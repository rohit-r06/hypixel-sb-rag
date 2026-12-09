package hypixelsbrag.client;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.BufferedWriter;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.time.LocalTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;

public class RagBridgeService {
    private static final Logger LOGGER = LoggerFactory.getLogger("skyrag-bridge");
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();
    private static final DateTimeFormatter TIME_FMT = DateTimeFormatter.ofPattern("HH:mm:ss");

    private final Object startupLock = new Object();
    private final Deque<String> recentOutputLines = new ArrayDeque<>();
    private final HttpClient httpClient;
    private final RagConfig config;
    private final Path logDir;
    private final Path serverLogPath;

    private volatile Process managedServerProcess;
    private volatile CompletableFuture<Boolean> activeStartupFuture;
    private volatile String lastFailureReason = "None";

    public RagBridgeService(RagConfig config, Path logDir) {
        this.config = config;
        this.logDir = logDir;
        this.serverLogPath = logDir.toAbsolutePath().normalize().resolve("skyrag-server.log");
        this.httpClient = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(Duration.ofSeconds(2))
                .build();
    }

    public RagConfig getConfig() {
        return config;
    }

    public Path getServerLogPath() {
        return serverLogPath;
    }

    public void sendStatusReport(Consumer<String> chatSink) {
        isServerHealthy().thenAccept(healthy -> {
            boolean procAlive = managedServerProcess != null && managedServerProcess.isAlive();
            String lastLine = getLastOutputLine();
            chatSink.accept("§6[SkyRAG Status] §fHealthy: " + (healthy ? "§aYES" : "§cNO")
                    + " §7| Process Alive: " + (procAlive ? "§aYES" : "§cNO"));
            chatSink.accept("§7Log Path: §f" + serverLogPath);
            chatSink.accept("§7Command: §f" + String.join(" ", config.serverCommand));
            chatSink.accept("§7Last Error: §c" + lastFailureReason);
            if (!lastLine.isEmpty()) {
                chatSink.accept("§7Last Output: §e" + lastLine);
            }
        });
    }

    public CompletableFuture<Boolean> handleLoadRag(Consumer<String> chatSink) {
        return isServerHealthy().thenCompose(alreadyHealthy -> {
            if (alreadyHealthy) {
                chatSink.accept("§a[SkyRAG] §fRAG server is already loaded and ready.");
                return CompletableFuture.completedFuture(true);
            }
            return ensureServerReady(chatSink).thenApply(ready -> {
                if (ready) {
                    chatSink.accept("§a[SkyRAG] §fRAG server loaded and ready for §e/ask§f!");
                } else {
                    reportStartupFailure(chatSink);
                }
                return ready;
            });
        });
    }

    public CompletableFuture<String> handleAsk(String question, Consumer<String> chatSink) {
        String trimmed = question == null ? "" : question.trim();
        if (trimmed.isEmpty()) {
            String err = "Please enter a question after /ask.";
            chatSink.accept("§c[SkyRAG] §f" + err);
            return CompletableFuture.completedFuture(err);
        }

        return ensureServerReady(chatSink).thenCompose(ready -> {
            if (!ready) {
                reportStartupFailure(chatSink);
                return CompletableFuture.completedFuture(lastFailureReason);
            }

            chatSink.accept("§7[SkyRAG] Searching wiki & thinking...");
            return sendAskRequest(trimmed, chatSink);
        });
    }

    private void reportStartupFailure(Consumer<String> chatSink) {
        chatSink.accept("§c[SkyRAG] §fServer failed to start: §e" + lastFailureReason);
        String lastLine = getLastOutputLine();
        if (!lastLine.isEmpty()) {
            chatSink.accept("§7Last server output: §f" + lastLine);
        }
        chatSink.accept("§7Full log: §f" + serverLogPath);
    }

    public CompletableFuture<Boolean> ensureServerReady(Consumer<String> chatSink) {
        return isServerHealthy().thenCompose(healthy -> {
            if (healthy) {
                return CompletableFuture.completedFuture(true);
            }

            synchronized (startupLock) {
                if (activeStartupFuture != null && !activeStartupFuture.isDone()) {
                    chatSink.accept("§7[SkyRAG] Server is currently booting, waiting...");
                    return activeStartupFuture;
                }

                chatSink.accept("§e[SkyRAG] §7Starting local RAG server (loading MiniLM & ChromaDB)...");
                activeStartupFuture = CompletableFuture.supplyAsync(this::spawnAndPollServer);
                return activeStartupFuture;
            }
        });
    }

    public CompletableFuture<Boolean> isServerHealthy() {
        HttpRequest healthReq = HttpRequest.newBuilder()
                .uri(URI.create(config.baseUrl + "/health"))
                .timeout(Duration.ofMillis(800))
                .GET()
                .build();

        return httpClient.sendAsync(healthReq, HttpResponse.BodyHandlers.ofString())
                .thenApply(resp -> resp.statusCode() == 200)
                .exceptionally(ex -> false);
    }

    private boolean spawnAndPollServer() {
        try {
            if (managedServerProcess == null || !managedServerProcess.isAlive()) {
                Files.createDirectories(logDir);
                synchronized (recentOutputLines) {
                    recentOutputLines.clear();
                }

                ProcessBuilder pb = new ProcessBuilder(config.serverCommand);
                pb.environment().put("WSL_UTF8", "1");
                pb.environment().put("PYTHONUNBUFFERED", "1");

                if (config.workingDirectory != null && !config.workingDirectory.isBlank()) {
                    File workDir = new File(config.workingDirectory);
                    if (workDir.isDirectory()) {
                        pb.directory(workDir);
                        pb.environment().put("PYTHONPATH", new File(workDir, "src").getAbsolutePath());
                    }
                }
                pb.redirectErrorStream(true);

                LOGGER.info("[SkyRAG] Launching server command: {} (log: {})", config.serverCommand, serverLogPath);
                managedServerProcess = pb.start();

                Process procRef = managedServerProcess;
                Thread readerThread = new Thread(
                        () -> drainProcessOutput(procRef.getInputStream(), serverLogPath),
                        "skyrag-server-log-reader"
                );
                readerThread.setDaemon(true);
                readerThread.start();
            }

            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(config.startupTimeoutSeconds);
            while (System.nanoTime() < deadline) {
                if (managedServerProcess != null && !managedServerProcess.isAlive()) {
                    // Brief pause so readerThread finishes flushing final error lines
                    Thread.sleep(200);
                    int code = managedServerProcess.exitValue();
                    lastFailureReason = "Process exited early with code " + code;
                    LOGGER.error("[SkyRAG] {}", lastFailureReason);
                    return false;
                }

                try {
                    if (isServerHealthy().get(1, TimeUnit.SECONDS)) {
                        lastFailureReason = "None";
                        return true;
                    }
                } catch (Exception ignored) {
                    // Still booting
                }

                Thread.sleep(500);
            }

            lastFailureReason = "Timed out after " + config.startupTimeoutSeconds
                    + "s waiting for " + config.baseUrl + "/health";
            LOGGER.error("[SkyRAG] {}", lastFailureReason);
        } catch (Exception e) {
            lastFailureReason = e.getClass().getSimpleName() + ": " + e.getMessage();
            LOGGER.error("[SkyRAG] Failed to launch RAG server process", e);
        }
        return false;
    }

    private void drainProcessOutput(InputStream in, Path logFile) {
        try (BufferedWriter writer = Files.newBufferedWriter(
                logFile,
                StandardCharsets.UTF_8,
                StandardOpenOption.CREATE,
                StandardOpenOption.TRUNCATE_EXISTING,
                StandardOpenOption.WRITE
        )) {
            writer.write("[" + LocalTime.now().format(TIME_FMT) + "] CMD: "
                    + String.join(" ", config.serverCommand));
            writer.newLine();
            writer.flush();

            ByteArrayOutputStream lineBuf = new ByteArrayOutputStream();
            int b;
            while ((b = in.read()) != -1) {
                if (b == 0x00 || b == '\r') {
                    // Strip NUL bytes emitted when wsl.exe outputs UTF-16LE
                    continue;
                }
                if (b == '\n') {
                    flushLogLine(lineBuf, writer);
                } else {
                    lineBuf.write(b);
                }
            }
            if (lineBuf.size() > 0) {
                flushLogLine(lineBuf, writer);
            }
        } catch (IOException e) {
            LOGGER.error("[SkyRAG] Failed writing server log to {}", logFile, e);
        }
    }

    private void flushLogLine(ByteArrayOutputStream lineBuf, BufferedWriter writer) throws IOException {
        String line = lineBuf.toString(StandardCharsets.UTF_8).trim();
        lineBuf.reset();
        if (line.isEmpty()) {
            return;
        }
        String stamped = "[" + LocalTime.now().format(TIME_FMT) + "] " + line;
        writer.write(stamped);
        writer.newLine();
        writer.flush();
        LOGGER.info("[SkyRAG-Server] {}", line);

        synchronized (recentOutputLines) {
            if (recentOutputLines.size() >= 15) {
                recentOutputLines.removeFirst();
            }
            recentOutputLines.addLast(line);
        }
    }

    private String getLastOutputLine() {
        synchronized (recentOutputLines) {
            return recentOutputLines.isEmpty() ? "" : recentOutputLines.getLast();
        }
    }

    private CompletableFuture<String> sendAskRequest(String question, Consumer<String> chatSink) {
        JsonObject payload = new JsonObject();
        payload.addProperty("prompt", question);
        payload.addProperty("top_k", config.topK);

        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(config.baseUrl + "/ask"))
                .timeout(Duration.ofSeconds(config.requestTimeoutSeconds))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(payload.toString(), StandardCharsets.UTF_8))
                .build();

        return httpClient.sendAsync(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8))
                .thenApply(response -> {
                    if (response.statusCode() != 200) {
                        String body = response.body() == null ? "" : response.body().trim();
                        LOGGER.error("[SkyRAG] /ask HTTP {} | Request: {} | Body: {}",
                                response.statusCode(), payload, body);
                        String detail = body.length() > 140 ? body.substring(0, 140) + "..." : body;
                        String err = "Server returned HTTP " + response.statusCode()
                                + (detail.isEmpty() ? "" : " (" + detail + ")");
                        chatSink.accept("§c[SkyRAG] §f" + err);
                        return err;
}

                    JsonObject json = JsonParser.parseString(response.body()).getAsJsonObject();
                    String answer = json.has("answer")
                            ? json.get("answer").getAsString().trim()
                            : "No answer returned.";
                    int latencyMs = json.has("latency_ms") ? json.get("latency_ms").getAsInt() : -1;

                    Set<String> sourceTitles = new LinkedHashSet<>();
                    if (json.has("sources") && json.get("sources").isJsonArray()) {
                        JsonArray sources = json.getAsJsonArray("sources");
                        for (JsonElement el : sources) {
                            if (el.isJsonObject() && el.getAsJsonObject().has("title")) {
                                sourceTitles.add(el.getAsJsonObject().get("title").getAsString());
                            }
                        }
                    }

                    chatSink.accept("§a[SkyRAG] §f" + answer);
                    if (!sourceTitles.isEmpty()) {
                        String latencyTag = latencyMs >= 0 ? " §8(" + latencyMs + "ms)" : "";
                        chatSink.accept("§7Sources: §b" + String.join("§7, §b", sourceTitles) + latencyTag);
                    }
                    return answer;
                })
                .exceptionally(ex -> {
                    LOGGER.error("[SkyRAG] /ask request failed", ex);
                    String err = "Request failed: " + ex.getMessage();
                    chatSink.accept("§c[SkyRAG] §f" + err);
                    return err;
                });
    }

    public void shutdown() {
        if (managedServerProcess != null && managedServerProcess.isAlive()) {
            LOGGER.info("[SkyRAG] Shutting down managed RAG server process...");
            managedServerProcess.destroy();
            try {
                if (!managedServerProcess.waitFor(3, TimeUnit.SECONDS)) {
                    managedServerProcess.destroyForcibly();
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                managedServerProcess.destroyForcibly();
            }
        }
    }

    public static RagConfig loadOrCreateConfig(Path configDir, Path searchStartDir) {
        Path configPath = configDir.resolve("skyrag.json");
        if (Files.exists(configPath)) {
            try {
                String raw = Files.readString(configPath, StandardCharsets.UTF_8);
                RagConfig loaded = GSON.fromJson(raw, RagConfig.class);
                boolean isLegacyBroken = loaded != null
                        && loaded.serverCommand != null
                        && (loaded.serverCommand.contains("-lc")
                        || loaded.serverCommand.stream().anyMatch(s -> s.contains("~/personal_projects")));

                if (loaded != null && loaded.serverCommand != null && !loaded.serverCommand.isEmpty() && !isLegacyBroken) {
                    return loaded;
                }
            } catch (IOException e) {
                LOGGER.warn("[SkyRAG] Could not read skyrag.json, regenerating defaults", e);
            }
        }

        RagConfig defaults = RagConfig.createDefault(searchStartDir);
        try {
            Files.createDirectories(configDir);
            Files.writeString(configPath, GSON.toJson(defaults), StandardCharsets.UTF_8);
        } catch (IOException e) {
            LOGGER.warn("[SkyRAG] Could not write default skyrag.json", e);
        }
        return defaults;
    }

    public static class RagConfig {
        public String baseUrl = "http://127.0.0.1:8000";
        public int topK = 4;
        public int startupTimeoutSeconds = 60;
        public int requestTimeoutSeconds = 30;
        public String workingDirectory = "";
        public List<String> serverCommand = new ArrayList<>();

        public static RagConfig createDefault(Path startDir) {
            RagConfig cfg = new RagConfig();
            Path repoRoot = findRepoRoot(startDir);
            String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);

            if (os.contains("win")) {
                Path winPython = repoRoot != null
                        ? repoRoot.resolve(".venv").resolve("Scripts").resolve("python.exe")
                        : null;
                if (winPython != null && Files.exists(winPython)) {
                    cfg.workingDirectory = repoRoot.toString();
                    cfg.serverCommand = List.of(
                            winPython.toString(),
                            "-m", "hypixel_sb_rag.query.rag",
                            "--serve", "--host", "127.0.0.1", "--port", "8000"
                    );
                } else {
                    cfg.serverCommand = List.of(
                            "wsl.exe",
                            "--cd", "/home/rohitr06/personal_projects/hypixel-sb-rag",
                            "--",
                            "env", "PYTHONPATH=src",
                            ".venv/bin/python",
                            "-m", "hypixel_sb_rag.query.rag",
                            "--serve", "--host", "127.0.0.1", "--port", "8000"
                    );
                }
            } else {
                Path unixPython = repoRoot != null
                        ? repoRoot.resolve(".venv").resolve("bin").resolve("python")
                        : null;
                if (unixPython != null && Files.exists(unixPython)) {
                    cfg.workingDirectory = repoRoot.toString();
                    cfg.serverCommand = List.of(
                            unixPython.toString(),
                            "-m", "hypixel_sb_rag.query.rag",
                            "--serve", "--host", "127.0.0.1", "--port", "8000"
                    );
                } else {
                    cfg.serverCommand = List.of(
                            "python3", "-m", "hypixel_sb_rag.query.rag",
                            "--serve", "--host", "127.0.0.1", "--port", "8000"
                    );
                }
            }
            return cfg;
        }

        private static Path findRepoRoot(Path startDir) {
            Path cursor = startDir.toAbsolutePath().normalize();
            for (int i = 0; i < 4 && cursor != null; i++) {
                if (Files.isDirectory(cursor.resolve(".venv"))) {
                    return cursor;
                }
                cursor = cursor.getParent();
            }
            return null;
        }
    }
}