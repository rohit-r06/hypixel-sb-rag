package hypixelsbrag.client;

import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;

import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SkyRAGClientTest {

    private RagBridgeService bridge;
    private HttpServer mockServer;

    @AfterEach
    void tearDown() {
        if (bridge != null) {
            bridge.shutdown();
        }
        if (mockServer != null) {
            mockServer.stop(0);
        }
    }

    @Test
    void testLoadRagAndAskWithMockHttpServer(@TempDir Path tempDir) throws Exception {
        AtomicBoolean serverReady = new AtomicBoolean(false);

        mockServer = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        int port = mockServer.getAddress().getPort();

        mockServer.createContext("/health", exchange -> {
            int code = serverReady.get() ? 200 : 503;
            byte[] body = "{\"status\":\"ok\"}".getBytes(StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(code, body.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(body);
            }
        });

        mockServer.createContext("/ask", exchange -> {
            String json = """
					{
					  "query": "tier xii flower minion",
					  "answer": "Crafted after gaining the recipe from Museum Milestone 10.",
					  "sources": [{"title": "Minions", "section": "Tier XII Minions", "url": "", "score": 0.89}],
					  "latency_ms": 420
					}
					""";
            byte[] body = json.getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, body.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(body);
            }
        });
        mockServer.start();

        RagBridgeService.RagConfig cfg = new RagBridgeService.RagConfig();
        cfg.baseUrl = "http://127.0.0.1:" + port;
        cfg.startupTimeoutSeconds = 5;
        // Dummy process that stays alive while mockServer toggles healthy
        cfg.serverCommand = List.of("sleep", "10");

        bridge = new RagBridgeService(cfg, tempDir);
        List<String> chatLog = new CopyOnWriteArrayList<>();

        // Simulate server becoming healthy 600ms after /loadrag triggers spawn
        new Thread(() -> {
            try {
                Thread.sleep(600);
                serverReady.set(true);
            } catch (InterruptedException ignored) {
            }
        }).start();

        boolean loaded = bridge.handleLoadRag(chatLog::add).get(5, TimeUnit.SECONDS);
        assertTrue(loaded, "Expected /loadrag to report server ready");
        assertTrue(chatLog.stream().anyMatch(m -> m.contains("loaded and ready")));

        // Second /loadrag call should detect it is already warm
        chatLog.clear();
        boolean secondLoad = bridge.handleLoadRag(chatLog::add).get(3, TimeUnit.SECONDS);
        assertTrue(secondLoad);
        assertTrue(chatLog.stream().anyMatch(m -> m.contains("already loaded and ready")));

        // Now test /ask
        chatLog.clear();
        String answer = bridge.handleAsk("how do i get a tier xii flower minion", chatLog::add)
                .get(5, TimeUnit.SECONDS);
        assertTrue(answer.contains("Museum Milestone 10"));
        assertTrue(chatLog.stream().anyMatch(m -> m.contains("Sources:") && m.contains("Minions")));
    }

    @Test
    @EnabledIfSystemProperty(named = "liveRag", matches = "true")
    void testLiveWslEndToEndPipeline(@TempDir Path tempDir) throws Exception {
        // Automatically locates ../.venv/bin/python from hypixel-sb-rag/mod
        RagBridgeService.RagConfig cfg = RagBridgeService.RagConfig.createDefault(Path.of("").toAbsolutePath());
        cfg.startupTimeoutSeconds = 45;
        cfg.requestTimeoutSeconds = 45;

        bridge = new RagBridgeService(cfg, tempDir);
        List<String> chatLog = new CopyOnWriteArrayList<>();

        boolean loaded = bridge.handleLoadRag(msg -> {
            System.out.println("[CHAT] " + msg);
            chatLog.add(msg);
        }).get(50, TimeUnit.SECONDS);

        assertTrue(loaded, "Live Python FastAPI server failed to boot in WSL");

        String answer = bridge.handleAsk("how do i get a tier xii flower minion", msg -> {
            System.out.println("[CHAT] " + msg);
            chatLog.add(msg);
        }).get(50, TimeUnit.SECONDS);

        assertFalse(answer.isBlank());
    }
}