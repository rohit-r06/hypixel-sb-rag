package hypixelsbrag.client;

import com.mojang.brigadier.arguments.StringArgumentType;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.ClientCommands;
import net.fabricmc.fabric.api.client.command.v2.FabricClientCommandSource;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Minecraft;
import net.minecraft.network.chat.Component;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.file.Path;

public class SkyRAGClient implements ClientModInitializer {
	public static final String MOD_ID = "skyrag";
	public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

	private RagBridgeService bridge;

	@Override
	public void onInitializeClient() {
		Path configDir = FabricLoader.getInstance().getConfigDir();
		Path gameDir = FabricLoader.getInstance().getGameDir();
		RagBridgeService.RagConfig config = RagBridgeService.loadOrCreateConfig(configDir, gameDir);

		this.bridge = new RagBridgeService(config, configDir);
		LOGGER.info("[SkyRAG] Client mod initialised! GameDir: {} | ConfigDir: {} | ServerLog: {}",
				gameDir, configDir, bridge.getServerLogPath());

		Runtime.getRuntime().addShutdownHook(new Thread(bridge::shutdown, "skyrag-shutdown-hook"));

		ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> {
			dispatcher.register(
					ClientCommands.literal("loadrag")
							.executes(context -> {
								FabricClientCommandSource source = context.getSource();
								bridge.handleLoadRag(msg -> sendChat(source, msg));
								return 1;
							})
			);

			dispatcher.register(
					ClientCommands.literal("ragstatus")
							.executes(context -> {
								FabricClientCommandSource source = context.getSource();
								bridge.sendStatusReport(msg -> sendChat(source, msg));
								return 1;
							})
			);

			dispatcher.register(
					ClientCommands.literal("ask")
							.then(
									ClientCommands.argument("question", StringArgumentType.greedyString())
											.executes(context -> {
												FabricClientCommandSource source = context.getSource();
												String question = StringArgumentType.getString(context, "question");
												bridge.handleAsk(question, msg -> sendChat(source, msg));
												return 1;
											})
							)
			);
		});
	}

	private void sendChat(FabricClientCommandSource source, String message) {
		Minecraft.getInstance().execute(() -> source.sendFeedback(Component.literal(message)));
	}
}