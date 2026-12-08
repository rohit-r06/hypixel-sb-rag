package hypixelsbrag.client;

import com.mojang.brigadier.arguments.StringArgumentType;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.ClientCommands;
import net.minecraft.network.chat.Component;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class SkyRAGClient implements ClientModInitializer {
	public static final String MOD_ID = "skyrag";
	public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

	@Override
	public void onInitializeClient() {
		LOGGER.info("[SkyRAG] Client mod initialised!");

		ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> {
			dispatcher.register(
					ClientCommands.literal("ask")
							.then(
									ClientCommands.argument("question", StringArgumentType.greedyString())
											.executes(context -> {
												String question = StringArgumentType.getString(context, "question");
												context.getSource().sendFeedback(
														Component.literal("§a[SkyRAG] §fMod loaded! You asked: §e" + question)
												);
												return 1;
											})
							)
			);
		});
	}
}