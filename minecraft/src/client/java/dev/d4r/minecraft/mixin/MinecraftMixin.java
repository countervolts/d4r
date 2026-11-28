package dev.d4r.minecraft.mixin;

import dev.d4r.minecraft.FrameGen;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(Minecraft.class)
public abstract class MinecraftMixin {
	/** Start of a frame, before input events are polled: the low-latency gate holds the frame back until the presenter is ready for it. */
	@Inject(method = "run", at = @At(value = "INVOKE", target = "Lcom/mojang/blaze3d/systems/RenderSystem;pollEvents(Lcom/mojang/blaze3d/platform/SDLEventHandler;)V"))
	private void d4r$frameGate(CallbackInfo ci) {
		FrameGen.frameGate();
	}
}
