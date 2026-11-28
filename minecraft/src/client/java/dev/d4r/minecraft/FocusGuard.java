package dev.d4r.minecraft;

import com.mojang.blaze3d.platform.Window;
import dev.d4r.minecraft.mixin.WindowAccessor;
import net.minecraft.client.Minecraft;
import org.lwjgl.sdl.SDLVideo;

/**
 * Minecraft drops to 10 fps while it believes its window is unfocused (exclusive fullscreen) or iconified. After a tab-out the focus event can
 * get lost, and the game then stays at 10 fps although the window is back. If SDL reports the window as focused and visible for half a
 * second while Minecraft still thinks otherwise, the flag is corrected.
 */
public final class FocusGuard {
	private static long mismatchSince;

	private FocusGuard() {
	}

	public static void tick(Minecraft mc) {
		Window w = mc.getWindow();
		if (w == null) {
			return;
		}
		long flags = SDLVideo.SDL_GetWindowFlags(w.handle());
		boolean sdlFocused = (flags & SDLVideo.SDL_WINDOW_INPUT_FOCUS) != 0;
		boolean sdlIconified = (flags & SDLVideo.SDL_WINDOW_MINIMIZED) != 0;
		if (sdlFocused && !sdlIconified && !w.isFocused()) {
			long now = System.nanoTime();
			if (mismatchSince == 0) {
				mismatchSince = now;
			} else if (now - mismatchSince > 500_000_000L) {
				((WindowAccessor) (Object) w).d4r$setFocused(true);
				mismatchSince = 0;
				D4rClient.LOGGER.warn("[D4R] the window is focused but Minecraft had missed it (it would stay at 10 fps): focus restored");
			}
		} else {
			mismatchSince = 0;
		}
	}
}
