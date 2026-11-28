package dev.d4r.minecraft.mixin;

import com.mojang.blaze3d.platform.Window;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(Window.class)
public interface WindowAccessor {
	@Accessor("focused")
	void d4r$setFocused(boolean focused);
}
