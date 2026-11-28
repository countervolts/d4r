package dev.d4r.minecraft;

import java.util.ArrayList;
import java.util.List;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.network.chat.Component;

/** First-run setup: asks once whether D4R may download NVIDIA's DLSS-G DLL, then shows progress with an ETA. */
public final class D4rSetupScreen extends Screen {
	private static final int W = 360, H = 180;
	private static final String[] QUESTION = {
		"D4R needs NVIDIA's DLSS-G 310.9.16 library (one file, about 7 MB).",
		"It is downloaded once from NVIDIA's public Streamline release",
		"on GitHub and checked against a known SHA-256.",
		"NVIDIA's license applies:",
		D4rSetup.LICENSE_URL,
		"Missing build tools (Python, glslang) are fetched from their",
		"official releases too. Your GPU's kernels are then translated here.",
		"Nothing from NVIDIA is shipped inside this mod.",
	};
	private final Screen parent;
	private D4rSetup.State shown;

	public D4rSetupScreen(Screen parent) {
		super(Component.literal("D4R frame generation setup"));
		this.parent = parent;
	}

	@Override
	protected void init() {
		shown = D4rSetup.state();
		int x = this.width / 2, y = this.height / 2 - H / 2 + H - 28;
		switch (shown) {
			case NEEDS_LICENSE, IDLE -> {
				addRenderableWidget(Button.builder(Component.literal("Download and set up"), b -> D4rSetup.acceptLicense()).bounds(x - 170, y, 166, 20).build());
				addRenderableWidget(Button.builder(Component.literal("Not now"), b -> onClose()).bounds(x + 4, y, 166, 20).build());
			}
			case WORKING -> addRenderableWidget(Button.builder(Component.literal("Hide (keeps running)"), b -> onClose()).bounds(x - 80, y, 160, 20).build());
			default -> addRenderableWidget(Button.builder(Component.literal(shown == D4rSetup.State.READY ? "Done" : "Close"), b -> onClose()).bounds(x - 50, y, 100, 20).build());
		}
	}

	@Override
	public void extractRenderState(GuiGraphicsExtractor g, int mouseX, int mouseY, float a) {
		if (D4rSetup.state() != shown) {
			this.clearWidgets();
			this.init();
		}
		int left = this.width / 2 - W / 2, top = this.height / 2 - H / 2;
		g.fill(left, top, left + W, top + H, 0xD0101010);
		g.text(this.font, "D4R frame generation: first-time setup", left + 10, top + 10, 0xFFFFFFFF, true);
		switch (shown) {
			case WORKING -> progress(g, left, top);
			case READY -> {
				g.text(this.font, "All set. Frame generation is ready.", left + 10, top + 40, 0xFF8FE08F, true);
				g.text(this.font, "Use a 16:9 window or fullscreen size (720p to 2160p).", left + 10, top + 56, 0xFFCCCCCC, true);
			}
			case FAILED -> {
				g.text(this.font, "Setup failed:", left + 10, top + 34, 0xFFFF8080, true);
				int y = top + 50;
				for (String line : wrap(D4rSetup.message(), W - 20)) {
					if (y > top + H - 40) {
						break;
					}
					g.text(this.font, line, left + 10, y, 0xFFCCCCCC, true);
					y += 12;
				}
			}
			default -> {
				for (int i = 0; i < QUESTION.length; i++) {
					g.text(this.font, QUESTION[i], left + 10, top + 30 + i * 13, i == 4 ? 0xFF8AB4FF : 0xFFCCCCCC, true);
				}
			}
		}
		super.extractRenderState(g, mouseX, mouseY, a);
	}

	private void progress(GuiGraphicsExtractor g, int left, int top) {
		double p = Math.max(0, Math.min(1, D4rSetup.progress()));
		g.text(this.font, D4rSetup.message() + "...", left + 10, top + 40, 0xFFDDDDDD, true);
		int bx = left + 10, by = top + 64, bw = W - 20, bh = 12;
		g.fill(bx - 1, by - 1, bx + bw + 1, by + bh + 1, 0xFF5A5A5A);
		g.fill(bx, by, bx + bw, by + bh, 0xFF1A1A1A);
		g.fill(bx, by, bx + (int) (bw * p), by + bh, 0xFF4CAF50);
		String pct = Math.round(p * 100) + "%";
		g.text(this.font, pct, bx + bw / 2 - this.font.width(pct) / 2, by + 2, 0xFFFFFFFF, true);
		long eta = D4rSetup.etaSeconds();
		String t = eta < 0 ? "Estimating time left..." : eta <= 1 ? "Almost done" : "About " + (eta >= 60 ? (eta / 60) + " min " + (eta % 60) + " s" : eta + " s") + " left";
		g.text(this.font, t, left + 10, by + bh + 8, 0xFFAAAAAA, true);
		g.text(this.font, "This only happens once. You can hide this and keep playing.", left + 10, by + bh + 26, 0xFF888888, true);
	}

	private List<String> wrap(String text, int width) {
		List<String> lines = new ArrayList<>();
		StringBuilder cur = new StringBuilder();
		for (String word : text.split(" ")) {
			String next = cur.isEmpty() ? word : cur + " " + word;
			if (this.font.width(next) > width && !cur.isEmpty()) {
				lines.add(cur.toString());
				cur = new StringBuilder(word);
			} else {
				cur = new StringBuilder(next);
			}
		}
		if (!cur.isEmpty()) {
			lines.add(cur.toString());
		}
		return lines;
	}

	@Override
	public void onClose() {
		Minecraft.getInstance().gui.setScreen(parent);
	}
}
