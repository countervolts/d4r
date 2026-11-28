package dev.d4r.minecraft;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Operating system and GPU generation, which pick the native files, the kernel-translation target and the kernel cache. */
public final class D4rPlatform {
	private static String arch;
	private static boolean archKnown;
	private static int computeUnits = -1;

	private D4rPlatform() {
	}

	public static boolean windows() {
		return System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("win");
	}

	public static String nativeLibName() {
		return windows() ? "d4r_mc.dll" : "libd4r_mc.so";
	}

	public static String scanName() {
		return windows() ? "nvxrt-scan.exe" : "nvxrt-scan";
	}

	/** Folder (inside the d4r data dir) with the Vulkan layer and its manifest for this OS. */
	public static String layerDirName() {
		return windows() ? "layer-windows" : "layer";
	}

	public static String exe(String name) {
		return windows() ? name + ".exe" : name;
	}

	/** "gfx11" (RDNA3 / 3.5) or "gfx12" (RDNA4) for the GPU in this machine; null when there is none of those. Override: config/property {@code arch}. */
	public static synchronized String arch() {
		if (!archKnown) {
			archKnown = true;
			String forced = System.getProperty("d4r.arch", System.getenv("D4R_MC_ARCH"));
			arch = forced != null && !forced.isBlank() ? forced.trim() : windows() ? detectWindows() : detectLinux();
		}
		return arch;
	}

	/** Compute units of the largest AMD GPU, or 0 when unknown (the hand-written kernels' persistent grids are sized to it). */
	public static synchronized int computeUnits() {
		if (computeUnits < 0) {
			arch();
			computeUnits = Math.max(0, computeUnits);
		}
		return Math.max(computeUnits, 0);
	}

	/** Default kernel cache folder; the same names d4r's own installer uses. */
	public static String defaultKernelCache() {
		String home = System.getProperty("user.home");
		return home + "/.cache/" + ("gfx12".equals(arch()) ? "nvxrt" : "nvxrt-gfx11");
	}

	private static String detectLinux() {
		int bestSimd = -1;
		String best = null;
		try (var nodes = Files.newDirectoryStream(Path.of("/sys/class/kfd/kfd/topology/nodes"))) {
			for (Path n : nodes) {
				Path props = n.resolve("properties");
				if (!Files.isRegularFile(props)) {
					continue;
				}
				int target = 0, simd = 0;
				for (String l : Files.readAllLines(props)) {
					if (l.startsWith("gfx_target_version ")) {
						target = Integer.parseInt(l.substring(19).trim());
					} else if (l.startsWith("simd_count ")) {
						simd = Integer.parseInt(l.substring(11).trim());
					}
				}
				String gen = target / 10000 == 11 ? "gfx11" : target / 10000 == 12 ? "gfx12" : null;
				if (gen != null && simd > bestSimd) {   // only RDNA3/RDNA4 GPUs count; the biggest of them wins
					bestSimd = simd;
					best = gen;
					computeUnits = simd / 2;
				}
			}
		} catch (IOException | RuntimeException ignored) {
		}
		return best;
	}

	private static String detectWindows() {
		List<String> names = new ArrayList<>();
		try {
			Process p = new ProcessBuilder("reg", "query", "HKLM\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}", "/s", "/v", "DriverDesc").redirectErrorStream(true).start();
			String out = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
			p.waitFor();
			for (String l : out.split("\\R")) {
				int i = l.indexOf("REG_SZ");
				if (l.contains("DriverDesc") && i > 0) {
					names.add(l.substring(i + 6).trim());
				}
			}
		} catch (IOException | InterruptedException e) {
			return null;
		}
		String best = null;
		for (String n : names) {
			String a = classify(n);
			if (a != null && (best == null || n.contains("RX "))) {
				best = a;
				computeUnits = windowsComputeUnits(n);
			}
		}
		return best;
	}

	/** Same product-name rules as the Vulkan layer (the AMD Windows driver reports names, not chip ids). */
	static String classify(String name) {
		int rx = name.indexOf("RX ");
		if (rx >= 0 && rx + 4 < name.length() && Character.isDigit(name.charAt(rx + 4))) {
			char family = name.charAt(rx + 3);
			return family == '9' ? "gfx12" : family == '7' ? "gfx11" : null;
		}
		int w = name.indexOf("Radeon PRO W");
		if (w >= 0 && w + 12 < name.length()) {
			char family = name.charAt(w + 12);
			return family == '7' ? "gfx11" : family == '9' ? "gfx12" : null;
		}
		for (String igpu : new String[] {"780M", "760M", "740M", "880M", "890M", "8050S", "8060S"}) {
			if (name.contains(igpu)) {
				return "gfx11";
			}
		}
		return null;
	}

	private static int windowsComputeUnits(String n) {
		String[][] table = {
			{"9070 XT", "64"}, {"9070 GRE", "48"}, {"9070", "56"}, {"9060 XT", "32"}, {"9060", "28"},
			{"7900 XTX", "96"}, {"7900 XT", "84"}, {"7900 GRE", "80"}, {"7800 XT", "60"}, {"7700 XT", "54"}, {"7700", "40"},
			{"7600 XT", "32"}, {"7600", "32"}};
		for (String[] e : table) {
			if (n.contains(e[0])) {
				return Integer.parseInt(e[1]);
			}
		}
		return 0;
	}
}
