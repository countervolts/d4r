package dev.d4r.minecraft;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;
import java.util.zip.ZipFile;
import net.fabricmc.loader.api.FabricLoader;

/**
 * First-run setup, so that the jar is all a user has to install:
 * <ol>
 * <li>unpacks the bundled native library, Vulkan layer, kernel translator and frame-generation scripts to {@code <gameDir>/d4r};</li>
 * <li>finds NVIDIA's DLSS-G 310.9.16 DLL (config, an existing d4r install) or downloads just that file from NVIDIA's public Streamline
 * release (after the user agrees; NVIDIA's license applies), verified by SHA-256;</li>
 * <li>translates the DLL's CUDA kernels for the GPU on this machine (about 30 s, once).</li>
 * </ol>
 * Everything derived from NVIDIA's DLL stays on the user's machine. Frame generation stays off until {@link State#READY}.
 */
public final class D4rSetup {
	public enum State { IDLE, NEEDS_LICENSE, WORKING, READY, FAILED }

	static final String DLL_SHA256 = "8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7";
	static final String SL_URL = "https://github.com/NVIDIA-RTX/Streamline/releases/download/v2.14.16/streamline-sdk-v2.14.16.zip";
	static final String SL_ENTRY = "bin/x64/nvngx_dlssg.dll";
	static final String LICENSE_URL = "https://github.com/NVIDIA-RTX/Streamline/blob/main/license.txt";

	// Build tools, fetched from their upstream releases (pinned, SHA-256 checked) only when not already installed
	static final String GLSLANG_VERSION = "16.6.0";
	static final String GLSLANG_URL = D4rPlatform.windows()
		? "https://github.com/KhronosGroup/glslang/releases/download/16.6.0/glslang-16.6.0-windows-x86_64-release.zip"
		: "https://github.com/KhronosGroup/glslang/releases/download/16.6.0/glslang-16.6.0-linux-x86_64-release.zip";
	static final String GLSLANG_SHA256 = D4rPlatform.windows()
		? "82bf434e69b9bb4829de7e2b4bc2c5e7a7861e53d66cf75e5cc70f5f694a8d9b"
		: "a3fc4f083b1793eb53e55fa3577ac9649ffbe0340715e30d116290fb5382393f";
	static final String PYTHON_VERSION = "3.12.16+20261124";
	static final String PYTHON_URL = D4rPlatform.windows()
		? "https://github.com/astral-sh/python-build-standalone/releases/download/20261124/cpython-3.12.16%2B20261124-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
		: "https://github.com/astral-sh/python-build-standalone/releases/download/20261124/cpython-3.12.16%2B20261124-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz";
	static final String PYTHON_SHA256 = D4rPlatform.windows()
		? "96694b50dcfde13d56e40346ddaa552a9cd650290e9b933cecf83c1d82226960"
		: "7e1adaea26c959d13aa1120be1ae62a1ea1bb52adcb382679fffe9217e22adff";

	private static volatile State state = State.IDLE;
	private static volatile String message = "";
	private static volatile boolean screenShown;
	private static volatile double progress;      // 0..1 over the whole setup
	private static volatile long etaSeconds = -1;  // -1: not known yet
	private static double stageLo, stageHi, laterSeconds;
	private static long stageStartNs;
	private static final int KERNELS_EXPECTED = 72;  // translations in DLSS-G 310.9.16 (only used for the bar)

	private D4rSetup() {
	}

	public static State state() {
		return state;
	}

	public static String message() {
		return message;
	}

	/** 0..1 over the whole setup. */
	public static double progress() {
		return progress;
	}

	/** Seconds left, or -1 while still unknown. */
	public static long etaSeconds() {
		return etaSeconds;
	}

	private static void stage(String text, double lo, double hi, double later) {
		message = text;
		stageLo = lo;
		stageHi = hi;
		laterSeconds = later;
		stageStartNs = System.nanoTime();
		progress = lo;
		etaSeconds = -1;
	}

	private static void stageProgress(double f) {
		f = Math.max(0, Math.min(1, f));
		progress = stageLo + (stageHi - stageLo) * f;
		double el = (System.nanoTime() - stageStartNs) / 1e9;
		etaSeconds = f > 0.03 ? Math.round(el * (1 - f) / f + laterSeconds) : -1;
	}

	public static boolean needsLicenseScreen() {
		return state == State.NEEDS_LICENSE && !screenShown;
	}

	public static void markScreenShown() {
		screenShown = true;
	}

	public static Path dataDir() {
		return FabricLoader.getInstance().getGameDir().resolve("d4r");
	}

	public static Path dllPath() {
		return dataDir().resolve("nvidia").resolve("nvngx_dlssg.dll");
	}

	// ------------------------------------------------------------------------------------------ bundle

	/** Unpacks the jar's {@code d4r/MANIFEST} files into the data dir (a no-op in a development run, which has no manifest, or when unchanged). */
	public static void extractBundle() {
		try (InputStream in = D4rSetup.class.getResourceAsStream("/d4r/MANIFEST")) {
			if (in == null) {
				return;
			}
			String manifest = new String(in.readAllBytes(), StandardCharsets.UTF_8);
			String version = FabricLoader.getInstance().getModContainer("d4r").map(m -> m.getMetadata().getVersion().getFriendlyString()).orElse("?");
			String stamp = version + "\n" + manifest;
			Path dir = dataDir();
			Path stampFile = dir.resolve(".bundle");
			if (Files.isRegularFile(stampFile) && Files.readString(stampFile).equals(stamp) && Files.isRegularFile(dir.resolve("libd4r_mc.so"))) {
				return;
			}
			Files.createDirectories(dir);
			for (String line : manifest.split("\n")) {
				String rel = line.trim();
				if (rel.isEmpty()) {
					continue;
				}
				// bundle/<x> lands in the data dir as <x>; everything else (fg/<WxH>/mfcN/script.txt) keeps its path
				String target = rel.startsWith("bundle/") ? rel.substring("bundle/".length()) : rel;
				Path out = dir.resolve(target).normalize();
				if (!out.startsWith(dir)) {
					continue;
				}
				try (InputStream src = D4rSetup.class.getResourceAsStream("/d4r/" + rel)) {
					if (src == null) {
						continue;
					}
					Files.createDirectories(out.getParent());
					Path tmp = out.resolveSibling(out.getFileName() + ".tmp");
					Files.copy(src, tmp, StandardCopyOption.REPLACE_EXISTING);
					Files.move(tmp, out, StandardCopyOption.REPLACE_EXISTING);
				}
				if (target.equals("nvxrt-scan") || target.endsWith(".so")) {
					out.toFile().setExecutable(true, false);
				}
			}
			Files.writeString(stampFile, stamp);
			D4rClient.LOGGER.info("[D4R] unpacked the bundled runtime to {}", dir);
		} catch (IOException e) {
			D4rClient.LOGGER.error("[D4R] cannot unpack the bundled runtime: {}", e.toString());
		}
	}

	// ------------------------------------------------------------------------------------------ first-run work

	/** Pre-launch, after the native bridge is loaded: starts the DLL + kernel work (or waits for the license answer). */
	public static void begin(D4rConfig c) {
		try {
			// the layer reads <cache>/arch when Minecraft enumerates the GPU, which is before the kernels exist
			Path cache = Path.of(c.kernelCache());
			Files.createDirectories(cache.resolve("kernels"));
			Path arch = cache.resolve("arch");
			if (!Files.isRegularFile(arch)) {
				Files.writeString(arch, D4rPlatform.arch() + "\n");
			}
			NativeBridge.setEnv("D4R_FG_DLL", dllPath().toString());
		} catch (IOException e) {
			fail("cannot prepare the kernel cache: " + e);
			return;
		}
		Path dll = findDll(c);
		if (dll != null) {
			start(dll);
		} else if (c.acceptNvidiaLicense()) {
			start(null);
		} else {
			state = State.NEEDS_LICENSE;
			message = "needs NVIDIA's DLSS-G DLL";
		}
	}

	/** The user agreed to the download (title-screen prompt). */
	public static void acceptLicense() {
		if (state == State.NEEDS_LICENSE) {
			start(null);
		}
	}

	private static void start(Path dll) {
		state = State.WORKING;
		message = "starting";
		Thread t = new Thread(() -> work(dll), "d4r-setup");
		t.setDaemon(true);
		t.start();
	}

	private static void fail(String reason) {
		message = reason;
		state = State.FAILED;
		D4rClient.LOGGER.error("[D4R] setup failed: {}", reason);
	}

	private static void work(Path found) {
		try {
			Path dll = dllPath();
			boolean needDll = found == null;
			boolean needPython = pythonExe() == null, needGlslang = glslangDir() == null && !onPath("glslangValidator");
			double wDll = needDll ? 0.10 : 0, wPy = needPython ? 0.30 : 0, wGl = needGlslang ? 0.08 : 0, wTr = 0.52;
			double total = wDll + wPy + wGl + wTr, at = 0;
			if (needDll) {
				stage("Downloading NVIDIA's DLSS-G library", at / total, (at + wDll) / total, 20 + (needPython ? 10 : 0));
				at += wDll;
				byte[] data = download();
				Files.createDirectories(dll.getParent());
				Path tmp = dll.resolveSibling("nvngx_dlssg.dll.tmp");
				Files.write(tmp, data);
				Files.move(tmp, dll, StandardCopyOption.REPLACE_EXISTING);
			} else if (!found.toAbsolutePath().normalize().equals(dll.toAbsolutePath().normalize())) {
				Files.createDirectories(dll.getParent());
				Files.copy(found, dll, StandardCopyOption.REPLACE_EXISTING);
			}
			if (needPython) {
				stage("Downloading Python (build tool)", at / total, (at + wPy) / total, 25);
				at += wPy;
				installPython();
			}
			if (needGlslang) {
				stage("Downloading glslang (build tool)", at / total, (at + wGl) / total, 25);
				at += wGl;
				installGlslang();
			}
			stage("Translating kernels for your GPU", at / total, 1, 0);
			translate(dll);
			progress = 1;
			etaSeconds = 0;
			message = "ready";
			state = State.READY;
			D4rClient.LOGGER.info("[D4R] setup complete");
		} catch (Exception e) {
			fail(e.getMessage() != null ? e.getMessage() : e.toString());
		}
	}

	// ------------------------------------------------------------------------------------------ build tools

	private static Path toolsDir() {
		return dataDir().resolve("tools-bin");
	}

	/** The python3 to run the translator with: the system one when there is one, else the downloaded one; null when neither exists. */
	private static Path pythonExe() {
		Path sys = D4rPlatform.windows() ? null : onPathFile("python3");   // on Windows "python" is often the Store stub: always use ours
		if (sys != null) {
			return sys;
		}
		Path own = ownPython();
		return Files.isExecutable(own) && Files.isRegularFile(toolsDir().resolve(".python-" + PYTHON_VERSION)) ? own : null;
	}

	private static Path ownPython() {
		Path root = toolsDir().resolve("python");
		return D4rPlatform.windows() ? root.resolve("python.exe") : root.resolve("bin").resolve("python3");
	}

	/** Folder holding the downloaded glslangValidator, or null. */
	private static Path glslangDir() {
		Path bin = toolsDir().resolve("bin");
		return Files.isRegularFile(bin.resolve(D4rPlatform.exe("glslangValidator"))) && Files.isRegularFile(toolsDir().resolve(".glslang-" + GLSLANG_VERSION)) ? bin : null;
	}

	private static void installPython() throws IOException, InterruptedException {
		Path tar = fetch(PYTHON_URL, PYTHON_SHA256);
		try {
			Path tools = toolsDir();
			deleteTree(tools.resolve("python"));
			Files.createDirectories(tools);
			Process p = new ProcessBuilder("tar", "-xzf", tar.toString(), "-C", tools.toString()).redirectErrorStream(true).start();
			String out = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
			if (p.waitFor() != 0 || !Files.isRegularFile(ownPython())) {
				throw new IOException("cannot unpack Python: " + out.trim());
			}
			Files.writeString(tools.resolve(".python-" + PYTHON_VERSION), "ok\n");
		} finally {
			Files.deleteIfExists(tar);
		}
	}

	private static void installGlslang() throws IOException, InterruptedException {
		Path zip = fetch(GLSLANG_URL, GLSLANG_SHA256);
		try (ZipFile z = new ZipFile(zip.toFile())) {
			var entry = z.getEntry("bin/" + D4rPlatform.exe("glslang"));
			if (entry == null) {
				throw new IOException("bin/" + D4rPlatform.exe("glslang") + " not found in the glslang archive");
			}
			Path bin = toolsDir().resolve("bin");
			Files.createDirectories(bin);
			Path exe = bin.resolve(D4rPlatform.exe("glslangValidator"));   // the release ships it as a link to 'glslang' (or not at all on Windows)
			try (InputStream in = z.getInputStream(entry)) {
				Files.copy(in, exe, StandardCopyOption.REPLACE_EXISTING);
			}
			exe.toFile().setExecutable(true, false);
			Files.writeString(toolsDir().resolve(".glslang-" + GLSLANG_VERSION), "ok\n");
		} finally {
			Files.deleteIfExists(zip);
		}
	}

	/** Downloads a pinned file to a temp file with progress; the SHA-256 must match. */
	private static Path fetch(String url, String sha256) throws IOException, InterruptedException {
		Path tmp = Files.createTempFile("d4r-tool", ".bin");
		try {
			HttpResponse<InputStream> r = HTTP.send(HttpRequest.newBuilder(URI.create(url)).GET().build(), HttpResponse.BodyHandlers.ofInputStream());
			if (r.statusCode() != 200) {
				r.body().close();
				throw new IOException("HTTP " + r.statusCode() + " from " + url);
			}
			long len = r.headers().firstValueAsLong("Content-Length").orElse(-1);
			MessageDigest md = MessageDigest.getInstance("SHA-256");
			long got = 0;
			try (InputStream in = r.body(); var out = Files.newOutputStream(tmp)) {
				byte[] buf = new byte[1 << 16];
				int n;
				while ((n = in.read(buf)) > 0) {
					out.write(buf, 0, n);
					md.update(buf, 0, n);
					got += n;
					if (len > 0) {
						stageProgress(got / (double) len);
					}
				}
			}
			if (!sha256.equals(HexFormat.of().formatHex(md.digest()))) {
				throw new IOException("SHA-256 mismatch for " + url);
			}
			return tmp;
		} catch (IOException | InterruptedException | RuntimeException | java.security.NoSuchAlgorithmException e) {
			Files.deleteIfExists(tmp);
			if (e instanceof InterruptedException ie) {
				throw ie;
			}
			throw e instanceof IOException io ? io : new IOException(e.toString());
		}
	}

	private static void deleteTree(Path root) throws IOException {
		if (!Files.exists(root)) {
			return;
		}
		try (var walk = Files.walk(root)) {
			for (Path p : (Iterable<Path>) walk.sorted(java.util.Comparator.reverseOrder())::iterator) {
				Files.delete(p);
			}
		}
	}

	private static Path findDll(D4rConfig c) {
		List<Path> candidates = new ArrayList<>();
		if (!c.dlssgDll().isBlank()) {
			candidates.add(Path.of(c.dlssgDll()));
		}
		candidates.add(dllPath());
		String home = System.getProperty("user.home");
		candidates.add(Path.of(home, ".cache", "d4r", "nvidia", "dlssg", "nvngx_dlssg.dll"));
		String local = System.getenv("LOCALAPPDATA");
		if (local != null) {
			candidates.add(Path.of(local, "d4r", "nvidia", "dlssg", "nvngx_dlssg.dll"));
		}
		for (Path p : candidates) {
			try {
				if (Files.isRegularFile(p) && DLL_SHA256.equals(sha256(Files.readAllBytes(p)))) {
					return p;
				}
			} catch (IOException ignored) {
			}
		}
		return null;
	}

	private static String sha256(byte[] data) {
		try {
			return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(data));
		} catch (java.security.NoSuchAlgorithmException e) {
			throw new IllegalStateException(e);
		}
	}

	// ------------------------------------------------------------------------------------------ translation

	private static void translate(Path dll) throws IOException, InterruptedException {
		Path dir = dataDir();
		Path script = dir.resolve("tools").resolve("dlssg_setup.py");
		Path scan = dir.resolve(D4rPlatform.scanName());
		if (!Files.isRegularFile(script) || !Files.isRegularFile(scan)) {
			throw new IOException("the kernel translator is missing from " + dir + " (use the release jar, or run scripts/build-native.sh and ./gradlew build)");
		}
		Path python = pythonExe();
		if (python == null || (glslangDir() == null && !onPath("glslangValidator"))) {
			throw new IOException("the build tools (Python, glslang) are missing and could not be installed");
		}
		ProcessBuilder pb = new ProcessBuilder(python.toString(), "-I", script.toString(), "--arch", D4rPlatform.arch(), "--cache", D4rConfig.get().kernelCache(), "--scan", scan.toString(), dll.toString());
		Path gl = glslangDir();
		if (gl != null) {
			pb.environment().put("PATH", gl + java.io.File.pathSeparator + System.getenv().getOrDefault("PATH", ""));
		}
		if (System.getenv("NVXRT_CUS") == null) {
			int cus = D4rPlatform.computeUnits();
			if (cus > 0) {
				pb.environment().put("NVXRT_CUS", Integer.toString(cus));
			}
		}
		Path log = dir.resolve("setup.log");
		pb.redirectErrorStream(true).redirectOutput(log.toFile());
		Process proc = pb.start();
		while (!proc.waitFor(300, java.util.concurrent.TimeUnit.MILLISECONDS)) {
			stageProgress(Math.min(0.98, translatedKernels() / (double) KERNELS_EXPECTED));
		}
		int rc = proc.exitValue();
		if (rc != 0) {
			String tail = "";
			try {
				List<String> lines = Files.readAllLines(log);
				tail = lines.isEmpty() ? "" : ": " + lines.get(lines.size() - 1);
			} catch (IOException ignored) {
			}
			throw new IOException("kernel translation failed (exit " + rc + ")" + tail + " (see " + log + ")");
		}
	}

	/** Kernels translated so far: "ok" lines of the newest build log in the kernel cache. */
	private static int translatedKernels() {
		try (var logs = Files.newDirectoryStream(Path.of(D4rConfig.get().kernelCache()), "build-*.log")) {
			Path newest = null;
			for (Path l : logs) {
				if (newest == null || Files.getLastModifiedTime(l).compareTo(Files.getLastModifiedTime(newest)) > 0) {
					newest = l;
				}
			}
			if (newest == null) {
				return 0;
			}
			int n = 0;
			for (String line : Files.readAllLines(newest, StandardCharsets.ISO_8859_1)) {
				if (line.startsWith("ok ")) {
					n++;
				}
			}
			return n;
		} catch (IOException | RuntimeException e) {
			return 0;
		}
	}

	private static boolean onPath(String tool) {
		return onPathFile(tool) != null;
	}

	private static Path onPathFile(String tool) {
		String path = System.getenv("PATH");
		if (path == null) {
			return null;
		}
		for (String p : path.split(java.io.File.pathSeparator)) {
			if (!p.isEmpty() && Files.isExecutable(Path.of(p, D4rPlatform.exe(tool)))) {
				return Path.of(p, D4rPlatform.exe(tool));
			}
		}
		return null;
	}

	// ------------------------------------------------------------------------------------------ download

	private static final HttpClient HTTP = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build();

	/** Fetches only {@value #SL_ENTRY} out of the 263 MiB Streamline zip with HTTP range requests; falls back to the whole zip. */
	private static byte[] download() throws IOException, InterruptedException {
		byte[] data = null;
		try {
			data = downloadEntryByRange();
		} catch (IOException | RuntimeException e) {
			D4rClient.LOGGER.warn("[D4R] ranged download failed ({}); fetching the whole archive", e.toString());
		}
		if (data == null || !DLL_SHA256.equals(sha256(data))) {
			message = "Downloading NVIDIA's Streamline SDK (263 MiB)";
			data = downloadWholeZip();
		}
		if (!DLL_SHA256.equals(sha256(data))) {
			throw new IOException("the downloaded nvngx_dlssg.dll does not match the expected DLSS-G 310.9.16 (SHA-256 mismatch)");
		}
		return data;
	}

	private record Resp(int statusCode, byte[] body, java.net.http.HttpHeaders headers) {
	}

	private static Resp get(String range, boolean track) throws IOException, InterruptedException {
		HttpRequest.Builder b = HttpRequest.newBuilder(URI.create(SL_URL)).GET();
		if (range != null) {
			b.header("Range", range);
		}
		HttpResponse<InputStream> r = HTTP.send(b.build(), HttpResponse.BodyHandlers.ofInputStream());
		if (r.statusCode() != 200 && r.statusCode() != 206) {
			r.body().close();
			throw new IOException("HTTP " + r.statusCode() + " from " + SL_URL);
		}
		long len = r.headers().firstValueAsLong("Content-Length").orElse(-1);
		ByteArrayOutputStream out = new ByteArrayOutputStream((int) Math.max(1 << 16, Math.min(len, 64 << 20)));
		try (InputStream in = r.body()) {
			byte[] buf = new byte[1 << 16];
			int n;
			while ((n = in.read(buf)) > 0) {
				out.write(buf, 0, n);
				if (track && len > 0) {
					stageProgress(out.size() / (double) len);
				}
			}
		}
		return new Resp(r.statusCode(), out.toByteArray(), r.headers());
	}

	private static byte[] downloadEntryByRange() throws IOException, InterruptedException {
		Resp tailResp = get("bytes=-2097152", false);
		if (tailResp.statusCode() != 206) {
			throw new IOException("server ignores range requests");
		}
		byte[] tail = tailResp.body();
		String cr = tailResp.headers().firstValue("Content-Range").orElseThrow(() -> new IOException("no Content-Range"));
		long total = Long.parseLong(cr.substring(cr.indexOf('/') + 1).trim());
		long tailStart = total - tail.length;
		ByteBuffer t = ByteBuffer.wrap(tail).order(ByteOrder.LITTLE_ENDIAN);
		int eocd = -1;
		for (int i = tail.length - 22; i >= 0; i--) {
			if (t.getInt(i) == 0x06054b50) {
				eocd = i;
				break;
			}
		}
		if (eocd < 0) {
			throw new IOException("no zip end record");
		}
		long cdSize = t.getInt(eocd + 12) & 0xFFFFFFFFL, cdOff = t.getInt(eocd + 16) & 0xFFFFFFFFL;
		if (cdOff == 0xFFFFFFFFL || cdSize == 0xFFFFFFFFL || cdOff < tailStart) {
			throw new IOException("central directory outside the fetched tail (or zip64)");
		}
		int p = (int) (cdOff - tailStart);
		long localOff = -1, csize = 0;
		int method = 0;
		byte[] want = SL_ENTRY.getBytes(StandardCharsets.UTF_8);
		while (p + 46 <= eocd && t.getInt(p) == 0x02014b50) {
			int meth = t.getShort(p + 10) & 0xFFFF;
			long cs = t.getInt(p + 20) & 0xFFFFFFFFL;
			int nl = t.getShort(p + 28) & 0xFFFF, el = t.getShort(p + 30) & 0xFFFF, cl = t.getShort(p + 32) & 0xFFFF;
			long lo = t.getInt(p + 42) & 0xFFFFFFFFL;
			if (nl == want.length && java.util.Arrays.equals(java.util.Arrays.copyOfRange(tail, p + 46, p + 46 + nl), want)) {
				localOff = lo;
				csize = cs;
				method = meth;
				break;
			}
			p += 46 + nl + el + cl;
		}
		if (localOff < 0) {
			throw new IOException(SL_ENTRY + " not found in the archive");
		}
		long span = 30 + 1024 + csize;
		Resp er = get("bytes=" + localOff + "-" + Math.min(total - 1, localOff + span), true);
		ByteBuffer e = ByteBuffer.wrap(er.body()).order(ByteOrder.LITTLE_ENDIAN);
		if (e.getInt(0) != 0x04034b50) {
			throw new IOException("bad local header");
		}
		int dataStart = 30 + (e.getShort(26) & 0xFFFF) + (e.getShort(28) & 0xFFFF);
		if (method == 0) {
			return java.util.Arrays.copyOfRange(er.body(), dataStart, dataStart + (int) csize);
		}
		if (method != 8) {
			throw new IOException("unsupported zip method " + method);
		}
		Inflater inf = new Inflater(true);
		inf.setInput(er.body(), dataStart, (int) csize);
		ByteArrayOutputStream out = new ByteArrayOutputStream(16 << 20);
		byte[] buf = new byte[1 << 16];
		try {
			while (!inf.finished()) {
				int n = inf.inflate(buf);
				if (n == 0 && (inf.needsInput() || inf.needsDictionary())) {
					break;
				}
				out.write(buf, 0, n);
			}
		} catch (DataFormatException ex) {
			throw new IOException("corrupt zip entry: " + ex.getMessage());
		} finally {
			inf.end();
		}
		return out.toByteArray();
	}

	private static byte[] downloadWholeZip() throws IOException, InterruptedException {
		Path tmp = Files.createTempFile("d4r-sl", ".zip");
		try {
			HttpResponse<Path> r = HTTP.send(HttpRequest.newBuilder(URI.create(SL_URL)).GET().build(), HttpResponse.BodyHandlers.ofFile(tmp));
			if (r.statusCode() != 200) {
				throw new IOException("HTTP " + r.statusCode() + " from " + SL_URL);
			}
			try (ZipFile z = new ZipFile(tmp.toFile())) {
				var entry = z.getEntry(SL_ENTRY);
				if (entry == null) {
					throw new IOException(SL_ENTRY + " not found in the archive");
				}
				try (InputStream in = z.getInputStream(entry)) {
					return in.readAllBytes();
				}
			}
		} finally {
			Files.deleteIfExists(tmp);
		}
	}
}
