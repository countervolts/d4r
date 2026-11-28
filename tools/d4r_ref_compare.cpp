// Standalone, zero-dependency reference image converter and comparator for D4R.
// Converts RGBA16F / RGBA8 raw outputs to standard PNGs and computes bit-exactness,
// 1-ULP agreement, linear & tonemapped PSNR, MAE, max |diff|, and amplified diff heatmaps.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static float fp16_to_f32(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0)
    {
        if (frac == 0)
        {
            bits = sign;
        }
        else
        {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x400u) == 0)
            {
                f <<= 1;
                --e;
            }
            f &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    }
    else if (exp == 31)
    {
        bits = sign | 0x7F800000u | (frac << 13);
    }
    else
    {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return std::bit_cast<float>(bits);
}

static int32_t fp16_ordered(uint16_t h)
{
    return (h & 0x8000u) ? -static_cast<int32_t>(h & 0x7FFFu) : static_cast<int32_t>(h & 0x7FFFu);
}

static float tonemap_reinhard(float v)
{
    if (!std::isfinite(v) || v <= 0.0f) return 0.0f;
    return v / (1.0f + v);
}

static uint8_t linear_to_srgb8(float v)
{
    v = std::clamp(v, 0.0f, 1.0f);
    const float s = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    return static_cast<uint8_t>(std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f));
}

// Minimal, 100% standards-compliant RGB8 PNG writer (stored deflate blocks, no external deps).
static uint32_t crc32_compute(const uint8_t* data, size_t len)
{
    static uint32_t table[256];
    static bool init = false;
    if (!init)
    {
        for (uint32_t i = 0; i < 256; ++i)
        {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        init = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i)
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static void push_be32(std::vector<uint8_t>& out, uint32_t v)
{
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

static void push_chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* payload, size_t len)
{
    push_be32(out, static_cast<uint32_t>(len));
    const size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    if (len > 0)
        out.insert(out.end(), payload, payload + len);
    const uint32_t crc = crc32_compute(out.data() + start, 4 + len);
    push_be32(out, crc);
}

static bool write_png_rgb(const fs::path& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgb)
{
    if (rgb.size() != static_cast<size_t>(w) * h * 3) return false;
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1 + w * 3));
    for (uint32_t y = 0; y < h; ++y)
    {
        raw.push_back(0); // filter type 0 (None)
        const uint8_t* row = rgb.data() + static_cast<size_t>(y) * w * 3;
        raw.insert(raw.end(), row, row + static_cast<size_t>(w) * 3);
    }

    // Adler-32 over raw scanlines
    uint32_t s1 = 1, s2 = 0;
    for (uint8_t b : raw)
    {
        s1 += b;
        if (s1 >= 65521u) s1 -= 65521u;
        s2 += s1;
        if (s2 >= 65521u) s2 -= 65521u;
    }
    const uint32_t adler = (s2 << 16) | s1;

    // Zlib stream with uncompressed (stored) deflate blocks (max 65535 bytes each)
    std::vector<uint8_t> z;
    z.reserve(raw.size() + (raw.size() / 65535 + 1) * 5 + 6);
    z.push_back(0x78); // CMF: deflate, 32K window
    z.push_back(0x01); // FLG: no dict, check bits valid (0x7801 % 31 == 0)
    size_t offset = 0;
    while (offset < raw.size())
    {
        const size_t chunk = std::min<size_t>(65535, raw.size() - offset);
        const bool last = (offset + chunk) >= raw.size();
        z.push_back(last ? 0x01 : 0x00);
        const uint16_t len16 = static_cast<uint16_t>(chunk);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        z.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        z.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFFu));
        z.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        z.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFFu));
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(offset),
                 raw.begin() + static_cast<std::ptrdiff_t>(offset + chunk));
        offset += chunk;
    }
    push_be32(z, adler);

    std::vector<uint8_t> png;
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.insert(png.end(), sig, sig + 8);

    std::vector<uint8_t> ihdr;
    push_be32(ihdr, w);
    push_be32(ihdr, h);
    ihdr.push_back(8); // bit depth
    ihdr.push_back(2); // RGB
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    push_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    push_chunk(png, "IDAT", z.data(), z.size());
    push_chunk(png, "IEND", nullptr, 0);

    std::error_code ec;
    if (path.has_parent_path()) fs::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    return static_cast<bool>(out);
}

static bool read_file_bytes(const fs::path& p, std::vector<uint8_t>& data)
{
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto sz = in.tellg();
    if (sz < 0) return false;
    data.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (sz > 0) in.read(reinterpret_cast<char*>(data.data()), sz);
    return static_cast<bool>(in);
}

static std::vector<uint8_t> raw_to_rgb8(const std::vector<uint8_t>& raw, uint32_t w, uint32_t h, bool rgba8, float exposure)
{
    const size_t pixels = static_cast<size_t>(w) * h;
    std::vector<uint8_t> rgb(pixels * 3, 0);
    if (rgba8)
    {
        for (size_t i = 0; i < pixels; ++i)
        {
            rgb[i * 3 + 0] = raw[i * 4 + 0];
            rgb[i * 3 + 1] = raw[i * 4 + 1];
            rgb[i * 3 + 2] = raw[i * 4 + 2];
        }
    }
    else
    {
        const uint16_t* h16 = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < pixels; ++i)
        {
            for (int c = 0; c < 3; ++c)
            {
                const float v = fp16_to_f32(h16[i * 4 + c]) * exposure;
                rgb[i * 3 + c] = linear_to_srgb8(tonemap_reinhard(v));
            }
        }
    }
    return rgb;
}

static void heatmap_color(float t, uint8_t& r, uint8_t& g, uint8_t& b)
{
    t = std::clamp(t, 0.0f, 1.0f);
    // 0: black, 0.25: blue, 0.5: cyan/green, 0.75: yellow, 1.0: red/white
    float rf = 0, gf = 0, bf = 0;
    if (t < 0.25f)
    {
        const float u = t / 0.25f;
        bf = u;
    }
    else if (t < 0.5f)
    {
        const float u = (t - 0.25f) / 0.25f;
        gf = u;
        bf = 1.0f - u;
    }
    else if (t < 0.75f)
    {
        const float u = (t - 0.5f) / 0.25f;
        rf = u;
        gf = 1.0f;
    }
    else
    {
        const float u = (t - 0.75f) / 0.25f;
        rf = 1.0f;
        gf = 1.0f - u;
        bf = u * 0.5f;
    }
    r = static_cast<uint8_t>(std::lround(rf * 255.0f));
    g = static_cast<uint8_t>(std::lround(gf * 255.0f));
    b = static_cast<uint8_t>(std::lround(bf * 255.0f));
}

struct CompareMetrics
{
    bool ok = false;
    std::string error;
    double psnrLinear = 0.0;
    double psnrTonemap = 0.0;
    double maxAbsDiff = 0.0;
    double meanAbsDiff = 0.0;
    double bitExactPct = 0.0;
    double ulp1Pct = 0.0;
    uint64_t nonFinite = 0;
    uint64_t totalSamples = 0;
};

static CompareMetrics compare_pair(const fs::path& refPath, const fs::path& testPath,
                                   uint32_t w, uint32_t h, bool rgba8, const fs::path& visualDir)
{
    CompareMetrics m;
    std::vector<uint8_t> refRaw, testRaw;
    if (!read_file_bytes(refPath, refRaw))
    {
        m.error = "cannot read ref: " + refPath.string();
        return m;
    }
    if (!read_file_bytes(testPath, testRaw))
    {
        m.error = "cannot read test: " + testPath.string();
        return m;
    }
    const size_t expected = static_cast<size_t>(w) * h * (rgba8 ? 4u : 8u);
    if (refRaw.size() != expected || testRaw.size() != expected)
    {
        std::ostringstream oss;
        oss << "size mismatch (expected " << expected << ", ref=" << refRaw.size() << ", test=" << testRaw.size() << ")";
        m.error = oss.str();
        return m;
    }

    const size_t pixels = static_cast<size_t>(w) * h;
    m.totalSamples = static_cast<uint64_t>(pixels) * 3;
    uint64_t exactBits = 0, within1Ulp = 0, finiteCount = 0;
    double sumSqLin = 0.0, sumSqTm = 0.0, sumAbs = 0.0, maxAbs = 0.0;

    std::vector<uint8_t> diff10, diff50;
    const bool makeVisuals = !visualDir.empty();
    if (makeVisuals)
    {
        diff10.resize(pixels * 3);
        diff50.resize(pixels * 3);
    }

    const uint16_t* ref16 = reinterpret_cast<const uint16_t*>(refRaw.data());
    const uint16_t* test16 = reinterpret_cast<const uint16_t*>(testRaw.data());

    for (size_t i = 0; i < pixels; ++i)
    {
        float pixTmDiff = 0.0f;
        for (int c = 0; c < 3; ++c)
        {
            float a = 0.0f, b = 0.0f;
            if (rgba8)
            {
                const uint8_t ra = refRaw[i * 4 + c];
                const uint8_t tb = testRaw[i * 4 + c];
                if (ra == tb) ++exactBits;
                if (std::abs(static_cast<int>(ra) - static_cast<int>(tb)) <= 1) ++within1Ulp;
                a = ra / 255.0f;
                b = tb / 255.0f;
            }
            else
            {
                const uint16_t ra = ref16[i * 4 + c];
                const uint16_t tb = test16[i * 4 + c];
                if (ra == tb) ++exactBits;
                a = fp16_to_f32(ra);
                b = fp16_to_f32(tb);
                if (std::isfinite(a) && std::isfinite(b) &&
                    std::abs(fp16_ordered(ra) - fp16_ordered(tb)) <= 1)
                    ++within1Ulp;
            }
            if (!std::isfinite(a) || !std::isfinite(b))
            {
                ++m.nonFinite;
                continue;
            }
            ++finiteCount;
            const double d = std::fabs(static_cast<double>(a) - static_cast<double>(b));
            sumAbs += d;
            sumSqLin += d * d;
            if (d > maxAbs) maxAbs = d;

            const double ta = rgba8 ? a : tonemap_reinhard(a);
            const double tb = rgba8 ? b : tonemap_reinhard(b);
            const double dt = std::fabs(ta - tb);
            sumSqTm += dt * dt;
            pixTmDiff = std::max(pixTmDiff, static_cast<float>(dt));
        }
        if (makeVisuals)
        {
            heatmap_color(pixTmDiff * 10.0f, diff10[i * 3 + 0], diff10[i * 3 + 1], diff10[i * 3 + 2]);
            heatmap_color(pixTmDiff * 50.0f, diff50[i * 3 + 0], diff50[i * 3 + 1], diff50[i * 3 + 2]);
        }
    }

    const double mseLin = finiteCount ? sumSqLin / static_cast<double>(finiteCount) : 0.0;
    const double mseTm = finiteCount ? sumSqTm / static_cast<double>(finiteCount) : 0.0;
    m.psnrLinear = mseLin == 0.0 ? std::numeric_limits<double>::infinity() : 10.0 * std::log10(1.0 / mseLin);
    m.psnrTonemap = mseTm == 0.0 ? std::numeric_limits<double>::infinity() : 10.0 * std::log10(1.0 / mseTm);
    m.maxAbsDiff = maxAbs;
    m.meanAbsDiff = finiteCount ? sumAbs / static_cast<double>(finiteCount) : 0.0;
    m.bitExactPct = 100.0 * static_cast<double>(exactBits) / static_cast<double>(m.totalSamples);
    m.ulp1Pct = 100.0 * static_cast<double>(within1Ulp) / static_cast<double>(m.totalSamples);
    m.ok = true;

    if (makeVisuals)
    {
        const auto refRgb = raw_to_rgb8(refRaw, w, h, rgba8, 1.0f);
        const auto testRgb = raw_to_rgb8(testRaw, w, h, rgba8, 1.0f);
        write_png_rgb(visualDir / "ref_nvidia.png", w, h, refRgb);
        write_png_rgb(visualDir / "test_d4r.png", w, h, testRgb);
        write_png_rgb(visualDir / "diff_10x.png", w, h, diff10);
        write_png_rgb(visualDir / "diff_50x.png", w, h, diff50);

        // Side-by-side (left = ref, 2px magenta divider, right = test)
        const uint32_t sw = w * 2 + 2;
        std::vector<uint8_t> sbs(static_cast<size_t>(sw) * h * 3, 0);
        for (uint32_t y = 0; y < h; ++y)
        {
            uint8_t* dst = sbs.data() + static_cast<size_t>(y) * sw * 3;
            std::memcpy(dst, refRgb.data() + static_cast<size_t>(y) * w * 3, static_cast<size_t>(w) * 3);
            dst[w * 3 + 0] = 255; dst[w * 3 + 1] = 0; dst[w * 3 + 2] = 255;
            dst[(w + 1) * 3 + 0] = 255; dst[(w + 1) * 3 + 1] = 0; dst[(w + 1) * 3 + 2] = 255;
            std::memcpy(dst + static_cast<size_t>(w + 2) * 3,
                        testRgb.data() + static_cast<size_t>(y) * w * 3, static_cast<size_t>(w) * 3);
        }
        write_png_rgb(visualDir / "side_by_side.png", sw, h, sbs);
    }
    return m;
}

static std::string fmt_psnr(double v)
{
    if (!std::isfinite(v)) return "    INF";
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%7.2f", v);
    return buf;
}

static void print_usage()
{
    std::fprintf(stderr,
        "Usage:\n"
        "  d4r_ref_compare.exe preview <in.raw> <width> <height> <out.png> [--rgba8]\n"
        "  d4r_ref_compare.exe compare <ref.raw> <test.raw> <width> <height> [visual_out_dir] [--rgba8]\n"
        "  d4r_ref_compare.exe compare-dir <ref_dir> <test_dir> <out_dir>\n");
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        print_usage();
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "preview")
    {
        if (argc < 6) { print_usage(); return 2; }
        const fs::path inPath = argv[2];
        const uint32_t w = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));
        const uint32_t h = static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 10));
        const fs::path outPath = argv[5];
        bool rgba8 = false;
        for (int i = 6; i < argc; ++i)
            if (std::strcmp(argv[i], "--rgba8") == 0) rgba8 = true;
        std::vector<uint8_t> raw;
        if (!read_file_bytes(inPath, raw))
        {
            std::fprintf(stderr, "Error: cannot read %s\n", inPath.string().c_str());
            return 1;
        }
        const size_t expected = static_cast<size_t>(w) * h * (rgba8 ? 4u : 8u);
        if (raw.size() != expected)
        {
            std::fprintf(stderr, "Error: size mismatch (%zu vs expected %zu)\n", raw.size(), expected);
            return 1;
        }
        const auto rgb = raw_to_rgb8(raw, w, h, rgba8, 1.0f);
        if (!write_png_rgb(outPath, w, h, rgb))
        {
            std::fprintf(stderr, "Error: cannot write %s\n", outPath.string().c_str());
            return 1;
        }
        std::printf("Wrote preview: %s (%ux%u)\n", outPath.string().c_str(), w, h);
        return 0;
    }
    if (cmd == "compare")
    {
        if (argc < 6) { print_usage(); return 2; }
        const fs::path refPath = argv[2];
        const fs::path testPath = argv[3];
        const uint32_t w = static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 10));
        const uint32_t h = static_cast<uint32_t>(std::strtoul(argv[5], nullptr, 10));
        fs::path visualDir;
        bool rgba8 = false;
        for (int i = 6; i < argc; ++i)
        {
            if (std::strcmp(argv[i], "--rgba8") == 0) rgba8 = true;
            else visualDir = argv[i];
        }
        const CompareMetrics m = compare_pair(refPath, testPath, w, h, rgba8, visualDir);
        if (!m.ok)
        {
            std::fprintf(stderr, "Compare failed: %s\n", m.error.c_str());
            return 1;
        }
        std::printf("Linear PSNR : %s dB\n", fmt_psnr(m.psnrLinear).c_str());
        std::printf("TM PSNR     : %s dB\n", fmt_psnr(m.psnrTonemap).c_str());
        std::printf("Bit-exact   : %.3f%%\n", m.bitExactPct);
        std::printf("Within 1ULP : %.3f%%\n", m.ulp1Pct);
        std::printf("Max |diff|  : %.6g\n", m.maxAbsDiff);
        std::printf("Mean |diff| : %.6g\n", m.meanAbsDiff);
        std::printf("Non-finite  : %llu\n", static_cast<unsigned long long>(m.nonFinite));
        return m.nonFinite == 0 ? 0 : 1;
    }
    if (cmd == "compare-dir")
    {
        if (argc < 5) { print_usage(); return 2; }
        const fs::path refDir = argv[2];
        const fs::path testDir = argv[3];
        const fs::path outDir = argv[4];
        const fs::path manifestPath = refDir / "manifest.tsv";
        std::ifstream manifest(manifestPath);
        if (!manifest)
        {
            std::fprintf(stderr, "Error: missing manifest.tsv in %s\n", refDir.string().c_str());
            return 1;
        }
        std::error_code ec;
        fs::create_directories(outDir, ec);
        std::ofstream txt(outDir / "comparison_report.txt");
        std::ofstream csv(outDir / "comparison_report.csv");
        csv << "test,width,height,format,status,linear_psnr_db,tm_psnr_db,bit_exact_pct,ulp1_pct,max_abs_diff,mean_abs_diff,non_finite\n";

        auto log_both = [&](const std::string& line) {
            std::printf("%s\n", line.c_str());
            txt << line << "\n";
        };

        log_both("D4R Reference Comparison Report");
        log_both("Reference (NVIDIA): " + refDir.string());
        log_both("Test (D4R / Other): " + testDir.string());
        log_both("------------------------------------------------------------------------------------------------------------");
        log_both("Test Name                    | Lin PSNR |  TM PSNR | BitExact |  <=1ULP  |  Max |d|  |  Mean |d| | Status");
        log_both("------------------------------------------------------------------------------------------------------------");

        int compared = 0, missing = 0, failed = 0;
        std::string line;
        while (std::getline(manifest, line))
        {
            if (line.empty() || line[0] == '#') continue;
            std::vector<std::string> cols;
            std::stringstream ss(line);
            std::string col;
            while (std::getline(ss, col, '\t')) cols.push_back(col);
            if (cols.size() < 5) continue;
            const std::string& name = cols[0];
            const std::string& rel = cols[1];
            const uint32_t w = static_cast<uint32_t>(std::strtoul(cols[2].c_str(), nullptr, 10));
            const uint32_t h = static_cast<uint32_t>(std::strtoul(cols[3].c_str(), nullptr, 10));
            const bool rgba8 = (cols[4] == "rgba8");

            const fs::path rFile = refDir / rel;
            const fs::path tFile = testDir / rel;
            if (!fs::exists(tFile))
            {
                char row[256];
                std::snprintf(row, sizeof(row), "%-28s |      N/A |      N/A |      N/A |      N/A |       N/A |       N/A | MISSING",
                              name.c_str());
                log_both(row);
                csv << name << "," << w << "," << h << "," << cols[4] << ",MISSING,,,,,,,\n";
                ++missing;
                continue;
            }
            const CompareMetrics m = compare_pair(rFile, tFile, w, h, rgba8, outDir / "visuals" / name);
            if (!m.ok)
            {
                char row[256];
                std::snprintf(row, sizeof(row), "%-28s |      ERR |      ERR |      ERR |      ERR |       ERR |       ERR | %s",
                              name.c_str(), m.error.c_str());
                log_both(row);
                csv << name << "," << w << "," << h << "," << cols[4] << ",ERROR,,,,,,,\n";
                ++failed;
                continue;
            }
            ++compared;
            const char* verdict = m.nonFinite > 0 ? "NONFINITE"
                                : (m.bitExactPct >= 99.999) ? "BIT-EXACT"
                                : (m.psnrTonemap >= 55.0) ? "EXCELLENT"
                                : (m.psnrTonemap >= 45.0) ? "GOOD"
                                : "DIFF";
            char row[256];
            std::snprintf(row, sizeof(row),
                          "%-28s | %s  | %s  | %7.2f%% | %7.2f%% | %9.4g | %9.4g | %s",
                          name.c_str(), fmt_psnr(m.psnrLinear).c_str(), fmt_psnr(m.psnrTonemap).c_str(),
                          m.bitExactPct, m.ulp1Pct, m.maxAbsDiff, m.meanAbsDiff, verdict);
            log_both(row);
            csv << name << "," << w << "," << h << "," << cols[4] << "," << verdict << ","
                << m.psnrLinear << "," << m.psnrTonemap << "," << m.bitExactPct << ","
                << m.ulp1Pct << "," << m.maxAbsDiff << "," << m.meanAbsDiff << "," << m.nonFinite << "\n";
            if (m.nonFinite > 0) ++failed;
        }
        log_both("------------------------------------------------------------------------------------------------------------");
        char summary[160];
        std::snprintf(summary, sizeof(summary), "Summary: %d compared, %d missing, %d errors. Visual PNGs in: %s",
                      compared, missing, failed, (outDir / "visuals").string().c_str());
        log_both(summary);
        return (compared > 0 && failed == 0) ? 0 : 1;
    }
    print_usage();
    return 2;
}
