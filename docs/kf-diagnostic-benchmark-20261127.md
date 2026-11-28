# D4R Diagnostic Benchmark Baseline (2026-11-27): Preset K, F, M vs NVIDIA

**Hardware compared**:
- **D4R**: AMD Radeon RX 9060 XT (`gfx1200`, RDNA 4), Windows D3D12 (`build/d4r_nvngx.dll` with Preset K `LinearLighting = off` default + LDR guard; default D4R `rr-f` and `m` models).
- **NVIDIA**: RTX 5070 Ti (driver `621.24`, DLSS/DLSSD `310.9.16.0`, suite `2026-11-27-KMFv2`, 79/79 OK), plus prior RTX 5060 Laptop (`310.9.1.0`) and RTX 4060 Ti (`310.9.16.0`) captures for native Preset K (the 5070 Ti had NVIDIA App global override forcing Preset M on SR-K).

**New diagnostic harness (`tools/d3d12_dlss_harness.cpp` + `tools/d4r_rr_bench_scene.h`)**:
- `D4R_HARNESS_QUALITY_INVERSE=1`: inverse contrast (dark thin details on bright/HDR fields).
- `D4R_HARNESS_DISOCCLUSION=1`: moving foreground occluder + trailing disocclusion strip + mid-run camera cut (`Reset=1`).
- `D4R_HARNESS_STRESS_EDGE=1`: adversarial `NaN`, `+Inf`, `-Inf`, `65504`, `-4.0`, and FP16 `subnormal` patches (`nonfinite == 0`, `neg == 0`, `subnormal_max`, `clean_psnr`).
- `D4R_HARNESS_RR_GT=1`: dedicated nighttime wet-asphalt neon courtyard (`tools/d4r_rr_bench_scene.h`) with organic puddles, sub-pixel cables/louvers, HDR neon `12–22`, deep shadowed alcove, moving drone with object motion vectors, `DLSSD.SpecularHitDistance`, 1-spp soft shadows + fireflies, camera cut, and 2×2 supersampled 6-region GT.
- `DIAG summary`: `bias`, `sharp_ratio`, `p99_abs`, `max_abs`, `dark_rmse`, `mid_rmse`, `hi_rmse`.

## 1. Preset F (Ray Reconstruction) — D4R Default vs RTX 5070 Ti

| Test (`2560x1440`) | GPU | GPU ms | GT PSNR (`Gain`) | Refl | Detail | Dark | HDR | Moving | Cut | Flicker | `DIAG` (`sharp` / `p99` / `dark-mid-hi`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `rr_F_1440p_quality_gt` | **D4R (9060 XT)** | `13.57` | **36.14 dB** (`+16.96`) | `33.09` | **31.73** | **46.33** | `29.32` | **31.00** | **31.75** | **0.00389** | `0.907` / `0.068` / `0.013-0.016-0.059` |
| `rr_F_1440p_quality_gt` | RTX 5070 Ti | `3.10` | `35.41 dB` (`+16.23`) | **33.24** | `30.22` | `43.42` | **29.85** | `30.71` | `31.69` | `0.00426` | `0.941` / `0.072` / `0.014-0.018-0.060` |
| `rr_F_1440p_balanced_gt` | **D4R (9060 XT)** | `11.16` | **35.09 dB** (`+15.89`) | **32.09** | **30.31** | **45.58** | `29.95` | **30.17** | **31.22** | **0.00416** | — |
| `rr_F_1440p_balanced_gt` | RTX 5070 Ti | `2.58` | `34.27 dB` (`+15.06`) | `32.01` | `28.91` | `42.41` | **30.41** | `29.70` | `30.71` | `0.00471` | `0.900` / `0.084` / `0.016-0.020-0.067` |
| `rr_F_1440p_performance_gt` | **D4R (9060 XT)** | `8.64` | **34.86 dB** (`+15.76`) | `31.31` | **31.33** | **45.49** | `31.24` | **29.54** | **30.60** | **0.00437** | `0.826` / `0.075` / `0.017-0.018-0.065` |
| `rr_F_1440p_performance_gt` | RTX 5070 Ti | `1.97` | `33.89 dB` (`+14.79`) | **31.47** | `28.93` | `41.14` | **31.27** | `29.11` | `29.84` | `0.00511` | `0.857` / `0.083` / `0.018-0.020-0.067` |
| `rr_F_1440p_perf_stress_edge` | **D4R (9060 XT)** | `8.65` | **31.28 dB** (`PASS`, `nf=0`) | **31.08** | **29.25** | **38.34** | `31.15` | **32.93** | `19.49` | **0.01420** | `sub_max 0.00026`, `neg=0` |
| `rr_F_1440p_perf_stress_edge` | RTX 5070 Ti | `2.00` | `30.57 dB` (`PASS`, `nf=0`) | `30.90` | `27.26` | `35.91` | **32.17** | `32.24` | **21.59** | `0.01535` | `sub_max 0.00005`, `neg=0` |

## 2. Preset K (Fixed: `LinearLighting = off` Default + LDR Guard)

- `K_1440p_Q_std_HDR`: `24.37 dB` (`blinds 21.11`, `flk 0.01223`, `2.558 ms`) vs NVIDIA K (`5060`/`4060 Ti`) `24.04 dB`.
- `K_1440p_Q_std_LDR`: **`25.81 dB`** (`blinds 21.98`, `2.524 ms`; was `17.02 dB` with `LinearLighting=half`) vs NVIDIA K `24.82 dB`.
- `K_1440p_Q_INVERSE_SDR`: `23.12 dB` (`blinds 19.72`, `2.554 ms`).
- `K_1440p_Q_DISOCCLUSION`: `gt 18.98 dB`, `disocc 9.58 dB`, `cut 15.35 dB`, `nf=0`.
- `K_1440p_Q_STRESS_EDGE`: `PASS`, `nf=0`, `neg=0`, `sub_max 0.000002`, `clean_psnr 24.38 dB` (zero contagion).

## 3. Preset M — D4R vs RTX 5070 Ti

- `Inverse SDR (Q)`: D4R `22.43 dB` / `sharp 0.9838` / `bias -0.03589` vs 5070 Ti `22.42 dB` / `sharp 0.9838` / `bias -0.03591`.
- `Disocclusion (Q)`: D4R `gt 20.59 / disocc 13.50 / cut 15.26` vs 5070 Ti `gt 20.59 / disocc 13.45 / cut 15.27`.
- `Stress Edge (Q)`: D4R `clean 26.52 / sub_max 0.000021 / PASS` vs 5070 Ti `clean 26.51 / sub_max 0.000021 / PASS`.
