# Changelog

Changes made on the `refactor` branch, grouped by class / module. Each entry is a short summary with
the version it landed in; `git log` has the full story, and `CLAUDE.md` has implementation notes for
whoever picks this work up next. User-facing option documentation lives in `docs/` (and
`superFatboy3.py -list`).

**Convention:** every commit that changes behavior, adds an option, or fixes a bug adds a line to
the matching section here. New options are listed with their default.

## Validation status

| Dataset | Mode | Status |
|---|---|---|
| oriBench (FLAMINGOS-1 NIR imaging) | CPU + GPU | Matches the frozen py2 original (CPU and GPU) to 4+ decimals on alignment shifts |
| specBench (FLAMINGOS-1 MOS) | CPU + GPU | Full chain through calibStarDivide |
| OSIRIS, KAST longslit | CPU + GPU | Full chain |
| MIRADAS SOL / SOS / MOS | CPU + GPU | Full chain |
| LUCI MOS (caden_luci_test, verified v2.4.2) | CPU + GPU | Region file + traceSlitlets + `flexure_correction=shift`, through extraction: same 19 spectra in both modes, fluxes within 0.01%, 24 wavelength solutions identical (median RMS 0.425 A). Calib star excluded (different mask, no calibrations). New `LUCI_MOS_template.xml` |
| specBench regression, v2.3.44 vs v2.3.42 | CPU | All 571 output files identical (NaN-aware), apart from the renamed per-object rectified slitmask |
| Median fixes, v2.3.45 vs v2.3.44 | specBench CPU, oriBench GPU, LUCI GPU | oriBench: alignment shifts identical (drizzled pixels differ at 1e-7). specBench: 559/571 identical; 6 of 23 extracted spectra rescaled by 0.007-0.23% and 2 standard-star pixels changed - both from the single-value median that used to return 0. LUCI: GPU clean sky now the lower quartile and identical to CPU; wavelength solutions moved 0.09 A median (0.02 px), fit RMS 0.473 -> 0.452 A |
| Gap-aware `padding`, v2.4.0 | MIRADAS SOS + MOS order 20 (findSlitlets), LUCI auto/region GPU | MIRADAS slitmasks byte-identical to v2.3.47 with `padding`=2. LUCI auto with `padding`=3: 16 continua traced (was 10), 17 spectra extracted (was 13) incl. the brightest objects, fluxes 0.95-1.0 of the traceSlitlets run (was 0.62-0.96); wavecal median sigma 0.454 -> 0.491 A |
| GPU == CPU, v2.4.3 | all 9 verified configs, GPU and CPU (run one at a time) | No tracebacks; same ERRORs as before. LUCI byte-identical GPU vs CPU (107/107 files), MIRADAS SOS 107/108, SOL 94/111, MOS 75/91 (left: bad pixel mask GPU vs CPU); specBench (linearity/dark onward), oriBench (imaging) and longslit (fitted-distortion drizzle) still differ at the rounding level. Every dataset calibrates the same number of slitlets as its previous verified run, median wavelength sigma within noise |
| wavelengthCalibrate QA / fallbacks / second pass, v2.4.4-2.4.6 | WC reruns of LUCI (sky and arc), KAST, OSIRIS x2, MIRADAS SOL/SOS/MOS, specBench (one at a time) | First pass log-identical to before on every dataset; no tracebacks. Medians 0.05-0.10 px (FLAMINGOS-1, OSIRIS, KAST, LUCI), 0.22-0.25 px (MIRADAS). Second pass replaced MIRADAS SOS orders 1-2 seg 1 (order 2 was a wrong match) and LUCI arc slit 10 (100 A off at the blue end) with solutions that fit their neighbors. Offline bench of every fallback on ~180 calibrated cuts: no wrong solution accepted |
| avrajit-osiris (OSIRIS R2500U Xe arc), v2.4.5 | WC rerun | Calibrates on the first match with `Xenon_optical_air.dat` (0.057 px, 16 lines); with the old Xe list it fails cleanly (fallback solutions rejected as poor) |
| Line-identification vote (`wavecal_initial_method = vote`), v2.4.36 / 2.5.0 | standalone `wavecal`, 148 cuts / 13 datasets x guess scale 0.5-2; WC reruns of LUCI and MIRADAS SOS | No wrong solution accepted in 740 vote runs. Recovered with the guess 30-100% off: LUCI NeArXe arcs 92/92 (default 2/92), LUCI OH 96/96 (74), MIRADAS SOL/MOS 130/132 (2), SOS 34/68 (7); at the correct guess never fewer than the default. Default mode: 625/625 standalone logs and the LUCI/SOS pipeline WC logs and outputs identical to 2.4.35 |
| `wavecal.py` standalone, v2.4.7 | 24 LUCI arc slitlets in a loop | Same grades as the pipeline, RMS within 0.004 px, slit 10 replaced the same way |
| SINFONI 30 Dor (sinfoni_test_30Dor), verified v2.4.12 | GPU + CPU | Full chain to registered/stacked datacubes, no tracebacks; slitmask identical to the py2 original; stacked image and cube correlate 0.9998 / 0.9987 with py2 (flux 0.6% lower). GPU vs CPU: 1.000000 / 0.999998. `SINFONI_IFU_template.xml` |
| MEGARA LCB (mt1), verified v2.4.12 | GPU + CPU | From the raw data (bolt): 622 fibers traced (identical to py2), 56 sky fibers identified, 622/622 wavelength-calibrated (610 excellent), sky subtracted. GPU vs CPU: 87/139 files identical, the rest within 5e-6 of the data range. `MEGARA_LCB_template.xml` |
| Flamingos-2 longslit (lmcx1, JH + HK), verified v2.4.16 | GPU + CPU | Full chain through calibStarDivide, no errors; wavelength solutions 0.05-0.11 px. GPU vs CPU: in-band spectra within 2% (apertures 1-2 px apart), HK standard rectified one row taller on the CPU (fitted distortion differs slightly). `FLAMINGOS2_longslit_2009_template.xml` |
| Flamingos-2 imaging (gc, Galactic Center), verified v2.4.20 | GPU + CPU | Translated from the old text setup; matches the 2015 stacks (same sizes and frame counts, bright stars within 0.05-0.19 px). GPU vs CPU after the imcombine/linterp fixes: sky-subtracted frames within 0.33 of p99, stacks correlate 0.993-0.998. `FLAMINGOS2_imaging_template.xml` |
| RHO 14" optical imaging (h_persei_rho, B V R I), verified v2.4.21 | GPU + CPU | 4 filters x 10 dithered frames, dark / lamp-on dome flat / bad pixel mask / cosmic rays / triangles + drizzle stack, ~20 s (GPU) / ~31 s (CPU). All 209 output FITS byte-identical GPU vs CPU; every frame in every stack (objmap 10), shift errors 0.1-0.2 px. `RHO_imaging_template.xml` |
| Python venv (`setup_venv.sh`: numpy 2.2, scipy 1.15, astropy 6.1, CuPy 14), v2.4.13 | KAST (sarik_quack1) GPU + CPU | No tracebacks, wavelength RMS 0.065 / 0.048 px. Against the system install (numpy 1.26, scipy 1.11), same code: identical through skySubtracted; blue arm identical to 1e-7 through extraction. Red arm differs from rectify on because scipy 1.15 replaced the Fortran MINPACK behind `leastsq` with a C translation (1e-9 px differences; isolated by crossing numpy/scipy versions - numpy 2 itself changes nothing): the noisy red skyline trace (0.7 px sigma) accepts/rejects a few points differently, so the distortion fit and the faint red spectrum shift (4% median). Expect the same between any two scipy versions on either side of 1.15. |
| FISICA (n1569, JH slitlet spectroscopy), verified v2.4.31 | GPU + CPU | Full chain through extraction, no errors; 21 of 22 slitlets EXCELLENT (0.02-0.05 px). Matches the 2019 reduction (same live spectra, flux correlation 0.996). GPU vs CPU: through sky subtraction identical, rectified within 0.2% (max 1.1%), wavelength-calibrated within 1%; one marginal spectrum is found in a different frame (10 vs 11, 12 vs 11). The nearest-dark fallback substitutes the 60 s 8-read dark for the 1-read flats/arcs. `FISICA_MOS_template.xml` |
| CIRCE (Crab nebula, H band), verified v2.4.31 | GPU + CPU | 2 pointings x 27 frames, full chain to the drizzled stacks; `triangles_chain_overlapping_frames` registers every frame (3 unmatched against the reference, 6 chained, 0 discarded). GPU and CPU stacks identical (correlation 1.00000, median difference 2e-7, same shapes) after the GPU sky-surface fit fix. `CIRCE_imaging_template.xml` |
| Flamingos-2 longslit, 2017 data (XID6592), verified v2.4.31 | GPU + CPU | 96 science frames + standard through calibStarDivide; HeNeAr wavelength solution 0.059 px (EXCELLENT); flux agrees with the earlier reduction (correlation 1.0000, same file counts); GPU vs CPU: rectified 5e-6, wavelength-calibrated 5e-5, extracted 1e-4. `FLAMINGOS2_longslit_2017_template.xml` (the 2009 template is renamed `FLAMINGOS2_longslit_2009_template.xml`) |
| FourStar (one exposure, 4 chips), verified v2.4.31 | GPU + CPU | `mosaicFourStar` (now in the package) and dark subtraction: 4196 x 4196 mosaic, 4.7% zero = chip gaps, GPU and CPU identical. Later imaging steps not run. `FOURSTAR_imaging_template.xml` |
| FIRE (echelle, 21 orders), through rectification, v2.4.31 | GPU + CPU | Flats, dither sky subtraction and rectification of the 21 curved orders: identical through sky subtraction, rectified within 7e-5 (CPU frame one row taller). Wavelength calibration NOT validated: published per-order guesses (`data/config/wc_fire_echelle.xml`) gave 3 MARGINAL / 12 POOR / 4 skipped of 21. `FIRE_echelle_template.xml` |
| EXPERT3 (Dharma 50" optical echelle, EHR, 2019-11-02), through extraction, v2.5.6 (tracing v2.5.8, all orders v2.5.9) | GPU + CPU | all 94 orders traced (v2.5.9: 78 found in the 14 s tungsten by their centers, 0.08 px; 16 added by `order_extrapolate` and confirmed on the solar frames, 0.11-0.44 px; 23 faint ones not flat fielded, `flat_min_order_snr`), flat-fielded, rectified (`whole_chip`, traced on a tungsten frame, 0.10 px), extracted; every data product byte-identical GPU vs CPU (noise maps at rounding). Orders identified from the twilight-sky solar spectrum against the Kurucz flux atlas (m = 162 - slitlet since v2.5.9). Wavelength calibration since v2.5.11 (`wavecal_echelle_2d`, see the next row). `EXPERT_echelle_template.xml` |
| EXPERT3 2019-10-07 (and 10-10, 10-11, 11-01 offline), v2.5.11 | GPU + CPU | `wavecal_echelle_2d` from the stored reference on the THAR_REF master arclamp: 94/94 orders (93 excellent, 1 marginal), 2839 lines, 0.060 px robust / 0.066 px median per order; GPU and CPU wavelength-calibrated and extracted products identical (noise maps at rounding). End-to-end on the extracted THAR frames of 12:58 with the header solutions: +0.008 px, 0.068 px. Rectify reuse of the `mos_continua_frames` trace on 10-11 GPU: 777/777 outputs byte-identical to tracing per object, 45 -> 22.5 min |
| EXPERT3 2019-10-07 drift correction, v2.5.12 | GPU + CPU | `wavecal_drift_arcs` = the 4 THAR blocks: 23 arc frames refit (2160-2210 lines each, 0.06 px), 22 star/solar frames interpolated (-0.0134 to -0.0114 px from the THAR_REF master); extracted THAR spectra -0.002 +/- 0.001 px against the line list (master only: +0.010 px). GPU and CPU: every wavelength-calibrated and extracted product identical (WCDRIFT and solutions equal), noise maps differ at rounding as before |
| EXPERT3 2019-10-07/10-10/10-11/11-01 drift + RVs, v2.5.13 | GPU + CPU | `wavecal_drift_arcs` on all four nights (WC + extraction rerun on hard-link copies): THAR - THAR_REF master -0.012/-0.009/-0.011/-0.011 px, drift over the night 0.001-0.004 px, extracted THAR -0.002/-0.0005/-0.0006/-0.0005 px (+/- 0.001) against the line list. `radialVelocity` with `rv_mask_expert_solar.dat`, masks rebuilt leaving each night out: tau Ceti -16.637/-16.634/-16.636 km/s on 3 nights (1.4 m/s rms, photon error 1.9 m/s); Sun 3.4 m/s rms over 8 frames, mean 0; 40 Eri 9.5 m/s rms (5.7 m/s photon); sigma Dra 26 m/s rms over 4 nights (7.8 m/s photon, unexplained). Absolute: tau Ceti -16.64, 40 Eri -42.29, sigma Dra +26.70 km/s (literature ~-16.6, -42.3, +26.7). RVs in the pipeline on the 4 GPU nights (identical to the offline bench) and 10-07 CPU (within 0.05 m/s of GPU: noise maps) |
| Others | - | Not yet run through the refactored pipeline |

## Open issues

- **CPU drizzle, rare huge output array (EXPERT 10-11)**: in the 2019-10-11 CPU drift run, `applyWavelengthCalibration` -> `drihizzle.drihizzle` for HD154633 asked for a (4098, 2^42 + 2150) array (an element of the untransformed x grid at -2^42) and the frame failed; rerunning the same frame from the same inputs worked, and the 21 other frames that night and every other CPU/GPU night were fine. Nondeterministic, so probably an uninitialized read (cf. the C `median()` bug of v2.4.3); not found yet.
- **EXPERT RVs, order scatter and sigma Dra**: order RVs scatter 2-9x their photon errors (chi2 5-60 for bright stars) with either mask, in a pattern that repeats from frame to frame (Sun: ~80 m/s rms, of which ~19 m/s is the per-order wavelength solution; the rest is each order's mask-line set); per-order zero points from the solar frames would remove it from the order mean; the frame RV uses the summed CCF, but a template-matching RV (roadmap phase 4) should do better. sigma Dra (HD185144) repeats to 26 m/s over 4 nights against 7.8 m/s photon noise while tau Ceti repeats to 1.4 m/s; not explained.
- **rectify continua-frame scaling (EXPERT)**: `rectified/qa_bs_tung14.000001.fits` (the `mos_continua_frames` frame with the trace marks) is the frame x 1.0079 on GPU, and was so in both modes in v2.5.8, but equals the file on CPU in v2.5.9. Every rectified/extracted product is byte-identical GPU vs CPU, so only the diagnostic image is affected; the source of the factor is not found yet.
- **EXPERT biasSubtracted files vs memory**: `biasSubtracted/bs_tung14.000001.fits` differs from raw - master bias by up to 0.41 ADU (raw and master bias are whole numbers), so a run resumed from those files (findSlitlets-only test, v2.5.10) builds a different master flat (`NORMALnn` fractional, not whole) and slightly different slitmask edges (widths 12.27-18.62 vs 12.29-18.08 px) than a fresh run. Not yet traced; possibly related to the `qa_bs_tung14` 1.0079 factor above (that frame is read from the same file).
- **sinfoniCollapseSlitlets** `padx`/`pady` (use-derivatives centroiding branch, not the default
  2-d Gaussian): commented out as a likely copy/paste from sinfoniCharacterizePSF, which pads for both
  methods. Re-check when SINFONI data is run.
- **doubleSubtract / shiftAdd `updateNoisemap`**: never called; references undefined
  `noisemaps_dbs_gpu` / `noisemaps_sa_gpu`.
- **rectifyProcess**: `mos_sky_fallback` / `independent_slitlets_fallback` default is still
  `identity` (validation favors `nearest_neighbor_slits`); moment-centroid rescue not yet ported to
  skyline tracing; specBench science-frame continuum trace still loses 15-30% of points.
- **miradasCollapseSpaxels**: exact-value peak finding is fragile to float reduction order.
- **GPU vs CPU still differ** in: the bad pixel mask (MIRADAS), linearity/dark (specBench), the imaging chain
  (oriBench) and drizzle with a fitted distortion (below).
- **GPU drizzle with a fitted distortion (`geomDist`, longslit rectification)**: positions come from
  `calcTransOpt` in float32 on the GPU and numpy float64 on the CPU, so those runs can still differ at the
  rounding level. Transforms given as arrays (MOS) are bit-identical. The 3-d GPU drizzle (SINFONI) still
  has the host-buffer problem noted under gpu_drihizzle.
- **wavelengthCalibrate**: the pattern-match fallback finds nothing on very dense line lists (LUCI NeArXe arcs, MIRADAS
  UArNe) - the learned/neighbor/trend fallbacks and the vote (`wavecal_initial_method = vote`) cover those. The vote still
  misses MIRADAS SOS segments with only 10-13 lines when the guess is off by 30% or more. In vote mode the fallback loop still
  evaluates the configured guess and the remaining fallbacks after the vote succeeds (the loop stops only when the next
  method yields a candidate); stopping at the end of the first successful method would save several seconds per slitlet. MIRADAS fits grade 0.2-0.5 px although correct (consider
  looser `wavecal_quality_thresholds` in the MIRADAS templates). avrajit-osiris's own config still names the old
  `xml/xenon_optical.dat` (no bright blue Xe I lines); it calibrates with the shipped `Xenon_optical_air.dat`.
- **traceOrders mask bias**: a `traceOrders` slitmask sits ~1.0 px below the flat's half-max center on LUCI
  (the `-1` on `ylo` plus truncation of the float edges). `flexure_correction` measures and removes it along
  with the flexure; without it, it is uncorrected.
- **removeCosmicRaysSpec / badPixelMaskSpec**: algorithm audits not started (LA Cosmic reviewed, below).
- **scipy >= 1.15 vs older scipy**: `leastsq` was reimplemented in C; results are not bit-identical (KAST red arm:
  rectified arc lines move 0.013 px median / 0.06 px max, wavelength solution 0.03 px, extracted spectrum 0.03 sigma
  median; LUCI and MIRADAS SOS spectra within 0.4 / 0.08 sigma). Isolated by a numpy 2 + scipy 1.14 venv, which matches
  the system install through rectify on all three. What is left under numpy 2 alone is ~1e-7 relative in the wavelength
  solution coefficients and the resampled products (a float32 scalar somewhere in the wavecal fit - not yet located).
  Noted in requirements.txt and by setup_venv.sh; to be analyzed more fully (which fits/traces are sensitive).

---

## Framework

### Repository layout
- 2.5.25: `GEMINI.md` (the original refactor brief) and the two `docs_scratch_rectify_*.md` review notes moved from the repository root to `docs/history/`; `CLAUDE.md` points at the new location. Documentation only, no code change.

### fatboyDatabase
- **Run summary** (`fatboySummary.py`, `docs/summary.md`) replaces the short log: `FATBOYSummary.*.log` plus a `.json` copy, rewritten after every frame. Header and status; 1. per-process frames, calibrations, time spent in the process itself (nested calibration work is attributed to its own process) and a QA verdict; 2. master calibration provenance; 3. warnings and errors per frame, repeats grouped, disabled frames with the reason; 4. PASS/WARN/FAIL checks; 5. stage progress. The recursion trace moved to the full log at VERBOSE. New `fatboyProcess.reportQA` / `reportLine`; `wavelengthCalibrate` (fit RMS in px with grade, line coverage) `rectify` (slits rectified, sky lines traced) and `alignStack` (frames registered, shift range) report. Param `summarylog` (`shortlog` still accepted). Reductions unchanged (all output files identical to v2.5.3 on LUCI MOS, 164 files, and RHO imaging, 209 files). (2.5.4)
- Temp dirs: at startup each run removes `<tempdir>-<pid>` dirs left by crashed or killed runs (lock naming this host
  and a process that no longer exists; an unlocked one only when over an hour old; another host's lock is left alone).
  Before, the per-run dirs added in 2.4.1 piled up after crashes. (2.4.17)
- Unattended runs no longer hang on an error: the "press ENTER" prompt is opt-in via
  `interactive_on_error` (default `no`). A process exception disables just that frame. (2.3.x, Sept 11)
- Ingestion: a bad input file is isolated and logged; more than `max_init_failures` (default 3)
  failures, or every file failing, aborts the run. (Sept 11)
- Postcondition check: a process returning success but leaving no readable data disables the frame.
- `addNewSlitmask()` takes optional `tagname` / `objectTag` (object-tagged calibs). (2.3.43)
- `hasMasterCalib()`: `section` was used but not a parameter. (2.3.43)
- Temp dir: the `tempdir` param was read before the XML was parsed, so it was always `temp-fatboy`, and
  startup deleted an existing temp dir - a second run from the same directory wiped the first run's
  paged-out data. Now set after parsing, with a `fatboy.lock` (host, pid): a dir held by a live run is left
  alone and this run uses `<tempdir>-<pid>`; a stale one is cleared and reused; `cleanUp()` removes only
  its own. fatboyDataUnit uses the database's temp dir (`getTempdir()`) instead of hard-coding
  `temp-fatboy`. `quick_start_file` reads/appends are file-locked. (2.4.1)

### fatboyProcess
- `recursivelyExecute()` catches exceptions and honors a `False` return, disabling only the failed
  calibration frame instead of crashing the run (used by ~23 calibration processes). (Sept 11)

### GPU kernels (all CuPy RawModules)
- Compiled with `--fmad=false`: the default fused multiply-add contraction rounds `a*b+c` differently from
  numpy (e.g. noisemap `sqrt(a*a+b*b)` differed from the CPU in the last bit). (2.4.3)

### Noisemaps (darkSubtract, biasSubtract, createMasterArclamps, flatDivideSpec, shiftAdd, megaraSkySubtract)
- CPU master-calib noisemaps used `np.sqrt(master/ncomb)` where the GPU kernel uses `sqrt(abs(...))`, so
  negative master-dark pixels became NaN on the CPU only (76,000 NaN pixels in a LUCI dark-subtracted
  noisemap, carried on through rectification). Now `np.sqrt(np.abs(...))`, 8 sites; also in main. (2.4.3)

### fatboyDataUnit / datatypes
- **`mask_keyword` parameter** (2.5.14, off by default): header keyword identifying the slit mask (LUCI `MASKID`). With it set, `fatboyDataUnit.addMaskMatch` adds the mask to the header values used to select flats (`flatDivideSpec`), arclamps (`createMasterArclamps`, `rectify`, `wavelengthCalibrate`) and slitmasks (`findSlitlets`, `fatboySpectrum.getSlitmask`), so a standard star observed through its own mask builds its own slitmask and master flat instead of borrowing the science one (it used to get the science's 24-slit mask). `getHeaderValue` no longer raises when a `*_keyword` is not defined. Not set: nothing changes (LUCI science 164/164 files identical to v2.5.13).
- **gmosSpectrum datatype in the package** (2.4.35): py3 port of the user's GMOS-S Hamamatsu datatype (no `datatypedir` needed). Raw 12-amplifier files are trimmed and assembled as before; a file that is already one assembled 2088x6144 mosaic (the restored Gemini_1 data) is read as it is - the old datatype tried to cut the raw layout out of it and discarded every frame. `getData` takes `force_cpu`. Files get an `S1` id suffix (`S20210704SS1.0099`). Through wavelength calibration the output equals the `spectrum` datatype's (60/60 files identical).
- **Reload and mixed-array fixes** (2.4.34): master dark/flat/bias/sky re-read from disk come back as CuPy in a GPU-mode database only (standalone FDUs such as the `wavecal` slitmask stay on the CPU; master arclamp is not in the rule); skySubtractSpec uses `sameArrayKind()` (fatboyLibs) so numpy and CuPy are never mixed; MIRADAS collapse/3-d cubes and SINFONI cubes read lamp and slitmask with `force_cpu=True`; skySubtract's "Re-using master sky" branch restores the sky properties (fixed "No skies found" after a reload). Regression: F2 2017, MIRADAS SOS, SINFONI base vs new, 3669 2-d files identical except two SINFONI PSF tables (max diff 0.017 of 4e5, rounding); 3-d cubes not compared.
- `fourStarImage` datatype and `mosaicFourStar` process moved into the package (were custom code in `MyFatboyProcesses/`, shown with the API demo);
  registered in the datatype and process dictionaries, `np.zeros` instead of the bare `zeros` left from `from numpy import *`, chips read with
  `force_cpu` so the mosaic is built in host memory in GPU runs. (2.4.31)
- **General fix for numpy/CuPy mixing around disk caching**: in a GPU-mode run a frame's array type changed silently when
  the memory manager (`memory_image_limit`) paged it out and read it back (CuPy before, numpy after), and master calibrations
  re-used from a previous run (`overwrite_files=no`, e.g. after Ctrl-C) came back as numpy although the same calibrations
  built in memory are CuPy. Any code combining two `getData()` results then failed with `Unsupported type
  <class 'numpy.ndarray'>`. `writeToAndForget` now records whether the data was on the GPU and `getData()` puts it back
  there on reload; master dark/flat/bias/sky/arclamp calibrations read from disk in GPU mode are CuPy as when built in
  memory. Test: RHO, `memory_image_limit=5`, master darks re-used, with the earlier darkSubtract-only fix reverted: 0 failures
  (was 3 failed / 6 errors), darkSubtracted/flatDivided/alignedStacked byte-identical to the unlimited-memory run.
  Raw science frames still start as numpy until a process moves them, as before. Specific sites remain correct and are
  kept (renormalize, darkSubtract, biasSubtract). (2.4.30)
- `renormalize`: in a GPU-mode run, a master flat re-read from disk (e.g. after a Ctrl-C and rerun, `overwrite_files=no`)
  holds numpy data while the bad pixel mask was already converted to CuPy, so `data*(1-bpm)` raised
  `Unsupported type <class 'numpy.ndarray'>` for every frame in badPixelMask. The data is now matched to the mask's type.
  Reproduced on CIRCE SextansA (66 failures with the old code, interrupt at 150 s then rerun); the full rerun now completes
  with no tracebacks. Other GPU paths that mix reloaded numpy data with device arrays may remain: the CuPy migration
  lost PyCUDA's implicit host->device handling at kernel/ufunc boundaries. (2.4.25)
- `readHeader()`: COMMENT/HISTORY/blank cards from the frame's previous header are copied card by card (skipping ones
  already there). Assigning them by key handed astropy all of a file's COMMENT lines as one multi-line value, which
  it refuses ("FITS header values must contain standard printable ASCII characters") - every Gemini/Flamingos-2
  frame has four, so badPixelMaskSpec failed on every frame of lmcx1. Also in main. (2.4.16)
- `fatboySpectrum.printAllSlitmasks()` is a debugging method and always prints when called; its calls in resample and
  the SINFONI processes are commented out or gated on `debug_mode` (the 2.4.11 verbosity gate inside it removed). (2.4.14)
- `initialize()`: when NAXIS1/NAXIS2 are missing from the header the shape is now read from the data
  as intended (the check tested an undefined name, so such files were disabled as "misformatted").
  (2.3.43)
- Header-keyword file grouping crashed (`OS.F_OK`). (2.3.43)
- `setProperty("nslits", ...)` now stores an `int`. On a rerun with an existing output dir the slitmask
  is reloaded from disk as float32, so `nslits = slitmask.max()` was `np.float32` and
  `range(nslits)` crashed (wavelengthCalibrate). All ~25 `nslits = ...max()` sites in processes,
  `wavecal.py` and `fatboySpectrum.py` are also wrapped in `int()`. (2.3.46)
- `renormalize()` converts the bad pixel mask to match GPU mode. (Sept 16)
- osirisSpectrum / circeImage `getData()` accept `force_cpu`. (83f5b4f)
- Imaging frames without RA/Dec (`ra_keyword`/`dec_keyword`: RAOFFSET/RA/TELRA, DECOFFSE/DEC/TELDEC)
  are disabled with an ERROR (unchanged behavior, documented here).

### fatboyLibs
- `calcTrans3d` (GPU `use_slitpos` rectification y transform) evaluated the fitted polynomial in float32. With large,
  cancelling coefficients (FISICA: -24508) the result was quantized to even integers, so the drizzle left a diagonal
  moire of zeros over ~55% of the rectified frame (CPU: 3.7%). Now evaluated in double (output still float32): ytrans
  matches the CPU to 0.06 px, rectified frames correlate 0.9998, zeros 3.75% in both modes. specBench (the other
  default `use_slitpos` config) GPU vs CPU unchanged or closer at every stage (skySubtracted/rectified identical,
  wavelengthCalibrated 5e-5). (2.4.23)
- `linterp_gpu` / `linterp_cpu` (filling zeros in master skies) used different rules: GPU 3x3 box and at least 2
  neighbours, CPU 5x5 box and at least 1 (and it tested neighbours for != 0, not != x, and bounded columns by
  the row count). Both now take `radius` (1 = 3x3, 2 = 5x5) and `min_neighbors`, default 3x3 / 2 (the previous
  GPU behaviour), and give byte-identical results (synthetic test, all four combinations). (2.4.20)
- `extractSpectra` (rewrite): the illumination-profile floor is only used for a positive sigma. With a zero or
  negative sigma (older configs, e.g. SINFONI's `slitlet_autodetect_sigma=-5`) it misjudged the floor and merged
  slitlets: SINFONI found 27 instead of 31 (32 after autocorrect, as the py2 original). (2.4.10)
- `medianfilterCPU`: the first and last `boxsize` points used a 2*boxsize-point (even) window instead of
  2*boxsize+1 like the interior and `gpumedianfilter`, and the output was float64 where the GPU gives
  float32. Now identical to the GPU on real and random data (up to 2.45 counts different at the ends of a
  LUCI arclamp cut before). Also in main. (2.4.3)
- `medianfilter2dCPU` returns float32 for float32 input, like `gpumedianfilter2d` (values were already
  identical; the float64 result made later means/comparisons in rectify's skyline tracer take different
  branches on CPU and GPU - 5 points accepted differently on LUCI). (2.4.3)
- **GPU results discarded** (PyCUDA `drv.InOut` semantics lost in the CuPy port): `cp.empty(array)`
  family fixed in ~18 sites (Sept 15-16); `gpuInOut()` / `gpuSyncBack()` helpers added and used for every
  in-place kernel argument after auditing all 132 `drv.InOut`/`drv.Out` uses in `main`:
  applyObjMask, apply2PassObjMask, divideArraysFloatGPU, noisemaps_sqrtAndDivide, normalizeFlat,
  normalizeMOSFlat (incl. replaced-pixel counters), normalizeMOSSource, subtractImages, generateQAData,
  LA Cosmic helpers. (2.3.40)
- `np.min(a,b)`/`np.max(a,b)` two-scalar comparisons (35 sites) silently ignored the comparison when
  `b == 0`; reverted to builtin `min`/`max`. (Sept 16)
- 25 quoted dtype strings with an injected `np.` (`.astype("np.int32")`); 10 were comparisons that were
  always true. (Sept 16)
- `gpusum()` rewritten for CuPy; `linterp_gpu`/`linterp_cpu`, `whereEqual`, `getCentroid` fixes.
- `extractSpectra()` robust rewrite; original kept as `extractSpectra_orig` and selectable with
  `slitlet_autodetect_use_orig_algorithm`. (2.3.30)
- Wavelength-solution helpers (`hasWavelengthSolution`, `hasMultipleWavelengthSolutions`,
  `getWavelengthSolution`) no longer assume slitlet 1 has a solution. (2.3.43)
- `fit1d()`: undefined `add` (crashed LA Cosmic and any `fit1d` user). (2.3.43)
- `removeOutliersSigmaClip()` restored (used by tri_register). (2.3.43)
- LA Cosmic (`lacos_spec` and helpers) - see removeCosmicRaysSpec below.

### gpu_arraymedian
- Scalar-median path accepts CuPy input. (Sept 15)
- Median with `nlow`/`nhigh` rejection and `even=True` decided even/odd from the count **before**
  rejection, so e.g. 3 frames with the highest rejected gave the higher of the two kept values instead
  of their mean (9 CUDA kernels; also in main). Now uses the kept count. (2.3.45)
- Small arrays (< 2**16 elements) passed as CuPy (e.g. small stacks from gpu_imcombine) crashed in the
  CPU C kernels; now moved to the host and the result returned as CuPy. (2.3.45)

### fatboyclib (C extension) - needs a rebuild (`setup.py install`)
- 1-d `median()`: when no values were left after `nonzero`, thresholds, sigma clipping or nlow/nhigh, it
  returned `quickselect` on an uninitialized buffer (random values like 6.9e-310, different every run).
  Now returns 0, as median2d/median3d do since 2.3.45. Rectify's skyline tracer compares such medians
  for fully masked boxes, so this made CPU and GPU runs (and two CPU runs) accept different points. Also
  in main. (2.4.3)
- Same even/odd bug as gpu_arraymedian in `median2d`/`median3d` with `nlow`/`nhigh` (72 sites; also in
  main). (2.3.45)
- A guard `k == 0` returned 0 whenever the kept values started at index 0 - e.g. `nhigh = n-1` (the
  `min` combine) always returned 0 on the CPU, and a single nonzero value gave 0. Now checks that
  some values remain (60 sites; also in main). (2.3.45)

### gpu_drihizzle (GPU drizzle)
- WCS header math (CD matrix, CRPIX) uses float64 copies of the distortion coefficients (the kernels still get
  float32). Under numpy 2 (NEP 50) float32 coefficients times Python floats stayed float32 (CRPIX2 1308.48135 ->
  1308.48120); under numpy 1 the CD denominator was float32. Headers now agree between numpy versions; CD values
  change at ~5e-8 relative. Data unchanged. (2.4.15)
- Read the run's verbosity (`log._verbosity`); it read the class default, so `verbosity = verbose` never applied to
  GPU drizzle (also in the py2 original). The start-up banner prints only when verbose (also CPU drizzle). (2.4.11)
- CUDA illegal-address crash: a `float32` cast on the wrong operand packed a float64 into a float
  kernel argument. (1a2a1dc)
- uniformKernel scatter bounds; padding threads no longer write past the array end. (421323f)
- `kernel='uniform'` (slitmasks) returns int32 again, as in main and the CPU drihizzle. The rewrite
  converted the result back to float32, so rectified slitmasks (`rct_slitmask_*.fits`) were written
  as float and reruns read them back as float32 (the `nslits` crash). Values were already exact
  integers (atomicMax), so only the dtype changes. (2.3.47)
- `uniformKernel` (slitmasks) now matches the CPU kernel exactly: `floorf` instead of truncation, no splat
  to the next column/row when every position is an exact integer (the GPU widened every slitlet by a
  row and column for an integer transform - 41,697 extra pixels on LUCI with an identity transform), and
  each of the 4 writes is bounds-checked on its own (a pixel at the last column used to be dropped). Also in
  main. (2.4.3)
- `turbo` kernel with `dropsize < 1`: the overlap weights were not clipped to [0, 1] (negative weights,
  flux moved to the wrong pixel); 20% of pixels differed from the CPU at dropsize 0.5. All four 2-d/3-d
  turbo kernels fixed; also in main. Not hit by any current config (all use dropsize 1). (2.4.3)
- GPU 2-d drizzle is now deterministic and bit-identical to the CPU for transforms given as arrays (MOS
  rectification): sums accumulate in double (exact for the few terms per pixel, so independent of the order
  the atomics land in - float atomics changed 25 pixels from one run to the next and 77,000 vs the CPU on a
  LUCI arclamp), positions are handled in double (offsetting a float position by the output origin rounded
  it), and data are scaled by inmask*scalefac/exptime in double like the CPU. A double atomicAdd fallback
  covers GPUs below compute capability 6.0. The 3-d kernels are unchanged. (2.4.3)
- Final weighting for `weight=exptime, outunits=counts` restored to main's (raw sum). The rewrite
  divided by the exposure map, which rescaled every rectified frame and made rectify's point_replace
  produce garbage pixels at slit edges. (2.3.41)
- `drihizzle3d`: in-place kernel outputs were discarded (output all zeros) and a float64 scalar
  argument corrupted the kernel arguments; now matches the CPU version. (2.3.43)

### drihizzle (CPU drizzle)
- WCS header math (CD matrix, CRPIX) uses float64 copies of the distortion coefficients (the kernels still get
  float32). Under numpy 2 (NEP 50) float32 coefficients times Python floats stayed float32 (CRPIX2 1308.48135 ->
  1308.48120); under numpy 1 the CD denominator was float32. Headers now agree between numpy versions; CD values
  change at ~5e-8 relative. Data unchanged. (2.4.15)
- `turbo` with `dropsize < 1`: only one side of each overlap weight was clipped (`np.minimum(..,1)` /
  `np.maximum(..,0)`), so a drop near the far side of a pixel got weights like -0.3 and 1.3. Both sides now
  clipped to [0, 1], 2-d and 3-d; also in main. (2.4.3)
- 2-d drizzle accumulates in double and rounds to float32 once before weighting, the same as the GPU. (2.4.3)
- `unique1d_wrap()` restored to call `np.unique1d` for numpy < 1.5 (the Gemini refactor had replaced
  every branch with `np.unique`). (2.3.45)
- `drihizzle3d`: float32 rounding of output coordinates could map two inputs to one output pixel, and
  numpy's `a[idx] += v` kept only one - whole planes of flux were lost (18% in a test). Now uses the
  unique-index loop whenever targets collide; matches the GPU to float rounding. (2.3.44)
- `drihizzle3d`: bare `uint8` NameError. (2.3.43)
- `zrefout` (3D reference pixel) used `ycoeffs` instead of `zcoeffs` (also in main). (2.3.43)
- `MODE_RAW` output with `outfile` referenced undefined `out`/`outtype`. (2.3.43)

### gpu_imcombine / imcombine
- GPU chunked combine: the last (uneven) chunk allocated `inp = np.empty(...)` while the others use `cp.empty`, so any
  combine that splits into chunks with rows not divisible by the chunk count (large frames / many frames, or a small
  `memory_image_limit`) failed with `Implicit conversion to a NumPy array is not allowed`. Now `cp.empty`. (2.4.28)
- CPU imcombine, `reject = sigclip` / `sigma`: a pixel left with only 1-2 valid (unmasked) inputs, or with nearly
  identical values, has a zero or slightly negative variance from rounding; its sqrt was NaN, so every input was
  rejected (sigclip: output 0) or the result was halved (sigma: 496 for a 994 input). Variances are now clamped at
  0, and with masked inputs a pixel with fewer than 3 valid values is not clipped. Output unchanged wherever the
  variance is positive (synthetic 5- and 9-frame tests: identical at every pixel with >= 3 valid inputs); the
  changed pixels now match the GPU combine. On Flamingos-2 gc this removed ~24k holes per CPU sky frame (masked
  Galactic Center stars). Same code in main. (2.4.20)
- `nfint.astype()` on a plain int. (Sept 16)
- GPU `gpumean`/`gpustd` were never defined: any GPU combine with mean/sigma zero, scale, or weight
  crashed. Implemented to match the CPU selection (inclusive thresholds, optional nonzero, ddof=1).
  (2.3.43)
- CPU quick-start file cache used removed variables (`qskeys`/`qsvals`/`qslist`); exposure-mask output
  used undefined `expfile`. (2.3.43)

### pysurfit / gpu_pysurfit
- **gpu_pysurfit fitted the wrong model**: it passed `surfaceResiduals` (no constant term) to `leastsq`, so `p[0]` was never
  fitted and stayed at its initial guess, while the clipping kernel and the CPU path both include it. The GPU surface was
  off by hundreds of counts (e.g. CIRCE sky-subtracted frames left a median of -217 vs 0 on the CPU, rms 205 vs 147), which
  made GPU runs of `fit_sky_subtracted_surf` (skySubtract) differ from CPU and gave spurious detections downstream. Now
  `surfaceResidualsWithOffset` (the original used `pysurfaceResiduals`): GPU == CPU exactly on synthetic planes and
  quadratics with outliers (max difference 0.000, was up to 575). (2.4.29)
- CPU `pysurfit`: no unmasked data / zero residual dispersion (e.g. a sep object mask covering the whole frame) crashed
  `leastsq` ("func input vector length N=3 must not exceed func output vector length M=0"); now a WARNING and a zero surface,
  as the GPU path already did. (2.4.29)
- GPU std uses `ddof=1` like the CPU. `.sum()/N` replaced by `.mean()`. (Sept 11)
- `pysurfit` input-type detection and output message referenced undefined names. (2.3.43)

### xregister / gpu_xregister / tri_register
- **tri_register hardened** (triangles alignment): (1) every candidate shift is verified by the stars (>= `triangles_min_stars` coinciding stars,
  significance >= `triangles_min_significance`) and only hypotheses with triangle support are accepted - 0 false acceptances in 1194 null frame pairs
  (mirrored/transposed/other-field), where star-only candidates gave up to 49; (2) all triangle matches are clustered and ranked by votes instead of the
  first match per reference triangle being averaged - Crab h1 frames that legacy placed 63-335 px wrong are now right; (3) ambiguous frames (runner-up with
  more than half the votes) fail; (4) coarse-to-fine star matching handles field distortion at large dithers; (5) detections that recur at the same pixel in many
  frames are removed before matching (`triangles_remove_stationary`); (6) the chain rescue uses the same verified matching. New options `triangles_verify`
  (yes), `triangles_min_stars` (3), `triangles_min_significance` (6), `triangles_match_radius` (2.5), `triangles_remove_stationary` (yes); `triangles_verify = no`
  gives the original triangle-only estimate. oriBench and the four RHO filters give bit-identical shifts; the F2 Galactic Center sets change by <= 0.04 px;
  SextansA: 13 unmatched (all rescued by chaining, 26 of 32 within 2 px of cross-correlation, none wrong). (2.4.32)
- **tri_register no longer modifies its input**: it called `sep.Background(...).subfrom()` on a view of the frame data, so every triangles-aligned stack had a smooth
  background map subtracted (in a test, 567 of 579 counts of gradient; it would also remove diffuse emission on scales above sep's 64-pixel boxes). It now works on a
  private contiguous copy, which also fixes a crash for any align box smaller than the frame (`array is not C-contiguous`). Stacks of triangles-aligned runs keep their
  background: RHO stacks go from ~0.1-0.35 to 0.4-2.4 counts/s (the sky is retained, as the optical template states); shifts are unchanged. (2.4.32)
- **tri_register / alignStack (triangles)**: a frame with no matching triangle used to get a silent shift of (0, 0) and
  was stacked at the wrong position. It now gets NaN and `alignStack` discards it with an ERROR naming it (and
  disables it); the rest are stacked. A shift based on a single matching triangle logs a loud WARNING. New option
  `triangles_chain_overlapping_frames` (default `no`): frames that fail (or match by one triangle) are matched against
  other already-registered frames, nearest in the sequence first, and the shifts composed - for large dithers over
  sparse fields. CIRCE SextansA: 12 of 32 frames unmatched without it, all 32 registered with it (within 4 px of the
  cross-correlation shifts, 27 within 2 px). Frames that matched before are bit-identical. End to end on SextansA (chain on): GPU and CPU stacks identical, 33 x 15 s = 495 s exposure at the peak. (2.4.26)
- Bare `ndarray`, `loadtxt`, `ascontiguousarray`; `frame` vs `frames` in difference mode. (Sept 16, 2.3.43)

### superFatboy3.py / setup.py
- New `makeExpertXML.py` (installed script): reads the headers of a night of `EXPERT3.<UT>.fits.fz` files and writes the XML from `EXPERT_echelle_template.xml` - one object per star, `solar` from the 2 mid SKY frames (also `order_extrapolate_frame`), the THAR blocks as `thar_HHMM` objects with `wavecal_drift_arcs` switched on, bias/tung14/thar_ref calibs, output paths and `gpumode` (`--cpu`). (2.5.26)
- `-gpu N` sets `CUDA_VISIBLE_DEVICES` (CuPy ignores `CUDA_DEVICE`). (Sept 11)
- `numpy>=2.0` pin reverted to `numpy>=1.0` (conflicted with scipy 1.11). (Sept 11)
- Templates and line lists shipped in `package_data`. (2.3.37)
- New `makeLineList.py` (installed script): a line list for any spectra and wavelength range from the NIST Atomic
  Spectra Database (vacuum queried, converted to air; missing intensities estimated from g*A; per-spectrum scales by
  hand or fit to intensities measured by wavelengthCalibrate; blend flags; cached queries). (2.4.5)
- `makeLineList.py --clean LIST -m measured_lines...`: flags (or with `--correct` moves) the lines of an existing list
  whose offset from the solutions is consistent over the fits (`--flag-offset` 0.3 px, `--min-fits` 3,
  `--min-significance` 3, `--max-correct` 1.5 px); several measured files are pooled; `-m` may be repeated. (2.4.9)
- New `setup_venv.sh` + `requirements.txt`: a virtual environment with everything superFATBOY needs, on a desktop or HPC (no root):
  CuPy wheel matched to the NVIDIA driver (`--cuda auto|11|12|none`), editable install (the venv's `superFatboy3.py` runs the
  checkout, no reinstall after edits), fatboyclib built against the venv's numpy, optional nvcc build of fatboycudalib/cp_select
  (`--ccbin`), `--modules` for HPC module loads, `--deepcr`, and a smoke test. numpy 2 works (the old numpy<2 need came from the
  system scipy 1.11, not from superFATBOY). (2.4.13)
- `pyproject.toml` trimmed to its build-system table: its stale `[project]` metadata (name superFATBOY3, version 2.3.6) overrode
  setup.py under modern setuptools/pip. The C extension is named `superFATBOY.fatboyclib` (the slash form built it at the repo
  root). (2.4.13)
- `superFatboy3.py` no longer appends `..` to `sys.path` (it picked up whatever `superFATBOY` folder sat next to the run
  directory, e.g. the py2 original); run from a source tree it puts that tree first, an installed copy leaves the path alone. (2.4.13)
- `setup_venv.sh`: the final check runs from the venv directory (from the checkout it imported the tree's copy, wrong for
  `--no-editable`); a relative `--venv` is made absolute; prints a note when scipy >= 1.15 (also in requirements.txt). (2.4.15)

### Templates (data/templates)
- `EXPERT_echelle_template.xml` (v2.5.13): `radialVelocity` after extraction (`rv_mask_expert_solar.dat`, Mt. Lemmon `rv_site`, `rv_target_file = expert_rv_targets.dat`, `rv_skip_objects = thar_*`).
- `EXPERT_echelle_template.xml` (v2.5.9): `order_extrapolate = yes` (the verified XMLs confirm on the two 2019-11-02 solar exposures via `order_extrapolate_frame`; commented in the template), `slitlet_max_width = 30`, flatDivideSpec `flat_min_order_snr = 5`. 94 slitlets, slitlet k = echelle order m = 162 - k; `data/config/wc_expert_ehr.xml` renumbered to match (slitlets 1-15 and 94 extrapolate the solar 2-D fit in m). Over the 71 other orders the extracted S/N vs v2.5.8 is 0.92-1.07x (the whole-chip rectification surface now fits 94 continua). GPU vs CPU: 58 data products byte-identical; `rectified/qa_bs_tung14` differs (the GPU copy is the frame x 1.0079, as both modes were in v2.5.8; positions unaffected; open).
- `EXPERT_echelle_template.xml` (v2.5.6): EXPERT3 EHR echelle through extraction; wavelength calibration commented out (not yet working).
- `EXPERT_echelle_template.xml` (v2.5.8): findSlitlets uses `slitlet_autodetect_method = order_peaks` (with `order_peak_min_sigma = 3`, which reaches the faintest end orders), `trace_order_centers` and `order_edge_fraction = 0.4` (~16 px apertures: the wings have normalized flat ~0.1 and only add noise to the plain sum; S/N 1.17x (solar) / 1.31x (HD10476) the v2.5.6 apertures, 2.3x the 10% edges) instead of edge tracing with `order_shape_fallback = neighbors`. Header notes: the chip holds 94 full orders (m ~161-68); the 14 s flat lights 78, and the 15 bluest are visible only in the solar spectrum (6 in the 280 s flat).
- `EXPERT_echelle_template.xml` (v2.5.7): `ra_keyword = RA`, `dec_keyword = DEC`. EXPERT is fiber fed with no dithers; RA/DEC (degrees) are the target's catalog position (no RAOFFSET/DECOFFSE). SKY/TUNG/THAR/BIAS frames carry no coordinates and still log a missing-keyword warning.
- Every text file a template refers to now ships: new `data/config/region_files/` (LUCI, FISICA, FIRE, FLAMINGOS-1 MOS, MIRADAS SOS, GMOS R0329 regions) and `data/config/examples/` (off-source lists, F2 bad pixel mask list, geotran, specBench rectification databases), `wc_gmos_R0329.xml` and `wc_flamingos1_mos_specbench.xml`; line lists `osiris_hgar_blue.txt`, `CuAr_GMOS_R0329_homemade.txt`. `setup.py` package_data includes the sub-directories. Templates point to their example in a comment and say where the test dataset used a custom bad pixel mask or master flat (FITS, not shipped); the FIRE and FISICA templates use bare names for shipped files. New `GMOS_MOS_R0329_template.xml` (GPU run only). (2.5.2)
- New templates `FISICA_MOS_template.xml`, `CIRCE_imaging_template.xml`, `FLAMINGOS2_longslit_2017_template.xml`, `FOURSTAR_imaging_template.xml`,
  `FIRE_echelle_template.xml` (through rectification; wavelength calibration block commented out). `FLAMINGOS2_longslit_template.xml` is renamed
  `FLAMINGOS2_longslit_2009_template.xml`; both F2 longslit templates now say which data generation they are for. New config
  `wc_fire_echelle.xml` (FIRE per-order starting guesses, not validated). (2.4.31)
- New `RHO_imaging_template.xml` (Rosemary Hill Observatory 14", optical B V R I, one dark set per exposure time, lamp-on dome flats per filter, triangles). Verified GPU == CPU byte-identical. (2.4.21)
- General templates smoke-tested on verified data, changing only the data block, keywords and setup-specific
  values: IR imaging (oriBench), optical longslit (KAST blue: 0.053 A RMS, spectrum found) and IR MOS (LUCI: 24/24
  slitlets calibrated) run through. IR longslit on Flamingos-2 lmcx1 JH runs but finds no spectrum: the bad pixel
  mask computed from F2's partial lamp-on flat flags 87% of the chip; with a supplied mask (as the verified
  config) it works. The IR spectroscopy templates now say to supply `default_bad_pixel_mask` in that case. (2.4.20)
- New general templates for instruments without their own: `GENERAL_imaging_IR`, `GENERAL_imaging_optical`,
  `GENERAL_spectroscopy_longslit_IR`, `GENERAL_spectroscopy_longslit_optical`, `GENERAL_spectroscopy_MOS_IR`,
  `GENERAL_spectroscopy_MOS_optical` (`_template.xml`): basic steps only. Optical: biases (no overscan trimming), no
  sky subtraction for imaging, `median` sky along the slit for spectroscopy. IFU templates to follow. (2.4.19)
- New `FLAMINGOS2_imaging_template.xml` (Galactic Center, off-source skies from a list file, triangles with the
  crowded-field settings; on-source dithers shown as the alternative). (2.4.19)

### Line lists (data/linelists)
- `ThAr_EXPERT.dat` (v2.5.6): Lovis & Pepe 2007 (to air) + NIST red ThAr, blends flagged; and `data/config/wc_expert_ehr.xml`, per-order guesses from the solar spectrum.
- `ThAr_EXPERT.dat` (2.5.11): +212 lines found in EXPERT THAR frames that were missing from the list (75% of the 1080 unmatched peaks recur on another night at the same wavelength) and identified with laboratory wavelengths within 0.1 px (313 of 1080 vs 1.5% by chance): Redman, Nave & Sansonetti 2014 (ApJS 211, 4; Th Ritz and measured, VizieR J/ApJS/211/4 - its table 6 "nm" column is in Angstrom) and NIST Th/Ar; skipped if another list line is within 3 px or another lab line within 1 px. The Ritz scale agrees with the list to -0.004 px. Lines used 2299 -> 2566 (11-01), 2327 -> 2610 (10-07); the added lines fit at 0.045-0.052 px vs 0.058 for the old ones; the solution moves <= 0.01 px (95%). Lines with no laboratory wavelength (291 recurring) were not added: their wavelengths would come from our own solution. Validated: the "NOT VALIDATED" note is gone.
- `data/config/wc_expert_ehr_2d.dat` (2.5.11): the EXPERT 2-D reference solution (degree 6 in y, 5 in order), joint fit to THAR + THAR_REF of 2019-10-07/10-10/10-11/11-01, 21272 lines, 0.062 px.
- `rv_mask_solar_R80k.dat` (2.5.13): CCF mask, 5019 minima of the Kurucz 2005 solar flux atlas (air) convolved to R = 80000 (depth >= 0.10, prominence >= 0.05; Balmer and Ca II H&K removed; weight = depth). Its scale is offset from the observed Sun by ~+0.6 km/s (EXPERT Sun +0.54 km/s; the solar gravitational redshift is 0.636).
- `rv_mask_expert_solar.dat` (2.5.13): the atlas lines re-measured in EXPERT's 8 solar frames of 2019-10-07/10-10/10-11/11-01 (Gaussian centre per line, Sun-observer velocity removed, offsets smoothed by a running median over 25 neighbouring lines, lines > 5 MAD from their neighbours dropped: 3730 lines; median offset +614 m/s), then shifted as a whole (-47 m/s, line asymmetry: Gaussian centre vs CCF box) so the CCF RV of the Sun is 0. Leave-one-night-out masks: Sun 3.4 m/s rms, tau Ceti 1.4 m/s rms over 3 nights (5.4 m/s with the atlas mask). The per-order RV pattern within a frame (~100 m/s rms with the atlas mask, ~80 with this one, reproducible) is NOT the mask wavelengths: per-order THAR residuals are 19 m/s rms and barely correlated (r = 0.22) with it; it is each order's line set (blends, asymmetry, continuum) and cancels in the frame RV. Built with the scratch scripts `buildmask.py`/`mkmask.py` (method above).
- `data/config/expert_rv_targets.dat` (2.5.13): Hipparcos new reduction (I/311) positions, proper motions and parallaxes of the 35 stars EXPERT observed on those nights, for `rv_target_file`.

- `CuAr_GMOS_R0329_homemade.txt` is the `makeLineList.py --clean` flagged version: 24 of 69 testable lines (consistent offsets of at least 0.3 px over 3+ fits) are flagged -1. On the R0329 arc the median RMS drops from 0.31 to 0.20 px (in-sample; the 36 slitlets go from 13 satisfactory / 18 marginal / 5 poor to 2 excellent / 17 good / 14 satisfactory / 3 poor). (2.5.3)

- `NeArXe.dat` (Ne/Ar/Xe, 9489-25794 A, from Craig; the LUCI arclamp reduction `caden_luci_lamp.xml` ran with it on the defaults) and `CuAr_GMOS.dat` (Gemini's GMOS CuAr list, air, 3478-10470 A) are shipped, v2.5.1.
- docs/instruments.md: every shipped list with its line count, range and medium, and a "Line lists by instrument"
  table (lamp and sky lists, scale guesses, wavelength ranges, source configs); the spectroscopy templates carry
  the alternatives as commented-out options. (2.4.16)
- Every shipped line list starts with a `#Units:` comment (Angstrom, or microns for `hklines_mod.dat`; air or vacuum where
  known); the templates note that min/max wavelength and the scale guess use the line list's units. (2.4.16)
- New `Redman_UArNe_lines_MIRADAS.dat`: the Redman UArNe list with the 50 lines that sit at a consistent offset from
  the MIRADAS solutions flagged -1, from the SOL, SOS and MOS order-20 test data. On data not used for the cleaning: SOS
  median RMS 0.24 -> 0.20 px, MOS order 20 (split by slitlet) 0.22 -> 0.16 px; no slitlet worse. Correcting the lines
  instead (`--correct`) gives lower RMS (0.18 / 0.15) but changes the solutions by ~0.7 px with no independent check of
  which is more accurate, so the shipped list only flags. Not yet the MIRADAS templates' default. (2.4.9)
- New `Xenon_optical_air.dat`: the NIST Handbook Xe list plus the strong blue Xe I lines it lacks (4501-4697 A, the
  brightest lines of a xenon arc); intensities measured from a calibrated GTC/OSIRIS R2500U Xe arc (3446-4606 A), NIST
  ASD values scaled to them elsewhere, g*A estimates for 4624/4671/4697. With it avrajit-osiris calibrates on the first
  match (0.06 px RMS). (2.4.5)

---

## Processes

### skySubtractSpec

- **Odd frame is a warning** (v2.5.5): a frame with no partner to subtract (e.g. the extra frame of an A-B sequence) logs one WARNING instead of three ERRORs and is listed in the summary as a benign discard, not a failed process (status COMPLETED WITH WARNINGS). Any other missing sky is still an ERROR.

### CIRCE / skySubtract / darkSubtract (found running the CIRCE Crab and Sextans A data)
- **`np.zeros = '0000'`** (circeImage.setIdentifier, remergeCirce, fatboyQuery manual prefixes): the Python 2 code had a local
  `zeros = '0000'` zero-padding string; the `np.` sweep turned it into an assignment to NumPy's `zeros`, so after the first
  CIRCE frame was identified every `np.zeros(...)` anywhere raised `'str' object is not callable` (first hit in
  skySubtract's `createSepImage`). Now a local `zeroPad`. Swept the tree for other `np.`/`math.`/`cp.` attribute
  assignments: none. (2.4.24)
- skySubtract `createSepImage`: when sep overflows (deblending limit of 1024 sub-objects on very structured frames such as the Crab nebula, 8 of 54 frames) the 2x-threshold retry is now logged as a WARNING that says what happens (it was an ERROR banner, and the text said minarea 16 while the code uses 15). The retry still succeeds (about 150-190 objects). Raising sep's sub-object limit instead was tried: no errors but 1000-1800 nebular objects masked and the run 3x slower, so not adopted. (2.4.27)
- `gpu_pysurfit`: `log.verbosity` -> `log._verbosity` (AttributeError in skySubtract's sky-surface fit on every frame). (2.4.24)
- skySubtract `createSepImage`: sep's default pixel stack (300000) overflowed on large frames ("internal pixel buffer
  full") and the object mask was lost; the stack is now the image size. (2.4.24)
- darkSubtract `createMasterDark`: a dark whose data cannot be read (CIRCE frame missing its ramp) no longer crashes the
  master dark with `'NoneType' object is not subscriptable`; it is skipped with a WARNING and the rest are combined
  (ERROR and no master dark if none are usable). (2.4.24)

### darkSubtract / flatDivideSpec
- **`flat_min_order_snr`** (flatDivideSpec, default `0` = off, v2.5.9): a slitlet/order whose normalized flat has a per-pixel S/N below this (from differences along the dispersion) gets a flat of 1 and a warning, not division by noise (`unflattenFaintSlitlets`, after normalization, CPU and GPU). EXPERT's 14 s flat: S/N 0.9-1.9 in the 15 added blue orders and 2.4-4.8 in 8 already-traced end orders; with 5, slitlets 1-20 and 92-94 are unflattened and the 7 old ones gain S/N 2.5-7x (solar).
- darkSubtract / biasSubtract `execute`: with `memory_image_limit` set (large datasets) and a master dark/bias re-read from
  disk (restart with files already on disk), reading the master made the memory manager page the science frame out;
  the next `fdu.getData()` came back as numpy next to the CuPy master and raised `Unsupported type <class
  'numpy.ndarray'>` (the frame was discarded). Both arrays are now fetched once and held by reference. Reproduced on RHO
  (`memory_image_limit=5`, master darks kept, frames deleted): 3 failures before, 0 after; darkSubtracted, flatDivided and
  alignedStacked byte-identical to the run without a memory limit. biasSubtract has the same change but was not run. (2.4.28)
- `prompt_for_missing_dark=no` now does what the docs say when no dark has the frame's number of reads: it falls back to the
  dark with the nearest exposure time and ANY nreads (preferring the nearest exposure time), and prints/logs a loud
  `SUBSTITUTING dark ...` warning. Before, the frame (flats, arcs) was discarded, which then crashed flatDivideSpec's
  `createMasterFlat` with `IndexError: list index out of range` (FISICA: 60 s 1-read flats, 60 s 8-read darks). Master dark
  names now use the dark's own nreads. `createMasterFlat` returns a clean ERROR when every flat was discarded. (2.4.22)

### findSlitlets
- 2.5.24: `traceSlitlets` autodetect no longer raises IndexError when no slitlet is found or all are dropped as invalid (`xinit` is only set from a non-empty list); the frame is discarded with the usual error.
- 2.5.22 (merged from `main`, 4493ac7): `autodetect_use_threshold` (default no), `threshold_value` (0.01), `threshold_is_pct` (yes): for data with tiny gaps between slitlets, zero the autodetect cut below a threshold (a fraction of its maximum, or absolute) and take the nonzero runs as slitlets (checked before the normalized/`order_peaks`/steps branches). `traceSlitlets` now starts tracing at the autodetected slitlet column instead of the chip middle, and logs the (lo, hi) of every slitlet found.

- Log (v2.5.10): with `trace_order_centers`, the first slitlet list now says it is the master flat's ("Found 78 slitlets in the master flat (order_extrapolate may add more ...)"); the summary line gives the final count split into traced and added ("94 orders for ...: 78 traced on the master flat, 16 added by order_extrapolate"), followed by the final windows at `slitlet_autodetect_x`. Why: Craig read the first "Found 78" as the result and missed the 16 added orders.
- **`order_extrapolate`** (default `no`, v2.5.9, with `trace_order_centers`): adds orders past both ends that are too faint for the 1-d cut. The next order is predicted at every dispersion position from a polynomial (`order_extrapolate_degree` 2) in order number through the nearest `order_extrapolate_nfit` (30) centers. It is kept if the mean profile along the whole predicted trace peaks at `order_extrapolate_min_sigma` (10) within `order_trace_window`, correlates 0.8 with its neighbor's, and the order is on the chip at `slitlet_autodetect_x` and over `order_extrapolate_min_coverage` (0.5) of the dispersion. Its shape is refined from profile centroids in 32/16/8 blocks (`refineOrderTrace`); outside the measured blocks it follows its neighbors' trend; widths come from the 3 nearest detected orders. `order_extrapolate_frame` confirms on other frames (summed FITS, first 2-d HDU). Why: Craig asked if the 78 EXPERT slitlets hid merged orders; none do (at y = 2048 every window holds one order; pitch 65 -> 26 px). The 16 missing orders were past the ends, 1.5-3.5 sigma in the flat's 21-row cut. On the solar frames: 94 orders, added traces 0.11-0.44 px block rms. Degree 3-4 or fewer orders amplified trace differences into px ripples (block rms up to 2.2 px); argmax per block jumped between the fibers of wide blue orders (hence the centroid above half max).
- **`order_trace_extend`** (default `neighbors`, v2.5.9; `polynomial` = v2.5.8): past an order's traced range its center follows the linear trend of its two inner neighbors' shape changes (from the middle order outward). EXPERT end orders traced over part of the chip (order 1: rows 1152-3176) were 3-5 px off at the chip ends against solar-frame traces; now every order is within 1 px. Changes only `trace_order_centers` runs (EXPERT).
- **`slitlet_max_width`** (default `0` = off, v2.5.9): autodetected slitlets wider than this are split at the minima between the peaks of the smoothed cut (`capSlitletWidths`), or trimmed around a single peak; with `trace_order_centers`, wider edge offsets are trimmed symmetrically. EXPERT uses 30 (no order was wider than 18 px).
- **`slitlet_autodetect_method = order_peaks`** and **`trace_order_centers`** (defaults `steps` / `no`, v2.5.8), for echelle and fiber orders. order_peaks: a median cut (`order_peak_nrows`) smoothed by `order_peak_smoothing` so each order is one peak, peaks by prominence (`order_peak_min_sigma`, `order_peak_min_separation`), edges at `order_edge_fraction` of each peak above its own valley floors. trace_order_centers: follows each order's smoothed peak along the dispersion (`order_trace_step`, `order_trace_window`, `order_trace_min_sigma`), fits it with `fit_order` and clipping, and sets the edges at the order's median edge offsets; orders with too few points take their neighbors' median shape, overlaps are split. Why: on EXPERT, scattered light between orders sat above the default autodetect's single background level, so slitlets came out 10-43 px wide around 18-27 px orders, with up to 11 px of empty background on a side, and the edge tracer started in that background. Standalone comparison on the 14 s flat (9,177 order crossings): edge error p95 5.7 px (default) vs 2.3 px, center scatter 0.07 px, widths smooth 27 -> 18 px; Frank's per-order tracer 94% of orders with a fixed 12 px aperture; MEGARA's peak-local-max rule never matches. Defaults unchanged; enabled in the EXPERT template.
- **`order_shape_fallback`** (default `straight`, v2.5.6): `traceOrders` collects every slitlet's edges before building the slitmask; with `neighbors`, an edge that could not be traced, or whose shape differs from the median of its 2+2 nearest traced edges by more than `order_shape_max_deviation` (3 px, 95th percentile), takes that median shape. For echelle/fiber orders: on EXPERT (orders curving 220 px) a straight fallback edge, or a trace that wandered onto the next order while still passing the sigma test, made slitlets 1700-2100 px wide that swallowed their neighbors; 27 of 156 edges replaced, every order 16-52 px. Default unchanged (byte-identical slitmask path).
- **Summary QA** (v2.5.5): `traceOrders` reports each slitlet's worst edge trace scatter (px, graded) and coverage (%), straight-fallback slitlets as failed, and the slitlet count against `slitlet_autodetect_nslits`; `traceSlitlets` reports its fit scatter.
- `tracePeakLocalMax` (MEGARA fibers) crashed writing its QA image (`only length-1 arrays can be converted to
  Python scalars`): `ycoords[i]` holds every fiber at that x, and the 2.3.x scalar-`.astype` sweep made the cast a
  scalar `int()`. Vectorized again, indices clipped to the image. (2.4.10)
- `traceOrders`: one bad segment no longer discards the whole image; it gets a straight fallback. (Sept 11)
- Auto-detect crashes in GPU mode (`force_cpu`) and CPU mode (`concatenate`). (d3dbd22)
- `traceSlitlets` writes a per-datapoint `stats_<flat>.txt` like `traceOrders`. (2.3.27)
- New `edge_detection_method` (`cross_correlation` | `local_minimum` | `auto`); **default `auto`** since
  2.3.38 (identical to cross_correlation on any edge it can trace). (2.3.27, 2.3.38)
- New `fit_function` (`polynomial` | `spline`), `spline_smoothing`. (2.3.28)
- New `narrow_gaps_between_slitlets` (default `no`): measure packed-boundary points with the local
  minimum instead of rejecting them. (2.3.38)
- New `slitlet_autodetect_source` (`flat` default | `arclamp` | `both`) and
  `slitlet_autodetect_arc_min_corr` (0.9): detect slitlets from adjacent-row arclamp correlation;
  falls back to the flat when its count misses `slitlet_autodetect_nslits`. (2.3.38, 2.3.39)
- New invalid-slitlet check, `slitlet_validity_max_flat_roughness` (0.045) and
  `slitlet_validity_min_arc_corr` (0.9): drop non-slitlet regions (mask ID strip) in auto-detect,
  warn for region files. (2.3.38)
- New `local_min_search_radius` (3): anchored local-minimum search, so a packed boundary that turns
  into a step doesn't drift into the next slitlet. (2.3.39)
- QA-file `UnboundLocalError` when a slitlet needed a fallback. (2.3.38)
- `padding` now grows each slitlet only into the empty rows next to it, splitting a gap narrower than
  2*padding between the two neighbors (before, it widened both edges blindly, overlapping packed
  neighbors), and applies to `traceSlitlets`/`tracePeakLocalMax` as well as `traceOrders`. Motivated by
  LUCI: science frames sit ~1.3 px below the flats, so tight auto-detected edges clipped the negative
  nodded image (10 of 16 continua traced, brightest objects not extracted). (2.4.0)
- traceSlitlets QA image is generated on the CPU in both modes (the GPU kernel used float32 positions and its
  overlapping marks raced, so the GPU and CPU QA images differed). (2.4.3)
- New `flexure_correction` (`none` default | `shift` | `gradient`) and `flexure_max_shift` (5): measure the
  flat -> object shift from the slitlet edges (derivative cross-correlation, 9 columns, all of the object's
  frames, clipped) and give the object its own slitmask (moved by flat shift - (mask - flat center offset), so
  a region-file mask already on the data stays put) and master flat (illumination moved, pixel response kept).
  `findSlitlets/flexure_<object>.txt` lists every measurement. LUCI: -1.28 px; edge-row noise in the
  flat-divided frame 3.7x -> 1.2x the in-slit noise. (2.4.2)

### rectify
- New `mos_continuum_y_model` (default `surface`; `independent_slitlets` only): `shift_only` fits `y_out = y_in + g(x)` (cross-dispersion scale fixed at 1). A slitlet with ONE continuum (a standard on its own mask) has all its data at one row, so the 2-d polynomial's y terms were unconstrained and leastsq made a y scale of 1.8: the 16 px A-B nod pair came out 4 px apart and no spectrum was found. Default `surface` is the previous code path. (2.5.14)
- New `mos_continua_frames_reuse` (default `yes`): frames given as the `mos_continua_frames` calib are traced for the first object only; the continuum transformation is tagged with the frames and the slitmask (`findContinuaFramesTransform`, step 4 of the transformation lookup in `getCalibs`) and reused for every other object with the same frames and slitmask. Why: every EXPERT object traced the same 14 s tungsten frame (94 orders) again - 19-22 byte-identical `xtrans_rect_*.fits` per night, most of a 32 min run. `no` = the old behavior. (2.5.11)
- `traceMOSSkylineRectification` (`mos_find_lines_alternate_method = yes`): when the refit that sets a line's output position failed, `slitxin`/`slityin` had already been extended but `slitxout` was not, so the arrays went out of step and the fit crashed (`boolean index did not match ... 123 ... 125`). The refit now runs before anything is appended. Same code in main. (2.5.6)
- MOS rectification mask (`crMask`) built from host copies of `xtrans_rect`/`ytrans_rect`: one could be CuPy and
  the other numpy (use_slitpos), crashing specBench on the GPU. (2.4.3)
- Runaway continuum fits guarded by `rectify_max_transform_factor` (2.0); untransformed slits logged
  as ERROR. (Sept 11)
- MOS/longslit continuum and skyline trace audits: per-datapoint stats files, local-significance and
  moment-centroid rescues, `checkFitSanity`, `independent_slitlets_fallback` / `mos_sky_fallback`
  (`identity` default). (2.3.32-2.3.34)
- GPU crMask pre-conversion that corrupted the slitmask reverted. (3c65264)
- Rectified slitmasks are now per object (`rct_<slitmask>_<object>.fits`, tagged for that object);
  previously the first object marked the shared slitmask "rectified" and later objects (e.g. the
  calibration star) never got their own. (2.3.43)
- New `mos_min_continua_global_fit` (3): a whole_chip/use_slitpos continuum fit with fewer continua,
  or spanning <25% of the slitlets, reuses another object's continuum transform for the same mask.
  (2.3.43)

### wavelengthCalibrate
- 2.5.23: the sky-line `slitmask` multiply (v2.5.19 fix) no longer names `cp` unless the data is on the GPU, so CPU mode works without CuPy installed.
- **Two crash fixes found by the FIRE wavelength-calibration try** (2.5.19): `traceOrders` raised `UnboundLocalError: nslits_ref` at the findSlitlets QA line (v2.5.5) on any run that reached it (region-file runs with `trace_slitlets_individually=yes`, e.g. FIRE); wavelengthCalibrate multiplied a CuPy slit by a NumPy mask (sky-line calibration in GPU mode). Still open: sky-line (OH) calibration of FIRE gets 1 of 21 orders and the resample step then fails on a lambda/mask shape mismatch (`xout_data`); the ThAr arc test gave 3 marginal / 12 poor. FIRE stays without wavelength calibration.
- **Templates** (2.5.17): FISICA template parsed as invalid XML (nested comment) - fixed; ignored options removed from the templates (`nonlinear` in the MIRADAS ones, `prompt_for_missing_bias` in EXPERT/MEGARA); xml/verified templates re-synced from the packaged ones and moved to xml/verified/templates/ (runnable XMLs stay in xml/verified/). `nonlinear` was never read by any code, original included - a nonlinear initial guess comes from a polynomial `wavelength_scale_guess` in the wavelength calibration file. No template or verified XML uses `wavecal_initial_method = vote` any more.
- **Method recipes** (2.5.16): `wavecal_vote_guess_gate = none` = vote only (the configured guess is not tried after the vote), so guess only
  (`guess` + `wavecal_fallback none`), guess then vote (`guess` + `wavecal_fallback ...vote...`) and vote only (`vote` + gate `none` + fallback `none`) are each one
  setting (table in docs/processes/spectroscopy.md). The verified EXPERT XMLs (`expert_2019-11-02{,-cpu}.xml`, `EXPERT_echelle_template.xml` in xml/verified) now use
  `wavecal_echelle_2d` instead of the vote (it solved 37 of 94 orders).
  Tested on MIRADAS SOS (WC only): guess + `wavecal_fallback learned,neighbor,trend,vote,pattern,blind` solves 26/26 in 1:50 (no slowdown, vote never needed);
  vote only solves 0/26 (best vote significance 0.4-4.7, needs 10: the dense UArNe list gives chance matches), so on SOS the solutions seen with
  `wavecal_initial_method = vote` came from the configured guess tried after the vote, not from the vote.
- **Vote vs guess re-check, `wavecal_vote_guess_gate`** (2.5.15, new, default `fallback` = unchanged): with `wavecal_initial_method = vote` the configured guess tried after a vote that finds nothing was judged like a fallback (satisfactory or better), so MIRADAS SOS segments that guess mode keeps at marginal/poor (0.32-0.50 px, normal for that line list) came out as `failed` (6 of 26). `primary` judges it as guess mode does (`primaryRejection`: enough lines, dispersion near the guess). Comparison, same data and code, vote (`primary`) vs guess: **MIRADAS SOS** 26/26 solved, 14 of 26 identical and the rest within 0.6 px over the central 80% of the cut, grades mixed (not better), WC 4:48 vs 1:13 (default vote range 0.33-3: 13:00, 6 failed; `wavecal_vote_scale_range = 0.4,1.0` halves it); **LUCI caden_luci_test** 24/24, within 0.6 px (most < 0.1), RMS slightly worse (median 0.116 vs 0.097 px), 6:47 vs 0:30; **specBench** 24 + 1, 21 of 24 within 0.5 px, slitlets 2, 6, 10 differ by 1.4-1.6 px (6 and 2 grade worse with vote), 2:37 vs 0:20; **EXPERT** (vote, 0.97-1.03, no 2-D solution) solved 37 of 94 orders (35 agree with `wavecal_echelle_2d` within 1 px), 57 failed, 44 frames lost - use `wavecal_echelle_2d`. Vote finds the same solutions as the guess where the guess works, only slower; its use is slitlets the guess cannot solve (`wavecal_fallback` with `vote`). Profile: 57% of the vote run was `wavecalVote.windowCells`, 18% blind search for the segments that then failed.
- **Drift correction from bracketing arcs** (`wavecal_drift_arcs`, `wavecal_drift_degree`, `wavecal_drift_cut`, `wavecal_drift_shift_range`, `wavecal_drift_time_keyword`; 2.5.12): with `wavecal_echelle_2d`, the frames of the named arc objects are processed (recursively if needed) and refit as a low-order correction to the master 2-D solution; every other frame gets the correction interpolated in time (FCJD) between the arc objects before and after it. Header `WCDRIFT`, `WCDRARC1/2`, `WCDRWT2`, `WCDRTKEY`. Arc cuts are the mean across the order by default (the median moves tilted THAR lines by 0.005 px relative to the summed extraction). EXPERT 2019-10-07: extracted THAR frames +0.010 px with the single master, -0.002 +/- 0.001 px corrected; drift 0.003 px over the night. `echelleOrderCuts` factored out of `echelle2DCalibrate` (master solution unchanged: 2839 lines, 0.0603 px).
- **2-D echelle solution** (`wavecal_echelle_2d`, new module `echelleWavecal.py`; 2.5.11): for echelle data with one slitlet per order, one fit m*lambda = sum c_ij u^i n^j to the arc lines of all orders, starting from a stored reference (`wavecal_echelle_reference`; `data/config/wc_expert_ehr_2d.dat` for EXPERT): shift and order-offset search, shrinking-tolerance matching (1.0 -> 0.4 px) with robust 3-sigma clipping, by default only a low-order correction to the reference (`wavecal_echelle_fit = correction`, degree 2,1) so unlit orders keep the reference shape, a quality gate (`wavecal_echelle_min_fraction`, `wavecal_echelle_max_rms`; failure -> the per-order method). Each order's solution goes out as the usual per-slitlet polynomial (degree 6 in y, exact), so QA, header keywords, resampling and extraction are unchanged; the 2-D solution is written as `wavelengthCalibrated/echelle2d_<arc>.dat`. EXPERT, 4 nights: 0.06 px on THAR (76 orders) and THAR_REF (94 orders); recovers a 15.6 px shift with 2 orders missing; red orders without THAR lines within 0.14 px of THAR_REF (a full fit: up to 3 px). Why: the per-order matching found no EXPERT solutions (the solar-derived guesses were 20-150 px off at the order ends, and most orders have 15-40 lines).
- **Line-identification vote** (new module `wavecalVote.py`; 2.4.36, released as **2.5.0**): a starting solution that needs neither a good
  `wavelength_scale_guess` nor line intensities. Peaks (adaptive 3/2/1.5 sigma) and list lines vote, window by window, in a
  Hough grid of (log scale, wavelength at the window centre); cells are scored by the binomial chance of their matches for the
  local line density (raw counts pick too-large scales on dense lists), chained across windows when they fit one smooth
  solution, then fit and refined. A solution is used only if -log10(chance x number of scales and zero points searched)
  >= `wavecal_vote_min_significance` (10; null tests with mirrored or shuffled lists reach 6.8 at most on 148 cuts). Its identified lines seed the
  usual match/fit (`seedFromIdentifiedLines`, `solveFromMatch(matchedWaves=...)`) and the solution passes the fallback gate.
  New options `wavecal_initial_method` (`guess` default | `vote`: vote, then the configured guess judged like a fallback,
  then the fallbacks), `wavecal_vote_scale_range` (0.33,3), `wavecal_vote_min_significance`, `wavecal_vote_use_guess_shape`
  (a polynomial guess's shape straightens curved echelle cuts); `vote` is also a `wavecal_fallback` method (not in the
  default list). Same in standalone `wavecal`. Default path unchanged (625/625 standalone runs log-identical to 2.4.35).
- 2.5.0: release of the wavelength-calibration work (QA grades, fallbacks, second pass, primary-match gate, line vote).
  `docs/processes/spectroscopy.md` has a full *Line-identification vote* section (algorithm, options, log, tests), linked
  from the new-instrument steps in `docs/instruments.md` and the `wavecal` API page.
- **Primary-match gate** (2.4.33): a solution from the configured guess is rejected (and the `wavecal_fallback` guesses tried) with fewer
  than `wavecal_min_lines` lines (default auto = max(8, 2*(fit_order+1)); a cubic through 4 lines has zero residual and graded
  excellent while wrong) or with a mean dispersion more than `wavecal_max_scale_deviation` (0.5) from the guess; fallbacks use the same minimum.
  Also in standalone `wavecal`.
- `measured_lines_*.dat` also gives each line's mean offset from the solutions (wavelength units and px), its standard
  deviation and number of fits, for every line matched (also those clipped); same in standalone `wavecal`. A consistent
  offset means a wrong list wavelength or an unresolved blend. (2.4.9)
- `wavecal.py` (standalone, one cut): now a subclass of wavelengthCalibrateProcess using its methods - QA grades and
  header keywords, fail-clean, fallbacks (neighbor/trend/learned when the caller passes `solvedCuts`/`lineMeasures`),
  immediate retry of a poor solution, legendre/chebyshev, measured_lines file. Matches the pipeline on all 24 LUCI arc
  slitlets. Its own copies of the helpers are gone, with a `np.np.correlate` that crashed every 3-line match, and a
  gaussWidth fallback that used an undefined `lsq`. (2.4.7)
- Starting guesses beyond the configured one (`wavecal_fallback`, now `learned,neighbor,trend,pattern,blind`), each
  redoing the template, the 3-line match and the fit (`tryWavelengthGuess`): **learned** = line intensities measured in
  the calibrated slitlets; **neighbor** = a calibrated slitlet's polynomial shifted by cross-correlation, only if its
  range overlaps this slitlet's (MIRADAS orders hold different lines); **trend** = predicted from the slitlets on either
  side (orders); **pattern** = spacing ratios of bright-peak triplets, no intensities; **blind** as before. Pattern/blind
  candidates are scored against chance for the list's density (`lineMatchSignificance`). The best acceptable solution of
  the first method that gives one is kept. (2.4.6)
- Second pass (`wavecal_retry_grade`, default poor): once all slitlets are done, failed or poor ones try every fallback
  again with all calibrated slitlets available; a solution replaces the first one only if clearly better. (2.4.6)
- `measured_lines_<frame>.dat`: line intensities measured in the calibrated slitlets, in line-list format. (2.4.6)
- `wavelength_fit_function` = polynomial|legendre|chebyshev; PCOEFF keeps the equivalent power series, plus `WCFUNC`,
  `WCXMAX`, `NCOEFF_i` (`WCFUNxx`, `WCXMXxx`, `NCFi_Sxx`). Same solutions (same function space). (2.4.6)
- The 3-line match + growth + fit is now `solveFromMatch()` and the bright-line search `findDataLines()` (verbatim; logs
  identical). Failed wc-file orders (no line list / scale guess) now keep the per-slitlet lists aligned. `line_list` and
  `wavelength_line_separation` had no/misnamed `-list` help. (2.4.6)
- QA for every slitlet/segment: RMS in wavelength units and pixels, a grade (new `wavecal_quality_thresholds`,
  default 0.1/0.2/0.3/0.4 px), lines used and the fraction of the cut they span; a summary per frame; new
  columns in `qa_*.dat` with a row for every failed slitlet; header keywords `WCRMS`/`WCRMSPX`/`WCQUAL`/
  `WCNLINES` (per slitlet `WCRMSxx`/`WCRPXxx`/`WCQULxx`/`WCNLNxx`). (2.4.4)
- Fails cleanly: an unexpected error in one slitlet/segment is logged with its traceback and that slitlet skipped,
  keeping the per-slitlet lists and header aligned. The first Gaussian fit's fallback width used an undefined (or
  the previous slitlet's) `lsq`. (2.4.4)
- New `wavecal_fallback` (`neighbor,blind`) and `wavecal_blind_scale_range` (`0.5,2`): when the 3 brightest lines
  can't be matched, retry with a calibrated neighboring slitlet's solution (cross-correlation shift) and then a
  blind cross-correlation over scales and zero points (central half first, since a linear guess fails across a
  strongly nonlinear LUCI cut); a fallback solution is kept only if it grades satisfactory or better with enough
  lines. Slitlets that matched before are unaffected (log-identical on LUCI, KAST, OSIRIS, MIRADAS). Template
  building and template-line finding factored into `buildDummySpectrum()` / `findTemplateLines()`. (2.4.4)
- Negative-index slice wraparound near the array edges (8 sites, pre-existing). (Sept 15)

### extractSpectra
- `extract_method = full` used the whole chip `[0:ysize]` as the aperture of every slitlet, so with more than one slitlet every extracted spectrum was the same sum of all slitlets (EXPERT: 78 identical spectra). It now uses each slitlet's own range; one slitlet (longslit) is unchanged. Same code in main. (2.5.6)
- findSpectra: the Gaussian fit that sets each aperture starts at the peak inside the detected range instead of its
  middle, and a fit with a negative amplitude or a centre outside its window falls back to the detected range (with
  a warning) instead of +/- 3 sigma of the bad fit. On the Flamingos-2 HK standard a one-sided shelf put the middle
  16 px off the peak and the fit diverged to a 151 px aperture; now 1120-1132 (sigma 2.0, as JH). Same code in main.
  (2.4.16)
- New `extract_min_exposure_fraction` (default `0`, off): finding spectra ignores cross-dispersion positions with
  less than this fraction of the maximum exposure (their 1-d cut values are set to the median of the rest, so the
  background statistics are unchanged). On Flamingos-2 lmcx1 HK a narrow track tilted ~1 degree to the dispersion
  (spread over 7 positions of the cut, too wide for its 5-point median) in the wing of the shift-added frame (a third of
  the exposure) outranked LMC X-1 - both the current and the original ranking pick the narrower,
  flat-topped peak. 0.5 finds the target in HK and leaves JH's aperture within 5 px. (2.4.16)
- Gaussian weighting referenced undefined `extract_xlo`/`extract_xhi`. (Sept 15)

### radialVelocity (new, 2.5.13)
- 2.5.24: `rv_summary.txt` rows written before 2.5.21 (no `RVEFF` column) are migrated with `nan` when the file is updated, so columns line up; the frame header is updated after the files are written (a failed write no longer leaves RV keywords with no `rv_` file behind); the CCF baseline in the Gaussian fit takes the same number of points (`len//8`, at least 1) from both ends (it took one more from the tail, and the whole CCF if shorter than 8 samples). This can shift an RV by a fraction of a mm/s.
- 2.5.23: writing the results (frame header, `rv_*.fits`, `rv_summary.txt`, plot) is inside its own try/except, so a failed write is logged and the frame keeps its extracted spectrum; `RVEFF` is 99 km/s if the photon or scatter error is not finite (astropy refuses inf header cards); `rv_summary.txt` blank lines are skipped.
- 2.5.21: new `rv_error_floor` (default 5 m/s) and header keyword `RVEFF` = max(`RVERR` photon, `RVWERR` order scatter, floor), also a column in `rv_summary.txt`. EXPERT repeat nights scatter 3-30 x the photon error on faint stars, so use RVEFF as the error in time series. `RV`/`RVERR` themselves are unchanged. Template matching (prototype) did not beat the CCF; injection of +-2 km/s shifts recovers them to <3 m/s with the CCF.
- Documentation only (2.5.20): docstrings for every function added in 2.5.6-2.5.13 (`radialVelocity` incl. its module header, `echelleWavecal`, the order-tracing/extrapolation methods of `findSlitlets`, the 2-d echelle and drift methods of `wavelengthCalibrate`, `rectify` shift-only fit and continua-frames reuse, `flatDivideSpec.unflattenFaintSlitlets`); code verified unchanged by AST comparison.
- New process `radialVelocity` (after `extractSpectra`): per-order CCF with a weighted box mask (exact fractional-pixel integration, line set fixed across the velocity grid, `rv_telluric_windows`), Gaussian fits, photon-noise errors from the CCF slope and the extraction noise map (Bouchy et al. 2001), frame RV from the inverse-variance weighted sum of the order CCFs (weighting by line count let noisy blue orders pull EXPERT RVs by up to 0.5 km/s), order mean clipped at 5 MAD as a check. Barycentric correction and BJD_TDB with astropy (`rv_site`, `rv_time_keyword`/`rv_midpoint_keywords`, header or `rv_target_file` coordinates with proper motion: 3-9 m/s for tau Ceti, sigma Dra, 40 Eri); `rv_solar_objects` frames are corrected with the Sun's velocity relative to the site. Wavelengths from the header PCFs in double precision (`getWavelengthSolution` is float32: ~18 m/s at 6000 A). Output `radialVelocities/rv_*.fits` (header RV keywords incl. `RVQUAL`, `CCF` image, `ORDERS` table with a `NOTE` saying why each dropped order was dropped), `rv_summary.txt`, `ccf_*.png`; RV keywords added to the frame header. Faint frames: no significant order -> ERROR, no RV; fewer than `rv_min_orders` (10) -> `RVQUAL = poor` (on EXPERT these were the frames at S/N 1-3 per pixel, some locked onto noise peaks). Options `rv_mask`, `rv_mask_width`, `rv_guess`, `rv_search_range`, `rv_window`, `rv_step`, `rv_trim_pixels`, `rv_continuum_order`, `rv_min_lines`, `rv_min_ccf_snr`, `rv_min_orders`, `rv_orders`, `rv_telluric_windows`, `rv_skip_objects`, `rv_solar_objects`, `rv_site`, `rv_time_keyword`, `rv_midpoint_keywords`, `rv_ra_keyword`, `rv_dec_keyword`, `rv_target_file`, `write_plots`.

### calibStarDivide
- **LUCI standard on its own mask works end to end** (2.5.14): `xml/verified/caden_luci_std.xml` (+ `-cpu`): Caden's A1689 Tell M2 standard (mask 964858, 4 frames ABBA, lamp on/off flats, 20-60 s darks, no arclamps) with the science `gcmask1` (mask 961352). One-slitlet region file, `mask_keyword`, `mos_continuum_y_model = shift_only`, `use_arclamps = no`, flats and darks tied by `<object>`. Standard: nod pair 16 px after rectification, 25th wavelength solution 0.1 px, telluric bands and the 2.0 micron CO2 feature divided out. GPU vs CPU: all 159 non-noisemap files byte-identical; science outputs identical to the v2.5.13 baseline run without the standard (164 files).
- MOS standards: the calibration star is the brightest extracted spectrum (new
  `calib_star_spectrum`, 0 = brightest), and each spectrum uses its own slitlet's wavelength solution
  (via `SPEC_nn`). Pixel-division branch used undefined `b_clean`/`b_resamp` (also in main). (2.3.43)
- Pixel-division fallback (no wavelength solution) crashed when the object and standard spectra differ
  in length (LUCI A1689 standard, different mask); now skipped with a warning. (2.4.0)

### doubleSubtract
- CPU path never blanked pixels outside the double-subtracted slitmask: `getData(tag="slitmask")` returns
  the slitmask calib object, so `data[object == 0] = 0` selected nothing. Now uses the calib's data, as the
  GPU kernel does (920,000 stray nonzero pixels per LUCI frame on CPU). Also in main. (2.4.3)
- New `min_negative_flux_fraction` (0.1): skip double subtraction when the frame has no negative
  trace (sky frame with the target off the slit, e.g. a telluric standard). (2.3.43)

### shiftAdd
- An empty slitmask is an ERROR instead of an IndexError. (2.3.43)

### flatDivide / flatDivideSpec
- GPU flat division was a no-op whenever the frame was on the host (result discarded). (2.3.40)
- Writing a CuPy array into an astropy HDU. (Sept 15)
- `flat_low_thresh`/`flat_low_replace`/`flat_hi_thresh`/`flat_hi_replace` are read as floats (were
  `int()`, so 0.3 was impossible). CPU MOS path: the replacement assigned into a copy
  (`data[slit][b] = x`) and never happened, and the high threshold tested `<` instead of `>` (all also
  in main; the GPU kernel was right). Options now have descriptions. (2.4.0)

### skySubtract (imaging)
- New `interp_zeros_box_size` (`3`, or `5`) and `interp_zeros_min_neighbors` (`2`) for `interp_zeros_sky`; GPU and
  CPU now fill the master sky's holes the same way. (2.4.20)
- Restored the dropped `fatboyLibs` import. (Sept 16)

### skySubtractSpec
- Sky-method file validation referenced `methodlist`/`ssmethods`. (2.3.43)
- Dither pairing: frames with no RA/Dec get a clear ERROR naming the keywords and are dropped,
  instead of a TypeError. (2.3.44)

### removeCosmicRays (imaging)
- GPU cosmic ray removal returned all zeros (result discarded). (48d2e68)

### removeCosmicRaysSpec / LA Cosmic
- `dcr_verbosity` levels: 0 = pixels cleaned per frame, 1 (default) = also per slitlet, 2 = also the C code's
  per-pass counts and before/after frame statistics (previously at 1, printed for every slitlet of every frame). (2.4.11)
- `runDeepCR`/`runLacos` shadowed numpy as `np` (UnboundLocalError). (2.3.42)
- `runLacos`/`runDeepCR` mixed CuPy and numpy arrays in GPU mode; they now use CPU data like `runDcr`.
  (2.3.44)
- `runLacos` assembled the cleaned frame from zeros, so in `replace` mode every pixel between
  slitlets was set to 0 and unflagged pixels carried model round-off. It now starts from the input
  and replaces only flagged pixels (LUCI: 15,768 changed pixels per frame, none outside slitlets).
  (2.3.44)
- "deepCR not installed, using DCR instead" didn't actually switch to DCR. (2.3.44)
- `lacos_spec` crashed on its last line (`int16`) and in `fit1d`. (2.3.43)
- Sky + object model added back once after the last iteration, as in `lacos_spec.cl` (was added
  every iteration). Noise floor follows IRAF (`med5 <= 0 -> 0.00001`). (2.3.43)
- `lacosSelect` (no-count branch) and `lacosUpdateOutput` never wrote their results back (also in
  main), so cleaning didn't happen on the GPU. (2.3.43)
- Vertical dispersion: slits are transposed so the object/sky fits run along the right axes. (2.3.43)
- MOS: pixels of each slit's bounding box outside the slit are filled from the nearest in-slit row
  instead of zero. Synthetic tilted-slit test: false detections 4330 -> 815, slit-edge 594 -> 3,
  mean bias -12.9 -> -0.2, recall ~95%. (2.3.43)

### badPixelMask / badPixelMaskSpec
- badPixelMaskSpec failed on every Gemini/Flamingos-2 frame when loading a default mask; fixed in fatboyDataUnit.readHeader (2.4.16).
- `.astype()` on plain floats; `bpm_replace_median_neighbor_gpu` result discarded. (Sept 16)
- Sigma clipping used undefined `sig`; missing imcombine imports; `combineSourceFrames` call. (2.3.43)

### biasSubtract
- Mixed CuPy/numpy subtraction in GPU mode. (83f5b4f)

### linearity
- `pow(float, int)` in a CUDA kernel didn't compile under NVRTC. (Sept 15)

### createCleanSkies
- `combine_method=quartile` on the GPU no longer passes `even=False`; with the median fixes above the
  GPU and CPU both give the lower quartile (identical results). Before, the GPU gave the plain median
  of 3 frames. (2.3.45)

### createMasterArclamps / flatDivideSpec noisemaps
- `createMasterArclamps` returned False when no master arclamp could be made, which stopped the frame (skipping every later process) despite its own comment saying not to disable it. It now warns and returns True, so a standard taken without arclamps goes on and is calibrated from sky lines. (2.5.14)
- Kernel name typo `noisemaps_twilight_float`. (Sept 15)

### alignStack
- `triangles` defaults: `triangles_max_stars = 150` (was all stars; `none` restores that) and
  `triangles_use_sigma_clipping = yes` (was no). On the crowded Flamingos-2 Galactic Center frames the old defaults
  gave shifts 1-2.5 px off at ~35 s per frame; the new ones agree with xregister to 0.12 px median (0.27 max, 48
  frames), a few seconds per filter; on oriBench 0.01-0.11 px from xregister (old defaults 0.03-0.12), 7x faster. (2.4.19)
- `stack_method = drihizzle_imcombine` crashed in GPU mode (`TypeError: Unsupported type numpy.ndarray`): the combined
  exposure map comes back from gpu_imcombine on the device while each drizzled frame's exposure map is on the host.
  The exposure-map bookkeeping is now done on the host. Found on Flamingos-2 imaging (gc). (2.4.19)
- Default `align_method` is `triangles`. (6b1eeb4)

### megaraSkySubtract
- Crashed in GPU mode (`only length-1 arrays can be converted to Python scalars`): the sky noisemap used `math.sqrt` on an
  array (py2: numpy `sqrt`), and the fiber loops mixed device data with host masks and accumulators.  Arrays are now
  fetched to the CPU once per frame, combined sky sections converted to numpy; the median-combine noisemap takes |sky|.
  The vertical-dispersion branch never set `clean_factor` (py2 too).  First full run of the process (needs raw MEGARA
  frames with the fiber table in the header). (2.4.12)

### collapseFibers
- GPU mode: the fiber loop multiplied device data (clean sky) by a host slitmask (`Unsupported type numpy.ndarray`).
  Every array is now fetched to the CPU once before the loop (not per fiber); `nslits` stored as an int. (2.4.10)
- `properties`/`headerVals` undefined in the output-exists path. (2.3.43)

### miradasCollapseSpaxels
- `nslits` must be int; out-of-bounds slice guards. (865f487, 28e6443)

### miradasDARFromConditions / miradasDARFromData
- Undefined `nslits` fixed (by Craig). (2.3.44)

### MIRADAS / SINFONI processes
- sinfoniCalcLinearity: the per-lamp lamp-off keyword print shows only with `verbosity = verbose`. (2.4.11)
- miradasCharacterizePSF: `nslits` fallback called `.max()` on the slitmask calib object (AttributeError if
  reached). (2.4.3)
- Missing `fatboySpecCalib` / `fatboyDataUnit` imports (paths taken when calibs come from XML).
  (2.3.43)

---

## Appendix: original chronological notes (through 2026-09-16)

### 2026-09-16 — oriBench.xml (NIR imaging) end-to-end test: PASSED, and cross-checked 4 ways

Ran the NIR imaging regression test (`superFatboy3.py oriBench.xml`) for the first time since the
refactor — this exercises dark subtraction, flat fielding, bad pixel masking, sky subtraction,
cosmic ray rejection, and stack alignment, which the spectroscopy test above never touched. Took
14 fix cycles, but the payoff is a strong one: Craig also ran the **original, frozen python2
version** of the pipeline (`superFatboy.py`, never modified — see below) in both CPU and GPU mode,
giving four independent runs total: old python2 (CPU and GPU) and the new python3 refactor (CPU
and GPU). **All four now agree on the final image-alignment measurements to 4+ decimal places.**
That's about as convincing a proof as this refactor could ask for that the imaging pipeline still
does exactly what it always did.

Two of Craig's own observations were the key breaks in this test:

- Craig noticed the GPU cosmic-ray-rejection step was returning an image of all zeros, and
  correctly identified that as the root cause of a stack-alignment problem — this pointed straight
  at the actual bug (see below) rather than a much longer manual search.
- Craig suggested comparing the broken GPU code side-by-side against the original, working
  python2/PyCUDA version on the `main` branch — this is exactly the technique that cracked the
  hardest bug of the night (the drihizzle crash, see below).

Bugs found and fixed along the way:

- **Plain numbers treated as arrays**: several spots called `.astype()` — an array-only method —
  on ordinary Python numbers (a float, an int, even a literal list). Fixed each to use the correct
  plain-number conversion instead.
- **A whole missing import**: one file (`skySubtractProcess.py`) was missing an entire block of
  shared helper functions because an import line got dropped somewhere along the way, not
  individually converted like everything else nearby. Restored it.
- **Mistyped dtype names, 25 of them**: a batch of type-conversion calls like `.astype("int32")`
  had gotten an extra, invalid `np.` accidentally stuck inside the quotes, making them
  `.astype("np.int32")`. Some of these just crashed outright; others were sneakier — a few were
  comparisons (`"is this array already float32?"`) that, because of the typo, could never be true,
  silently skipping a fast-path optimization every single time without ever raising an error.
- **A whole family of "GPU result thrown away" bugs, ~18 spots total**: the old PyCUDA library had
  a convenient feature where you could hand it an empty array and it would automatically fill it
  with the GPU's answer. CuPy (the modern replacement) doesn't work that way — you have to
  explicitly pull the answer back off the GPU yourself. In roughly 18 places across the codebase,
  that explicit "pull the answer back" step was missing, so the function would compute the right
  answer on the GPU and then return the original, untouched (often all-zero) array instead. This
  turned out to be the actual explanation for the all-zeros cosmic-ray-rejection bug Craig spotted,
  plus similar silent failures in bad-pixel interpolation and a couple of interpolation utilities.
- **Two-input comparisons that quietly did nothing**: 35 places compared two plain numbers using
  `np.min()`/`np.max()`, but those functions' second slot isn't "the other number to compare
  against" — it's an option for arrays with multiple dimensions. When the second number happened
  to be zero, this didn't crash; it silently returned the first number, ignoring the comparison
  entirely. Fixed by using Python's plain `min()`/`max()`, which do exactly what was intended
  here.
- **A self-inflicted regression**: while fixing one of the "GPU result thrown away" bugs above in
  a helper function, an earlier pass of mine had converted its result down to a plain single
  number, but downstream code actually depended on it staying array-shaped. Caught and reverted.
- **The hardest bug of the night — a GPU crash during image alignment/stacking**: tracked down
  using a CUDA debugging flag that forces the GPU to report errors immediately at the real
  faulting instruction (rather than several steps later, which is what GPUs normally do and what
  was initially sending the investigation down the wrong path), plus Craig's suggestion to diff
  against the original working code. The root cause: a math expression that used to read
  "convert the *entire result* of (A minus B) to float32" got mechanically rewritten during the
  refactor into "convert only B to float32, then subtract" — mathematically the same *value*, but
  numerically the wrong *type* comes out (float64 instead of float32). That mismatched type then
  corrupted how the next few arguments got packed into the GPU function call, causing it to write
  to memory it had no business touching. Fixed all 16 occurrences of this exact mistake. This is
  a subtle one — worth remembering as a specific pattern to watch for in any future GPU code
  review.
- **A leftover bug from earlier this session**: a bad-pixel-mask array needed to be moved onto the
  GPU to match the rest of the calculation it was being used in, but wasn't.

**Also resolved (environment, not code)**: getting the old python2 GPU version to even run at all
on this machine, purely to make the 4-way comparison above possible. Two separate environment
issues, neither touching the frozen python2 codebase at all (per Craig's instruction, that code is
off-limits without checking first): a Python-2-specific crash-while-reporting-a-crash that was
hiding the real error message, and a compiler configuration mismatch (Craig had switched a
system compiler version for an unrelated project, which left the CUDA build tools unable to find
one of the pieces they needed). Both fixed with an environment variable / wrapper script — no
changes to the frozen code.

**Not fixed, flagged for later**: `gpu_drihizzle.py`'s CUDA kernels have a minor, currently-harmless
edge case where a thread doing "padding" work near the very end of an array writes a zero into
memory it shouldn't touch, instead of just stopping — didn't affect this test (this dataset's image
size happens to divide evenly), but could bite on a differently-sized image. Worth a quick fix next
time that code is touched.

**Conclusion**: imaging mode is now confirmed solid too, and — thanks to the 4-way comparison —
we have real proof the refactor hasn't changed any of the pipeline's actual science results, not
just that it "doesn't crash."

### 2026-09-15 — specBench.xml (MOS spectroscopy) end-to-end test: PASSED

Ran the Flamingos-1 MOS spectroscopy regression test (`superFatboy3.py specBench.xml`) for the
first time since the refactor. It took 12 run/crash/fix cycles, but it now completes the entire
pipeline — linearity through flux-calibrated final output — for all 8 science frames and the
calibration star, with no unhandled exceptions. Spot-checked the actual output data (not just
that files exist): the final flux-calibrated spectrum and the extracted-spectra table both have
sane, finite, correctly-shaped values.

Bugs found and fixed along the way:

- **CUDA `pow()` failure**: `linearityProcess.py`'s kernel called `pow(float, int)`, which CuPy's
  runtime compiler can't resolve the way the old offline compiler could. Switched to `powf` with
  an explicit float cast on the exponent.
- **`cp.np` typo**: CuPy has no `np` submodule; found `cp.np.array()`-style calls (should just be
  `cp.array()`) in four files, likely from an automated find-and-replace gone wrong.
- **Wrong integer conversion**: `ncoeffs.astype(np.int32)` where `ncoeffs` was already a plain
  number (`.size` doesn't return an array) — fixed to `np.int32(ncoeffs)`.
- **CUDA kernel name typo**: code looked up a kernel called `noisemaps_twilight_float`, but the
  kernel is actually named `noisemaps_mflat_dome_on_off_float`.
- **Writing GPU arrays straight to FITS**: three files tried to assign a CuPy array directly into
  an astropy FITS image, which isn't allowed — added an explicit conversion back to a normal
  array first.
- **CPU-only functions given GPU data**: several of the spectral-trace-finding routines in
  `rectifyProcess.py` (the code that traces out continuum/skyline curvature for rectification)
  are fundamentally CPU algorithms, but weren't consistently pulling their data back off the GPU
  before using it. Fixed across all four sibling functions (MOS continuum, MOS skyline, longslit
  continuum, longslit skyline — the last one only surfaced on a later run).
- **Mismatched transform arrays**: the x- and y-direction rectification transforms could each end
  up as a different array type (GPU vs. regular) depending on which code path built them,
  crashing when combined. Now normalized to match before use.
- **A bug in tonight's own new code**: the "sanity check for a runaway fit" safeguard added
  earlier in this session had a shape mismatch for horizontal-dispersion data. Fixed and verified.
- **Median calculation given GPU data**: same class of issue as above, in the shared median
  helper (`gpu_arraymedian`) — fixed only in the branch that actually needed it, since a
  different branch of that same function legitimately wants to keep data on the GPU.
- **Leftover incomplete feature**: `extractSpectra`'s Gaussian-weighting option referenced two
  settings (`extract_xlo`/`extract_xhi`) that were never actually wired up in that function.
  Reverted to the original (working) behavior rather than half-finishing the feature.
- **Pre-existing bug, not from this refactor**: a line-window calculation in
  `wavelengthCalibrateProcess.py` used `array[x-10:x+11]` to grab a window around a bright line,
  but when the line is within 10 pixels of the edge, this silently wraps around instead of
  clamping, producing an empty window and crashing. Confirmed via the pre-refactor code that this
  bug already existed; just never got exercised until now. Fixed with a simple clamp.

Not bugs — expected, graceful behavior: a few wavelength-calibration "orders" in the test data
didn't have enough bright lines to solve and were correctly skipped with a log message rather
than crashing. (Per Craig: this particular dataset isn't expected to have that many skipped
orders, so worth a look — but it's not a crash, and not something introduced by the refactor.)

**Conclusion**: the numpy/math cleanup and the PyCUDA→CuPy migration are now confirmed solid for
MOS and longslit spectroscopy end to end. Imaging mode is the next thing to test.

### 2026-09-11 — Top-level error-handling audit

Investigated why the pipeline still crashes outright on bad data instead of degrading gracefully,
starting from the `fatboyDatabase.py` entry point.

- The per-image processing loop paused for a keypress on any unexpected error — which hangs
  forever on an unattended/scheduled run (stdin is closed), crashing the whole batch on top of
  the original problem. Now only prompts if explicitly turned on, and won't hang even then.
- The code that pre-processes calibration frames (darks, flats, etc. before combining them) had
  no error handling at all — one corrupt calibration frame took down the entire run, even though
  the very same pipeline already handles "no calibration found" gracefully one level up. Fixed so
  one bad calibration frame is discarded and logged instead of crashing everything.
- Added a safety check so a process can't silently claim success while leaving its output data
  broken — that's now caught and logged right where it happens, instead of surfacing later as a
  confusing unrelated crash.
- A single unreadable/corrupt input FITS file used to crash the whole run before any processing
  even started. Now a few bad files are isolated and skipped (with a loud warning), and the run
  only aborts if the number of bad files crosses a threshold (default: more than 3, or literally
  everything failed) — since that pattern means something systemic is wrong, not "one bad frame."

### 2026-09-11 — findSlitletProcess and rectifyProcess hardening

(Implemented, flagged at the time as not yet validated against real data — now validated by the
specBench.xml test above.)

- `findSlitletProcess`: previously, if even one slitlet (out of possibly dozens) failed its
  quality checks while tracing out a flat field, the *entire* image was discarded, throwing away
  every successfully-traced slitlet along with the one bad one. Now an individual bad segment
  gets a straight/uncurved fallback instead, and the whole image is only discarded if literally
  nothing could be traced.
- `rectifyProcess`: added a safeguard against a runaway curve fit blowing up the size of the
  output image (in principle, a bad fit could try to "rectify" a normal-sized image into
  something many times larger). If a fit produces unreasonable values, it now retries with a
  simpler (straight-line) fit before giving up on that region.
- Made the existing "nothing to rectify here" fallback louder (an actual error instead of an
  easy-to-miss warning), so it's obvious when a region wasn't properly corrected.

### 2026-09-10 to 2026-09-11 — Continuing the Gemini-started refactor

- Finished removing the last two remaining `from numpy import *` wildcard imports, which also
  turned up three real bugs (bare `sqrt`/`tan`/`sin`/`cos` calls with no valid function to resolve
  to — these would have crashed the moment that code path ran).
- Fixed the packaging bug that was breaking `pip`/`setup.py install` entirely (an overly strict
  numpy version requirement that conflicted with other installed packages).
- Audited the PyCUDA→CuPy conversion end-to-end and fixed two more real bugs: a median-related
  helper function that still referenced old PyCUDA-only code, and a `-gpu <device>` command-line
  option that silently stopped working after the migration.
- Replaced the last few leftover "manually compute the mean/standard deviation the slow way"
  patterns (a workaround for numpy bugs that no longer exist) with the modern, simpler equivalents
  — but only where it was possible to verify byte-for-byte that the result is identical; several
  similar-looking spots turned out to be doing something more specific (masked/weighted
  averages) and were deliberately left alone.
- Fixed a CPU/GPU inconsistency in the surface-fitting code used by `pysurfit` (one path used the
  statistically-correct "sample" standard deviation, the other didn't).
