<p align="center"><img src="../images/superFATBOY.png" alt="superFATBOY" width="110"></p>

# Spectroscopy processes

*[Docs home](../README.md) · [Process guide](README.md) · [Imaging processes](imaging.md)*

These processes reduce longslit, multi-object (MOS) and slitlet-based IFU spectra. They are validated on FLAMINGOS-1 MOS,
OSIRIS longslit, KAST longslit and MIRADAS (see [instruments](../instruments.md)). Typical orders:

```
Longslit:  noisemap → biasSubtract → createMasterArclamps → cosmicRaysSpec → flatDivideSpec → skySubtractSpec
             → rectify → shiftAdd → wavelengthCalibrate → extractSpectra → calibStarDivide

Echelle RVs: ... → rectify → wavelengthCalibrate → extractSpectra → radialVelocity

MOS:       linearity → noisemap → darkSubtract → createCleanSkies → createMasterArclamps → findSlitlets
             → cosmicRaysSpec → flatDivideSpec → badPixelMaskSpec → skySubtractSpec → rectify → doubleSubtract
             → shiftAdd → wavelengthCalibrate → extractSpectra → calibStarDivide
```

[`linearity`](imaging.md#linearity), [`darkSubtract`](imaging.md#darksubtract) and [`biasSubtract`](imaging.md#biassubtract)
are shared with imaging. All of the processes on this page need two pieces of information on the frames, which you supply as
[`<property>` tags](../xml-guide.md#children-of-object-and-calib) in `<queries>`: `specmode` (`longslit`, `ifu`, or anything else
meaning MOS) and `dispersion` (`horizontal`, the default, or `vertical`).

## Terms used below

- **Slitlet**: a slit in a MOS mask, a slicer slice-group in an IFU, or (for longslit) the whole slit. A **slitmask** is a 2-d image the size of the detector in which every
  pixel inside slitlet *n* has the value *n* and everything else is 0. Many processes use it to work on one slitlet at a time.
- **Clean sky**: a median of all the dark-subtracted frames of a dataset. The object continua median away and the sky lines remain, so it is an excellent image for finding sky lines.
- **Rectified**: geometrically resampled so that continua run exactly along rows and sky or arc lines run exactly along columns (or the reverse, for vertical dispersion).
- **Noisemap**: a per-pixel uncertainty image created once by `noisemap` and then carried through every later step (added in quadrature when frames are subtracted, resampled when frames are rectified, and so on).

- [noisemap](#noisemap)
- [createCleanSkies](#createcleanskies)
- [createMasterArclamps](#createmasterarclamps)
- [findSlitlets](#findslitlets)
- [cosmicRaysSpec](#cosmicraysspec)
- [flatDivideSpec](#flatdividespec)
- [badPixelMaskSpec](#badpixelmaskspec)
- [skySubtractSpec](#skysubtractspec)
- [rectify](#rectify)
- [doubleSubtract](#doublesubtract)
- [shiftAdd](#shiftadd)
- [slitletAlign](#slitletalign)
- [wavelengthCalibrate](#wavelengthcalibrate)
- [resample](#resample)
- [extractSpectra](#extractspectra)
- [radialVelocity](#radialvelocity)
- [calibStarDivide](#calibstardivide)

---

## noisemap

Creates a noise image from the (linearized) data: `noise = sqrt(counts / gain)`. From then on the noisemap is propagated through every process, so the final spectra carry proper
uncertainties. After `noisemap`, every later process gains a `write_noisemaps` option to save its noisemap alongside its output.

The gain is read from the header (`gain_keyword`); if it is missing the gain defaults to 1 with a warning, and the absolute noise values will be wrong. It has no options of its own.

## createCleanSkies

Median-combines the dark-subtracted frames of each dataset into a "clean sky", the image later used to find sky lines for rectification and wavelength calibration. Combining many
frames suppresses the target and improves signal-to-noise, so skylines are found even in short exposures. It is cleaner than using a single, flat-fielded frame because flat-fielding adds noise.

| Option | Default | Meaning |
|---|---|---|
| `combine_method` | `median` | `median`, `quartile` or `min`. `quartile` rejects the brightest half of the frames at each pixel and takes the median of the rest (the lower quartile), which suppresses continua that land on a pixel in some frames; `min` takes the faintest frame and helps when a bright continuum is present in every frame (MIRADAS uses it). GPU and CPU give identical results (since 2.3.45). |
| `max_frames_to_combine` | `10` | Combine at most this many frames |
| `default_master_clean_sky` | `None` | Use this file instead |

Output: `cleanSkies/` with `write_calib_output`. The rectify and wavelengthCalibrate steps use it unless you set `use_arclamps = yes`.

## createMasterArclamps

Combines arclamp frames (`<calib type="arclamp">`) into a master arclamp, used by `rectify` and `wavelengthCalibrate` when `use_arclamps = yes`. This is the usual choice when
your sky has few lines (short exposures, or optical data, where the sky is not line-rich) or the target has a bright continuum.

| Option | Default | Meaning |
|---|---|---|
| `lamp_method` | `lamp_on` | `lamp_on`, or `lamp_on-off` (subtract a lamp-off frame to remove the background). For `lamp_on-off`, mark the frames with `<property name="lamp_type" value="lamp_on"/>` or `lamp_off`. |
| `lamp_off_files`, `lamp_off_header_value` | `off`, `OFF` | Alternative ways to identify lamp-off frames: a filename fragment, an ASCII file, or a FITS keyword and value |
| `default_master_arclamp` | `None` | Use this master arclamp file (or list). Selected by filter and grating. |

Output: `masterArclamps/` with `write_calib_output`.

A frame for which no master arclamp can be made (for instance a standard taken without arclamps) gets a warning and goes on through the chain; it can still be calibrated from its sky lines (`use_arclamps = no`).
Before v2.5.14 such a frame silently stopped here.

## findSlitlets

Finds every slitlet (or fibre) on the detector, traces the top and bottom edge of each across the detector, and builds the **slitmask**.
It uses the master flat, and if none exists yet it asks `flatDivideSpec` to build one. The slitmask is used by nearly everything after it.

How it works: it takes a 1-d cut across the flat in the cross-dispersion direction, finds the slitlets in it (they appear as plateaus
separated by gaps), then steps along the dispersion direction, finding each edge at each step and fitting a smooth curve through
the points. With `trace_slitlets_individually = yes`, each slitlet has its own fit (needed when the curvature varies between slitlets, as in echelle and MIRADAS data); otherwise one group
fit is used for all.

**Where slitlets come from:** automatically (set `slitlet_autodetect_x` to a column where the flat is well illuminated, and `slitlet_autodetect_nslits` to the number you
expect as a check) or from a region file given with `region_file` (DS9 `.reg`, `.xml` or `.txt`).

Auto-detection normally uses the flat. If closely packed slitlets merge together because the flat barely dips between them, set
`slitlet_autodetect_source` to `both`. It then uses the master arclamp: rows of one slitlet all share the same arc line pattern, so
the boundary between two slitlets shows up clearly, as long as they are offset in wavelength. The master arclamp is found or created on
the fly (`createMasterArclamps` must be in the XML).

**Invalid slitlets.** Illuminated regions that are not real slitlets, such as the mask ID strip at the top of LUCI masks, are flagged.
Their flat is rough from row to row and their arc rows don't share one spectrum. Auto-detected ones are dropped with an `ERROR` in the log.
Ones listed in a region file are kept, but a `WARNING` is logged.

| Option | Default | Meaning |
|---|---|---|
| `slitlet_autodetect_source` | `flat` | `flat`, `arclamp`, or `both`. `both` takes slitlets and packed boundaries from the arclamp and refines outer edges with the flat; `arclamp` alone has slightly wide outer edges. Correlates over the whole dispersion range, so is a poor fit for strongly curved data such as MIRADAS. If `slitlet_autodetect_nslits` is set and the arclamp gives the wrong count while the flat gives the right one, it falls back to the flat with an `ERROR` in the log. |
| `slitlet_autodetect_arc_min_corr` | `0.9` | Minimum correlation between adjacent arclamp rows for them to be in the same slitlet |
| `slitlet_validity_max_flat_roughness` | `0.045` | Flag a slitlet whose flat varies from row to row by more than this fraction of its flux (0 = off). Real slitlets on LUCI and MIRADAS score 0.001 to 0.024; the LUCI mask ID scores 0.09. |
| `slitlet_validity_min_arc_corr` | `0.9` | With an arclamp in use, flag a slitlet whose arc rows correlate less than this on average (0 = off) |

| Option | Default | Meaning |
|---|---|---|
| `slitlet_autodetect_x` | `1024` | Column (along dispersion) at which to take the 1-d cut that finds slitlets |
| `slitlet_autodetect_nslits` | `0` | How many slitlets you expect; superFATBOY reports an error if it finds a different number (0 = no check) |
| `region_file` | `None` | Use slitlet positions from a file instead of autodetecting |
| `fit_order` | `2` | Polynomial order for each edge. 2 for individual tracing is typical, 3 for group mode; MIRADAS uses 3 to 4. |
| `trace_slitlets_individually` | `yes` | One fit per slitlet (`yes`) or one shared fit (`no`) |
| `n_segments` | `1` | Fit piecewise functions; 2 for MIRADAS, whose detector is two chips |
| `padding` | `0` | Widen each slitlet by up to this many pixels on each side, into the empty rows between slitlets (MIRADAS: 2). A gap narrower than 2×padding is split between its two neighbors, so slitlets never overlap and packed slitlets are left with no zeros between them. Applies to every tracing method. Useful when the science frames are shifted from the flats (flexure) or a half-maximum edge clips the slit's wings: on LUCI the science slits sit ~1.3 px below the flat's, so unpadded auto-detected edges cut the negative image of a nodded object off the bottom of the slit. |
| `boundary` | `10` | Don't trace within this many pixels of a segment's edge (MIRADAS: 100) |
| `min_coverage_fraction` | `30` | A traced edge must cover at least this percentage of the slitlet to be used |
| `max_residual_error` | `2.0` | Reject a fit whose residual scatter is bigger than this |
| `order_shape_fallback` | `straight` | What an edge gets when its trace fails (too few points, low coverage, `max_residual_error`): `straight` = a straight line. `neighbors` = the median shape of its nearest traced edges (2 on each side); an edge whose shape differs from that median by more than `order_shape_max_deviation` (also an edge that passed the other checks but wandered onto the next order) is replaced the same way. Use `neighbors` for echelle and fiber orders, whose curvature changes smoothly from order to order (EXPERT): a straight edge on a strongly curved order makes a slitlet that cuts across its neighbors. |
| `order_shape_max_deviation` | `3.0` | `order_shape_fallback = neighbors`: largest difference in pixels (95th percentile along the dispersion) between an edge and its neighbors' median shape |
| `slitlet_autodetect_method` | `steps` | How slitlets are found in the autodetect cut. `steps` = flux steps against one background level for the whole cut. `order_peaks` = for echelle or fiber orders: a median of `order_peak_nrows` rows smoothed by `order_peak_smoothing`, so each order is one peak; peaks found by prominence (`order_peak_min_sigma` × the cut's pixel noise, `order_peak_min_separation` apart); each order's edges where the smoothed cut falls to `order_edge_fraction` of its peak above the valley floor on that side. |
| `autodetect_use_threshold` | `no` | For data with tiny gaps between slitlets: zero the autodetect cut below `threshold_value` and take the nonzero runs as slitlets (before the other autodetect methods). |
| `threshold_value` | `0.01` | Threshold for `autodetect_use_threshold`: a fraction of the cut's maximum if `threshold_is_pct = yes`, else an absolute level. |
| `threshold_is_pct` | `yes` | Is `threshold_value` a fraction of the maximum or an absolute level. |
| `trace_order_centers` | `no` | `yes` = trace each order's center instead of its two edges (see below). Takes precedence over `trace_slitlets_individually`. Use with `slitlet_autodetect_method = order_peaks`. |
| `order_peak_nrows` | `21` | Rows medianed into each cut (`order_peaks`, `trace_order_centers`) |
| `order_peak_smoothing` | `3.0` | Gaussian sigma in pixels that blends an order's fibers into one peak; about 0.6 × fiber pitch × (fibers per order − 1) |
| `order_peak_min_sigma` | `4.0` | Minimum peak prominence, in units of the unsmoothed cut's pixel noise |
| `order_peak_min_separation` | `12` | Minimum distance in pixels between order peaks |
| `order_edge_fraction` | `0.1` | Edge level as a fraction of the peak above the local valley floor; 0.1 keeps essentially all the flux, 0.5 is half maximum |
| `order_trace_step` | `8` | `trace_order_centers`: pixels between trace points along the dispersion |
| `order_trace_window` | `6` | `trace_order_centers`: half-width of the window searched around the predicted center |
| `order_trace_min_sigma` | `2.3` | `trace_order_centers`: minimum peak height above its local floor, in units of the unsmoothed cut's pixel noise (smoothing lowers the noise ~3×, so 2.3 is about a 7σ detection) |
| `order_trace_extend` | `neighbors` | `trace_order_centers`: past the range an order was traced over, continue it with the linear trend of its two inner neighbors' shapes (`neighbors`), or extrapolate its own polynomial (`polynomial`, which was up to 5 px off at the EXPERT chip ends) |
| `order_extrapolate` | `no` | `trace_order_centers`: `yes` = add orders past both ends that are too faint for the 1-d cut (see below) |
| `order_extrapolate_frame` | none | FITS file(s), comma separated and summed, to confirm extrapolated orders on instead of the master flat (e.g. twilight/solar frames; raw frames are fine) |
| `order_extrapolate_nfit`, `order_extrapolate_degree` | `30`, `2` | Orders nearest the end, and the polynomial degree in order number, that predict the next order |
| `order_extrapolate_min_sigma` | `10` | Minimum peak of the mean profile along the predicted trace, in units of its statistical noise |
| `order_extrapolate_min_coverage` | `0.5` | Minimum fraction of the dispersion length over which a predicted order is fully on the chip (it must also be on the chip at `slitlet_autodetect_x`) |
| `slitlet_max_width` | `0` | Maximum slitlet/order width in px (0 = no limit). Autodetected slitlets wider than this are split at the minima between their peaks, or trimmed around a single peak; traced order edges are trimmed equally on both sides |

**Tracing echelle and fiber orders by their centers** (`trace_order_centers = yes`, v2.5.8). For orders made of several blended fibers, or any
order whose edges are soft, the center is far better defined than the edges. Each order is followed from its autodetected (or region-file)
center along the dispersion direction every `order_trace_step` pixels. At each step the cut is smoothed so the order is one peak, the peak is
found within `order_trace_window` of the position predicted from the last few points, and refined with a parabola. The points are fitted with
`fit_order` and 3σ clipping. The edges sit at a constant offset from the center: the order's median `order_edge_fraction` half-widths along
its length. An order with too few points takes the median shape of its 2 + 2 nearest traced neighbors; neighboring orders never overlap.
The QA image marks the accepted points, and `stats_<flat>.txt` lists every point with its peak height and noise.

Why it was added: on EXPERT, scattered light between orders sits above the single background level of the default autodetect, so neighboring
orders joined into one run and were split in the wrong place (slitlets 10-43 px wide around 18-27 px orders, with up to 11 px of empty background on
a side); the edge tracer then started in empty background. A standalone comparison on the 14 s flat (125 rows, 9,177 order crossings) gave
edge errors (95th percentile) of 5.7 px for the default and 2.3 px for the center trace, 0.07 px center scatter, and widths changing smoothly from
27 px (blue) to 18 px (red). Frank's per-order tracer reached 94% of the orders with a fixed 12 px aperture, and could not trace the 4 fibers
separately (5 px pitch). The MEGARA peak-local-max rule never saw one peak per order on any row. In the pipeline: 78 of 78 orders traced
(`order_peak_min_sigma = 3` reaches the faintest end orders), 75 excellent and 3 good, GPU and CPU byte-identical.

**Finding orders the flat barely lights** (`order_extrapolate = yes`, v2.5.9). A tungsten flat can be too faint in the blue for any 1-d cut to show
the orders (EXPERT: 78 orders found, 94 on the chip; the bluest are 1.5-3.5σ in a 21-row cut). Integrating along the order gains ~15×, but the
orders are curved, so the trace has to be predicted. Past each end the next order's center is predicted at every dispersion position from a
polynomial (`order_extrapolate_degree`) in order number through the nearest `order_extrapolate_nfit` centers. The mean cross-dispersion profile
along the whole predicted trace must peak within `order_trace_window` of it at `order_extrapolate_min_sigma` or more, with a profile shaped like
its neighbor's (correlation 0.8). The order's shape is then refined from the centroids of its profile in 32 (or 16, 8) blocks along the
dispersion, fit with `fit_order`; outside the measured blocks it follows its neighbors' trend. It is added, and the next one is predicted, until
one fails, is too faint to measure, or leaves the chip. Added orders take their neighbors' widths. With `order_extrapolate_frame` the orders are
confirmed on other frames (EXPERT: the two solar exposures, which light all 94 orders) while the slitmask still belongs to the flat; such orders
have little flat signal, so use `flat_min_order_snr` in flatDivideSpec. Measured on EXPERT: a quadratic through 30 orders kept the 15 added blue
orders' traces within 0.1-0.5 px (block rms on the solar frames) and the 280 s flat's traces within 0.9 px of the solar ones; a quartic, or fewer
orders, amplifies small differences between the traces into ripples of several px that grow with each added order. The centroid (above half
of the peak) is used because wide blue fiber orders have flat tops where the maximum jumps between fibers.

**Faint order ends** (`order_trace_extend`, v2.5.9). An end order traced over only part of the dispersion (EXPERT order 1: rows 1152-3176) used
to extrapolate its 4th-order fit, 3-5 px off at the chip ends against the solar frames; the neighbors' trend is within 1 px for every order.

**Choosing `order_edge_fraction` for a plain sum.** The normalized flat keeps the fibers' cross-order profile, so an order's wings have flat
values near 0.1 and flat division multiplies their noise ~10×. With `extract_method = full` (an unweighted sum) wide apertures then hurt: on
EXPERT, 10% edges (24 px) halved the S/N of the summed spectra compared with 40% edges (~16 px, about the FWHM). 40% gave 1.17× (solar) and
1.31× (HD10476) the S/N of the v2.5.6 edge-traced apertures, up to 5× where those edges had drifted, and no order worse, for 2.5-11% less flux.
The EXPERT template uses 0.4. Extracting the flat with the same aperture and dividing in 1-d, or optimal extraction, would keep the wings
without the noise; neither is in superFATBOY yet.
| `slitlet_trace_boxsize` | `21` | Width of the cut used for tracing in individual mode (MIRADAS: 51) |
| `edge_extend_to_chip` | `no` | If one edge runs off the chip, extend the other rather than clipping it |
| `write_plots` | `no` | Save QA plots as PNG |

**Closely-packed slitlets.** Where adjacent slitlets are separated by a genuine gap, the default edge detector (cross-correlation) works well. When they sit right
next to each other and the boundary is only a shallow dip, it can find nothing for that edge. The default `auto` handles this:

| Option | Default | Meaning |
|---|---|---|
| `edge_detection_method` | `auto` | `cross_correlation`, `local_minimum`, or `auto`. `auto` tries cross-correlation first for each edge and only falls back to the local-minimum finder for an edge where cross-correlation finds no points at all, so it gives exactly the same result as `cross_correlation` on any edge that method can trace. `local_minimum` on its own regresses on genuine step edges. |
| `narrow_gaps_between_slitlets` | `no` | With `yes`, a point on an edge where both sides of the cut are lit (a packed boundary) is measured with the local-minimum finder instead of being rejected. Unlike `auto`, this switches point by point, so it also handles an edge that is a clean step along part of the slit and packed along the rest. |
| `slitlet_autodetect_min_trough_depth` | `0.3` | When splitting packed slitlets during auto-detection: minimum depth of the trough between two slitlets, as a fraction of the fainter slitlet's height. Lower (for example 0.1) for very shallow boundaries. |
| `local_min_depth_threshold` | `0.05` | For `local_minimum`: minimum dip depth to accept a point |
| `local_min_search_radius` | `3` | For `local_minimum`: once the trace has a point, only look for the minimum within this many pixels of the predicted position, and reject the point if there is no dip there. This stops the trace wandering onto a fainter neighbouring slitlet where a packed boundary turns into a plain step. |
| `fit_function` | `polynomial` | `polynomial` or `spline`. At the low fit orders normally used here the two are numerically identical; `spline` helps only when you raise the order. |
| `spline_smoothing` | `-1` | Smoothing for `spline` (`-1` = scipy's default, `0` = interpolate exactly) |

**Flexure.** If the instrument flexed between the flats and the science frames, the slitmask and flat no longer line up with the data. On LUCI the science slits sit 1.1-1.3 px below the flat's, a rigid shift of both edges, because the flats and arcs were taken at the end of the night at a rotator angle 14 degrees from the science. A misaligned flat amplifies the slit-edge rows 3-4x in the flat-divided frame (the edge rows of the data get divided by the dim edge of the flat). `flexure_correction` measures and removes this per object:

| Option | Default | Meaning |
|---|---|---|
| `flexure_correction` | `none` | `none`, `shift` (one shift per object; `linear` is accepted as a synonym) or `gradient` (shift varying linearly along the cross-dispersion direction). The shift between the master flat and the object's frames is measured by cross-correlating the slitlet edges (sky-lit in the science frames) slit by slit at 9 columns, with outliers (edges distorted by a bright object) clipped. The object then gets its own slitmask, moved to its frames, and its own master flat with the slit illumination moved (smooth along the dispersion direction) and the pixel response left in place. A slitmask that already matches the object, for example one from a region file drawn on the science data, is not moved; only the flat is. The measurements are written to `findSlitlets/flexure_<object>.txt`. |
| `flexure_max_shift` | `5` | Largest shift in pixels searched for |

On LUCI, `shift` brought the edge-row noise in the flat-divided frame from 3.7x to 1.2x the in-slit noise, raised the S/N of the bright objects (85 to 98 for the brightest), and removed a spurious sky-residual pedestal that had inflated the fluxes of faint objects. `gradient` gave the same result to 1-2%.

**Fibres.** For fibre-fed data such as MEGARA, `autodetect_peak_local_max`, `trace_peak_local_max` and `fiber_width` switch to a peak-finding approach.

**Robustness.** If one slitlet cannot be traced (a fit failure or poor coverage), it is given a straight edge and the rest of the frame is kept; the whole image is only discarded if every slitlet
failed. With `write_calib_output = yes`, a `stats_<flat>.txt` file in `findSlitlets/` lists every traced point and why it was kept or rejected, and `qa_*` images show the result.

Output: `findSlitlets/slitmask_*.fits` (with `write_calib_output`) and region files. The slitmask is also stored as a calibration for later processes.

## cosmicRaysSpec

Removes cosmic rays from spectroscopic frames. For MOS and IFU data, the algorithms are run slitlet by slitlet (skylines are at different positions in different slitlets)
unless you set `mos_use_whole_chip = yes`.

| `cosmic_ray_algorithm` | How it works |
|---|---|
| `dcr` *(default)* | Histograms of small postage-stamp sub-images (the DCR algorithm of Wojtek Pych, wrapped from C) |
| `lacos` | L.A. Cosmic (van Dokkum): Laplacian edge detection, translated to Python from the IRAF original |
| `deepcr` | A deep neural network; needs `deepCR`. The default models were trained on HST imaging, so check the results on your data. |

| Option | Default | Meaning |
|---|---|---|
| `cosmic_ray_method` | `mask` | `mask` (flag the pixels; masked pixels are excluded later) or `replace` (fill in an estimate) |
| `dcr_disp_axis` | `1` | `0` no dispersion, `1` horizontal (X), `2` vertical (Y). **Set to 2 for vertically dispersed data** (MIRADAS, KAST red). |
| `dcr_threshold` | `4.0` | Detection threshold in standard deviations |
| `dcr_npass` | `5` | Maximum number of cleaning passes |
| `dcr_xradius`, `dcr_yradius` | `9`, `9` | Half-size of the statistics box |
| `dcr_grow_radius` | `1` | Grow each detected cosmic ray by this many pixels |
| `lacos_cosmic_ray_sigma` | `10` | L.A. Cosmic detection threshold |
| `lacos_cosmic_ray_passes` | `1` | Number of passes |
| `lacos_xorder`, `lacos_yorder` | `-1` | Fit orders (`-1` = smooth rather than fit and subtract) |
| `remove_stray_light` | `no` | Also remove round stray-light artifacts (KAST red); needs `sep` |
| `mos_use_whole_chip` | `no` | Run the algorithm on the whole chip instead of slitlet by slitlet |

For each algorithm there are several more tuning options (`deepcr_*`, `stray_light_*`, `dcr_lower_radius`, ...); see the [reference](../options-reference.md#cosmicraysspec).

**L.A. Cosmic notes.** It follows `lacos_spec.cl`: object spectra are fitted along the dispersion direction and sky lines along the slit, then
removed before the Laplacian search, and added back once at the end. For vertically dispersed data each slitlet is transposed first, so the fits
always run along the right axes. In MOS mode each slitlet is processed in its bounding box; pixels of the box outside the slitlet are filled
with the nearest in-slit value rather than zero, so slitlet edges are not mistaken for cosmic rays.
The noisemap is left untouched by cosmic ray removal, so it can be used to find where rays were.

## flatDivideSpec

Builds a master flat, **normalizes it slitlet by slitlet** (so every slitlet has unit median even though some are brighter than others), and divides the science frames by it. It uses
the slitmask from `findSlitlets`, building it on demand if the slitmask does not exist yet.

Sky lines are found in the *clean sky* (or master arclamp), which is built from frames that have not been flat-fielded, so the extra noise flat-fielding adds near the detector edges never
reaches the line-finding steps.

| Option | Default | Meaning |
|---|---|---|
| `flat_method` | `dome_on` | `dome_on`, or `dome_on-off` with `flat_type` properties on the flats |
| `normalize_flat` | `yes` | Normalize within each slitlet |
| `flat_selection` | `all` | `all` flats for the filter/grating, or `object_keyword` to use only flats with a matching object name |
| `flat_min_order_snr` | `0` | MOS/IFU/echelle: a slitlet or order whose normalized flat has a per-pixel S/N below this (from differences along the dispersion, where a flat is smooth) gets a flat of 1 and a warning, instead of being divided by noise (0 = off). EXPERT uses 5: its 14 s tungsten flat has S/N 0.9-3 per pixel in the bluest orders and 2-3.5 in the reddest. |
| `flat_low_thresh`, `flat_low_replace`, `flat_hi_thresh`, `flat_hi_replace` | `0`, `1`, `0`, `1` | After normalizing, replace pixels below or above the threshold with the replacement value (0 = off). Values may be fractional (e.g. `flat_low_thresh` = 0.3 stops dim slit-edge rows, where the normalized flat is ~0.1, from being amplified ~10x). On LUCI with `padding` = 3 this raised S/N but lowered extracted fluxes 10-20%, since the wing rows are then not flat-corrected; off by default. |
| `prompt_for_missing_flat` | `yes` | If there is no matching flat, ask for a file. **Set to `no` for unattended runs**, or comment the process out entirely if you have no flats. |
| `default_master_flat` | `None` | Use this master flat |

## badPixelMaskSpec

Builds and applies a bad pixel mask for spectroscopic data. The options for building the mask are the same as for
[`badPixelMask`](imaging.md#badpixelmask) (from the flat by threshold, from a source file by threshold or sigma, from `<calib type="bad_pixel_mask">`, or named in `default_bad_pixel_mask`). Unlike
imaging, spectroscopy can **interpolate** over bad pixels, since there is typically only one exposure per slit position.

| Option | Default | Meaning |
|---|---|---|
| `behavior` | `mask` | `mask` (just flag; use when you will shift and add several frames) or `interpolate` (fill in; use when reducing a single A-B pair) |
| `interpolation_algorithm` | `median_neighbor` | `median_neighbor`, `linear_1d_x`, `linear_1d_y`, `linear_2d`, `linear_spline`, `cubic_spline`, `quintic_spline`, `weighted`, `biharmonic_2d` |
| `interpolation_iterations` | `1` | Maximum iterations for algorithms that iterate |
| `interpolation_arg` | `None` | Extra argument specific to the algorithm |
| `use_individual_slitlets` | `yes` | Normalize each slitlet individually when building the mask from the flat |
| `normalize_source` | `yes` | Normalize the source before applying `clipping_high` and `clipping_low` |

## skySubtractSpec

Subtracts the sky. The right `sky_method` depends on how you observed. Spectroscopic sky subtraction normally pairs frames (A-B) so that the sky lines and
detector background cancel, which also gives you a negative spectrum to be combined later by [`doubleSubtract`](#doublesubtract).

| `sky_method` | Observing pattern | What happens |
|---|---|---|
| `dither` *(default)* | Any on-source dither pattern (A-B, A-B-C, ABBA, AABB, ...) | Each frame is paired with the next frame (in time order) at a *different* position (at least `sky_dithering_range` arcsec away in RA or Dec) and subtracted. You end up with half as many frames, each with one positive and one negative spectrum. |
| `ifu_onsource_dither` | On-source dither, IFU data | As `dither`, but each pair yields *both* A-B and B-A and neither is double-subtracted, so you keep both observations |
| `step` | Stepping along the slit (every frame at a new position) | Even number of frames: pairs 1-2, 3-4, ... (double subtracted later). Odd number: 1-2, 2-3, ..., n-1 (same count as inputs, not double subtracted). |
| `offsource_dither` | Sky frames observed off-source (ABBA or ABAB with B = sky) | Each object frame is paired with the off-source sky nearest in time, without reusing a sky frame. Add the skies as `<calib type="sky">`. |
| `offsource_multi_dither` | Several short exposures at each position (AAAABBBB...) | Each group of short on-source frames is median combined, as is each group of short sky frames, then combined A minus combined B |
| `median` | Many frames of one target | The median of the other frames of the same target, scaled, is subtracted. Frame count is preserved. |
| `median_boxcar` | Longslit | A running median along the slit is used as the sky |

| Option | Default | Meaning |
|---|---|---|
| `sky_dithering_range` | `2` | Minimum separation, in arcsec, for two frames to count as different dither positions |
| `ignore_odd_frames` | `yes` | With an odd number of frames, discard the extra frame (`yes`) or subtract it from a frame used twice (`no`) |
| `double_subtract_odd_frames` | `no` | Whether a re-used odd frame is double subtracted (recommended: `no`) |
| `onsource_sorting_key` | `full` | How to order frames in time: `full` (string sort of the identifier), `index` (numeric sort of the index, correct when indices are not zero-padded), or a FITS keyword such as `MJD` (needed if the index resets, for example at midnight UTC) |
| `sky_offsource_method` | `auto` | `auto` assumes the first frame is on-source and takes any frame more than `sky_offsource_range` arcsec away as a sky; or give a 6-column ASCII file: `object_prefix start stop sky_prefix start stop` |
| `sky_offsource_range` | `240` | Offset in arcsec, for `auto` |
| `offsource_multi_dither_ncombine` | `0` | Short frames per position (0 = detect automatically) |
| `remove_residuals`, `residual_removal_method` | `no`, `median_boxcar` | Try to remove sky-subtraction residuals afterwards (`median_boxcar` or `response_curve`) |
| `default_master_sky` | `None` | Use this master sky |

The dither methods pair frames by their RA/Dec offsets, so every frame needs a position: the header keywords listed in `ra_keyword` /
`dec_keyword` (by default `RAOFFSET`/`RA`/`TELRA` and `DECOFFSE`/`DEC`/`TELDEC`). A frame with none of them is discarded with an `ERROR` naming the
keywords; set the right keywords for your instrument (for example in its template).

Per-object override: put `<property name="sky_method" value="step"/>` on an `<object>` or `<calib>` (used in the FLAMINGOS-1 MOS template, which
reduces a standard star taken with a stepped pattern alongside dithered science frames).

## rectify

Straightens the curved continua and sky/arc lines so that, in the rectified image, continua lie exactly along rows and lines exactly along columns (for horizontal
dispersion). It fits two functions per slitlet (or per segment): `x_out = f(x_in, y_in)`, constant along each continuum, and `y_out = g(x_in, y_in)`,
constant along each emission line. It then applies them to the image with a drizzle kernel.

<p align="center"><img src="../images/cont_rect_trace.png" alt="Continuum tracing QA" width="600"><br>
<em>QA image from tracing continua (MIRADAS): a box is drawn at every point that was successfully traced and used in the fit.</em></p>

- **Continua** are traced from the science frames (or from special frames you point to with `longslit_continua_frames` and `mos_continua_frames`) or taken from a distortion map.
  For MOS data with no bright continua the curvature is often constant for a given instrument setup, in which case you can provide a precomputed map with `xtrans_rect_file`.
  Frames given with `mos_continua_frames` are traced once per run and the transformation reused for the other objects with the same slitmask (`mos_continua_frames_reuse`, v2.5.11).
- **Sky or arc lines** are traced from the clean sky (`use_arclamps = no`) or the master arclamp (`use_arclamps = yes`). A precomputed map can be given with `ytrans_rect_file`.
- Everything is carried through to the noisemap and the slitmask, so later processes see rectified versions of both.

How the work is divided depends on `mos_mode` (MOS and IFU data):

| `mos_mode` | What is fitted |
|---|---|
| `use_slitpos` *(default)* | One 3-d function `f(x, y, x_slit)` shared by every slitlet, using each slitlet's position as the third variable. Needs a good continuum in many slitlets. |
| `independent_slitlets` | Each slitlet (and segment) gets its own fit. **Required for MIRADAS.** |
| `whole_chip` | One 2-d function fitted to the whole chip |

| Option | Default | Meaning |
|---|---|---|
| `mos_mode` | `use_slitpos` | See above (MOS and IFU only) |
| `fit_order` | `2` | Polynomial order for continua in longslit data |
| `mos_fit_order` | `2` | Polynomial order for continua in MOS data (MIRADAS: 3 to 4) |
| `sky_fit_order` | `4` | Order for longslit sky-line fit |
| `mos_sky_fit_order` | `2` | Order for MOS sky-line fit, per slitlet (MIRADAS: 3 to 4) |
| `use_arclamps` | `no` | Trace lines in the master arclamp instead of the clean sky |
| `n_segments` | `1` | Number of piecewise functions (2 for MIRADAS) |
| `continuum_find_xlo`, `continuum_find_xhi` | full chip | Range of columns summed to find continua. Narrow it for highly curved orders (MIRADAS: 1700 to 1900). |
| `continuum_trace_xinit` | middle of chip | Column at which to start tracing (MIRADAS: 1800) |
| `max_continua_per_slit` | `1` | Trace up to this many continua per slitlet (MIRADAS: 3) |
| `min_threshold` | `5` | Minimum significance, in sigma, for a continuum (MIRADAS: 4) |
| `mos_continua_frames_reuse` | `yes` | With `mos_continua_frames` given as a `<calib>`: trace those frames for the first object, then reuse that continuum transformation for every other object with the same frames and the same slitmask, instead of tracing the same frames again for each object (the result would be identical). `no` = trace them for every object. EXPERT: 22 objects x 94 orders used to be traced 22 times. |
| `mos_continuum_y_model` | `surface` | `mos_mode = independent_slitlets` only. `surface` = fit each slitlet's continuum transformation with a 2-d polynomial in (x, y). `shift_only` = `y_out = y_in + g(x)`, the cross-dispersion scale held at 1. Use it for a slitlet with a **single** continuum (a standard star on its own slitmask): all its data lie at one row, so the y terms of the 2-d fit are unconstrained and the fit invents a scale (a nod pair 16 px apart was squeezed to 4 px). |
| `mos_min_continua_global_fit` | `3` | For `whole_chip` and `use_slitpos`: if fewer continua are traced (or they span less than 25% of the slitlets), the global fit can't constrain the cross-dispersion terms, so the continuum transformation already calculated for another object with the same mask is reused (with a warning). Typical case: a telluric standard with one bright star. `0` = always fit. |
| `min_sky_threshold` | `2.5` | Minimum significance for a sky or lamp line |
| `sky_max_slope` | `0.04` | Maximum slope of a sky line. Raise for strongly tilted lines (MIRADAS: 0.6). |
| `sky_boxsize` | `6` | Box size in pixels for tracing lines (MIRADAS: 10) |
| `mos_sky_step_size` | `5` | Step size for MOS skyline tracing (MIRADAS: 2) |
| `mos_find_lines_alternate_method` | `no` | Use an alternative line finder for extremely curved slits (required for MIRADAS) |
| `min_coverage_fraction` | `30` | Percentage of the line or continuum that must be traced for it to be used |
| `rectify_continua`, `rectify_sky` | `yes`, `yes` | Switch either half off |
| `drihizzle_kernel`, `drihizzle_dropsize` | `turbo`, `1` | Drizzle kernel: `turbo` is a square of drop size 1 (a bilinear redistribution of flux into the four nearest output pixels). Others: `point`, `point_replace`, `tophat`, `gaussian`, `fastgauss`, `lanczos`. |
| `xtrans_rect_file`, `ytrans_rect_file` | `None` | Precomputed distortion maps (FITS) for the continuum and emission-line transformations. May also be given as a `<calib>` inside the process. |
| `xtrans_coord_list`, `ytrans_coord_list` | | Passed as `<calib>`s: ASCII lists of `y_in x_in x_out i_slit i_segment` (`y_out` for the y list) from which a map is built |
| `write_plots` | `no` | Save QA plots as PNG |

**Robustness features.** `rectify` had a dedicated robustness review. The features that change what you see:

- A fit that extrapolates to an absurd transformation (which would balloon a 2048 by 2048 image into something enormous)
  is caught by `rectify_max_transform_factor` (default 2.0): one retry with a linear fit, then a fallback (an identity transformation for that slitlet, or
  discarding the frame for single-fit modes). An `ERROR` and a count of un-rectified slits appear in the log.
- A slitlet with *no usable trace* is left un-rectified by default. You can substitute a fit from its neighbours with
  `independent_slitlets_fallback` (continua) and `mos_sky_fallback` (skylines): `identity` (default), `pooled_good_slits` (fit from all
  slits that do have a trace), or `nearest_neighbor_slits` (only the nearest `*_neighbor_count` good slits, which tracks local curvature better). On MIRADAS data `nearest_neighbor_slits` was consistently best in a
  leave-one-out test, but the default stays `identity` until that change is signed off for production runs.
- `mos_faint_floor_pct` and `mos_faint_local_sigma` stop a continuum trace being abandoned the first time the continuum dims along its length (blaze falloff, telluric absorption).
- `min_continuum_fwhm` (default 1.5 pixels): lower for very narrow continua. A trace point whose Gaussian-fit width is implausible is re-estimated by a flux-weighted centroid.
- `fit_function` (`polynomial` or `spline`) is used for the outlier-rejection fit in continuum tracing. At the usual low orders it makes no difference.
- With `write_calib_output` and `write_output` you also get `stats_<frame>.txt` (continua) and `stats_<frame>-skylines.txt` in `rectified/`: one row per traced point with a code saying whether it was kept or why it was rejected.
  If a trace looks wrong, start there.

Output: `rectified/rct_*.fits` (plus `continua_*`, `skylines_*`, `qa_*`, `region_*`). A rectified clean sky, master arclamp and slitmask are stored for later steps. Each object gets its own rectified slitmask, made with its own transformation (`rectified/rct_<slitmask>_<object>.fits`), since objects sharing a mask (for example a science field and its standard) can have different transformations.

## doubleSubtract

For a frame produced by A-B subtraction, the result has one positive spectrum and one negative one (displaced by the dither offset). `doubleSubtract` measures
the shift between the positive and negative spectra (to the nearest whole pixel, by cross-correlating 1-d cuts of each), shifts a copy of the frame by that amount and
subtracts it from itself. The result is one bright spectrum to which both exposures contributed, flanked by two fainter negative spectra. This increases S/N and is normally
run after `rectify`.

<p align="center"><img src="../images/double_subtracted.png" alt="Double-subtracted frame" width="500"><br>
<em>A double-subtracted frame: one bright (A+B) continuum fringed by two darker (-A and -B) continua.</em></p>

It acts only on frames that came from `dither` or an even-count `step` sky subtraction. Frames sky-subtracted with an off-source sky or with
`ifu_onsource_dither` are flagged during sky subtraction and skipped, even if `doubleSubtract` is in your XML.

| Option | Default | Meaning |
|---|---|---|
| `find_shift_box_xlo`, `find_shift_box_xhi` | `0`, `-1` | Range along the dispersion direction used to find the shift (`-1` = to the end) |
| `find_shift_box_ylo`, `find_shift_box_yhi` | `0`, `-1` | Range in the cross-dispersion direction |
| `find_shift_constrain_boxsize` | `None` | Constrain the correlation to a window of this size around a guess from the RA and Dec offsets |
| `use_header` | `no` | Use the RA, Dec and pixel scale in the header for the shift instead of measuring it |
| `min_negative_flux_fraction` | `0.1` | If the frame's total negative flux is below this fraction of its positive flux there is no negative spectrum to shift (the sky frame had the target off the slit, as for some telluric standards), so double subtraction is skipped with a warning. `0` = never skip. |

## shiftAdd

Combines all frames of one dataset into a single 2-d image. The shift between each frame and the first is found (to the nearest pixel, from cross-correlation of 1-d cuts of the positive
part of each frame) and the frames are shifted and added (an exposure map is tracked alongside). If you have several A-B pairs (ABBA gives two double-subtracted frames), they
are all combined so that every exposure contributes. For MOS data the work is done slitlet by slitlet, with `output_rows_between_slitlets` blank rows between them.

| Option | Default | Meaning |
|---|---|---|
| `find_shift_box_*`, `find_shift_constrain_boxsize` | as `doubleSubtract` | Region used to measure shifts |
| `use_header` | `no` | Use header offsets (RA, Dec, pixel scale) instead of measuring shifts |
| `manual_shifts` | `None` | A number, a comma-separated list, or an ASCII file of shifts |
| `mos_use_whole_chip` | `no` | Shift and add the whole chip rather than each slitlet |
| `output_rows_between_slitlets` | `3` | Blank rows to insert between slitlets in the output |

Output: `shiftAdded/`.

## slitletAlign

MOS only (longslit data is skipped). Aligns the skylines of all slitlets so that they line up like jail bars, making a MOS image look like a
longslit image with respect to wavelength. Slitlets are at different positions on the detector, so a given sky line falls at a different column in each. `slitletAlign`
matches the lines in every slitlet to those in a reference slitlet (by default the central one) and transforms each slitlet with a polynomial fit so
that they line up. It is meant to run before `wavelengthCalibrate` for MOS data whose slitlets need aligning first; none of the validated templates use it (the MOS templates calibrate each slitlet on its own).

| Option | Default | Meaning |
|---|---|---|
| `reference_slit` | `None` | The slitlet to align everything else to: a number, `prompt`, or `None` for the central one |
| `n_segments` | `2` | Split the spectrum into this many segments and match each separately. Useful when lines are much brighter in one part of the spectrum than another (for example the H half of a JH spectrum). |
| `min_threshold` | `3,2` | Minimum line significance, one value per segment |
| `max_lines` | `None` | Maximum lines to fit per segment |
| `fit_order` | `3` | Polynomial order for the alignment |
| `use_arclamps` | `no` | Match lines in the arclamp instead of the clean sky |
| `nebular_emission_check`, `reverse_order_of_segments` | `no`, `no` | Extra care when nebular emission appears in only some slitlets |

Output: `slitletAligned/sa_*.fits`.

## wavelengthCalibrate

Fits a wavelength solution for the image (longslit) or for each slitlet (MOS and IFU) by matching lines in a rectified clean sky or master arclamp to a **line list**
of known wavelengths and relative intensities. The heart of the algorithm:

1. Build an initial guess at the wavelength scale from `wavelength_scale_guess` and the wavelength range (`min_wavelength`, `max_wavelength`), or from two known lines (`wavelength_line_1`, `wavelength_line_2`, `wavelength_line_separation`).
2. Create a "dummy" spectrum from the line list with that scale.
3. Match the brightest lines in the data to the brightest in the dummy by cross-correlating windows around each, which identifies the first few lines. (This is why the **relative intensities in your line list matter.**)
4. Use the scale implied by those matches to find more lines, then fit a polynomial of order `fit_order` (recommended 3) to every matched line.
5. Resample the data to a linear wavelength scale (per slitlet, or a common scale for MOS with `resample_to_common_scale = yes`), and store the polynomial in the header for later use.

Steps 1-3 need a fairly good scale guess and a line list whose relative intensities resemble your lamp or sky. When
either is missing (a new or unfamiliar instrument), set `wavecal_initial_method = vote`: the
[line-identification vote](#line-identification-vote) replaces steps 1-3 with a search that uses only line
positions, and steps 4-5 run as usual.

| Option | Default | Meaning |
|---|---|---|
| `line_list` | `None` | Line list file. Files in `superFATBOY/data/linelists/` can be named without a path. |
| `wavelength_scale_guess` | `None` | Initial linear scale (units per pixel); or a space-delimited list of polynomial coefficients, linear term first |
| `min_wavelength`, `max_wavelength` | `10000`, `18500` | Approximate wavelength coverage of the frame |
| `fit_order` | `3` | Polynomial order of the solution |
| `use_arclamps` | `no` | Use the master arclamp (`yes`) or clean sky (`no`) |
| `calibrate_slitlets_individually` | `no` | One solution per slitlet. **`yes` for MIRADAS and other echelle-like data** |
| `n_segments` | `1` | Piecewise polynomial pieces (2 for MIRADAS chips) |
| `resample_to_common_scale` | `yes` | For MOS: all slitlets to one scale (`yes`) or each to its own (`no`). MIRADAS: `no` for SOL/SOS, `yes` for MOS. |
| `wavelength_calibration_file` | `None` | An XML file of per-order starting guesses (see below) |
| `n_brightest_lines`, `n_brightest_data` | `14`, `5` | How many of the brightest lines in the list and in the data to try to match. Rarely needs changing. |
| `min_bright_line_separation`, `max_bright_line_separation` | `15`, `None` | Allowed separation between the three bright lines used for matching. Set a maximum for nonlinear data. |
| `max_shift_tolerance` | `None` | Maximum shift in pixels between a line's expected position and its cross-correlation peak. 15 to 20 is sensible if your line list has extra lines. |
| `min_threshold` | `3` | Minimum local significance for a detected line |
| `min_intensity_percent` | `0.5` | Ignore lines fainter than this percent of the brightest |
| `use_initial_guess_on_fail` | `no` | If a solution cannot be found, fall back to the initial guess rather than skipping the slitlet |
| `slitlets_to_debug`, `slitlets_to_write_plots` | `None` | Restrict diagnostics to these slitlets, for example `3,5,7` |
| `wavecal_fallback` | `learned,neighbor,trend,pattern,blind` | Other starting guesses, tried in this order when the 3 brightest lines can't be matched with the configured guess, or (second pass) when the solution is graded `wavecal_retry_grade` or worse; `none` turns them off. See **Fallbacks and the second pass** below. |
| `wavecal_min_lines` | `0` (auto) | Fewest lines a solution may be fit with: 0 = max(8, 2*(`fit_order`+1)). Applies to the configured-guess match too: a fit with only `fit_order`+1 lines has zero residual and is graded excellent even when wrong. A rejected solution goes on to the `wavecal_fallback` guesses. |
| `wavecal_max_scale_deviation` | `0.5` | A solution from the configured guess whose mean dispersion differs from `wavelength_scale_guess` by more than this fraction is rejected as a wrong match (0 = no check). |
| `wavecal_retry_grade` | `poor` | Once every slitlet has been tried, slitlets that failed or were graded this or worse are tried again with all the fallbacks (`none`: only failed ones) |
| `wavecal_blind_scale_range` | `0.5,2` | Scales searched by the pattern and blind fallbacks, as factors of `wavelength_scale_guess` |
| `wavecal_initial_method` | `guess` | How each slitlet's first solution is found: `guess` (steps 1-3 above) or `vote` (the [line-identification vote](#line-identification-vote), for when the scale guess or the list's intensities can't be trusted) |
| `wavecal_vote_scale_range` | `0.33,3` | Vote: mean dispersions searched, as factors of `wavelength_scale_guess` |
| `wavecal_vote_min_significance` | `10` | Vote: least significance a solution needs to be used |
| `wavecal_vote_use_guess_shape` | `yes` | Vote: straighten the cut with the shape of a polynomial `wavelength_scale_guess` first |
| `wavelength_fit_function` | `polynomial` | `polynomial`, `legendre` or `chebyshev`, of order `fit_order` (see **Fit functions** below) |
| `wavecal_quality_thresholds` | `0.1,0.2,0.3,0.4` | RMS of each fit in **pixels** separating excellent / good / satisfactory / marginal / poor |
| `write_plots` | `no` | Save QA plots as PNG |

**Choosing the method.** Three setups, from the two options `wavecal_initial_method` and `wavecal_fallback` (plus the gate):

| You want | `wavecal_initial_method` | `wavecal_fallback` | `wavecal_vote_guess_gate` |
|---|---|---|---|
| Guess only | `guess` | `none` | (unused) |
| Guess, then the vote for slitlets the guess fails on | `guess` | `learned,neighbor,trend,vote,pattern,blind` (or just `vote`) | (unused) |
| Vote only | `vote` | `none` | `none` |
| Vote first, then the guess, then the other fallbacks | `vote` | the default list | `fallback` (default) or `primary` |

`wavecal_echelle_2d = yes` replaces all of these (every order gets its solution from one 2-D fit; no fallbacks).

**When to use the vote.** On datasets where the configured guess works (MIRADAS SOS, LUCI MOS, specBench) the vote finds the same solutions
(central 80% of the cut within 0.6 px for nearly every slitlet; a few specBench slitlets differ by 1.4-1.6 px with the guess's RMS no worse) and takes
4-13 times longer (the search is over every scale and zero point; narrowing `wavecal_vote_scale_range` to what the instrument can do helps: `0.4,1.0` roughly halved
MIRADAS SOS). Use it when the guess or the list intensities cannot be trusted, and preferably as a fallback (`wavecal_fallback = learned,neighbor,trend,vote,pattern,blind`)
so it only runs for slitlets the guess cannot solve. With `wavecal_initial_method = vote` on a dataset whose guess is only marginal, add `wavecal_vote_guess_gate = primary`.
For EXPERT (echelle) use `wavecal_echelle_2d`: the vote solved 37 of 94 orders there.


**Per-order guesses.** `wavelength_calibration_file` points to an XML file that can give each slitlet and segment its own range and guess:

```xml
<dataset wavelength_scale_guess="0.25" n_segments="2" fit_order="3">
  <order slitlet="12" segment="2" min_wavelength="24730" max_wavelength="25200" wavelength_scale_guess="0.3200 -2.0e-5"/>
  <order slitlet="12" segment="1" min_wavelength="23930" max_wavelength="24700" wavelength_scale_guess="0.3870 -1.1e-5"/>
  ...
</dataset>
```

Any option can be given as an attribute of `<dataset>` (applies to all) or of `<order>` (only that order). The MIRADAS files in `superFATBOY/data/config/` are examples.

**Quality report.** Every slitlet/segment prints its RMS in wavelength units and in pixels (each residual divided by the local dispersion), a grade (excellent < 0.1 px < good < 0.2 px < satisfactory < 0.3 px < marginal < 0.4 px < poor, see `wavecal_quality_thresholds`), the number of lines used and the fraction of the cut they span (a warning below 50%: the solution is extrapolated). A summary line counts the grades and failures for the frame. The same numbers are in `wavelengthCalibrated/qa_<frame>.dat` (columns RMS, RMS px, quality, coverage %, and a row with the reason for every failed slitlet) and in the header: `WCRMS`, `WCRMSPX`, `WCQUAL`, `WCNLINES` for a single solution, `WCRMSxx`, `WCRPXxx`, `WCQULxx`, `WCNLNxx` per slitlet.

**Fallbacks and the second pass.** Matching the 3 brightest lines depends on the configured guess and on the line
list's relative intensities, which are often wrong for a given lamp and instrument. When it fails, these guesses are
tried in the order of `wavecal_fallback`, each building a new template and redoing the match and the fit:

- **learned**: the configured guess, with line intensities **measured in the slitlets already calibrated** (each
  calibrated cut's peak at every line-list wavelength, put on the list's scale and median-combined) instead of the
  list's.
- **neighbor**: the solution of a calibrated slitlet, shifted by cross-correlating the two 1-d cuts. Only slitlets whose
  wavelength range overlaps this slitlet's configured range are used, so for MIRADAS (every slitlet a different order,
  with different lines) a neighboring order is never used as if it covered the same lines.
- **trend**: the solution predicted from the calibrated slitlets on either side (the wavelength at 9 points along the
  cut fit against slitlet number, using the 6 nearest). This is the one for orders: MIRADAS wavelengths change smoothly
  from order to order. It needs 3 calibrated slitlets.
- **pattern**: no intensities at all: the ratios of the spacings of groups of 3 neighboring bright peaks don't depend on
  the scale, so they are compared with the line list's to vote for a scale and wavelength. Good for sparse and
  moderately dense lists (KAST, OSIRIS, Xe, OH sky); with very dense lists (LUCI NeArXe arcs, MIRADAS UArNe) the votes
  are swamped by chance and it finds nothing (it does not find something wrong).
- **blind**: cross-correlation with the line list over the range of scales and all zero points.

- **vote**: the [line-identification vote](#line-identification-vote): positions only, every scale and zero point,
  scored against chance. Not in the default list; add it (for example `learned,neighbor,trend,vote,pattern,blind`) or
  set `wavecal_initial_method = vote`.

Pattern and blind candidates are judged by how many peaks land on line-list lines compared with what chance would give
for that list's density, so a dense list is not mistaken for a match. A solution from any fallback is kept only if it is
graded satisfactory or better with at least max(2(order+1), 8) lines: a wrong guess can still match 3 lines in a dense
list, and is then rejected rather than used.

Once every slitlet has been tried, a **second pass** gives the slitlets that failed, or were graded `wavecal_retry_grade`
(default poor) or worse, every fallback again, now with guesses from all calibrated slitlets on both sides. A new
solution replaces the old one only if it is clearly better (RMS under 80% with at least 90% as many lines, or 1.5 times
the lines with no worse RMS). The log says which slitlets were replaced and with which guess. On the test data: MIRADAS SOS order 2 (a
wrong first match, 3.3 px) and order 1 are replaced by trend solutions that continue the order-to-order progression
(0.08 and 0.14 px); LUCI arclamp slitlet 10 (wrong by 100 A at the blue end) by a solution with measured intensities
that agrees with the OH solution; data that calibrated well before are unchanged.

**Measured line intensities and offsets.** Every frame also gets `wavelengthCalibrated/measured_lines_<frame>.dat`, in
the line-list format: wavelength, measured intensity (median over the calibrated slitlets, on the list's scale; near 0
for a line in range but not seen) and flag, then after the `#`: the list's intensity, the number of slitlets, and for
lines used in fits the mean **offset** of the line from the solutions (solution wavelength at the line minus the list
wavelength, in wavelength units and px), its standard deviation (px) and the number of fits. Lines matched but clipped
from a fit are included. Poor solutions are left out. An offset that is the same in every slitlet is not noise: the
list's wavelength is off for this instrument, or the line is an unresolved blend. Use the file with `makeLineList.py`:
`-m` to put a NIST list's intensities on your lamp's scale, `--clean` to flag or correct the offset lines of an
existing list (see [Line lists](../instruments.md#making-a-line-list-makelinelistpy)).

**Fit functions.** `wavelength_fit_function = legendre` or `chebyshev` fits that series instead of a power series. Of
the same order they are the same functions of pixel, so the solution is the same (checked to 1e-11 A, and the existing
fit converges to the same answer up to order 9); what they add is a well-conditioned set of coefficients. The header
still holds the equivalent power series in `PORDER`/`PCOEFF_i` (`PCFi_Sxx` per slitlet), so everything that reads those
is unchanged, plus `WCFUNC` (the function), `WCXMAX` and `NCOEFF_i`, the native coefficients with pixels 0 to `WCXMAX`
mapped to [-1, 1] (per slitlet `WCFUNxx`, `WCXMXxx`, `NCFi_Sxx`; per segment with `HIERARCH`). In Python:
`numpy.polynomial.Legendre(coeffs, domain=[0, WCXMAX])(pixel)`.

**Failing cleanly.** An unexpected error in one slitlet or segment is logged (with a traceback in the log) and that slitlet skipped; the rest of the frame is calibrated as usual.

**When it reports `Could not match 3 brightest lines ... Skipping order!`** that slitlet had too few usable lines (faint or lineless), and the algorithm gave up on it gracefully; the rest are unaffected. If
*every* slitlet or order fails, check `wavelength_scale_guess` and `min_wavelength` / `max_wavelength`, and the line list itself: the bright lines in the data must be in the list. (The NIST Handbook xenon list, for example, has no Xe I lines between 4481 and 4734 Å, where a xenon arc's brightest blue lines are; `Xenon_optical_air.dat` adds them.)

Output: `wavelengthCalibrated/wc_*.fits`, with the solution coefficients in the FITS header.

### Line-identification vote

`wavecal_initial_method = vote` (since v2.5.0) finds each slitlet's starting solution without trusting either the scale
guess or the line list's intensities. Use it for a new or unfamiliar instrument, when you only know the dispersion to
within a factor of 2 or so, when the lamp's relative intensities don't match the list (different lamp, different
detector response, a list built from NIST), or when the configured guess fails on dense lists such as the LUCI NeArXe
arcs or the MIRADAS UArNe lamp. It uses only the **positions** of the peaks in the cut and the **wavelengths** in the
list. It is a search over all scales and zero points, scored against chance, in the spirit of RASCAL's Hough-transform
calibration.

```xml
<process name="wavelengthCalibrate">
  <option name="line_list" value="NeArXe.dat"/>
  <option name="min_wavelength" value="13000"/>   <!-- the middle of every cut must fall in this range -->
  <option name="max_wavelength" value="26000"/>
  <option name="wavelength_scale_guess" value="-4.5"/>   <!-- rough: 0.33-3 times the true value is searched -->
  <option name="wavecal_initial_method" value="vote"/>
</process>
```

**Options**

| Option | Default | Meaning |
|---|---|---|
| `wavecal_initial_method` | `guess` | `guess`: steps 1-3 above (configured guess, 3 brightest lines). `vote`: first the vote; if it finds no significant solution, the configured guess (now held to the fallback standard: satisfactory or better with enough lines); then the `wavecal_fallback` methods. The second pass also starts with the vote. |
| `wavecal_vote_scale_range` | `0.33,3` | Mean dispersions searched, as factors of `wavelength_scale_guess` (its sign gives the direction). A wider range costs time and a little significance. |
| `wavecal_vote_guess_gate` | `fallback` | How the configured guess, tried after a vote that finds nothing, is judged. `fallback`: like every fallback (satisfactory or better, enough lines). `primary`: as with `wavecal_initial_method = guess` (enough lines, dispersion near the guess, any grade), so marginal and poor solutions that guess mode keeps are not thrown away (MIRADAS SOS: 6 of 26 segments failed without it). `none`: vote only, the configured guess is not tried after the vote. |
| `wavecal_vote_min_significance` | `10` | A solution is used only if its significance (below) is at least this. With mirrored or shuffled line lists (right density, no true match) the best solution on the 148 test cuts reached 6.8 at most. |
| `wavecal_vote_use_guess_shape` | `yes` | If `wavelength_scale_guess` is a polynomial, its mean dispersion is the scale guess and its shape (not its scale) straightens the cut before the search. Echelle orders are strongly curved; once straightened, each window holds a nearly linear piece. |
| `wavecal_fallback` | `learned,neighbor,trend,pattern,blind` | Add `vote` here (for example `learned,neighbor,trend,vote,pattern,blind`) to use the vote only for slitlets the configured guess can't solve. |
| `min_wavelength`, `max_wavelength` | `10000`, `18500` | The middle of the cut must lie in this range. The zero points searched span it, so give the widest range you are sure of, not a tight one you are unsure of. |
| `fit_order` | `3` | The vote's own polynomial is at most cubic (lower if `fit_order` is); the final fit uses `fit_order` as usual. |

**How it works**

1. **Peaks.** The 60 brightest peaks above 3 sigma (MAD noise), at least 3 px apart, centroided with a parabola. If that
   gives fewer than 30, the threshold drops to 2, then 1.5 sigma: faint lines are real lines too, and the significance
   test below allows for the noise peaks that come with them. Only positions are kept.
2. **Hough vote per window.** The cut is divided into 1, 2, 3, 4 and 6 windows in turn (five passes). Within a window a
   solution is nearly linear, so it is described by a scale *s* and the wavelength at the window centre. For every scale
   on a logarithmic grid spanning `wavecal_vote_scale_range` (fine enough that the window's ends move 0.75 px per step),
   every (peak, list line) pair votes for the centre wavelength that would put that line on that peak. Votes go into
   bins 1.5 px wide, on two grids offset by half a bin, and each peak counts once per bin.
3. **Scoring against chance.** A bin's count is not a fair score: at too large a scale, a dense list puts a line within
   1.5 px of nearly every peak. Each bin is scored as -log10 of the binomial chance of at least that many of the
   window's *n* peaks matching, where the chance per peak is the number of list lines in the window's wavelength range
   times 1.5 px over the window width. This one change is what makes dense lists work. The best 2000 distinct bins per
   window are kept.
4. **Chaining windows.** Bins of neighboring windows are linked when they describe one smooth solution: the wavelengths
   at the two window centres must differ by the mean of their two scales times the distance between them (exact for a
   quadratic) to within 2 px, with scales within a factor 1.5. One window may be skipped (a window with no lines).
   Dynamic programming finds the 40 best chains by summed score.
5. **Fit and refine.** Each chain's matched pairs are fit with a polynomial (linear below 7 pairs, quadratic below 12,
   then cubic, with 3-sigma clipping). Every peak is then matched to its nearest line within 2.5 px (twice) and 1 px
   (twice), refitting each time. The solution must be monotonic, and the middle of the cut must fall between
   `min_wavelength` and `max_wavelength`.
6. **Significance.** For each solution, count the peaks *k* of *n* that land within 0.3, 0.5 or 1 px of a list line. The
   chance for a random position is the fraction of the solution's wavelength range lying within that distance of a list
   line, so a dense list is judged by its own density. The significance is

   S = -log10 P(X ≥ k | n, p) - log10 N<sub>trials</sub>

   with the best of the three tolerances, and N<sub>trials</sub> = 3 tolerances × 5 passes × (scale steps that move the
   cut's end by 1 px across the range) × (1-px zero-point steps across `min_wavelength`-`max_wavelength`). This
   look-elsewhere correction is the same idea as `matchSignificance` in the triangles registration. A typical LUCI
   OH-sky cut matches 55 of 60 peaks within 0.3 px where chance gives 5%: S = 56. Solutions that differ by less than 2 px
   everywhere are merged.
7. **Hand-off to the usual fit.** Up to 3 solutions with S ≥ `wavecal_vote_min_significance` become starting guesses,
   most significant first. Each builds the usual template, but the 3 bright lines that start the match are the
   brightest detected lines the vote has already identified (paired with their identified wavelengths) rather than the
   template's 3 brightest, so the list's intensities play no part. From there the normal line growth and the
   `fit_order` fit run, and the result must grade satisfactory or better with at least `wavecal_min_lines` lines, like
   any fallback.

**In the log**, for each slitlet (LUCI OH sky, slitlet 1, with the scale guess twice the true one):

```
Line vote: best solution matches 55 of 60 peaks within 0.3 px (chance 0.051 per peak), significance 56.762
Trying for order 1 of rct_cleanSky_ds_gcmask.1.fits with line vote (55 of 60 peaks, significance 56.762): 13583.0-23076.3, scale -4.350
Solution from line vote (55 of 60 peaks, significance 56.762): RMS 0.115 px (good), 66 lines
...
Rejecting the solution from line vote (28 of 60 peaks, significance 12.406) for order 1 of ... (poor, 42 lines)
Solution for order 1 of rct_cleanSky_ds_gcmask.1.fits found with line vote (55 of 60 peaks, significance 56.762)
```

Each significant candidate (up to 3) is tried and must pass the gate. A weaker candidate that is partly wrong, like the
third one here, fails it, and the best accepted solution is kept. A slitlet with no candidate logs
`No significant line-vote solution (need 10)`, after which the configured guess and the fallbacks are tried. When
the vote fails, the usual reasons are too few lines in the cut (fewer than about 15 peaks), a list that lacks the cut's
lines, a wavelength range that does not contain the middle of the cut, or a true dispersion outside
`wavecal_vote_scale_range`.

**Cost.** 10-15 s per slitlet, against 1-5 s for the configured guess: about 5 minutes for 24 slitlets. Part of that
is the configured guess and the later fallbacks, which the fallback loop still evaluates after the vote has succeeded
(the vote's solution is kept). When the guess
is good, the default is faster and just as accurate. When it is doubtful, `vote` in `wavecal_fallback` spends the time
only on the slitlets the guess fails.

**Tests.** The test set was 148 calibrated cuts from 13 datasets: LUCI OH sky and NeArXe arcs, FLAMINGOS-1 OH,
FISICA, Flamingos-2, OSIRIS, KAST, and MIRADAS SOL/SOS/MOS UArNe. Each was run through standalone `wavecal` with
`wavelength_scale_guess` multiplied by 0.5, 0.7, 1, 1.5 and 2. No wrong solution was accepted in any of the 740 vote
runs. A wrong solution here is one that identifies the cut's lines differently from the known solution; a solution that
differs only by extrapolating past the last line does not count. Cuts recovered (vote / default):

| Guess × | 0.5 | 0.7 | 1 | 1.5 | 2 |
|---|---|---|---|---|---|
| LUCI NeArXe arc (23) | 23 / 2 | 23 / 0 | 23 / 23 | 23 / 0 | 23 / 0 |
| LUCI OH sky (24) | 24 / 15 | 24 / 19 | 24 / 24 | 24 / 18 | 24 / 22 |
| FLAMINGOS-1 OH (23) | 23 / 23 | 23 / 23 | 23 / 23 | 23 / 23 | 23 / 23 |
| FISICA HeNeAr (22) | 22 / 20 | 22 / 20 | 22 / 22 | 22 / 22 | 22 / 9 |
| MIRADAS SOL (17) | 17 / 1 | 17 / 1 | 17 / 17 | 16 / 0 | 16 / 0 |
| MIRADAS MOS order 20 (16) | 16 / 0 | 16 / 0 | 16 / 16 | 16 / 0 | 16 / 0 |
| MIRADAS SOS (17) | 11 / 6 | 9 / 1 | 17 / 17 | 7 / 0 | 7 / 0 |
| 6 single cuts (F2 ×3, OSIRIS, KAST ×2) | 6 / 3 | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 5 |

The MIRADAS SOS misses are segments with only 10-13 lines. With the default `guess`, the pipeline's results are
unchanged: the logs of 625 standalone runs and of LUCI and MIRADAS SOS pipeline runs are identical to v2.4.35.

### Echelle data: one 2-D solution for all orders (`wavecal_echelle_2d`)

For a cross-dispersed echelle with one slitlet per order (`calibrate_slitlets_individually = yes`), `wavecal_echelle_2d = yes`
replaces the order-by-order matching with one fit to the arc lines of **all** orders (v2.5.11, module `echelleWavecal.py`):

    m * lambda = sum_ij c_ij u^i n^j,   u = (y - y_center)/y_scale,   n = (m - order_center)/order_scale

where y is the pixel along the dispersion and m the echelle order number. By the grating equation m*lambda is a smooth function of
position on the chip, so the lines of every order constrain every other order, and an order with few lines still gets a good
solution. It starts from a stored **reference solution** (`wavecal_echelle_reference`, a text file in `data/config`, e.g.
`wc_expert_ehr_2d.dat`), which also numbers the orders: m = `order_zero` + `order_sign` × slitlet.

1. One cut per order (the median across the order at each pixel). Arc peaks: local maxima above `wavecal_echelle_peak_sigma` (8)
   robust sigma over a 51-px running median, centroided with a Gaussian fit.
2. Shift search: the shift along the dispersion (±`wavecal_echelle_shift_range` px) and the order offset (±`wavecal_echelle_order_offsets`,
   in case findSlitlets found more or fewer end orders) that put the most peaks within 0.5 px of a list line.
3. Shrinking tolerance (`wavecal_echelle_tolerances`, 1.0, 0.6, 0.4, 0.4 px): match every peak to its nearest unflagged list line,
   fit, clip at 3σ robust (σ = 1.4826 × median absolute deviation, at least 0.15 px), five times per round.
4. `wavecal_echelle_fit = correction` (default) fits only a low-order correction (`wavecal_echelle_correction_degree`, 2,1) to the
   reference, so orders the arc does not light keep the reference's shape; `full` refits every coefficient (for an arc that lights all
   orders, e.g. to make a new reference).
5. Quality gate: at least `wavecal_echelle_min_fraction` (0.4) of the peaks used and robust rms at most `wavecal_echelle_max_rms`
   (0.2 px); otherwise an ERROR and the orders are calibrated one by one as without the option.
6. Each order's solution is written as an ordinary per-slitlet polynomial (degree `degree_y` in y, exact for this model), so the QA
   grades, `qa_*.dat`, header keywords, resampling and everything downstream are unchanged. An order with fewer than
   `wavecal_echelle_min_order_lines` (5) lines of its own is graded marginal at best (poor if a full fit extrapolates to it), with a warning.
   The fitted 2-D solution is written as `wavelengthCalibrated/echelle2d_<arc>.dat`, in the reference format.

Measured on EXPERT (4 nights, rectified THAR and THAR_REF frames): 2450-2840 lines in 76-94 orders, robust rms 0.06 px (~60 m/s per
line), the same with the stored reference as with a fresh bootstrap; it recovers a 15.6 px shift with two orders missing. A full fit
to THAR, which has no lines in the 19 reddest orders, extrapolates there by up to 3 px; the correction fit stays within 0.14 px of
the THAR_REF solution. THAR_REF and THAR give the same solution to +0.01 px.

How the EXPERT reference was made: the solar (twilight) spectrum was cross-correlated with the Kurucz flux atlas in 16 pieces per order,
grown out from each order's center, and fit in 2-D (0.55 px); ThAr peaks were then matched with the shrinking tolerance. That
bootstrap is needed only once per instrument setup; the stored reference was fit jointly to 8 arcs (THAR and THAR_REF on 4 nights,
21272 lines, 0.062 px).

| Option | Default | Meaning |
|---|---|---|
| `wavecal_echelle_2d` | `no` | `yes` = one 2-D solution for all orders (above) |
| `wavecal_echelle_reference` | `None` | Reference solution file (`data/config` or a path) |
| `wavecal_echelle_fit` | `correction` | `correction` (reference + low-order correction) or `full` |
| `wavecal_echelle_correction_degree` | `2,1` | Degree of the correction along the dispersion, across orders |
| `wavecal_echelle_tolerances` | `1.0,0.6,0.4,0.4` | Matching tolerance of each round (px) |
| `wavecal_echelle_shift_range` | `20` | Shift search range (px) |
| `wavecal_echelle_order_offsets` | `3` | Order-number offsets tried |
| `wavecal_echelle_peak_sigma` | `8` | Peak detection threshold (robust sigma) |
| `wavecal_echelle_min_fraction`, `wavecal_echelle_max_rms` | `0.4`, `0.2` | Quality gate: fraction of peaks used, robust rms (px) |
| `wavecal_echelle_min_order_lines` | `5` | Orders with fewer own lines are graded marginal at best |

#### Drift through the night: bracketing arcs (`wavecal_drift_arcs`, v2.5.12)

The 2-D solution comes from the master arclamp and is the same for every frame. With `wavecal_drift_arcs` set to the names of the
objects that hold arcs taken through the night (EXPERT: the THAR blocks, `thar_0043,thar_0657,thar_1258,thar_2244`), each frame
instead gets the master solution corrected for the drift at the time it was taken:

1. Every frame of those objects is run through the processes before wavelengthCalibrate if it has not been yet (as calibration
   frames are), collapsed to one cut per order (`wavecal_drift_cut`, `mean` by default) and refit with only a low-order correction to
   the master 2-D solution (`wavecal_drift_degree`, `0,0` = a constant in m*lambda, about a uniform pixel shift), tolerances
   0.4 and 0.3 px, the same quality gate as the master fit. Each arc frame is calibrated with its own fit.
2. Every other frame gets the correction interpolated linearly in time between the arc objects before and after it (each the median of
   its frames' corrections). A frame before the first or after the last arc object takes the nearest one (warning). The time is the
   first of `wavecal_drift_time_keyword` (`FCJD,MJD-OBS,JD`) present in the frame and in every arc frame.
3. Header keywords: `WCDRIFT` (median shift from the master solution, px), `WCDRARC1`/`WCDRARC2` (the arc objects), `WCDRWT2` (weight
   of the second), `WCDRTKEY` (time keyword). The log has one line per arc frame and per corrected frame.

Why `mean`: EXPERT lines tilt by 0.1-0.2 px across the four fiber slices of an order and the lamps light the slices differently, so
a median across the order centroids THAR lines 0.005 px away from where the summed extraction sees them. Measured on 2019-10-07
(23 THAR frames in 4 blocks, 22 star and solar frames): THAR sits 0.012 px from the THAR_REF master and drifts 0.003 px through the
night; on the extracted THAR spectra the header solutions go from +0.010 px (master for every frame) to -0.002 +/- 0.001 px. Leaving
one block out, interpolating between its neighbours predicts it to 0.001 px (about 1 m/s); frame-to-frame scatter within a block is
0.0013 px.

| Option | Default | Meaning |
|---|---|---|
| `wavecal_drift_arcs` | `None` | Objects whose frames are arcs through the night; `None` = no drift correction |
| `wavecal_drift_degree` | `0,0` | Degree of the drift correction (along the dispersion, across orders) |
| `wavecal_drift_cut` | `mean` | `mean` or `median` across the order for the arc cuts |
| `wavecal_drift_shift_range` | `2` | Shift search range (px) for an arc frame |
| `wavecal_drift_time_keyword` | `FCJD,MJD-OBS,JD` | Time keywords, first one present in all frames |

## resample

Resamples a wavelength-calibrated frame (and optionally its slitmask, master arclamp and clean sky) onto a linear wavelength scale, with flux in `counts` or counts per second (`output_units = cps`, the default).
`wavelengthCalibrate` already resamples its own output, so this stand-alone step is not used in the shipped templates; use it if you want to resample again (for instance after
stacking), or with a common scale across slitlets (`resample_to_common_scale`). Output: `resampled/`.

## extractSpectra

Finds the spectra in each rectified, wavelength-calibrated frame and extracts them to 1-d. It works in two stages.

**1. Find the spectra** (`extract_method`):

| Value | Behaviour |
|---|---|
| `auto` *(default)* | Sum the frame over an extraction box (`extract_xlo` to `extract_xhi`, by default the full width) to get a 1-d cut across the slit, and find peaks above `extract_sigma` with at least `extract_min_width` pixels of width, up to `extract_nspec` spectra per slitlet. Use a narrow box centred on a bright emission line to find an emission-line-only spectrum. |
| `full` | Extract the whole slit as one spectrum: the whole frame for longslit, each slitlet's (order's) full width for MOS and echelle data (before v2.5.6 every slitlet got the whole frame) |
| `manual` | You give the y-range with `extract_ylo` and `extract_yhi` (a comma-separated list for several spectra) |
| `semi` | Automatic finding, but only within the y-range `extract_ylo` to `extract_yhi` you give |
| `filename.xml` | Locations read from an XML file |

When your science frames have no bright continuum, add a bright standard or other continuum as `<calib type="continuum_source">` and its trace is used to locate the spectra.

Each detected spectrum is then fitted with a Gaussian, started at its peak, and extracted over `extract_gauss_width` sigma
(default 3) either side of the centre. If the fit fails or converges on something else (a negative amplitude, or a centre
outside the fit window) the detected range is used instead and a warning is logged.

**2. Extract** (`extract_weighting`):

| Value | Behaviour |
|---|---|
| `linear` *(default)* | Sum the rows of the spectrum's y-range |
| `gaussian` | Fit a Gaussian to the 1-d cut across the spectrum and weight each row by it (optimal-extraction style). `extract_gauss_width` sets the extraction width in sigma (default 3). |
| `median` | Take the median of each column across the y-range instead of summing |

| Option | Default | Meaning |
|---|---|---|
| `extract_nspec` | `1` | Maximum spectra per slitlet (MIRADAS extracts 3: one per slice) |
| `extract_sigma` | `2` | Minimum significance above the background in the cut |
| `extract_min_width` | `5` | Minimum width in pixels of a spectrum |
| `extract_min_flux_pct` | `0.001` | A dip below this percent of the peak flux separates two continua |
| `extract_min_exposure_fraction` | `0` | When finding spectra, ignore positions across the slit whose exposure is below this fraction of the maximum (try `0.5` for dithered data with large offsets). In the wings of a shift-added frame only a few frames overlap, so artifacts there are amplified and can outrank the real spectrum. `0` uses every position. |
| `gaussian_box_size` | `25` | Half-size of the box used for the Gaussian fit |
| `write_fits_table` | `no` | Also write the spectra as a FITS binary table |
| `write_plots` | `no` | Save QA plots as PNG |

If a frame has more than one spectrum (MOS), the output file is a 2-d image with **one row per spectrum**. Output: `extractedSpectra/es_*.fits` (and `qa_*` images).

## radialVelocity

Measures the radial velocity of each extracted frame by cross-correlation with a line mask (new in v2.5.13). Put it directly
after `extractSpectra`; it needs the per-slitlet wavelength solutions from `wavelengthCalibrate` (header `PORDERnn`/`PCFi_Snn`,
evaluated in double precision: the float32 evaluation used elsewhere rounds 6000 Å to ~18 m/s) and uses the `extractSpectra`
noise map (`write_noisemaps` is not needed; the map is on the frame) for the errors.

For every extracted spectrum (an echelle order or a slitlet):

1. The ends (`rv_trim_pixels`) are dropped and the spectrum is divided by an upper-envelope polynomial continuum
   (`rv_continuum_order`, absorption lines rejected iteratively).
2. Mask lines inside `rv_telluric_windows` (observed frame) are dropped. Each remaining line is a box `rv_mask_width` km/s wide
   whose flux is integrated exactly over fractional pixels, weighted by the line's mask weight. A line is kept only if its box
   stays on good pixels at every trial velocity, so the line set does not change across the CCF.
3. Without `rv_guess`, a coarse CCF of all orders over ±`rv_search_range` (1 km/s steps) gives the starting velocity; the fine
   CCF covers ±`rv_window` around it in `rv_step` steps.
4. A Gaussian fit to the order's CCF gives the order RV. The photon-noise error comes from the CCF slope and the propagated
   noise (Bouchy et al. 2001), corrected for the CCF being oversampled (points one pixel apart are independent).

The frame RV is the Gaussian fit to the **inverse-variance weighted sum** of the accepted orders' CCFs (weighting orders by
line count instead let noisy blue orders pull the RV by up to 0.5 km/s). The weighted mean of the order RVs, clipped at 5×MAD
in velocity, is recorded as a check (`RVWMEAN`, its scatter-based error `RVWERR` and `RVCHI2`).

**Velocity correction.** With `rv_site` set, the measured (topocentric) RV is corrected to the solar-system barycenter with
astropy (`RV = RVRAW + BERV + RVRAW·BERV/c`; `BJD_TDB` is written too). Coordinates come from `rv_target_file` (with proper
motion and parallax, applied to the date: 3-9 m/s for nearby high-proper-motion stars such as τ Ceti or 40 Eri) or the
`rv_ra_keyword`/`rv_dec_keyword` header values. Frames whose object matches `rv_solar_objects` (daytime sky) are corrected
with the Sun's velocity relative to the site instead, so the Sun should come out at 0. The time is the first of
`rv_time_keyword` present; keywords not listed in `rv_midpoint_keywords` are taken as the exposure start and EXPTIME/2 is
added. astropy is not allowed to download IERS tables (the built-in tables are accurate enough for this).

**Masks.** `rv_mask_solar_R80k.dat` (default) holds 5019 lines from the Kurucz 2005 solar flux atlas (air) convolved to
R = 80000: minima at least 10% deep with prominence ≥ 0.05, Balmer and Ca II H&K regions removed, weight = depth. Its
wavelengths are on a laboratory-like scale: on EXPERT the Sun comes out at +0.54 km/s (close to the solar gravitational
redshift, 0.636 km/s). `rv_mask_expert_solar.dat` re-measures every line in EXPERT's own solar spectra, so the Sun has
RV = 0: every atlas line is re-measured in the solar frames of four nights (Sun-observer velocity removed), the offsets are smoothed over 25 neighbouring lines, outliers dropped, and the whole mask shifted so the Sun's CCF RV is 0. Tested with masks built leaving one night out: the Sun repeats to 3.4 m/s over 8 frames, τ Ceti to 1.4 m/s over 3 nights (5.4 m/s with the atlas mask).
With either mask the order RVs of one frame scatter by ~80-100 m/s (a reproducible pattern, the same in every solar frame).
Only ~19 m/s of that is the wavelength solution (per-order THAR residuals); the rest is how each order's set of mask lines
(blends, asymmetry, continuum) sees the stellar spectrum. It is constant, so it cancels in the frame RV from night to night,
but the order mean (`RVWMEAN`) and `RVCHI2` reflect it. Use it for EXPERT, or build one the same way for another instrument.

**Which orders are used.** The `ORDERS` table of the output gives each spectrum's `USED` flag and a `NOTE` saying why an order
was dropped: no mask lines (all inside telluric windows), fewer than `rv_min_lines`, Gaussian fit failed, CCF contrast below
`rv_min_ccf_snr` (typically the faint blue orders), no wavelength solution, too few good pixels, or clipped from the order
mean as an outlier (`USED = 2`: still in the summed CCF). Frames with no significant order (too faint) log an ERROR and get no
RV; the frame itself is not disabled. Frames with fewer than `rv_min_orders` accepted orders are written with `RVQUAL = poor`
(on EXPERT, frames at S/N 1-3 per pixel, where the coarse search sometimes locked onto a noise peak).

| Option | Default | Meaning |
|---|---|---|
| `rv_mask` | `rv_mask_solar_R80k.dat` | Line mask: wavelength and weight columns; looked up in `data/linelists` |
| `rv_mask_width` | `1.0` | Width of each mask box (km/s; about one pixel at R = 80000) |
| `rv_guess` | none | Starting RV (km/s, as observed); default = coarse search |
| `rv_search_range` | `200` | Half-range (km/s) of the coarse search |
| `rv_window` | `25` | Half-width (km/s) of the fine CCF |
| `rv_step` | `0.25` | Step (km/s) of the fine CCF |
| `rv_trim_pixels` | `100` | Pixels ignored at each end of every spectrum |
| `rv_continuum_order` | `5` | Order of the continuum polynomial |
| `rv_min_lines` | `5` | Minimum mask lines for an order |
| `rv_min_ccf_snr` | `5` | Minimum CCF contrast / noise for an order |
| `rv_min_orders` | `10` | Frames with fewer accepted orders get `RVQUAL = poor` and a warning |
| `rv_error_floor` | `5` | Floor (m/s) for `RVEFF` = max(`RVERR`, `RVWERR`, floor), the error to use in time series |
| `rv_orders` | all | Slitlets/orders to use, 1-based (`10-75,80`) |
| `rv_telluric_windows` | O2 and H2O bands | Observed `lo:hi` ranges where mask lines are dropped; `none` keeps all |
| `rv_skip_objects` | none | Objects to skip (wildcards), e.g. `thar_*` for arcs reduced as objects |
| `rv_solar_objects` | `sun,solar,sky` | Objects that are sunlight: corrected with the Sun's velocity, not barycentric |
| `rv_site` | none | `latitude,longitude(east+),altitude_m`; not set = no correction (topocentric RVs) |
| `rv_time_keyword` | `FCJD,MJD-OBS,JD,DATE-OBS` | Time keywords, first present wins (JD, MJD or ISO date) |
| `rv_midpoint_keywords` | `FCJD,MJD-MID,JD-MID,BJD-MID` | Time keywords that already give the exposure midpoint |
| `rv_ra_keyword`, `rv_dec_keyword` | `RA`, `DEC` | Header coordinates (degrees or sexagesimal) |
| `rv_target_file` | none | Table `object ra dec [pmra pmdec epoch parallax]` (degrees, mas/yr, year, mas) |
| `write_plots` | `no` | `radialVelocities/ccf_*.png`: summed CCF with the fit and order RVs vs wavelength |

Output: `radialVelocities/rv_*.fits` (primary header = the frame header plus `RV`, `RVERR`, `RVRAW`, `BERV`, `RVBCTYPE`,
`BJD_TDB`, `RVTIME`, `RVTKEY`, `RVFWHM`, `RVCONTR`, `RVNORD`, `RVWMEAN`, `RVWERR`, `RVEFF`, `RVCHI2`, `RVMASK`, `RVSITE`; extension
`CCF` = one row per spectrum plus the summed CCF, velocity axis in `CRVAL1`/`CDELT1`, as observed; extension `ORDERS` = the
per-order table) and `radialVelocities/rv_summary.txt` (one line per frame). The RV keywords are also added to the frame's
header. The process does not change the data.

## calibStarDivide

Divides the extracted object spectra by the spectrum of a standard star, removing the instrument response and (roughly) telluric absorption. The standard is identified as a
`<calib type="standard">`. Its wavelength scale is reconstructed from the header and, where it differs from the object's, resampled to the object's scale by linear interpolation; only the overlap
is usable. The header records which standard was used.

Declare the standard as `<calib type="standard" ...>` in the `<dataset>`, not as an `<object>`: an `<object>` is reduced as a second science target and
`calibStarDivide` then finds no standard.

For a MOS standard, every slitlet with a source is extracted, so the standard can have several spectra. The calibration star is the brightest one
(or the one chosen with `calib_star_spectrum`), and each spectrum uses its own slitlet's wavelength solution.

| Option | Default | Meaning |
|---|---|---|
| `calib_star_spectrum` | `0` | Which extracted spectrum of the standard is the star (1-based); `0` = the brightest |
| `write_fits_table` | `no` | Also write the divided spectra as a FITS binary table |
| `debug_mode` | `no` | Show plots |

Output: `calibStarDivided/csd_*.fits`.
