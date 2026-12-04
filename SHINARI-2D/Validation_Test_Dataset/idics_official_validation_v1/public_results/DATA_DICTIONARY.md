# Reading the SHINARI-2D result files for the public iDICs benchmark

The [result report](README.md) gives the main findings. Use this page to interpret `summary.json`, `settings.json`, `provenance.json`, and the numerical worked example `sample1.dicproj` when included. These files contain recorded analysis results, not a certification or a pass/fail judgment. The JSON layout and analysis designs are SHINARI-2D conventions; the report cites the iDICs methods used.

- [Common rules](#common-rules)
- [Challenge 1 results](#challenge-1-results)
- [Challenge 2 results](#challenge-2-results)
- [Settings and provenance](#settings-and-provenance)
- [Worked project](#worked-project)

## Common rules

- Displacement and spatial distance are in image pixels (px), rotation in
  degrees, and strain is dimensionless. `u` is positive to the right; `v` is
  positive downward. `exx` and `eyy` are normal strain, and `exy` is tensor
  shear strain. Challenge 1 compares saved strain arrays with official commanded strain fields.
  `strain_measure` in settings.json gives a condition's strain definition when the run recorded it. Challenge 2 uses Green–Lagrange strain.
- A result row can describe a reference image, a reference-to-target image
  comparison, an image series, an image pair, or a subset condition. Check the
  row role and design before comparing values.
- Missing measurements are not zero. A field may be absent because it is
  inapplicable or could not be computed; JSON `null` also means no numerical
  value was recorded. Read the row role, status, and counts to distinguish them.
  In a worked project, a point is unavailable when `u` or `v` is non-finite.
- For a planned-denominator root-mean-square error (RMSE), only valid squared errors enter the
  numerator, while **all planned points** remain in the denominator. A low
  error with poor coverage can mislead; always read the valid and planned
  counts together. Smaller error and higher coverage are preferable.
- `schema` identifies the versioned JSON layout. `scope` flags interpretive
  limits; `evidence_stage = publication_final` denotes an integrity-checked
  evaluation run, not accuracy certification.

`official_groups` counts image groups: `present` means input available, `processed` counts groups only when the required design has no unexecuted images/pairs, and `valid_inputs` counts groups whose input archive matched the input catalog (size, SHA-256, file names, and decoded image content). These counts do not establish accuracy.

## Challenge 1 results

`summary.json → challenge1` keeps three designs separate:

| Key | Design |
|---|---|
| `c1-common-setting` | One numerical setting for all 19 image series; the recorded protocol assigns a fixed or sequential reference to each series (`reference_policy`). |
| `c1-condition-fit` | Settings assigned per series in the recorded protocol for selected series; `challenge1_protocol.json` states their purpose and selection rule under `official_condition_fit_v1`. |
| `c1-official-density` | A 5 px grid for Samples 14–16; Samples 14–15 use official pointwise truth grids, whereas Sample 16 uses official commanded stage positions. |

Each design has `groups` (series summaries) and `frames` (reference image
or target comparison). The reference row has `is_reference_image = true`.
It is excluded from truth-error scoring, but group-level requested and finite
point counts include it. `metrics = null` means no numerical score is reported
for that frame. Check `quantitatively_scored` to see whether truth was assigned
and `scoring_status` to see whether scoring succeeded; a truth-assigned frame
can still have `metrics = null` when scoring fails. `failure_category` names the first of these that applies: `analysis_failed` (the image's analysis did not complete), `score_failed` (its scoring failed), `no_pointwise_truth` (a target image without truth values; not a failure). It is `null` when none applies.

| Field or family | Reading rule |
|---|---|
| `planned_comparison_count`, `success_comparison_count`, `failed_comparison_count` | Target images, excluding the reference. Failed = planned − successful; execution success does not establish accuracy. |
| `quantitative_condition_count`, `successfully_scored_quantitative_condition_count` | Comparisons with assigned truth, and those whose score was computed. A processed image can lack a score. |
| `nominal_requested_subset_point_count`, `product_subset_point_count`, `finite_subset_point_count` | Requested points, points on the output grid, and points with finite `u` and `v`, respectively. Requested minus output-grid points are edge exclusions; output-grid minus finite points are invalid output points. For a series without truth values, the report's coverage divides the sum of finite points by the sum of nominal requested points over the target-image rows (`is_reference_image = false`). |
| `requested_range_finite_density` | Finite points divided by nominal requested points, given for each frame row and each group row; higher is better. The denominator includes missing points. A group value includes the reference row, so it can differ from the report's target-image coverage. |
| `valid_fraction` in a `metrics` component | `valid_point_count` divided by `planned_point_count` for that component; higher is better. This denominator can differ from the frame's nominal requested points. In the report's Challenge 1 table, the valid / planned counts of an RMSE row are the scored component's `valid_point_count` and `planned_point_count` summed over the target images; for vector RMSE they are `vector_valid_point_count` and that count plus `vector_failed_point_count`. |
| `rmse_official_planned_denominator` | `sqrt(sum(valid error²) / N_planned)`. Missing points add no squared-error term; read with coverage. Unit follows the measured quantity. Applying this denominator outside Samples 14–15 is a SHINARI-2D convention. |
| `rmse_valid_points` | `sqrt(sum(valid error²) / N_valid)`; unlike the planned-denominator RMSE, only finite measurements enter the denominator. |
| `mean_bias`, `standard_deviation` | Mean measured-minus-truth error and spread among valid points. Bias nearer zero and smaller spread are better; component-error spread uses the population denominator. |
| `measured_angle_mean_deg`, `angle_error_mean_deg`, `angle_error_sample_standard_deviation_deg` | Each valid point's angle is `atan(hypot(u, v) / r)`, with `r` the distance from the rotation center. Rotation angle mean and point-mean angle error (measured minus known) use `valid_point_count`; angle-error sample spread uses `valid_point_count − 1`. All are in degrees; `null` when too few valid points. For an exact rigid rotation θ the formula returns atan(2·sin(θ/2)), so the mean angle error includes the offset atan(2·sin(θ/2)) − θ (about -0.112° at 10°, -0.0142° at 5°); that offset belongs to the formula and is not a measurement error. |
| `step_bias_px` | Recovered displacement step in Sample 3b (mean `v` on the plateau lower in the image minus mean `v` on the plateau higher in the image) minus the known step. The transition band is excluded; this does not measure transition width. |
| `standard_deviation_ddof`, `mean_within_line_standard_deviation`, `max_abs_line_mean_bias` | Line spread uses divisor `N_valid_in_line − standard_deviation_ddof`. Mean within-line spread averages `valid_line_count_for_noise` computable lines (px or strain); maximum absolute line bias is the largest absolute line-mean bias among the `valid_line_count_for_bias` lines whose coordinate lies in the range used for bias (x from 50 to 1995 px in Sample 14, y from 50 to 945 px in Sample 15, ends included), not an average across lines. The mean and the maximum are `null` if no line is computable. |
| `primary_mean_horizontal_u` for Sample 16 | `mean_bias_px` is `measured_mean_u_px` (the mean measured `u` over valid points) minus the commanded stage displacement expressed as image `u`. The report gives the range of the absolute value of `mean_bias_px` over the target images as the Sample 16 bias. |
| `gross_error_count` for Sample 16 | Valid points whose absolute horizontal displacement error exceeds its recorded threshold. `gross_error_fraction_of_planned` divides this count by all planned points (the planned-point denominator); invalid points are not counted as gross errors and are reported separately. This SHINARI-2D diagnostic is not a pass/fail metric. |

The `metric_family` value identifies which truth and quantity a frame uses:
uniform translation, displacement step, rotation, Sample 11b strain change,
Sample 14 or 15 pointwise fields, or Sample 16 stage-mean displacement.
Check the corresponding `metrics` object for the measured component and
valid/planned counts. In `summary.json`, the `scope` flag
`sample14_spatial_resolution_not_validated` identifies runs for which Sample 14
spatial resolution is not validated; see the result report for any recorded reason. The known values of Challenge 1 (for example a commanded translation, step, or rotation angle) are not exported; where a `metrics` object gives a measured value and its error, the known value is the measured value minus the error.

## Challenge 2 results

`summary.json → challenge2` has `pairs` (deformed or undeformed noise-floor
images), `conditions` (one star and subset size), and `stars` (group summaries).
Stars 1, 2, and 5 measure displacement; Stars 3, 4, and 6 measure
Green–Lagrange strain. The noise-free Stars 1 and 3 have no metrological
efficiency indicator (MEI). For this evaluation, a valid point requires finite
`u`, `v`, the scored field (`selected_field`: `v` for displacement stars, `eyy` for strain stars) and
zero-mean normalized cross-correlation (ZNCC), with ZNCC ≥ 0.5. This threshold
is a SHINARI-2D choice; excluded and invalid points remain in the planned count.

| Field | Reading rule |
|---|---|
| `metric_valid`, `job_metric_valid` | True means the required metric calculations for the pair or condition completed with enough valid points (at least 13 in a deformed pair, one per coefficient of the degree-12 fit, and at least 2 in a noise-floor pair). False means too few valid points or a failed calculation; for a pair, `failure_category` is then `metric_unavailable`. Neither flag means that an L10 crossing was found or that an accuracy threshold was passed. |
| `l10_px`, `spatial_resolution_status` | L10 is the spatial period (px) at the first upward crossing of 90% amplitude recovery by a fixed degree-12 polynomial fit; smaller means finer recoverable detail. Read the status table below to distinguish exact, bound-only, and unavailable values. Bound values are not exported. In `pairs`, the `l10_px` key is present only when the status is not `null`. The row of a pair whose analysis failed has neither key; all other noise-floor rows have `spatial_resolution_status = null`. |

| Status | `l10_px` | Interpretation |
|---|---|---|
| `exact_upward_crossing_observed` | Measured crossing | Within the tested period range |
| `right_censored_beyond_measured_period_range` | `null` | Lower bound beyond the range |
| `left_censored_below_measured_period_range` | `null` | Upper bound below the range |
| `null` | `null` in `conditions`; no `l10_px` key in `pairs` | No crossing estimate |

| Field | Reading rule |
|---|---|
| `fit_rmse` | RMSE of valid central-row estimates about the degree-12 polynomial fit, not pointwise error from truth. Unit follows displacement or strain. |
| `noise_sample_std_ddof1` | Noise-floor sample spread among valid central-row points; divisor `N_valid − 1`; smaller is better. |
| `mei`, `mei_status` | Noise-floor spread × L10 for displacement (px²), squared noise-floor spread × L10 for strain (strain²·px). Compare only within one quantity and image group. Requires an exact L10; bound-only and noise-free cases have no exact MEI. |
| `gross_error_count` in `conditions` | SHINARI-2D diagnostic, not an official iDICs metric: valid estimates in that condition's deformed pair whose absolute value exceeds twice `true_amplitude` (given in the deformed pair's `pairs` row). For a rate, divide by that pair's planned central-row points (`nominal_roi_subset_point_count`); invalid estimates are not counted as gross errors and are reported separately. |
| `valid_job_count`, `exact_mei_count` | Computable conditions and conditions with `mei_status = exact`, each out of `planned_subset_count`. These are completeness counts, not accuracy-pass counts. |
| `official_mean_three_lowest_mei` | Mean of the three lowest exact MEIs, denominator 3; smaller is better within one group. The aggregation procedure is documented in [the result report](README.md#how-to-read-the-results); the word `official` in the key name does not imply certification. `official_mean_three_lowest_mei_valid` requires at least three exact values; otherwise the mean is `null`. Failed and bound-only settings receive neither zero nor a penalty. |

## Settings and provenance

`settings.json` records parameters for each design and condition. A search
radius `search_range` of r searches initial template-center offsets from `−r` through `+r` px
on each image axis before subpixel refinement; a point whose correlation peak lies on the edge of that range has no value, except where the image border cuts the search window short. `icgn_fallback = "nan"`
means that a point whose subpixel refinement is not accepted has no value (no substitute estimate is used); `icgn_reject_zncc` is the lowest final ZNCC that is accepted. A false value of
`parameters_selected_after_observing_results` records that the settings were
declared before analysis; this package cannot independently verify that timing. A true value records that at least one setting was chosen after earlier results had been viewed; `parameters_selected_after_observing_results_detail`, when present, gives the run's recorded note on what was chosen. `null` means that this package does not state when the settings were chosen.
Subset size and `step_size` are in pixels; `strain_source = grid` uses output-grid gradients, and `strain_window` counts grid points per window axis. `preprocess_static_layer` enables **Static artifact removal**. `icgn_shape` is the IC-GN shape function: `affine` is first order and `quadratic` is second order. In `summary.json`, Challenge 2 `pairs` and `conditions` with `scoring_profile = gui_default_correction_off` were scored from uncorrected values; the name does not mean that every analysis parameter was at its application default.
`strain_measure` is the strain definition: `engineering` (small strain), `green_lagrange`, or `true` (logarithmic). `fixed_reference_carryover` (**Incremental initial guess**: with a fixed reference, each image's search starts from the previous image's solution, and each point's motion is compared with that of the surrounding points), `global_motion_comp` (**Global motion prediction**), and `progressive_subset` (**Use progressive analysis**) are true only when that option was used. `update_reference` is true where `reference_policy` is `sequential` (**Incremental correlation**). `adaptive_reference` is a retired option kept as recorded.
An `nmt_enabled` setting allows optional outlier-corrected values (neighborhood-median outlier check) to be computed; false means that the condition computed none. `correction_enabled = false` together with `optional_correction_arrays_are_not_the_published_scoring_view = true` records that every published score was calculated from uncorrected values, whether or not a condition also computed optional corrected values; `null` means that the run record does not establish it.

`challenge1_protocol_sha256` and `official_input_catalog_sha256` are the
SHA-256 hashes of the analysis-time `challenge1_protocol.json` and
`source_catalog.json`. A copy of either file matches its recorded hash only if it is byte-identical to the analysis-time file; analysis-time copies are not bundled separately with these results.

`provenance.json` gives the analysis version, environment, source-file
SHA-256 fingerprints, and original-run identifiers. `analysis_commit` is the commit of the source tree in which the analysis ran; it identifies that tree and need not exist in the public repository. `exporter_sha256`
identifies the exporter (`export_public_results.py`) that wrote the JSON; a later version can render the
Markdown without recalculating those results. Exporting left the original
run record unchanged (`original_campaign_is_not_modified`), and the full
execution record is not included (`full_execution_record_included` is false).
Historical source hashes describe analysis-time files and need not match a
later public checkout.

## Worked project

Check `summary.json → sample1_project → status` before opening the example.
`included_without_images` means `sample1.dicproj` holds the Sample 1 results of the
Challenge 1 common setting; the exporter always packages this case and does not select it by its results.
`omitted_incomplete_sample1` means it was not provided because that series was incomplete.
When included, `result_frame_count` gives the stored target-frame count, and `official_images` lists the official image file names: the reference image first, then the target images in `frame_ordinal` order. The reference image is not embedded;
separately obtained images can be placed in a `Sample1` folder beside the project.

For numerical use, require both `u` and `v` to be finite. Other arrays can hold
finite values at unavailable positions, and strain values there can look like valid ones; those values are **not measurements**.
Read valid/planned counts for this run from the Sample 1 common-setting `frames`
rows in `summary.json`, excluding the reference row.
