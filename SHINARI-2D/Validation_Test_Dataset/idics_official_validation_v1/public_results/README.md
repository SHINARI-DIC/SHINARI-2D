# Numerical performance of SHINARI-2D 1.28.6 on the public iDICs benchmark

SHINARI-2D 1.28.6 was evaluated on the International Digital Image Correlation Society (iDICs) 2D DIC Challenges 1.0 and 2.0 [1, 2]. Source images are available from [iDICs](https://idics.org/challenge/); they are not redistributed here. This report highlights selected results; [summary.json](summary.json) contains every released result row.

- [Design](#design)
- [How to read the results](#how-to-read-the-results)
- [Results](#results)
- [Limits and re-evaluation](#limits-and-re-evaluation)
- [References](#references)

## Design

This SHINARI-2D evaluation uses three separate designs for Challenge 1: one common numerical setting for 19 image series, a protocol-defined condition-specific setting for 9 of those series, and a dense-grid setting for Samples 14–16. Challenge 2 covers six star fields and six subset sizes. Results from different designs are not merged.

- **Challenge 1 common setting:** subset 41 px, output spacing 20 px, search radius 20 px per axis. Reference image: fixed, or the preceding image (sequential update) for Samples 8, 9, 12, 13, and 17; the recorded protocol assigns the choice per series. Sequential update still reports displacement from the first image of the series, accumulated across reference updates; a point that has no value in one image has none in the later images of that series. In the application, sequential update is **Incremental correlation**, available only in Lab Mode.
- **Challenge 1 condition-specific setting:** the recorded protocol changes the common setting per series: output spacing 5 px for Samples 3b and 11b; fixed reference and search radius 70 px for Samples 8 and 9; search radius 40 px for Samples 10, 11, and 13; fixed reference for Samples 12 and 17. Other settings equal the common setting.
- **Challenge 1 dense-grid setting:** output spacing 5 px for Samples 14–16; other settings equal the common setting. Samples 14–15 are scored on the official 5 px truth grid.
- **Challenge 2:** subset sizes 9, 19, 29, 39, 49, 59 px; output spacing 1 px; search radius 4 px per axis. Each star was analyzed at all six sizes. Stars 1, 2, and 5 are displacement fields and Stars 3, 4, and 6 are strain fields; Stars 1 and 3 are noise-free.

Every design used template matching with inverse-compositional Gauss–Newton (IC-GN) subpixel refinement and fifth-order B-spline interpolation. The IC-GN shape function was first-order (affine) in every Challenge 1 design and second-order (quadratic) in Challenge 2. The recorded strain settings use output-grid gradients over a 5 × 5 grid-point window in every design.

In Challenge 1, **Incremental initial guess**, **Global motion prediction**, and **Use progressive analysis** were off for every condition. **Incremental initial guess** keeps the reference image fixed, starts each image's search from the previous image's solution, and compares each point's motion with that of the surrounding points; it is a different option from sequential update. In Challenge 2, **Global motion prediction** and **Use progressive analysis** were off for every condition. The Challenge 2 procedure does not use **Incremental initial guess**, and its settings have no entry for that option.

Processing: Gaussian blur 0.0 px; local contrast enhancement off; static artifact removal off; GPU analysis off. Published scores use uncorrected displacement and strain; optional outlier-corrected values were not used. Recorded parameters are in [settings.json](settings.json).

The recorded plan says the Challenge 2 IC-GN shape function was chosen after earlier results had been viewed; settings.json keeps the full recorded note (`parameters_selected_after_observing_results_detail`), and the [re-evaluation guide](../README.md#challenge-2-shape-function) describes the comparison.

## How to read the results

- Displacement and spatial periods are in image pixels (px); rotation is in degrees. Strain is dimensionless. Challenge 1 strain errors compare saved strain arrays with the official commanded strain fields. Challenge 1 strain is small strain. Challenge 2 strain is Green–Lagrange strain.
- Smaller root-mean-square error (RMSE) is better. Every RMSE in this report sums squared errors over valid points but divides by planned points, so missing points add no squared-error term; read each RMSE with its coverage. Applying this denominator outside Samples 14–15 is a SHINARI-2D convention. Vector RMSE is sqrt(sum(u error² + v error²) / N_planned), summed over points where both components are valid. A maximum or a range in the Challenge 1 table is taken over the target images of the series.
- Coverage is valid / planned point-comparisons; one grid point in 20 target images counts 20 times. A point is valid when the values being scored are finite. With the recorded analysis settings, a point for which the analysis accepts no match has no value (`icgn_fallback = "nan"`); among its acceptance checks, the final zero-mean normalized cross-correlation (ZNCC) must be at least 0.5 (`icgn_reject_zncc`). Challenge 2 scoring also requires finite `u` and `v` and ZNCC of at least 0.5; this threshold is a SHINARI-2D choice. Higher coverage means fewer missing results, not necessarily greater accuracy.
- The 90% recovery period (L10) is where a fixed degree-12 polynomial fit first recovers 90% of the imposed amplitude as spatial period increases, using measured values along the central image row (vertical displacement `v` for Stars 1, 2, and 5; vertical normal strain `eyy` for Stars 3, 4, and 6) versus spatial period as in the procedure of reference [2]. Smaller is better; a crossing beyond the tested range is a lower bound. Noise-floor spread is the sample standard deviation (denominator N_valid−1) of the same quantity along the same row of the undeformed image pair.
- Metrological efficiency indicator (MEI), Eq. (3) of reference [2], is noise-floor spread × L10 for displacement (px²), or squared noise-floor spread × L10 for strain (strain²·px). Smaller is better only within the same quantity and image group. The group value averages the three lowest exact MEIs (L10 determined within the tested range), as reference [2] does for each code; bound-only and unavailable values are omitted.

## Results

### Challenge 1

| Case | Design | Recorded result |
|---|---|---|
| Low-noise translation, Sample 1 | Common setting | maximum vector RMSE 0.00241 px; valid 11,501 / 11,520 point-comparisons |
| High-noise, low-contrast translation, Sample 2 | Common setting | maximum vector RMSE 0.160 px; valid 11,421 / 11,520 point-comparisons |
| Rotation, Sample 8 (10° known) | Common setting | point-mean angle error at the stated target angle (measured minus known) -0.112°, where an exact 10° rotation would score -0.112° under the official angle formula (see below); valid 523 / 576 points |
| Displacement step, Sample 3b | Common setting | 5 steps with known truth values; maximum absolute step bias 0.000905 px; valid 2,640 / 2,640 plateau points |
| Strain sign change, Sample 11b | Common setting | horizontal displacement RMSE 0.00224–0.00670 px; horizontal strain RMSE 0.0000344–0.000879; valid 2,880 / 2,880 point-comparisons |
| Known sinusoidal field, Sample 14 | Dense grid | horizontal displacement RMSE 0.00965–0.0128 px; horizontal strain RMSE 0.000439–0.000682; valid 117,000 / 117,000 point-comparisons |
| Known gradient field, Sample 15 | Dense grid | vertical displacement RMSE 0.0469–0.0511 px; vertical strain RMSE 0.00593–0.00596; valid 538,432 / 538,432 point-comparisons |

The rotation score uses the official per-point angle formula atan(|d|/r) (displacement magnitude |d|, distance r from the rotation center), which for an exact rigid rotation θ returns atan(2·sin(θ/2)) rather than θ. At 10° this formula offset is -0.112° and is not DIC error; the recorded mean angle error differs from it by 0.0000599°.

Sample 13, an experimental laser-weld tensile sequence, yielded finite displacement at 2,436 / 173,400 (1.40%) planned point-comparisons under the common setting and 100,996 / 173,400 (58.24%) under the condition-specific setting. No pointwise truth is available, so this is a coverage comparison, not an accuracy comparison. Other truth-free common-setting results: Sample 10: 2,433 / 5,184 (46.93%); Sample 11: 2,288 / 5,184 (44.14%); Sample 12: 9,480 / 9,900 (95.76%); Sample 17: 60,059 / 61,105 (98.29%) planned point-comparisons; these counts do not identify the cause of missing results.

Sample 16 used the separate dense grid: 51,125 / 51,300 point-comparisons were valid. Its absolute field-mean horizontal displacement bias was 0.000581–0.00923 px across the 10 target images. A SHINARI-2D diagnostic counted 477 valid points (0.93% of planned point-comparisons) whose horizontal displacement differed from the commanded stage displacement by more than 0.1 px; missing points were counted separately.

### Challenge 2

In Challenge 2, 94,810 of 94,812 planned central-row points in the deformed images and 71,206 of 71,208 in the undeformed noise-floor images were valid. The rows below give the smallest and largest tested subset for two fields; all six subset rows per group are in summary.json.

| Field | Subset | L10 | Noise-floor spread |
|---|---:|---:|---:|
| Displacement, Star 5 | 9 px | 25.5 px | 0.0466 px |
| Displacement, Star 5 | 59 px | 71.9 px | 0.00470 px |
| Strain, Star 6 | 9 px | 21.5 px | 0.0130 (dimensionless) |
| Strain, Star 6 | 59 px | 70.9 px | 0.000490 (dimensionless) |

Across the six tested subset sizes in Star 5 and Star 6 (whose spatial-period range extends to 300 px), larger subsets gave lower noise-floor spread and a longer 90% recovery period, except that in Star 5 the 90% recovery period at 19 px (24.9 px) was not longer than at 9 px (25.5 px). In neither field was one tested size both the least noisy and the best at recovering fine spatial detail. This observation applies only to these two benchmark fields and does not define a universally optimal subset size.

| Noisy group | Mean of three lowest exact MEIs | Subset conditions with exact MEI / planned |
|---|---:|---:|
| Displacement, Star 2 | 0.336 px² | 6 / 6 |
| Displacement, Star 5 | 0.345 px² | 6 / 6 |
| Strain, Star 4 | 0.0000285 strain²·px | 6 / 6 |
| Strain, Star 6 | 0.0000281 strain²·px | 6 / 6 |

36 of 36 subset conditions gave an L10 within the tested period range; 0 gave only a lower bound; 0 were unavailable.

## Limits and re-evaluation

Under the Challenge 1 common setting, 135 / 146 target-image comparisons with known truth values were scored; 11 were unavailable (all 3 target images of Sample 14 and all 8 of Sample 15). These analyses ran to completion, but the common-setting output grid (20 px spacing) did not cover the official 5 px evaluation grid. The dense-grid design scored those cases separately; its results do not replace the unavailable common-setting scores.

A SHINARI-2D large-value diagnostic, which is not an official iDICs metric, flagged 4 of 94,812 planned central-row points in the deformed images (0.00422%) as exceeding twice the known amplitude; the 2 unavailable estimates were counted separately. Flagged valid points remain in the fit and valid count.

The application's Standard Mode (the default) always uses **Incremental initial guess**; this benchmark did not, so each Challenge 1 fixed-reference result matches one target image to the reference independently of the other images. The effect of that difference on the scores was not measured. The application's default **Shape function:** setting is **First order**; Challenge 2 used **Second order**.

Sample 14 spatial resolution is withheld. For the anonymized participant code “Code A”, the values published in Table 6 of reference [1] differ from the values obtained by applying the procedure of the officially distributed analysis script to that participant's submitted results. It is therefore unclear which of the two a newly calculated value should be compared with, and this evaluation reports none rather than choose. The submitted results used for this recomputation are not bundled here, so the disagreement cannot be checked from this package.

Experimental sequences without pointwise truth show coverage only. The scores are descriptive point estimates without confidence intervals; grid points and frames are repeated observations, not independent specimens. No numerical pass/fail threshold was set, and this benchmark does not test installation, the graphical interface, or batch operation.

Scores were calculated with SHINARI-2D 1.28.6; see [provenance.json](provenance.json) for the analysis version and source fingerprints.

Use the [re-evaluation guide](../README.md) with separately obtained official images. A new run evaluates the release it is run on and writes its own records; it does not recreate the files in this folder byte for byte. Raw point arrays (other than those in the Sample 1 worked example below) and the full execution record are not included. See [settings.json](settings.json) for the recorded settings and [DATA_DICTIONARY.md](DATA_DICTIONARY.md) for units, status, and missing-value rules.

[sample1.dicproj](sample1.dicproj) is an image-free numerical worked example of the Sample 1 results under the common setting. Opened without the images, the application offers **Show results only**, which shows, plays, and exports these results without a background image. To display the results over the images, place the separately obtained official images in a folder named Sample1 beside the project; its first image is the reference.

## References

1. Reu, P. L., Toussaint, E., Jones, E., et al. “DIC Challenge: Developing Images and Guidelines for Evaluating Accuracy and Resolution of 2D Analyses.” *Experimental Mechanics* 58, 1067–1099 (2018). [doi:10.1007/s11340-017-0349-0](https://doi.org/10.1007/s11340-017-0349-0).
2. Reu, P. L., Blaysat, B., Andó, E., et al. “DIC Challenge 2.0: Developing Images and Guidelines for Evaluating Accuracy and Resolution of 2D Analyses: Focus on the Metrological Efficiency Indicator.” *Experimental Mechanics* 62, 639–654 (2022). [doi:10.1007/s11340-021-00806-6](https://doi.org/10.1007/s11340-021-00806-6).
