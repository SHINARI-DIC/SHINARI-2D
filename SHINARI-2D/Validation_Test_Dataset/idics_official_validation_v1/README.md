# Re-evaluate SHINARI-2D with the iDICs 2D DIC Challenges

The International Digital Image Correlation Society (iDICs) publishes shared
test images for digital image correlation (DIC). The
[result report](public_results/README.md) records an evaluation of
**SHINARI-2D 1.28.6** on all 19 image series in 2D DIC Challenge 1.0 and all six
star-image groups in Challenge 2.0. Under the SHINARI-2D
[common setting](public_results/README.md#design) for Challenge 1, those 19
series yield 232 reference-to-target comparisons. This guide shows how to run
the same evaluation procedure on a public release. A new run evaluates that
release and writes its own records; it does not recreate the bundled files byte
for byte.

## Contents

- [Challenge 2 shape function](#challenge-2-shape-function)
- [Get the official inputs](#get-the-official-inputs)
- [Prepare and run](#prepare-and-run)
- [Performance settings for the full-field and strain tests](#performance-settings-for-the-full-field-and-strain-tests)
- [Read the results](#read-the-results)

## Challenge 2 shape function

Inverse-compositional Gauss–Newton (IC-GN) refinement describes the
displacement inside each subset with a shape function. The procedure analyzes
every Challenge 2 star and subset size with the second-order (quadratic) shape
function. The Challenge 1 runs in the result report use the first-order
(affine) function.

The second-order function was selected for Challenge 2 after comparing
preliminary results on Stars 5 and 6. Challenge 2.0 asks for results at 1 px
spacing but does not prescribe a shape function, and some participating codes
used second-order functions. The choice of primary strain score for comparison
with other codes was also made after examining those preliminary results. That
comparison uses noise × period² to reproduce Fig. 13 of the Challenge 2 paper
and reports noise² × period from Eq. (3) alongside it. Here noise is the strain
standard deviation on the undeformed pair, and period is the spatial period at
90% amplitude recovery. Each run records both choices in its settings.

Challenge 2 summarizes each code with the metrological efficiency indicator
(MEI), which combines measurement noise with spatial resolution; lower is
better. In SHINARI-2D development runs that compared the two shape functions
under the same procedure, the second-order function lowered the Star 5
displacement MEI (the mean of the three lowest values among
the six subset sizes) from 0.594 to 0.345 px². It raised the Star 6 strain MEI
from 1.86 × 10⁻⁵ to 2.81 × 10⁻⁵ strain²·px: that MEI, defined by Eq. (3) of the
Challenge 2 paper, squares the noise, and the roughly doubled strain noise
outweighed the finer spatial resolution. The bundled results, which use the
second-order function, match both second-order values. The same
shape function is used for all six stars.

The second-order function resolves shorter spatial periods, which the MEI
rewards, but it is not more accurate in every case. In SHINARI-2D CPU tests of
translation, rotation, and uniform deformation with incremental initial guess
and equal subset sizes (33–57 px), its displacement error was about 1.9 times
that of the first-order function. New analyses in the application therefore
still default to the first-order function.

## Get the official inputs

Download the images and truth data from the [iDICs Challenge
page](https://idics.org/challenge/): [Challenge 1.0
files](https://drive.google.com/drive/folders/1tNUKPJ7UJOm23JhERtkrIy5gSBiwV3Dj)
and [Challenge 2.0
files](https://drive.google.com/drive/folders/1ASWZZZjV1SPnjiFncb5ofOtfrrRfFhSw).
The dataset designs and original assessment methods are described in the
[Challenge 1 paper](https://doi.org/10.1007/s11340-017-0349-0) and [Challenge 2
paper](https://doi.org/10.1007/s11340-021-00806-6). These third-party files
are not included here.

Place the downloads under
`Validation_Test_Dataset/idics_official_validation_v1/work/official_downloads/`
as shown below. Keep image archives as ZIP files. For image and truth inputs,
use the names and revisions in [source_catalog.json](source_catalog.json); the
runner checks their SHA-256 file fingerprints and image content. A mismatch
stops verification; obtain the recorded revision before retrying.

```text
work/official_downloads/
  challenge_1/
    2D Challenge 1.0 set descriptions.xlsx
    2D-DIC-Challenge-Matlab-Analysis.zip
    Sample1.zip                 (and the other listed Sample archives)
  challenge_2/
    Star1NoNoise.zip            (and the other listed Star archives)
  challenge_2_participant_results/Results/
    DisplacementResults_Star6/
    StrainResults_Star5/
```

A complete run also needs all **54 official participant-result files**,
including two empty files, from the `Results` folder of the Challenge 2.0
files. Place them in the last two folders and preserve their original names:
the official `Star6` displacement folder contains Star 5 results, and the
`Star5` strain folder contains Star 6 results. These files are used only to
recalculate reference values locally; their contents are not published.
They are checked in the final stage for expected file names, empty files, and
readable contents. Their hashes are recorded locally; these files are not in
`source_catalog.json` and are not compared with known official hashes.

## Prepare and run

Use Windows PowerShell from a clean Git checkout of the public release you
want to evaluate. From the outer repository root, run `.\setup.bat`, then
move into the inner product folder. All paths below are relative to that
product folder, including the official-input location shown above.

```powershell
Set-Location .\SHINARI-2D
$env:PYTHONUTF8 = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
$shinariPython = "$env:LOCALAPPDATA\SHINARI-2D\venv\Scripts\python.exe"
& $shinariPython -m pip install -r .\requirements-test.txt
$validationRunner = 'Validation_Test_Dataset/idics_official_validation_v1/run_official_validation.py'
& $shinariPython -B $validationRunner publication-final --dry-run --run-id p001
```

Choose an unused run ID. The dry run checks the planned stages, checkout, and
output path lengths, but does **not** verify downloads. It prints a JSON
report and can exit without an error even when a condition is unmet; before
starting, check that `publication_final_gate.currently_satisfied` and
`output_path_budget.within_limit` are both `true`. Use a shorter
checkout path or run ID if the output paths exceed the Windows limit. Once
the checkout and path checks pass, start the full run:

```powershell
& $shinariPython -B $validationRunner publication-final --run-id p001
```

The full run verifies the image archives and
Challenge 1 truth inputs, then runs the product tests selected by
`scripts\run_tests.ps1 -Full` and the validation tests. Image analysis starts
only if those checks pass on the unchanged checkout. Leave the checkout and
inputs unchanged while it runs. Results go to
`Validation_Test_Dataset/idics_official_validation_v1/work/runs/p001/`.
The current folder, the `$env:` settings, `$shinariPython`, and
`$validationRunner` apply only to the current PowerShell session; in a new
session, move into the inner product folder and run those lines again before
the commands below. If interrupted, resume that run:

```powershell
& $shinariPython -B $validationRunner --resume `
  'Validation_Test_Dataset/idics_official_validation_v1/work/runs/p001'
```

From the same unchanged checkout, export a completed run to a new, image-free
folder:

```powershell
& $shinariPython -B Validation_Test_Dataset/idics_official_validation_v1/export_public_results.py `
  Validation_Test_Dataset/idics_official_validation_v1/work/runs/p001 `
  --output Validation_Test_Dataset/idics_official_validation_v1/work/public_exports/p001
```

## Performance settings for the full-field and strain tests

Two additional runs use application settings selected after examining results
on the challenge images. They keep the original runs available for comparison.
The Challenge 1 run measures horizontal displacement and strain in Sample 14,
and vertical displacement and strain in Sample 15. It uses the same settings
across all deformation levels within each sample and evaluates each point on
the paper's 5 px grid. See the preset in
[challenge1_protocol.json](challenge1_protocol.json) for subset sizes, strain
windows and regularization strengths.

For each deformation level, compare the displacement and strain RMSE and
the number of valid points on the evaluation grid. Sample 15 also reports
the displacement standard deviation within each image row. That statistic
includes rows outside the full-field RMSE region and can increase even when
the RMSE on the evaluation grid decreases.

Run these commands from the inner product folder after preparing the environment
and downloading the official inputs. Choose an unused run ID and output file.

```powershell
$kit = 'Validation_Test_Dataset/idics_official_validation_v1'
& $shinariPython -B "$kit/run_challenge1.py" --profile full --sets sample14,sample15 --settings-preset precision_full_field_v1 --run-id perf_c1
& $shinariPython -B "$kit/run_performance_strain.py" --backend gpu --output "$kit/work/runs/perf_strain.json"
& $shinariPython -B "$kit/run_performance_strain.py" --backend gpu --profile short-period --stars 6 --output "$kit/work/runs/perf_short.json"
```

The second command uses the product's GPU implementation for correlation and
IC-GN. Select `--backend cpu` for a CPU run. It measures Stars 3, 4 and 6 with a
quadratic shape function, fifth-order B-spline interpolation, and each requested
subset width (9, 19, 29, 39, 49 and 59 px). Each target is compared to the
original reference. The analysis computes a 151-row displacement grid at 1 px
spacing, regularizes it in both directions and takes the central row of the
resulting Green–Lagrange strain. The strain window is 1. The default
`balanced` profile uses a curvature regularization strength of 2500. The
`short-period` profile uses 600 to retain more of the short-wavelength
signal. On this 1 px grid the corresponding **90% wavelength [px]**
settings are 76.93 px and 53.83 px, respectively. These values describe the
regularization filter alone. The JSON also gives the measured wavelength at
90% amplitude recovery for the complete analysis at each subset size.
Use one profile for both strain scores when reporting results. The
`short-period` profile was selected using Star 4 after preliminary results
for Star 6 had been examined.

For each subset the JSON records the noise standard deviation on the
undeformed pair and the spatial period at 90% amplitude recovery on the
deformed pair. Star 3 has no added noise pair and reports spatial response
only. For Stars 4 and 6 the file also reports both published combinations:
noise × period² (Fig. 13) and noise² × period (Eq. 3). Each score uses its own
three lowest values among the six widths. The same analysis settings produce
both scores. A run restricted with `--stars` or `--subsets` records its actual
coverage. Source images and participant results remain available from the
[iDICs Challenge](https://idics.org/challenge/).

## Read the results

For a new run, open `README.md` in the export folder selected above; that folder
also contains its summaries, settings, provenance, and data dictionary.

For the bundled results, start with the
[result report](public_results/README.md). The full summaries,
settings, and analysis provenance are in `public_results/summary.json`,
`public_results/settings.json`, and `public_results/provenance.json`. The
[data dictionary](public_results/DATA_DICTIONARY.md) defines their measures,
units, and missing values. The recorded analysis revision in the provenance
file is not a commit in the public repository; raw point arrays and the full
execution record are not included.

These descriptive results apply only to the recorded images, settings, and
version; before comparing a new run with them, read the report's
[limits](public_results/README.md#limits-and-re-evaluation) and the data
dictionary's rules for missing values and planned-point denominators.
