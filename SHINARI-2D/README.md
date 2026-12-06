# SHINARI-2D

<p align="center">
  <img src="assets/logo/SHINARI-2D-logo-official.png" width="180" alt="SHINARI-2D logo">
</p>

**Measure and review in-plane displacement and strain from experimental images.**

**English** | [日本語の導入ガイド](GETTING_STARTED_JA.md)

SHINARI-2D is an open-source Windows application for two-dimensional digital image correlation (DIC). It compares image patterns before and after deformation to estimate motion and strain. You can prepare images, run an analysis, inspect the results, and export figures and data through its graphical interface. It accepts videos, numbered images, and multi-page TIFF files.

**Version 1.28.6**

<p align="center">
  <img src="assets/screenshots/en/main_results.png" width="840" alt="SHINARI-2D window showing a strain heatmap over a speckle image with settings on the left"><br>
  <sub>Analysis of synthetic images of a block pressed down at the center of its top face, generated from a formula and not included with SHINARI-2D. The heatmap over the image shows <b>Eyy</b> (normal strain in y).</sub>
</p>

## Contents

- [Install and try it](#install-and-try-it)
- [Workflows](#workflows)
- [Measurement evidence and limits](#measurement-evidence-and-limits)
- [Storage and updates](#storage-and-updates)
- [Reports and security](#reports-and-security)
- [Software tests](#software-tests)
- [Citation and license](#citation-and-license)

## Install and try it

You need 64-bit Windows 10 version 1809 or later, or Windows 11, and standard x64 CPython 3.14. Setup accepts any Python 3.14 maintenance release. Native ARM, 32-bit, and free-threaded Python builds are unsupported. Some older CPUs and virtual machines lack instructions required by the numerical libraries. A GPU is optional.

1. Normally, get the Portable ZIP (the distribution ZIP you extract and run) from [Releases](https://github.com/SHINARI-DIC/SHINARI-2D/releases). The Portable filename for this version is `SHINARI-2D-v1.28.6-Windows-Portable.zip`. A source ZIP from **Code → Download ZIP** reflects the repository at that time and may differ from the released version. Extract the whole ZIP into a writable folder; do not run it from File Explorer's compressed-folder view. In the extracted folder, `setup.bat` is the only file you open; a short installation note is beside it, and the `SHINARI-2D` folder holds the application and this guide.
2. Double-click `setup.bat` in the extracted folder. First-time setup needs internet access. If x64 Python 3.14 is missing, setup tries to install it with winget. If that fails, open the [Windows page of python.org](https://www.python.org/downloads/windows/), choose the Python 3.14.x "Windows installer (64-bit)", select **Add python.exe to PATH** in the installer, then run setup again.
3. When setup finishes, it starts SHINARI-2D; when the SHINARI-2D window appears, setup has succeeded. The bundled sample opens on first launch. Later, or if the window does not appear, start from the desktop shortcut or `Start_SHINARI-2D.bat` in the `SHINARI-2D` folder.

<p align="center">
  <img src="assets/screenshots/en/first_launch.png" width="720" alt="SHINARI-2D window with the bundled sample open on first launch"><br>
  <sub>On first launch, SHINARI-2D opens the bundled sample and shows <b>ε_zz (linear)</b>, the out-of-plane strain estimated by assuming constant volume. The sample's displacement is defined by a formula, not measured.</sub>
</p>

SHINARI-2D starts in Japanese; the screenshots in this guide show the English interface. To switch, choose **設定 (Settings) → 言語 / Language → English** (or **Français**), then **はい** (Yes) when asked whether to restart now. If you choose **いいえ** (No), the new language appears at the next start.

If SHINARI-2D asks you to choose **標準解析** or **研究モード** before you can switch, choose **標準解析** (Standard Mode). The sample opens only on first launch, so it does not reopen after the restart; to open it again, choose **File → Load project (.dicproj)…** and select the project in `samples`.

If the launcher finds that the environment is missing or needs repair, it opens setup automatically. Setup may download Python and packages as described above.

On a PC where setup detects an NVIDIA GPU, setup also prepares the GPU environment and checks that it can run SHINARI-2D on that PC. GPU processing requires an NVIDIA GPU of the Turing generation or later (compute capability 7.5 or higher) and NVIDIA driver 580 or later.

After the setup check, the GPU can run fixed-reference analyses, with or without **Incremental initial guess**, using parabolic, Gaussian, or IC-GN subpixel registration, as well as Lab Mode **Incremental correlation** with IC-GN. All of these analyses can also use **Global motion prediction** (Lab Mode). Progressive analysis (Lab Mode) requires a fixed reference without **Global motion prediction** and can also be combined with **Incremental initial guess**. Optional muDIC runs on the CPU. The **Compute device** section of the built-in detailed manual lists the supported image types and settings. With **Compute device:** set to **Auto**, the analysis uses the CPU when these conditions are not met; with **GPU required**, SHINARI-2D reports the reason and the analysis does not start.

Even with a supported method, some inputs, including an averaged reference image with identical pixel values throughout a local region, may be unsupported on the GPU; Auto discards all partial GPU results and restarts from the first selected frame on the CPU, while GPU required reports an error and ends the analysis.

Setup checks that the GPU measures known displacements, including fractions of a pixel, in three images (a reference and two shifted images) analyzed with **Incremental initial guess** and IC-GN. Setup reuses a valid passing result for this PC. If a previous GPU check still lists failed methods, setup repeats the check, including those methods. Initial GPU preparation can take longer. Repeat setup after changing the GPU or its driver. CPU analysis remains available if the GPU check fails. To set up without the GPU preparation, open PowerShell in the `SHINARI-2D` folder and run the command below instead of `setup.bat`; run `setup.bat` later if you want to use the GPU.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -SkipGpuSetup
```

Use the sample to learn the controls; its displacement was prescribed rather than measured from the images. See the [sample guide](samples/README.md). When you open your own images in the sample's tab, its analysis and image-processing settings return to the defaults, unless you have loaded an analysis preset from the File menu or saved the sample as your own project. In those cases, the current settings are kept. Set up the analysis after opening your input.

To run a batch, first open your own input on the **Single analysis** tab or load batch settings from a file. The built-in **Help** tab explains the full workflow.

Setup downloads packages under their [third-party license terms](THIRD_PARTY_LICENSES.md). When installing Python through winget, setup accepts the installer and source agreements automatically.

Most setup messages are in Japanese; step headings and messages for common failures also include English. If setup or startup fails:

- **Components cannot be downloaded:** check the internet connection and run `setup.bat` again. On a managed PC, ask the administrator about network restrictions.
- **The disk is full or a file cannot be written:** close SHINARI-2D, then check free space and write permission for the extracted folder, `%LOCALAPPDATA%`, and `%TEMP%`.
- **A display or calculation component cannot be loaded:** restart the PC and run `setup.bat` again. If that does not help, ask the administrator to check the Microsoft Visual C++ 2015–2022 Redistributable (x64) and application restrictions.
- **Checking startup components stays on screen:** click **Cancel**. The check also stops by itself after 2 minutes and shows what to do.

## Workflows

In **Standard Mode** (the default), you choose a reference image and, optionally, a region to measure. A new custom reference averages the first 10 images, or all available images when there are fewer than 10; saved and manually selected ranges are retained. SHINARI-2D then matches local image patterns, estimates subpixel displacement, calculates several strain measures, and lets you review the results, save the project, and export them. Keep raw and corrected results separate when judging the effects of processing. A high correlation value alone does not prove that displacement or strain is accurate.

To analyze images, follow these steps. The screenshot below shows step 2 on the bundled synthetic images (`samples/SHINARI-Logo-2D.tif`); the results screenshots that follow show other synthetic images that are not included with SHINARI-2D.

1. Open a video, a TIFF file, or an image folder on the **Input** tab. The same tab sets the frame range and **Scale mm/px:**.
2. At the bottom of the **Input** tab, turn on **Enable ROI**, click **Pick rectangle**, and drag over the region to measure on the image.
3. Check **Subset:** (width in px of the square patch that is matched), **Step size:** (spacing between measurement points), and **Search range:** (how far each patch is searched for its match) on the **Analysis** tab.
4. Click **Start analysis** on the **Run** tab. The export buttons are on the same tab.

<p align="center">
  <img src="assets/screenshots/common/step_region.png" width="380" alt="Speckle image with a rectangle drawn around the region to measure"><br>
  <sub>Step 2: a rectangle drawn around the region to measure on the bundled synthetic images.</sub>
</p>

<p align="center">
  <img src="assets/screenshots/en/results_view.png" width="787" alt="Heatmap with the frame slider, playback buttons, and display controls"><br>
  <sub>Results: play the frames, choose the quantity in <b>Field:</b>, and set the color range in <b>Colorbar:</b>.</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center" valign="top"><img src="assets/screenshots/common/playback.gif" width="380" alt="Animation of the strain heatmap changing from frame to frame"><br><sub>Playback through the frames.</sub></td>
    <td width="50%" align="center" valign="top"><img src="assets/screenshots/common/exported_image.png" width="380" alt="Exported image with the heatmap and its colorbar"><br><sub>Image written by <b>Export image</b>. In the colorbar title, measure=engineering means <b>Small strain</b>.</sub></td>
  </tr>
</table>

<p align="center">
  <img src="assets/screenshots/en/time_series.png" width="840" alt="Three measurement points marked on the strain heatmap, with the Subset time series window in front showing one curve for each point"><br>
  <sub>Right-click a point on the image in the results to open the <b>Subset time series</b> window, which plots the values at the nearest measurement point over the frames. Ctrl+right-click adds more points. Each chosen measurement point is marked on the image; with two or more points, each mark has the color of its curve.</sub>
</p>

<table>
  <tr>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/field_exx.png" width="216" alt="Exx (normal strain in x)"><br><sub>Exx (normal strain in x)</sub></td>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/field_eyy.png" width="216" alt="Eyy (normal strain in y)"><br><sub>Eyy (normal strain in y)</sub></td>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/field_exy.png" width="216" alt="Exy (shear strain)"><br><sub>Exy (shear strain)</sub></td>
  </tr>
  <tr>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/field_e1.png" width="216" alt="ε1 (maximum principal strain)"><br><sub>ε1 (maximum principal strain)</sub></td>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/field_e2.png" width="216" alt="ε2 (minimum principal strain)"><br><sub>ε2 (minimum principal strain)</sub></td>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/field_theta.png" width="216" alt="θ_p (principal-axis angle)"><br><sub>θ_p (principal-axis angle; noisy where the strain is small)</sub></td>
  </tr>
  <tr>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/field_corr.png" width="216" alt="Correlation (pattern similarity)"><br><sub>Correlation (pattern similarity; colors span 0.93 to 1)</sub></td>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/field_u.png" width="216" alt="U (displacement in x)"><br><sub>U (displacement in x)</sub></td>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/field_v.png" width="216" alt="V (displacement in y)"><br><sub>V (displacement in y)</sub></td>
  </tr>
  <tr>
    <td colspan="3" align="center"><sub>Main quantities in <b>Field:</b>; each panel has its own color range. When <b>Incompressibility mode</b> in Lab Mode is on (it is on in the bundled sample), ε_zz, the out-of-plane strain estimated by assuming constant volume, is added. With <b>Formula:</b> set to <b>Linear approximation</b>, γ_eq (equivalent shear strain) is also added.</sub></td>
  </tr>
</table>

<table>
  <tr>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/mode_heatmap.png" width="216" alt="Heatmap"><br><sub>Heatmap</sub></td>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/mode_centers.png" width="216" alt="Subset center (tracked position)"><br><sub>Subset center (tracked position)</sub></td>
    <td width="33%" align="center" valign="top"><img src="assets/screenshots/common/mode_vectors.png" width="216" alt="Displacement vector"><br><sub>Displacement vector</sub></td>
  </tr>
  <tr>
    <td colspan="3" align="center"><sub>Examples of the display modes in <b>Display:</b> (part of the image, enlarged).</sub></td>
  </tr>
</table>

Standard Mode keeps the selected reference image fixed. Each point starts the next match from its previous solution (**Incremental initial guess**). With **Replace outliers only**, Standard Mode can fill flagged points when enough neighboring displacements are available; a filled value is an estimate, not a new image measurement. Raw results stay unchanged.

When moving to another PC, keep both the project (`.dicproj`) and the original video or image sequence. The project contains the reference image and measured results, but does not store every source frame. If the source images are not found after the move, press **Show results only** in the dialog that follows loading to show and play the saved results. To use the source images again, click **Locate source images…**, choose the moved folder (or the video or multi-page TIFF file), and save the project to remember the new location.

To use image evidence for outlier correction, switch to **Lab Mode**, select CPU and fixed-reference IC-GN with B-spline 3 or 5, and turn off **Incremental initial guess**, progressive analysis and **Global motion prediction** before running. Under these settings the software can refine up to three image matches at each outlier or missing point. Correction applies the saved matches, checks the field again, and uses a local polynomial fit for remaining outliers. Without enough usable neighbors, a point keeps its previous value, including a missing value. If you change **Outlier threshold:** after analysis and a point that was not checked during analysis becomes an outlier, the whole frame uses the polynomial fit. Rerun with that threshold to prepare image matches. A fitted point retains its raw correlation; that value does not measure the quality of the fit.

In Lab Mode, **Incremental correlation** uses the preceding image as the reference and accumulates displacement from one image to the next. **Incremental initial guess** keeps the original reference pattern; only the starting solution moves. **Global motion prediction** can center the search on a position predicted from the motion of the image as a whole. Optional muDIC provides full-field analysis.

When a result frame still needs correction or strain conversion, the application prepares it in the background while keeping the previous completed frame visible. The image, values, displayed frame number, and graph cursor refer to the same completed frame; heavy calculations can still delay image updates. While all frames are being calculated, the progress appears at the top left of the view.

The **Optimization** tab compares subset sizes by the share of points with usable matches. The comparison uses Gaussian peak fitting, even when you have selected IC-GN for analysis. The share is not a measure of accuracy and cannot tell you which shape function best recovers displacement or strain. The suggested size is not applied automatically. The built-in Help explains the comparison.

<p align="center">
  <img src="assets/screenshots/en/optimization.png" width="720" alt="Chart comparing subset sizes"><br>
  <sub><b>Subset comparison</b> window from the <b>Optimization</b> tab.</sub>
</p>

When you enable **Regularize displacement** on a uniform grid, enter the **90% wavelength [px]** in image pixels. For example, at 50 px, a sinusoidal displacement with a 50 px period along a grid axis retains 90% of its amplitude after regularization in the grid interior. Choose a shorter wavelength to preserve finer deformation. Stepping down once from the shortest wavelength selects **All ≥90%** and sets the regularization weight to zero. When you open an older project or preset, the application displays the wavelength corresponding to its saved regularization coefficient.

<p align="center">
  <img src="assets/screenshots/en/image_processing.png" width="720" alt="Image processing window with the original and processed images side by side"><br>
  <sub>Image processing window, opened with <b>Open image processing window…</b> on the <b>Image processing</b> tab: compare <b>Original</b> and <b>Processed</b> while building the processing steps.</sub>
</p>

`Start_Preprocess.bat` in the `SHINARI-2D` folder opens image processing without the analysis window. **Batch** on its toolbar applies a pipeline to multiple folders of numbered TIFF images. The command-line tool also accepts video and multi-page TIFF input. In PowerShell, from the `SHINARI-2D` folder:

```powershell
& "$env:LOCALAPPDATA\SHINARI-2D\venv\Scripts\python.exe" .\scripts\preprocess_batch.py --help
```

Use `--preset` to pass a pipeline saved in the image processing window. The tool writes TIFF files and, unless `--no-avi` is given, a review AVI. By default, the TIFF files hold 32-bit floating-point values. When **Save as 16-bit integers** is turned on in the pipeline's **Flat-field correction (I/I0)** step, they hold compressed 16-bit integers instead; dividing each stored value by the scale reported for the series gives the ratio to the flat-field image. When the applied steps include **Fixed 16-bit OD encoding**, the TIFF files hold 16-bit integers Q; the processed value is S = (Q − offset) / scale, which is (Q − 32768) / 4096 with the initial settings.

`--tiff-folder` writes one TIFF file per frame for each `--inputs` sequence. `--frame-start` and `--frame-end` limit the exported frames (1-based; an end of 0 means the last frame). `--bg-path` replaces the background image or folder of the **Optical density (OD)** or **Flat-field correction (I/I0)** step, and `--bg-start`, `--bg-end`, and `--bg-step` choose the images used from an **Optical density (OD)** background folder.

An AVI requires a playback rate (`--fps`) and an enabled **Display range** step in the pipeline; if either is missing, the command stops before processing. The **Batch** dialog applies the image processing window's current pipeline unless you load other settings in the dialog. When **8-bit AVI (for review)** is turned on there and that pipeline has no enabled **Display range** step, the dialog also stops before processing.

Select **Settings → Analysis mode → Lab Mode** to access experimental methods; see the built-in Help before using them for measurements.

<p align="center">
  <img src="assets/screenshots/en/help_manual.png" width="720" alt="Built-in manual window"><br>
  <sub>Built-in manual opened from the <b>Help</b> tab.</sub>
</p>

## Measurement evidence and limits

The [public benchmark report](Validation_Test_Dataset/idics_official_validation_v1/public_results/README.md) gives the settings, results, missing measurements, and limits for official images from the International Digital Image Correlation Society (iDICs) analyzed with SHINARI-2D **1.28.6**. The report does not predict accuracy on new images and is not iDICs certification.

The official images are not included. The [re-evaluation guide](Validation_Test_Dataset/idics_official_validation_v1/README.md) explains how to obtain them and reproduce the additional performance measurements on Sample 14, Sample 15 and the strain stars.

The benchmark used a Lab Mode method, **Incremental correlation** (“sequential update” in the benchmark report), for some image series; the benchmark report identifies which series and settings. Those results describe only those series, not the general accuracy of the method, and reproducing them in the application requires Lab Mode. Optional GPU processing was not used in the benchmark. All fixed-reference analyses in 2D DIC Challenge 1.0 and Challenge 2.0 also ran without **Incremental initial guess**, which Standard Mode always uses and only Lab Mode can turn off. For the Challenge 2.0 star images, **Shape function:** was set to **Second order** instead of the default **First order**.

Accuracy depends on the images, optics, deformation, and settings. Motion toward or away from a single camera can appear as in-plane motion ([Sutton et al., 2008](https://doi.org/10.1016/j.optlaseng.2008.05.005)); smoothing can hide brief or local deformation. Check scale, direction, and known motion under your imaging conditions before relying on a result.

## Storage and updates

Setup creates the CPU environment at `%LOCALAPPDATA%\SHINARI-2D\venv`; on a PC where setup detects an NVIDIA GPU, it also creates `%LOCALAPPDATA%\SHINARI-2D\gpu\venv` unless the GPU preparation is skipped. Temporary setup data uses `%TEMP%`. Windows determines these folders, so they are not fixed to drive C. Moving the extracted application to another drive does not move the environments or temporary files.

Setup creates `User_Analysis_Output` beside the `SHINARI-2D` folder, with one folder for each kind of file you save: `Snapshots`, `Projects`, `Presets`, `CSV`, `Videos`, `Processed_Images`, and `Reports`. The first save of each kind opens its folder here, and later saves open the folder you used last. Running `setup.bat` again leaves the contents of `User_Analysis_Output` unchanged. If the extracted folder cannot be written to, `Documents\SHINARI-2D\User_Analysis_Output` is used instead. The `SHINARI-2D` folder inside the extracted folder stores preferences in `config` and the comparison results of the **Optimization** tab in `output`. Image processing in the analysis window writes a `<name>_preprocessed_<ID>` folder beside the input; `<name>` is the input name and `<ID>` is generated automatically. A later run for the same input may remove older processed folders automatically; copy images you want to keep.

To speed up reopening results, the `SHINARI-2D` folder also keeps copies of display values in `output/view_*/display_cache/`, up to 20 GiB in total by default. Change the limit with **Display disk cache:** under **Display settings…**; 0 keeps none. When the total exceeds the limit, the copies of the least recently used projects are removed automatically. Copies of open projects are kept, except that copies for earlier settings that an open project no longer uses are removed once that project alone exceeds the limit. A project that still exceeds the limit loses all of its copies when you finish using it. As a guide, results with about 20,000 points and 3,000 frames take about 6 GiB when a component that the results do not store, such as ε1, is displayed in the corrected view. Displaying such a component in a raw view as well adds about 3 GiB (about 9 GiB in total). After closing SHINARI-2D you may delete these folders; analysis results are unaffected, and only the next display preparation takes longer.

Replacing a saved result requires free space for another copy in the destination folder. A long or dense analysis can also exceed available memory even when images are processed one at a time.

Launcher logs normally go to `%LOCALAPPDATA%\SHINARI-2D\logs`, and the application log to `%TEMP%\shinari\shinari.log`. A log file may be absent if its location cannot be written to.

### If an interrupted save cannot be recovered

The destination may contain a `.shinari-output-transaction-<ID>` folder with staged output and backups. Close all SHINARI-2D windows and preserve copies of that folder and the affected output files. Keep lock files and backups in place, and report the error and destination through **Help → Report a bug or request a feature…**. To continue working, save to a different empty folder.

### Update to a new version

1. Close every running SHINARI-2D window.
2. Extract the new ZIP into a different folder.
3. Run `setup.bat` there.

Preferences are stored in `config` inside each extracted copy's `SHINARI-2D` folder, so the new folder starts with the default settings, including the Japanese interface, and opens the sample on first launch.

Before deleting the old folder, move the contents of its `User_Analysis_Output` to `User_Analysis_Output` in the new folder. Also check its `SHINARI-2D` folder, including `output` and `presets`, for saved projects, images, and exports, and copy anything you need.

### Remove SHINARI-2D

Close SHINARI-2D, copy anything you need from the extracted folder, including `User_Analysis_Output`, then delete that folder and the desktop shortcut. If no other extracted copy of SHINARI-2D remains on this account, also delete `%LOCALAPPDATA%\SHINARI-2D` (the environments and launcher logs; every extracted copy shares it). Python itself is not removed.

## Reports and security

Use **Help → Report a bug or request a feature…** for a private report, request, or question.

- **Data sent:** what you enter, the application version, and any PNG/JPEG images you select. A name, reply address, and images are optional. No Google login is required, and the app does not attach logs or analysis data. Metadata from the original image files is removed, but visible content remains.
- **Storage and retention:** the report and images are stored privately in developer-managed Google storage. The service also attempts to email them to an address set by the developer. If the email cannot be sent, the report remains in that storage. The receiving service does not delete reports or images automatically.

Review the report and images before sending.

Use [GitHub Issues](https://github.com/SHINARI-DIC/SHINARI-2D/issues) for reports you can make public. For a potential vulnerability, use the repository's **Security → Report a vulnerability** form. If that option is unavailable, ask for a private contact channel in a public issue without describing the vulnerability.

## Software tests

After setup, open PowerShell in the `SHINARI-2D` folder, install `requirements-test.txt` into the application environment, and run the main regression tests:

```powershell
& "$env:LOCALAPPDATA\SHINARI-2D\venv\Scripts\python.exe" -m pip install -r requirements-test.txt
powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1 -Critical
```

To reproduce the exact CPU test environment, start in a clean Windows environment with 64-bit CPython 3.14.7. Follow **Install the public runtime** and **Apply the complete public release lock** in the [Windows test workflow](../.github/workflows/tests.yml). The workflow uses `requirements-release.txt` to constrain dependencies from the first installation; installing it over an existing environment can leave extra packages behind.

See `Get-Help .\scripts\run_tests.ps1 -Detailed` (in Japanese) for the available test groups. These software tests are separate from the [measurement benchmark](#measurement-evidence-and-limits).

## Citation and license

Cite the exact software release with [CITATION.cff](CITATION.cff). The software authors are Shin Ito, Toshiaki Nishi, and Takeshi Yamaguchi.

The publications behind the methods that SHINARI-2D implements, adapts, or calls, and behind its evaluation, are listed in [REFERENCES.md](REFERENCES.md).

Project-owned source code, documentation, samples, and media are under the [MIT License](LICENSE) unless a file says otherwise; see the [third-party notices](THIRD_PARTY_LICENSES.md). The MIT License does not address the project name or official status. Please do not present a modified copy as an official SHINARI-DIC release or imply endorsement by its authors or their institutions.
