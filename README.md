# SHINARI-2D

<p align="center">
  <a href="https://github.com/SHINARI-DIC/SHINARI-2D/releases/download/v1.28.6/SHINARI-2D-v1.28.6-Windows-Portable.zip"><img src="SHINARI-2D/assets/screenshots/common/download_windows.png" width="320" alt="Download SHINARI-2D for Windows (Portable ZIP)"></a><br>
  <sub>Version 1.28.6 for 64-bit Windows 10 (version 1809 or later) or Windows 11 · <a href="#install">Install steps</a> · <a href="https://github.com/SHINARI-DIC/SHINARI-2D/releases/tag/v1.28.6">Release notes and SHA-256</a> · <a href="https://shinari-dic.github.io/">Website</a></sub>
</p>

<p align="center">
  <img src="SHINARI-2D/assets/screenshots/common/banner.png" width="840" alt="SHINARI-2D logo and name beside the analysis window with a strain heatmap of synthetic images">
</p>

**Measure and review in-plane displacement and strain from experimental images.**

SHINARI-2D is an open-source Windows application for two-dimensional digital image correlation (DIC). It compares image patterns before and after deformation to estimate motion and strain, and it accepts videos, numbered images, and multi-page TIFF files.

<p align="center">
  <img src="SHINARI-2D/assets/screenshots/en/main_results.png" width="840" alt="SHINARI-2D window showing a strain heatmap over a speckle image with settings on the left"><br>
  <sub>Analysis of synthetic images of a block pressed down at the center of its top face, generated from a formula and not included with SHINARI-2D. The heatmap over the image shows <b>Eyy</b> (normal strain in y).</sub>
</p>

<p align="center">
  <img src="SHINARI-2D/assets/screenshots/common/playback.gif" width="480" alt="Animation of the strain heatmap changing from frame to frame"><br>
  <sub>Playback through the frames.</sub>
</p>

<p align="center">
  <img src="SHINARI-2D/assets/screenshots/en/time_series.png" width="840" alt="Three measurement points marked on the strain heatmap, with the Subset time series window in front showing one curve for each point"><br>
  <sub>Right-click a point on the image in the results to open the <b>Subset time series</b> window, which plots the values at the nearest measurement point over the frames. Ctrl+right-click adds more points. Each chosen measurement point is marked on the image; with two or more points, each mark has the color of its curve.</sub>
</p>

More screenshots are in the [user guide](SHINARI-2D/README.md) and the [導入ガイド（日本語）](SHINARI-2D/GETTING_STARTED_JA.md); both show the main quantities that **Field:** can display.

## Install

1. Download the Portable ZIP with the button above, or get `SHINARI-2D-v1.28.6-Windows-Portable.zip` from [Releases](https://github.com/SHINARI-DIC/SHINARI-2D/releases). Extract the whole ZIP into a writable folder.
2. Double-click `setup.bat` in the extracted folder and wait for it to finish. First-time setup needs internet access.
3. When the SHINARI-2D window opens automatically, setup has succeeded.

[INSTALL.txt](INSTALL.txt) gives these steps in Japanese and English. You need 64-bit Windows 10 version 1809 or later, or Windows 11, and standard x64 CPython 3.14; setup tries to install Python if it is missing.

SHINARI-2D starts in Japanese. To switch to English, choose **設定 (Settings) → 言語 / Language → English**, then **はい** (Yes) to restart.

## Documentation

The application, its documents, and its source code are in the [`SHINARI-2D`](SHINARI-2D) folder.

- [User guide (English)](SHINARI-2D/README.md): requirements, workflows, measurement evidence and limits, storage, updates, reports, and software tests.
- [導入ガイド（日本語）](SHINARI-2D/GETTING_STARTED_JA.md)

## Citation and license

Cite the exact software release with [CITATION.cff](CITATION.cff). Project-owned source code, documentation, samples, and media are under the [MIT License](LICENSE) unless a file says otherwise; see the [third-party notices](SHINARI-2D/THIRD_PARTY_LICENSES.md).
