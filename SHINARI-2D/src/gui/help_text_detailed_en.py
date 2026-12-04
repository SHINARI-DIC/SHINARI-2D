"""
help_text_detailed_en.py
========================
English version of the detailed manual.

This module has no imports and only defines the manual body as a string.
``help_text.py`` imports that string and adds the CSS, so the dependency
runs one way (no circular import).

Translation notes
-----------------
- Keep the factual coverage aligned with ``DETAILED_MANUAL`` (Japanese).
  When either manual changes, review the corresponding subject in the other language.
- The chapter numbering (1..31 + Appendix A/B), the ``sec-N``/``toc`` anchors,
  and the per-chapter "Back to table of contents" links mirror the Japanese
  ``_DETAILED_BODY`` one-to-one. Renumber both sides together.
- GUI label wording follows ``src/i18n_catalog.py:EN``.
- The per-subset CSV "Type" row uses Japanese values for the exported
  strain measure or displacement.
"""

DETAILED_MANUAL_EN_BODY = """
<h1>SHINARI-2D — Detailed manual</h1>

<p>SHINARI-2D measures displacement and strain by digital image correlation (DIC): it matches the patterns in
images taken before and after deformation.</p>

<p>In this manual, the rectangular area to be analyzed is called the region of interest (ROI). The standard
matching method is zero-mean normalized cross-correlation (ZNCC). Features available only in Lab Mode are marked
<b>[Lab Mode only]</b>. §1.2 describes Lab Mode.</p>

<a name="toc"></a>
<h2>Table of contents</h2>
<ul>
  <li><a href="#sec-1">1. Overview</a></li>
  <li><a href="#sec-2">2. Input data</a></li>
  <li><a href="#sec-3">3. Range / scale</a></li>
  <li><a href="#sec-4">4. Building a reference image</a></li>
  <li><a href="#sec-5">5. Region of interest (ROI)</a></li>
  <li><a href="#sec-6">6. DIC parameters</a></li>
  <li><a href="#sec-7">7. Subpixel registration</a></li>
  <li><a href="#sec-8">8. muDIC parameters [Lab Mode only]</a></li>
  <li><a href="#sec-9">9. Optimization</a></li>
  <li><a href="#sec-10">10. Run</a></li>
  <li><a href="#sec-11">11. Export</a></li>
  <li><a href="#sec-12">12. Choosing how to save</a></li>
  <li><a href="#sec-13">13. Display modes</a></li>
  <li><a href="#sec-14">14. Correlation threshold and coloring</a></li>
  <li><a href="#sec-15">15. Post-processing / correction</a></li>
  <li><a href="#sec-16">16. Time-series filter</a></li>
  <li><a href="#sec-17">17. Correlation-weighted time-series estimation [Lab Mode only]</a></li>
  <li><a href="#sec-18">18. Incompressibility mode [Lab Mode only]</a></li>
  <li><a href="#sec-19">19. Colorbar</a></li>
  <li><a href="#sec-20">20. Zoom and display settings</a></li>
  <li><a href="#sec-21">21. Optimization results</a></li>
  <li><a href="#sec-22">22. Status bar and menus</a></li>
  <li><a href="#sec-23">23. Image preprocessing</a></li>
  <li><a href="#sec-24">24. Batch analysis</a></li>
  <li><a href="#sec-25">25. Compute device</a></li>
  <li><a href="#sec-26">26. Settings menu</a></li>
  <li><a href="#sec-27">27. Keyboard and mouse</a></li>
  <li><a href="#sec-28">28. Log file</a></li>
  <li><a href="#sec-29">29. Choosing analysis settings</a></li>
  <li><a href="#sec-30">30. Troubleshooting</a></li>
  <li><a href="#sec-31">31. Analysis method names</a> / <a href="#method-references">References</a></li>
  <li><a href="#sec-a">Appendix A: GUI labels</a></li>
  <li><a href="#sec-b">Appendix B: Glossary</a></li>
</ul>

<a name="sec-1"></a>
<h2>1. Overview</h2>
<p><b>SHINARI</b> stands for <b>S</b>oftware <b>H</b>arnessing <b>I</b>mages for <b>N</b>umerical <b>A</b>nalysis and <b>R</b>esult <b>I</b>nterpretation. The name also echoes the Japanese word <i>shinari</i>, the supple flexing of a material under load.</p>
<p>SHINARI-2D has two analysis modes: Standard Mode and Lab Mode. Standard Mode uses ZNCC. Lab Mode also
offers muDIC and additional features, which §1.2 lists.</p>
<ul>
  <li><b>ZNCC</b> — matches each subset by a cross-correlation that is insensitive to differences in mean
      brightness and contrast.</li>
  <li><b>muDIC</b> <b>[Lab Mode only]</b> — global DIC with B-spline interpolation, which gives a smooth,
      element-based displacement field. §8 gives the installation steps.</li>
</ul>

<h3>1.1 First launch and projects</h3>
<ul>
  <li>On first launch, the bundled sample <code>SHINARI-Logo-2D.dicproj</code> opens. <b>Save</b> does not overwrite the bundled
      sample file. To keep the sample, choose a destination with <b>Save as…</b>.</li>
  <li>Opening your own video or images in the sample tab resets the analysis settings to their defaults. After you
      load an analysis preset, its settings stay when you open your own input.</li>
  <li>Load an image-processing preset after you open your own input. If you load one in the sample tab first, the image-processing settings return
      to their defaults when the input opens.</li>
  <li><b>Batch analysis</b> does not start with the settings of the bundled sample. First open your own input on the
      <b>Single analysis</b> tab, or load an analysis preset with <b>Load from file…</b> on the
      <b>Batch analysis</b> tab.</li>
</ul>

<h3>1.2 Standard Mode and Lab Mode</h3>
<p>Standard Mode always analyzes with ZNCC and <b>Incremental initial guess</b>.</p>
<p>To switch to Lab Mode, choose <b>Settings &rarr; Analysis mode &rarr; Lab Mode</b>. Lab Mode also offers the
following features.</p>
<table>
  <tr><th>Feature</th><th>Described in</th></tr>
  <tr><td>Progressive analysis</td><td>§6.3</td></tr>
  <tr><td>Incremental correlation and global motion prediction</td><td>§6.6</td></tr>
  <tr><td>Turning <b>Incremental initial guess</b> off</td><td>§6.7</td></tr>
  <tr><td>Displacement smoothing σ</td><td>§6.8</td></tr>
  <tr><td>Static artifact removal</td><td>§6.10</td></tr>
  <tr><td>Strain from the subset shape function of the inverse compositional Gauss-Newton method (IC-GN), chosen with
      <b>Strain source:</b></td><td>§7</td></tr>
  <tr><td>muDIC</td><td>§8</td></tr>
  <tr><td>Subpixel and spatial processing comparison</td><td>§9.3–§9.5</td></tr>
  <tr><td>Correlation-weighted time-series estimation</td><td>§17</td></tr>
  <tr><td>Incompressibility mode</td><td>§18</td></tr>
</table>
<p>Switching back to Standard Mode hides these controls, and their values no longer affect calculation, display,
or export. The analysis method returns to ZNCC, with <b>Incremental initial guess</b>. No value is lost, so the same values apply when you return to
Lab Mode. The analysis mode is an application-wide setting and is not saved in presets or projects.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-2"></a>
<h2>2. Input data</h2>
<h3>2.1 Supported formats</h3>
<ul>
  <li>Videos: <code>.avi .mp4 .mov .mkv</code></li>
  <li>Image sequences: files with the extensions <code>.tif .tiff .png .jpg .jpeg .bmp</code> directly inside a
      folder. Files load in natural numeric order; for example, frame2 comes before frame10.</li>
  <li>Multi-page TIFF</li>
</ul>
<p>In this manual, a <b>frame</b> means one image of a video, one file of an image sequence, or one page of a
multi-page TIFF.</p>
<h3>2.2 Loading behavior</h3>
<p>On the <b>Input</b> tab, press <b>Open video / TIFF</b> for a video or multi-page TIFF and <b>Open image folder</b>
for an image sequence. Videos, multi-page TIFFs, image folders, <code>.dicproj</code> projects, and analysis preset
JSON files can also be dragged onto the main window.</p>
<p>The type of input determines the pixel values used for analysis, as listed below.</p>
<table>
  <tr><th>Input</th><th>Values used for analysis</th></tr>
  <tr><td>16-bit integer TIFF and PNG, TIFF with packed 9–15-bit integers, 32-bit floating-point TIFF</td><td>The values stored in the file.</td></tr>
  <tr><td>64-bit floating-point TIFF</td><td>The values rounded to 32-bit floating point.</td></tr>
  <tr><td>8-bit TIFF, PNG, JPEG, BMP</td><td>The 8-bit values.</td></tr>
  <tr><td>Video</td><td>Read as 8-bit.</td></tr>
</table>
<p>Color images are converted to grayscale before matching.</p>
<p>To analyze 16-bit or higher images with their original values, do not convert them to video; use a TIFF or PNG
image sequence or a multi-page TIFF.</p>
<p>The image shown on screen is built separately from the values used for analysis. 16-bit integer and
floating-point images are converted to 8-bit for display with one intensity range shared by all frames. This range is
called the <b>display range</b>. A range embedded in the file takes precedence; otherwise, the 1st–99th percentile
range of the first frame read is used.</p>
<p>When a floating-point TIFF contains not-a-number values (NaN) or infinite values, NaN and negative infinity are replaced
with the lower limit of the display range, and positive infinity with the upper limit. The analysis continues.</p>
<p>When either condition below applies, 16-bit integer and floating-point input is converted to 8-bit with the display range
and analyzed in that form instead of at its original values.</p>
<ul>
  <li>The image sequence mixes images of different data types, such as 8-bit and 16-bit images.</li>
  <li><b>Custom reference</b> uses images of a different data type from the analysis frames.</li>
</ul>
<p>In Lab Mode, static artifact removal applies the same conversion.</p>
<p>The header of a video file records an estimated frame count, which can exceed the number of frames that can be
read. The table below lists how results are treated when the number of frames read differs from the expected number, or when an
image of a different data type is found during an analysis.</p>
<table>
  <tr><th>Situation</th><th>Treatment of results</th></tr>
  <tr><td>A video yields fewer frames than expected</td><td>If the uninterrupted range from the start produced
      at least one analysis result, SHINARI-2D keeps those results with a warning.</td></tr>
  <tr><td>A CPU analysis finds an image of a different data type</td><td>The analysis stops before that image and
      keeps the results so far with a warning.</td></tr>
  <tr><td>A GPU analysis finds an image of a different data type</td><td>The analysis ends without keeping
      results.</td></tr>
  <tr><td>No analysis results, or none of the above applies and the frame count differs from the expected number</td><td>Failure.
      The reference image is not counted as an analysis result.</td></tr>
</table>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-3"></a>
<h2>3. Range / scale</h2>
<p>In the <b>Range / scale</b> group on the <b>Input</b> tab, set the frame range to analyze and the values used for
time and length conversion.</p>
<table>
  <tr><th>Item</th><th>Description</th></tr>
  <tr><td><b>Start:</b></td><td>Number of the first frame to analyze. Numbering starts at 0.</td></tr>
  <tr><td><b>End:</b></td><td>Number that ends the range. This frame is not in the range: <b>Start:</b> 0 and
      <b>End:</b> 10 select frames 0–9. The default, <b>To end</b>, means through the last frame; the value in the
      input box is <code>-1</code>. If you enter a number less than or equal to <b>Start:</b>, it changes to the next
      number after <b>Start:</b>.</td></tr>
  <tr><td><b>Frame step:</b></td><td>Interval between analyzed frames. 1 selects every frame and 2 every other
      frame.</td></tr>
  <tr><td><b>Frame rate [fps]:</b></td><td>Enter the frame rate of the recording. The value is used for the time shown for the playback position, the
      1x speed of playback and video export, and the time axis of the time-series graph. The low-pass filter of the
      time-series filter needs a positive value. §16</td></tr>
  <tr><td><b>Scale mm/px:</b></td><td>Length of 1 px in mm. A positive value adds the displacement in mm to the
      pinned point readout in the status bar. Displacement in the <b>Per-subset CSV</b> stays in px.</td></tr>
</table>
<p>Matching uses neither <b>Frame rate [fps]:</b> nor <b>Scale mm/px:</b>, so setting them after the analysis does not change the
matching results.</p>
<p>Without a custom reference, the first frame of the frame range is the reference image, so selecting N frames
produces N−1 result frames. With a custom reference turned on, all N selected frames produce results, whichever
<b>Source:</b> is chosen. §4 describes the custom reference.</p>
<div class="tip">For inputs of several thousand frames or more, first check the overall trend with <b>Frame step:</b> set
to 10, then analyze only the part you need with <b>Frame step:</b> 1.</div>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-4"></a>
<h2>4. Building a reference image</h2>
<p>DIC measures the displacement and strain of each frame relative to a reference image, the image that defines zero
displacement. By default, the first frame of the frame range is the reference image. Turning on
<b>Custom reference</b> in the <b>Reference image</b> group on the <b>Input</b> tab lets you build the reference
image separately from the analysis frames. There are three uses.</p>
<ul>
  <li><b>Use one image as the reference image</b> — one separately captured image of the undeformed state is used
      as is.</li>
  <li><b>Average several frames</b> — averaging N frames of a static specimen raises the signal-to-noise ratio (SNR)
      of the reference image. If the random noise in each image is independent and of similar magnitude, the SNR rises by a
      theoretical factor of <code>√N</code>. This use suits low-SNR images such as X-ray transmission images.</li>
  <li><b>Use separate frame ranges for the reference image and the analysis</b> — a long recording supplies its
      static early part as the reference image and its deforming later part for analysis. Set the frame range of the
      analysis with <b>Start:</b> and <b>End:</b> in §3, and the frame range of the reference image in this group. For
      example, set the reference <b>Start:</b> to 1 and <b>End:</b> to 50 to use frames 1–49, and set the analysis
      <b>Start:</b> to 500 and <b>End:</b> to 2500 to analyze frames 500–2499.</li>
</ul>
<table>
  <tr><th>Item</th><th>Description</th></tr>
  <tr><td><b>Source:</b></td><td>Where the reference image comes from: <b>Same as input</b>, <b>Other file</b>, or
      <b>Other folder</b>. With <b>Select source…</b>, choose an image, TIFF, or video for <b>Other file</b>, and an
      image sequence in the formats of §2.1 for <b>Other folder</b>.</td></tr>
  <tr><td><b>Start:</b> / <b>End:</b> / <b>Frame step:</b></td><td>Frame range within <b>Source:</b> used for the reference
      image. Numbering works as in §3. The default is the first 10 frames. Several frames are averaged; one frame is
      used as is.</td></tr>
  <tr><td><b>Preview</b></td><td>Shows, in the view, the reference image built from the current settings.</td></tr>
</table>
<div class="warn">
The reference image must have the same height and width in pixels as the analysis frames. A size mismatch stops the
analysis at the start with an error.
</div>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-5"></a>
<h2>5. Region of interest (ROI)</h2>
<p>To analyze only part of the image, set the ROI in the <b>Region of interest (ROI)</b> group on the <b>Input</b> tab.
While <b>Enable ROI</b> is off, the whole image is analyzed.</p>
<ol>
  <li>Turn on <b>Enable ROI</b>.</li>
  <li>Press <b>Pick rectangle</b> and drag on the view. You can also type the values into <b>X:</b>, <b>Y:</b>,
      <b>Width:</b>, and <b>Height:</b>. <b>Full image</b> extends the ROI to the whole image.</li>
</ol>
<p>Measurement points are placed only where the whole subset fits inside the ROI in the reference image, so both the
width and the height of the ROI must be at least the subset size. The search range is not limited by the ROI and is
clipped at the image edges.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-6"></a>
<h2>6. DIC parameters</h2>
<p>The <b>DIC parameters</b> group on the <b>Analysis</b> tab sets the conditions for image matching and strain calculation.
A new project starts with <b>Analysis method:</b> set to ZNCC, <b>Subset:</b> to 21 px, <b>Step size:</b> to 10 px,
and <b>Search range:</b> to 30 px.</p>
<p>By default, every analysis frame is matched against the same reference image. This mode is called
<b>fixed reference</b>. The reference image is the image built with <b>Custom reference</b> when that option is on,
and the first frame of the frame range when it is off.</p>
<p>§25 describes <b>Compute device:</b> in the same group, §13.2 describes <b>Strain measure:</b>, §9.4 describes
<b>Regularize displacement</b> and <b>90% wavelength [px]:</b>, and §6.8 describes the VSG size.</p>
<h3>6.1 Analysis method</h3>
<p>Choose the matching method under <b>Analysis method:</b>. In Standard Mode, ZNCC is the only choice.
In Lab Mode, muDIC is also available.</p>
<table>
  <tr><th>Method</th><th>Use</th><th>Strengths</th><th>Limitations</th></tr>
  <tr><td>ZNCC</td><td>General purpose</td><td>Computes quickly and finds large displacements within the search range.
      The subpixel method can be <b>Parabolic fit</b>, <b>Gaussian fit</b>, or <b>IC-GN</b>. §7</td><td>Results depend on the search range setting and
      the pattern quality.</td></tr>
  <tr><td>muDIC <b>[Lab Mode only]</b></td><td>Smooth full-field displacement</td><td>Solves for a continuous displacement field
      with B-splines.</td><td>Requires iterative computation and settings such as the number of control points. §8</td></tr>
</table>

<h3>6.2 Subset size</h3>
<p>The subset size is the side length of the square region matched at each measurement point. Enter it in pixels under
<b>Subset:</b>. If you enter an even value, it is raised by 1 to an odd value.</p>
<p>A smaller subset captures local changes better but is more sensitive to noise. A larger subset is less sensitive
to noise but lowers the nominal spatial resolution. As a guide, choose a side length that spans 3–5 speckles.</p>

<h3>6.3 Progressive analysis <b>[Lab Mode only]</b></h3>
<p>Progressive analysis first finds the displacement of each measurement point with a large subset, then searches again
around the same point with successively smaller subsets. This coarse-to-fine, multi-pass scheme reduces jumps to similar patterns far away and
keeps the locality of a small subset at points where the match succeeds.</p>
<p>Turning on <b>Use progressive analysis</b> in the <b>Progressive analysis (Lab Mode)</b> group shows three input boxes.</p>
<table>
  <tr><th>Input box</th><th>Default</th><th>Meaning</th></tr>
  <tr><td><b>Initial subset [px]:</b></td><td>33</td><td>Subset size of the first stage. Use an odd value larger than the
      <b>Subset:</b> value.</td></tr>
  <tr><td><b>Reduction step [px] (even):</b></td><td>4</td><td>Amount by which the subset shrinks at each stage.</td></tr>
  <tr><td><b>Local search radii:</b></td><td>4, 8, and 12 px</td><td>From the second stage on, the radii searched around
      the position of the preceding stage. The search moves to the next radius when the correlation peak lands on the
      edge of the searched area. Enter the values in increasing order from the top, and keep the largest at or below
      <b>Search range:</b>.</td></tr>
</table>
<p>Matching starts with the initial subset, which shrinks by the reduction step at each stage until it reaches the <b>Subset:</b> value,
called the target size.</p>
<p>Progressive analysis requires ZNCC with a fixed reference and cannot be combined with global motion prediction.
§6.7 describes how it works with <b>Incremental initial guess</b>. §25 gives the conditions for running it on the GPU.</p>
<p>The result at each measurement point depends on how far the matching succeeded.</p>
<table>
  <tr><th>Matching outcome</th><th>Result used</th></tr>
  <tr><td>Succeeded down to the target size</td><td>The target-size result.</td></tr>
  <tr><td>Failed at a later stage</td><td>The result of the last larger subset that succeeded. The locality at that point
      is set by the size of the retained subset.</td></tr>
  <tr><td>Failed at the first stage</td><td>An ordinary analysis at the target size.</td></tr>
</table>
<p>With IC-GN, set <b>Strain source:</b> to <b>Displacement field</b>. With <b>Subset shape function</b> selected, the analysis does not
start.</p>
<p>To see the subset size actually used, hover over a measurement point in the view after the analysis. The status bar
shows the size.</p>

<h3>6.4 Step size</h3>
<p>The step size is the distance between neighboring subset centers. Enter it in pixels under <b>Step size:</b>.
A smaller value gives a denser grid but increases computation. Choose the value based on the image size and the acceptable
analysis time.</p>

<h3>6.5 Search range</h3>
<p>The search range is the radius searched from the search center along the x and y directions. Enter it in pixels under
<b>Search range:</b>. The search center depends on the reference mode.</p>
<table>
  <tr><th>Reference mode</th><th>Search center</th><th>Displacement to cover</th></tr>
  <tr><td>Fixed reference, Incremental initial guess off (Lab Mode)</td><td>Initial position</td><td>Largest displacement from the reference image to any analysis
      frame</td></tr>
  <tr><td>Fixed reference, Incremental initial guess on (always on in Standard Mode)</td><td>Position found in the previous analysis frame</td><td>Largest
      displacement between consecutive analysis frames, and the displacement from the reference image to the first
      analysis frame</td></tr>
</table>
<p>Set <b>Search range:</b> larger than the displacement in the table. With a <b>Frame step:</b> of 2 or more, consecutive
analysis frames are that many frames apart, so allow for the motion across that interval.</p>
<p>If the search range is too small, points whose correlation peak lands on the edge of the range receive missing values
(NaN), and points that match another pattern inside the range receive a wrong displacement. If it is too large, the
analysis slows down and false matches increase.</p>
<p>With <b>Incremental initial guess</b>, the search center moves with the point, so tracking continues even when the
accumulated displacement exceeds the search range.</p>
<p>In Lab Mode, incremental correlation uses the same search center and displacement to cover as <b>Incremental initial guess</b>. With global motion prediction on, the search center under a fixed reference or incremental
correlation is the position predicted from the overall motion, and the search range must cover the offset from that
prediction. With <b>Incremental initial guess</b>, the prediction is used only at points without a previous
solution, as described in §6.7.</p>

<h3>6.6 Incremental correlation and global motion prediction <b>[Lab Mode only]</b></h3>
<p><b>Incremental correlation</b> updates the reference image at every analysis frame. With <b>Incremental correlation</b>
on, each analysis frame is matched against the preceding analysis frame, and the displacements are summed. This mode
follows larger deformation than a fixed reference, but matching errors also accumulate over time.</p>
<p>With ZNCC, turning on <b>Incremental correlation</b> leaves <b>IC-GN</b> as the only choice under <b>Method:</b> in the <b>Subpixel registration</b> group.
Incremental correlation and <b>Incremental initial guess</b> cannot be used together. Because updating the reference
accumulates error, large deformation is better followed with <b>Incremental initial guess</b>, described in §6.7.</p>
<p>With ZNCC, incremental correlation sets a point to a missing value when its motion during one frame disagrees with that of
the surrounding measurement points; §6.7 gives the criterion. Once a point has a missing value, it keeps a missing value in all
later frames.</p>
<p><b>Global motion prediction</b> estimates the search center of each measurement point from the motion of the whole
image. With <b>Global motion prediction</b> on, patterns within the ROI are tracked between images, and the search centers
follow their translation, rotation, and uniform scaling. Global motion prediction is not available with muDIC.</p>
<p>Global motion prediction can be combined with a fixed reference, incremental correlation, or <b>Incremental initial guess</b>, and matching uses the reference image of the selected mode. The exported displacement is the matched current
position minus the initial position, so it includes the motion of the whole image.</p>
<p>§7 describes how <b>Subset shape function</b> is handled with incremental correlation or global motion prediction on.</p>

<h3>6.7 Incremental initial guess</h3>
<p><b>Incremental initial guess</b> follows large deformation and motion. Standard Mode always uses it. In Lab Mode, it
is on by default and can be turned off. The first image in the frame range, or the custom reference created in §4, remains the reference throughout the sequence. Matching at each measurement point starts from its solution in the previous analysis frame.
Because the reference image is never updated, matching errors do not accumulate with each update. It works with ZNCC and
any subpixel method.</p>
<p>With <b>IC-GN</b>, the displacement and displacement gradients (rotation and stretching) of the previous analysis frame
are the initial guess, and the point is matched without an integer search. Only when the match is rejected, moves more
than the search range from the initial guess, or has a correlation coefficient at least 0.05 lower than in the previous analysis
frame, is the search range around the previous position searched again; the match with the higher correlation coefficient is
kept. The drop is measured against the higher of two values from the previous analysis frame: the point's own correlation
coefficient and the median correlation coefficient of the surrounding points. With
<b>Parabolic fit</b> and <b>Gaussian fit</b>, the search is centered on the position found in the previous analysis frame. The
deformation is not carried over, so follow large rotation or stretching with <b>IC-GN</b>.</p>
<p>The first analysis frame has no previous solution, so it is searched around the initial position, as with a fixed
reference. The search range must therefore also cover the displacement from the reference image to the first analysis
frame. For a point that was missing in the previous analysis frame, the initial guess is predicted from the solutions
of the surrounding points matched in that frame. Without such neighbors, the point starts from its own last solution;
without either, it is searched around the initial position. With global motion prediction on, the predicted position
replaces the initial position.</p>
<p>As in the table in §6.5, set <b>Search range:</b> larger than the largest displacement between consecutive analysis
frames. Analysis frames are analyzed in order, so, unlike with a fixed reference, several frames are not analyzed in parallel. This option is also
available on the GPU.</p>
<p><b>Jumps that disagree with the surrounding points</b>: even a high correlation value can belong to another pattern, so the
motion of each point is compared with its surroundings. A point has jumped when its motion since the previous analysis
frame differs, in x or y, from the median motion of the surrounding measurement points by more than a limit. The limit is
the smaller of the step size and half the subset size rounded down.</p>
<p>With <b>IC-GN</b>, points judged to have jumped and points whose match failed are matched again from the solutions of
matched surrounding points, and the result is accepted only within 2 px of the prediction. A matched point more than 1 px,
in x or y, from the position predicted by its surrounding points is also matched again from that prediction, and the match
with the higher correlation coefficient is kept. With <b>Parabolic fit</b> and
<b>Gaussian fit</b>, a point judged to have jumped is matched again near the position predicted from the surrounding motion. A
point that still cannot be accepted has a missing value in that frame, and matching resumes from the surrounding solutions
in the next frame. When two or more rows of points jump together in the same direction, this check does not detect them.</p>
<p><b>Use with progressive analysis</b>: In Lab Mode, when the progressive analysis of §6.3 is on, with <b>IC-GN</b> every
measurement point is matched with the progressive procedure in every analysis frame and then refined by <b>IC-GN</b>. For a
point with a previous solution, the reference subset of each stage is warped by the carried-over displacement gradients
(rotation and stretching) before the comparison. <b>IC-GN</b> on the subset of the last successful stage also starts from the
carried-over displacement gradients, and its result becomes the value of the point. A point whose first stage fails (near the
image edge, for example) is matched as with <b>Incremental initial guess</b> alone.</p>
<p>With <b>Parabolic fit</b> and <b>Gaussian fit</b>, the search from the previous solution keeps the <b>Subset:</b> size,
and only points without a previous solution (such as in the first analysis frame) and points whose search failed are matched
with the progressive procedure. In both cases, the search is centered on the previous position or on the position predicted
from the surrounding points (the initial position for points without a previous solution), and the search range keeps its
meaning. The jump check and the matching that follows it, described above, are done at the target size.</p>
<p>With <b>IC-GN</b>, one more check follows. A solution whose movement from the point's solution in the previous analysis
frame differs by more than 2 px (on either axis) from that of the surrounding points, and the solution of a point that had a
missing value in the previous analysis frame, are kept only when at least three surrounding points that have been tracked
continuously and have a high correlation value (no more than 0.1 below the frame's median) predict a position within 2 px of
it; otherwise the point has a missing value. In the first analysis frame, a point has a missing value only when at least
three surrounding points with a high correlation value predict a position more than 2 px from its solution. This check keeps points
in weakly textured or repetitive areas (such as a dark area at the edge of the specimen) from moving to another position
while still being reported as valid. With <b>IC-GN</b>, this combination is slower than <b>Incremental initial guess</b>
alone. §25 gives the conditions for running it on the GPU.</p>

<h3>6.8 VSG size and displacement smoothing σ</h3>
<p>Strain is obtained by numerically differentiating the displacement field, so differentiation amplifies the random
displacement noise of each subset, and the noise appears as mottling in the strain field. The standard deviation of the
strain noise can be estimated as <code>σ_ε = σ_u/(√2·step)</code>, where <code>σ_u</code> is the standard deviation of the
displacement noise and <code>step</code> is the step size. This estimate applies to a uniform grid with no missing
values, with independent errors of equal standard deviation.</p>
<h4>VSG size</h4>
<p>The <b>VSG size</b> is an estimate of the width of the image region used to compute one strain value, that is, the size of the
virtual strain gauge (VSG). It is shown near the bottom of the <b>DIC parameters</b> group and changes with the
strain window and displacement smoothing σ. Standard Mode uses σ = 0.</p>
<p>For interior grid points, the VSG size is estimated as
<code>subset size + [max(N, 3) − 1 + 2r] × step size</code>. N is the strain window, and r is the number of grid points that
the smoothing Gaussian filter uses on each side, so r = 0 at σ = 0. For example, a 21 px subset, 10 px step size,
window 1, and σ = 0 give 41 px. The VSG size is computed from the settings and is a different quantity from
the effective spatial resolution.</p>
<p>The label describes the displayed results, or the selected settings before analysis.</p>
<table>
  <tr><th>Label</th><th>Condition</th></tr>
  <tr><td>VSG size: ~… px</td><td><b>Strain source:</b> is <b>Displacement field</b> (the default) and <b>Regularize displacement</b> is off. … is the value from the formula above.</td></tr>
  <tr><td>VSG size: whole ROI</td><td><b>Strain source:</b> is <b>Displacement field</b> (the default) and <b>Regularize displacement</b> is on. Regularization can affect the entire ROI,
      so the local formula does not describe it.</td></tr>
  <tr><td>VSG size: ~… px <b>[Lab Mode only]</b></td><td><b>Strain source:</b> is <b>Subset shape function</b>. … is the subset size, even when <b>Regularize displacement</b> is on, because regularization is not applied to this result.</td></tr>
  <tr><td>VSG size: not local <b>[Lab Mode only]</b></td><td>The analysis method is muDIC.</td></tr>
</table>
<h4>Displacement smoothing σ <b>[Lab Mode only]</b></h4>
<p><b>Displacement smoothing σ:</b> suppresses the mottling in the strain field by applying a Gaussian filter to the displacement
field before differentiation. A value of 0 means no smoothing. The unit is the step size, so the standard deviation of the Gaussian
in the image is <code>σ × step size</code> in px. The filter uses r grid points on each side, where r is about 4σ;
σ = 1 gives r = 4. Results whose <b>Strain source:</b> is <b>Subset shape function</b> do not use σ.</p>
<p>Depending on how the strain field looks, try the remedies below and compare the results.</p>
<table>
  <tr><th>Appearance</th><th>Remedy</th></tr>
  <tr><td>Mottling from random noise</td><td><b>Displacement smoothing σ:</b></td></tr>
  <tr><td>Periodic bands</td><td><b>Gaussian fit</b> as the subpixel method. §7</td></tr>
  <tr><td>Outliers from jumps</td><td><b>Post-processing / correction</b>. §15</td></tr>
</table>
<p>σ can blur bands or jumps, but it does not turn a false match into the correct value.</p>
<p>Choose σ as follows.</p>
<ol>
  <li>In the result with σ = 0, check the noise level and the displacement or strain amplitude to preserve.</li>
  <li>Try positive values in increasing order.</li>
  <li>Choose the value that reduces the noise while preserving the required amplitude and local structure.</li>
</ol>
<p>Changing <b>Displacement smoothing σ:</b> after an analysis recomputes strain from the displacements already found, so the analysis
does not need to be repeated.</p>

<h3>6.9 Strain window N×N</h3>
<p><b>Strain window N×N:</b> sets the number of grid points along each side of the window used to compute strain from the
displacement field, as an odd value. An even value is increased by 1.</p>
<p>The default, 1, is shown as <b>1 (diff)</b> and computes strain by central differences between the two neighboring grid
points. The outermost grid points use one-sided differences. With an odd value of 3 or more, a plane
<code>a0 + a1·ξ + a2·η</code> is fitted by least squares to the displacements in the N×N window around each grid point, and
strain in the measure selected under <b>Strain measure:</b> is computed from the plane's gradients. Here <code>ξ</code> and
<code>η</code> are the offsets from the grid point at the center of the window along x and y. The plane fit averages the
displacement gradient over the window.</p>
<ul>
  <li><b>Noise reduction</b>: under the assumptions of the formula in §6.8, a 5×5 plane fit reduces the standard deviation of
      the strain error to one fifth of the central-difference value <code>σ_u/(√2·step)</code>. In real images, the errors of
      overlapping subsets are correlated, so the actual reduction differs from that value.</li>
  <li><b>Tolerance of missing values</b>: the fit uses only the valid points in the window, so missing values spread less
      than with central differences. Strain is computed even when the point at the center of the window is missing. With too
      few valid points, the strain at that point is a missing value.</li>
  <li><b>Where the window applies</b>: the same window is used for strain computed from raw results, from corrected results, and from results after the
      time-series filter. Results whose <b>Strain source:</b> is <b>Subset shape function</b> do not use the window.</li>
  <li><b>Trade-off</b>: a larger window blunts fine strain features. Windows 1 and 3 have the same VSG size but use
      different points and weights. Choose a window that keeps the required amplitude and local structure.</li>
</ul>
<p>Changing the window after an analysis does not require repeating the analysis.</p>

<h3>6.10 Static artifact removal <b>[Lab Mode only]</b></h3>
<p>Static artifact removal estimates camera-fixed stains and uneven brightness from the input data and removes them from the
images before analysis. With <b>Static artifact removal</b> on in the <b>DIC parameters</b> group, the displacements of the affected
measurement points are also repaired after the analysis. It is off by default.</p>
<p>If the estimated fixed component contains part of the specimen pattern, the measured displacement also changes. Compare results with
static artifact removal on and off.</p>
<p>Removal candidates judged to move with the specimen are not removed. This judgment needs 23 images other than the
reference image, so no candidate is removed if the frame range contains fewer than 24 frames. If the estimation fails, the
analysis continues without static artifact removal.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-7"></a>
<h2>7. Subpixel registration</h2>
<p>ZNCC finds the correlation peak to the nearest integer pixel. Subpixel registration locates that peak more finely than one pixel.
Choose the method under <b>Method:</b> in the <b>Subpixel registration</b> group. The default is
<b>Parabolic fit</b>.</p>
<table>
  <tr><th>Method</th><th>Description</th><th>When to use</th></tr>
  <tr><td><b>Parabolic fit</b></td>
    <td>Fits a parabola to the correlation values around the peak. When the correlation peak is sharper than a parabola,
    the estimate is biased systematically toward integer-pixel values. This bias is called <b>peak locking</b>.</td>
    <td>Use this method if unsure.</td></tr>
  <tr><td><b>Gaussian fit</b></td>
    <td>Fits a parabola to <code>log(correlation)</code>, which is the same calculation as fitting a Gaussian. When
    the correlation peak is close to Gaussian, peak locking decreases.</td>
    <td>Use when periodic bands appear in the strain field.</td></tr>
  <tr><td><b>IC-GN</b></td>
    <td>Iteratively finds the translation, stretch, shear, and rotation of the subset. With incremental initial guess, matching starts from the previous solution when available. On the first analysis frame an integer-pixel peak supplies the initial position. See §6.7. When <b>Shape function:</b> is <b>Second order</b>, it also finds how the deformation curves within the
    subset. It matches the subset directly against the analysis frame, interpolated at subpixel positions. The
    iterations make it slower than <b>Parabolic fit</b> and <b>Gaussian fit</b>.</td>
    <td>Use when subsets jump on noisy images or on specimens with a faint pattern.</td></tr>
</table>
<p><b>IC-GN</b> finds the deformation that minimizes the zero-mean normalized sum of squared differences (ZNSSD). ZNSSD
cancels changes in brightness and contrast that are uniform across the subset.</p>
<p><b>IC-GN</b> <b>rejects</b> a match if its final correlation coefficient is below 0.50. Even at 0.50 or more, it rejects a match whose deformation maps part of the subset mirror-reversed, and a match that moved more than 3 px in x or y from the integer-pixel position found by the search (in progressive analysis, from the position matched in the last stage). The first does not occur in a real deformation; the second points to a different position from the one the search chose. A point with no accepted match has a missing displacement.
In Lab Mode, if progressive analysis is on and <b>Incremental initial guess</b> is off, a rejected final IC-GN refinement leaves the match from the last successful stage in place.
<b>Apply correction</b> in §15 can fill a missing displacement when usable neighboring values are available.</p>
<p><b>How to recognize peak locking</b>: if the displacement field looks clean but the strain field shows periodic bands
that are easily mistaken for a stress distribution, suspect peak locking. Set <b>Method:</b> to <b>Gaussian fit</b>, analyze
again, and check whether the bands decrease. Peak locking is smaller when the speckles are a few pixels across
and moderately blurred.</p>
<p><b>When subsets jump</b>: when noise destroys the correlation peak, the match moves to a different pattern and
produces a large false displacement. Try the following in order.</p>
<ol>
    <li>Average the reference image as described in §4 to raise the SNR.</li>
    <li>Raise the SNR of the analysis frames with <b>Time average</b> or <b>Gaussian blur</b> in §23. For X-ray
        transmission images, <b>Log transform (Beer-Lambert)</b> is also available.</li>
    <li>If jumps persist, set <b>Method:</b> to <b>IC-GN</b> and compare the results.</li>
</ol>

<h4>IC-GN interpolation</h4>
<p><b>IC-GN interpolation:</b> selects how <b>IC-GN</b> interpolates the analysis frame at subpixel positions. The
default, <b>bspline5</b>, uses quintic B-spline interpolation; <b>bspline3</b> uses cubic B-spline interpolation. The better choice
depends on the images and the deformation, so compare the results and the processing time on a short image
sequence.</p>
<p>With a fixed reference and <b>bspline5</b>, IC-GN can refine up to three candidates when the first peak gives an accepted match and the two highest integer peaks have similar correlation. It switches only if another candidate's correlation after refinement is high and sufficiently higher than that of the first peak. In Standard Mode this check applies to the first search and to points that are searched again. The same check is used in Lab Mode with ordinary fixed-reference matching and incremental initial guess turned off.</p>

<h4>Shape function</h4>
<p><b>Shape function:</b> selects the order of the expression with which <b>IC-GN</b> describes the deformation
within the subset. The default is <b>First order</b>.</p>
<table>
  <tr><th>Item</th><th>Description</th></tr>
  <tr><td><b>First order</b></td><td>Describes the displacement within the subset by a first-order expression of
      translation, stretch, shear, and rotation. When the deformation curves within the subset, the curvature is
      averaged.</td></tr>
  <tr><td><b>Second order</b></td><td>Allows the displacement gradient to vary within the subset. Try this when a large subset smooths out short-wavelength or localized deformation. The number of unknowns increases from 6 to 12, so the calculation takes longer.</td></tr>
</table>
<p>Use first order for translation, rotation, and uniform deformation. In CPU tests with these motions, the displacement error with the second-order function was about 1.9 times that with the first-order function at the same subset size (33–57 px) with incremental initial guess enabled. For localized deformation, compare both orders on a short sequence. Check the amplitude of the feature and the displacement scatter in a stationary region. With small subsets, also compare the number of missing displacements and check whether tracked points jump to a different pattern.</p>
<p>The second-order function can describe curvature within the subset, but its error from noise is larger, so it is more accurate than the first-order function only with large subsets. Tests on synthetic images with localized and short-wavelength deformation, compared at the same subset size, found the first-order function more accurate in every condition at 9 px and the second-order function more accurate in every condition at 41 px or more. In one X-ray image sequence, 5–10% of second-order matches with 17 px subsets were rejected because their deformation mapped part of the subset mirror-reversed. A larger subset, however, also increases the VSG size described in §6.8 and lowers the spatial resolution. To resolve fine deformation, use a small subset with the first-order function.</p>

<h4>Strain source <b>[Lab Mode only]</b></h4>
<p>When <b>Method:</b> is <b>IC-GN</b>, <b>Strain source:</b> selects how strain is obtained. The default
is <b>Displacement field</b>.</p>
<table>
  <tr><th>Item</th><th>Description</th></tr>
  <tr><td><b>Displacement field</b></td><td>Differentiates the displacement field on the grid to obtain strain.</td></tr>
  <tr><td><b>Subset shape function</b></td><td>Uses the displacement gradients <code>du/dx</code>, <code>du/dy</code>,
      <code>dv/dx</code>, and <code>dv/dy</code> that <b>IC-GN</b> determined within each subset. With a
      <b>Second order</b> shape function, the displacement gradients at the subset center are used. The VSG size
      equals the subset size. Because the displacement field is not differentiated, <b>Displacement smoothing σ:</b>,
      <b>Strain window N×N:</b>, and <b>Regularize displacement</b> are not applied to this result.</td></tr>
  <tr><td>When <b>Subset shape function</b> takes effect</td><td>With a fixed reference and <b>Incremental initial guess</b> on, it applies with or without global motion prediction. With the initial guess option off, it applies when global motion prediction is also off.
      With incremental correlation, or with global motion prediction alone, strain is calculated from the displacement field.
      Progressive analysis cannot start with <b>Subset shape function</b> selected.</td></tr>
  <tr><td>When the strain measure is changed</td><td>Strain is recalculated with the strain source used in the
      analysis. A new strain source takes effect on the next run.</td></tr>
</table>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-8"></a>
<h2>8. muDIC parameters <b>[Lab Mode only]</b></h2>
<p>muDIC is an analysis method that fits a smooth B-spline displacement field over the full field of view. Install
muDIC as follows before using it. Choosing muDIC under <b>Analysis method:</b> shows the <b>muDIC</b> group.</p>

<h4>Installation</h4>
<ol>
  <li>Open PowerShell in the SHINARI-2D folder that contains <code>requirements-mudic.txt</code>.</li>
  <li>Run the command below.<br>
      <code>&amp; "$env:LOCALAPPDATA\\SHINARI-2D\\venv\\Scripts\\python.exe" -m pip install -r .\\requirements-mudic.txt</code></li>
  <li>Restart SHINARI-2D.</li>
</ol>
<p>After the installation, the status bar shows "Backend: muDIC available" when muDIC is selected under
<b>Analysis method:</b>.</p>

<h4>Settings</h4>
<table>
  <tr><th>GUI label</th><th>Description</th></tr>
  <tr><td><b>X control points:</b>, <b>Y control points:</b></td><td>Numbers of B-spline control points. The default is
      10. Set both to at least <b>B-spline degree:</b> plus 1. With n control points and degree p, the number of active
      spans is n − p.</td></tr>
  <tr><td><b>B-spline degree:</b></td><td>Degree of the B-spline basis. The default is 3. A higher value gives a smoother
      displacement field but increases edge oscillation and computation.</td></tr>
  <tr><td><b>Evaluation points per axis:</b></td><td>Number of points along each axis of the ROI at which displacement
      and strain are obtained. The default is 21. More points give denser output but increase computation.</td></tr>
  <tr><td><b>Convergence tolerance:</b></td><td>The iteration ends when the change falls below this value. The default
      is 0.000001. A smaller value is stricter and increases computation time.</td></tr>
  <tr><td><b>Max iterations:</b></td><td>Maximum number of iterations for one image. The default is 40. Raising it helps
      convergence but increases computation time.</td></tr>
</table>
<p>With <b>Incremental correlation</b> turned on, the mesh follows the deformation and tracks points beyond the initial ROI
while they remain in the image. Analysis stops if a mesh control point leaves the image or the deformed mesh becomes
invalid.</p>
<p>muDIC results have no pointwise correlation values. Crosses are therefore drawn in magenta with a black outline, and
this color does not indicate correlation.</p>
<div class="warn">If the iteration does not converge for an image, the analysis stops with an error and the results up to that image are
not kept. Start with a short frame range.</div>

<h3>8.1 Starting values from the size of a local deformation</h3>
<p>For a roughly circular local deformation, the radius of the deformation gives starting values such as the number of
control points.</p>
<ol>
  <li>Under <b>Local deformation radius:</b>, enter the approximate radius of the deformed region in px.</li>
  <li>Under <b>Feature divisions:</b>, enter a value from 2 to 6. More divisions give finer spans, which can represent finer
      deformation but are also more sensitive to image noise.</li>
  <li>Press <b>Suggest settings</b>.</li>
</ol>
<p>SHINARI-2D obtains the target span size <code>h</code> by dividing the radius by the number of feature divisions, with a minimum of 2 px. It then
calculates the values of the fields below and overwrites the values already entered.</p>
<table>
  <tr><th>GUI label</th><th>Value entered</th></tr>
  <tr><td><b>X control points:</b>, <b>Y control points:</b></td><td>The ROI width and height, each divided by
      <code>h</code> and rounded to the nearest whole number of spans. Each axis uses at least 2 and at most 60 spans, plus 2 control points for the degree. While <b>Enable ROI</b> is off, these fields are left unchanged.</td></tr>
  <tr><td><b>B-spline degree:</b></td><td>2.</td></tr>
  <tr><td><b>Evaluation points per axis:</b></td><td>One more than the larger of the X and Y span counts, with a minimum
      of 21.</td></tr>
</table>
<div class="tip">The calculated values are geometric starting points. The image pattern and noise are not part of the
calculation.</div>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-9"></a>
<h2>9. Optimization</h2>
<p>Optimization compares candidate subset sizes on your own images and recommends one value for the analysis. This
comparison in Standard Mode is called the subset comparison. Follow these steps.</p>
<ol>
  <li>On the <b>Input</b> tab, open the input data and set the frame range and the ROI. The comparison uses this range.</li>
  <li>On the <b>Optimization</b> tab, enter the smallest and largest subset sizes to compare under <b>Subset:</b>.</li>
  <li>Press <b>Run optimization</b>. If you stop it with <b>Stop optimization</b>, no recommendation is given.</li>
  <li>When the comparison finishes, the results screen opens in its own window.</li>
  <li>Review the recommendation and enter the value under <b>Subset:</b> on the <b>Analysis</b> tab yourself.</li>
</ol>
<p>SHINARI-2D compares the candidates in the following order.</p>
<ol>
  <li>It checks all images in the frame range and selects up to 64 images for the comparison, including scenes with
      large changes.</li>
  <li>It estimates the size of the motion in the images and sets one search range, within 6–128 px, shared by all
      candidates. The search range in §9.2 is this value, which is separate from <b>Search range:</b> on the
      <b>Analysis</b> tab.</li>
  <li>It analyzes the selected images with each candidate subset. If the search range is judged too small, it widens
      the range and repeats the comparison once.</li>
  <li>It selects one candidate with the rules in §9.2 and checks it on all images in the frame range.</li>
</ol>
<p>All candidates are compared under the same conditions, which do not use the values on the <b>Analysis</b> tab.</p>
<ul>
  <li>The analysis method is ZNCC and the subpixel method is <b>Gaussian fit</b>. Each image is matched without using the solution from the preceding image.</li>
  <li>The reference image is the first image in the frame range. A reference image made with
      <b>Custom reference</b> is not used.</li>
  <li>The spacing of the measurement points is set from the ROI size so that each image has about 700 points.</li>
  <li>Correction and image preprocessing are not used.</li>
</ul>
<p>Settings cannot be changed while the optimization runs.</p>

<h3>9.1 Subset range</h3>
<p><b>Subset:</b> on the <b>Optimization</b> tab takes the smallest and largest sizes to compare, in px. The defaults are
9 and 49, and all odd sizes from the smallest to the largest become candidates. §6.2 describes the trade-off of subset
size.</p>

<h3>9.2 How the recommendation is chosen</h3>
<p>The <b>DIC analysis success rate</b> is the percentage of all planned measurement points in the comparison images
that are analyzed successfully; higher is better. A point counts as a success only when all three of the following
conditions hold.</p>
<ul>
  <li>Displacement <code>u, v</code> and the correlation value are finite.</li>
  <li>The correlation value is at least 0.60.</li>
  <li><code>|u|, |v| &lt; search range − 1 px</code>, that is, the matched position has not reached the edge of the
      search range.</li>
</ul>
<p>A point that fails any of these conditions is a <b>failed point</b>, even if it has a value, and remains in the
denominator. The success rate shows how many points pass the tracking conditions; it does not guarantee displacement or
strain accuracy.</p>
<p>The recommendation is chosen in the following order.</p>
<ol>
  <li>Among the candidates whose search range is confirmed to be sufficient and whose success rate is 100%, the smallest
      subset becomes the <b>recommendation</b>.</li>
  <li>If there is no such candidate, the smallest subset that meets all four of the following conditions becomes the
      <b>provisional recommendation</b>. With a provisional recommendation, the analysis fails at some measurement points.
    <ul>
      <li>Its search range is confirmed to be sufficient.</li>
      <li>Its success rate is at least 99%.</li>
      <li>There are at least two larger candidates whose search ranges are also confirmed.</li>
      <li>Its success rate is no more than 0.5 percentage points below the highest rate among those larger
          candidates.</li>
    </ul>
  </li>
</ol>
<p>If no candidate meets either rule, no subset is recommended; widen the subset range and run the comparison again.</p>
<p>After a candidate is chosen, SHINARI-2D checks it on all images in the frame range. This step is called the
<b>full-recording check</b>. A recommendation requires at least three images. Even when tracking succeeds, there may be no recommendation when the deformation type cannot be identified, as with biaxial deformation or pure shear. The full-recording check analyzes the images once with the first image as the reference image and once with the
preceding image as the reference image. If motion can be determined for fewer than 95% of the image pairs that use the
preceding image, the check fails and no recommendation is issued.</p>
<p>§21 describes how to read the results screen.</p>

<h3>9.3 Metrics used with ground-truth images <b>[Lab Mode only]</b></h3>
<p>The subpixel and spatial processing comparison in §9.5 compares settings on generated images whose true values are
known. These images are called <b>ground-truth images</b>. The measurement points where the error against the ground truth is calculated are called <b>scoring points</b>. The results screen shows the following metrics.</p>
<table>
  <tr><th>Name shown</th><th>Meaning and which direction is better</th></tr>
  <tr><td><b>Displacement RMSE [px]</b></td><td>Root-mean-square error (RMSE) of the displacement: the square root of the
      mean squared magnitude of the difference between measured displacement and ground truth at valid points. Smaller
      is better. Valid points are the scoring points where the coordinates, both measured displacement components, and
      all three strain components in both the result and the ground truth are finite. Failed points are excluded from
      this mean, so read it together with the DIC analysis failure rate. If all points fail, the value is a
      placeholder, not a measured error.</td></tr>
  <tr><td><b>Short-wavelength displacement amplitude recovery [%]</b></td><td>After removing the mean translation at
      valid points, this measures how much of the deformation component with the same shape as the ground truth remains
      in the measured result. Closer to 100% is better: below 100% means attenuation and above 100% means
      overestimation. The value can be 100% even when an error of a different shape is present, so also check displacement RMSE and the DIC
      analysis failure rate. Values are limited to 0–200%.</td></tr>
  <tr><td><b>DIC analysis failure rate [%]</b></td><td>The percentage of all planned scoring points for which the
      required displacement or strain is not finite. Smaller is better. If a condition fails to run at all, every point
      counts as failed and the rate is 100%.</td></tr>
  <tr><td><b>Normalized ground-truth strain error [0–1]</b></td><td>The magnitude of the error across the three strain
      components, divided by the 95th percentile of the ground-truth strain magnitude over the scoring points of each
      generated image, and limited to 0–1. The mean is taken over all planned scoring points, and a failed point
      contributes 1. Smaller is better.</td></tr>
</table>

<h3>9.4 Spatial-processing trade-offs</h3>
<p>The <b>DIC parameters</b> group on the <b>Analysis</b> tab has three settings that suppress noise in displacement and
strain. Increasing any of them reduces noise but also attenuates fine deformation.</p>
<table>
  <tr><th>Setting</th><th>Effect of increasing it</th></tr>
  <tr><td><b>Displacement smoothing σ:</b> <b>[Lab Mode only]</b></td><td>Reduces local scatter and banding in the
      displacement field. Also attenuates short-wavelength displacement and local strain peaks. §6.8</td></tr>
  <tr><td><b>Strain window N×N:</b></td><td>Estimates displacement gradients over a wider area, which lowers strain
      noise. Deformation confined to small areas is averaged out, and boundaries blur. §6.9</td></tr>
  <tr><td><b>Regularize displacement</b>, <b>90% wavelength [px]:</b></td><td>Suppresses abrupt spatial variation across the
      displacement field, which reduces isolated noise and bands. Genuinely sharp displacement gradients also weaken.
      Uniform strain can change near the grid boundaries.</td></tr>
</table>
<p><b>Regularize displacement</b> is off by default. On a uniform grid, turn it on and enter a wavelength in image pixels under
<b>90% wavelength [px]:</b>. For example, at 50 px, a sinusoidal displacement with a 50 px period along a grid axis retains 90% of its amplitude after regularization in the grid interior. Longer waves retain more of their amplitude, and shorter waves lose more. Choose a shorter wavelength to preserve finer deformation.</p>
<p>The shortest wavelength the grid can represent along an axis is twice the point spacing. Stepping down once from this wavelength selects <b>All ≥90%</b> and sets the regularization weight to zero. A weak saved weight also shows this label if all representable waves retain at least 90% of their amplitude. In muDIC the measurement points can be unevenly spaced in the image, so <b>Regularization λ:</b> sets the strength.</p>
<p>In Lab Mode, the comparison in §9.5 shows the effect of these settings.</p>

<h3>9.5 Subpixel and spatial processing comparison <b>[Lab Mode only]</b></h3>
<p>The subpixel and spatial processing comparison generates ground-truth images from the input and compares the choice
of subpixel method and the effect of displacement smoothing, the strain window, and displacement
regularization. §9.3 describes the metrics. Results are not applied to the settings automatically.</p>

<h4>Starting the comparison</h4>
<ol>
  <li>Run the subset comparison. It must give a recommendation or a provisional recommendation. This comparison cannot be started
      from a saved subset comparison. Even if you enter a value under <b>Subset:</b> on the <b>Analysis</b> tab, the next comparison uses the candidate selected on the results screen. Keep the input, frame range, ROI and other comparison settings unchanged until then.</li>
  <li>Press <b>Start comparison…</b> in the <b>Subpixel and spatial processing comparison</b> group on the <b>Optimization</b> tab. The
      comparison uses the recommended subset. To compare another candidate, select it on the results screen of the subset
      comparison and press the corresponding button, such as <b>Compare subpixel and spatial processing with 21×21…</b>.</li>
  <li>If <b>Scale mm/px:</b> is not set, you are asked for it at the start. Pressing <b>OK</b> without entering a value
      does not start the comparison. The value you enter goes into
      <b>Scale mm/px:</b> on the <b>Input</b> tab. The scale is used only to show lengths in real units on the results screen and
      has no effect on the calculation.</li>
  <li>Start from the confirmation dialog. To stop, press <b>Stop comparison</b>.</li>
</ol>

<h4>Generated deformations</h4>
<p>The comparison uses a region cropped from the center of the ROI in the first image of the frame range. Below,
<code>L</code> denotes the subset size used in the comparison plus 8 px. The ROI width and height must be at least
<code>7L</code>. Each side of the cropped region is the larger of 256 px and <code>7L</code>, or the ROI size if the
ROI is smaller.</p>
<p>The following eight deformations are applied to the cropped region.</p>
<table>
  <tr><th>Name on the results screen</th><th>Deformation</th></tr>
  <tr><td><b>Uniform translation (subpixel)</b></td><td>All points move by <code>u = 0.17 px</code>, <code>v = −0.13 px</code>.</td></tr>
  <tr><td><b>Uniform translation (observed)</b></td><td>All points move by an amount set from the motion measured in the
      full-recording check.</td></tr>
  <tr><td><b>Short wavelength</b>, <b>Medium wavelength</b>, <b>Long wavelength</b></td><td>Wavy deformation with
      wavelength <code>λ</code> of <code>2L</code>, <code>4L</code>, and <code>6L</code>.</td></tr>
  <tr><td><b>Local (narrow)</b>, <b>Local (medium)</b>, <b>Local (broad)</b></td><td>Local deformation with radius
      <code>r</code> of <code>L</code>, <code>2L</code>, and <code>3L</code>.</td></tr>
</table>
<p>The ground truth of the wavy deformations is <code>u = 0.23 + 0.15 sin(2πx/λ) cos(2πy/λ) px</code> and
<code>v = −0.19 + 0.12 cos(2πx/λ) sin(2πy/λ) px</code>.</p>
<p>A local deformation is a Gaussian deformation centered on the middle of the cropped region, with
<code>εxx = 0.005</code> at the center. With <code>X</code> and <code>Y</code> the signed offsets from the center, the ground truth is
<code>u = 0.005 X G px</code> and <code>v = −0.005 r G px</code>, where <code>G = exp(−(X²+Y²)/(2r²))</code>. For local
deformations, only points whose ground-truth strain is at least 5% of the center value are scored.</p>
<p>§21 describes the results screen.</p>

<h4>Comparison flow and aggregation</h4>
<p>The comparison proceeds in the following order.</p>
<ol>
  <li>Four subpixel methods are compared: <b>Parabolic fit</b>, <b>Gaussian fit</b>, <b>IC-GN</b> with <b>bspline3</b>, and
      <b>IC-GN</b> with <b>bspline5</b>. Both IC-GN methods in this comparison use the first-order shape function regardless of the order selected in the analysis settings. The four conditions are <b>Uniform translation (subpixel)</b> without noise,
      <b>Short wavelength</b> without noise, <b>Short wavelength</b> with one noisy trial, and <b>Local (narrow)</b> with
      one noisy trial.</li>
  <li>One method is selected and shown as <b>Recommended</b>.</li>
  <li>The selected method analyzes the remaining conditions, and the spatial-processing values are compared.
      <b>Displacement smoothing σ:</b> takes 0, 0.5, 1.0, 1.5, 2.0, and 2.5, <b>Strain window N×N:</b> takes 1, 3, 5, and 7, and
      <b>Displacement regularization</b> compares no regularization with four strengths and shows the corresponding wavelengths at 90% amplitude in image pixels. While one item is varied, the other two are kept at their no-processing values.</li>
</ol>
<p>Each graph on the results screen aggregates different conditions.</p>
<table>
  <tr><th>Value on the results screen</th><th>What is aggregated</th></tr>
  <tr><td><b>Displacement RMSE [px]</b> and <b>DIC analysis failure rate [%]</b> on the
      <b>Subpixel method</b> tab</td><td>The scoring points of the four conditions above, pooled.</td></tr>
  <tr><td><b>Short-wavelength displacement amplitude recovery [%]</b> on the <b>Subpixel method</b> tab</td>
      <td>The two short-wavelength conditions among the four.</td></tr>
  <tr><td><b>Ground-truth error</b> on the <b>Spatial processing</b> tab</td><td>The <b>overall value</b> of the
      normalized ground-truth strain error: the equal-weight average over the three wavy and three local deformations.
      The two uniform motions are left out because their ground-truth strain is 0, so their error is always the maximum
      of 1. Values with and without noise are shown separately.</td></tr>
  <tr><td><b>Short-wavelength response</b> on the <b>Spatial processing</b> tab</td><td>The short-wavelength deformation
      only. On the <b>Displacement smoothing σ</b> and <b>90% wavelength [px]</b> tabs, it is the displacement amplitude recovery:
      the equal-weight average of the noise-free value and the combined value of the three noisy trials. On the
      <b>Strain window N×N</b> tab, it is the normalized ground-truth strain error, shown separately without and with noise. Because the
      aggregation differs, the value does not always match the one on the <b>Subpixel method</b> tab for the same setting.</td></tr>
</table>

<h4>Synthetic-noise condition</h4>
<p>The noisy conditions add Gaussian noise at 4% of the standard deviation of the image intensity in the cropped region to the
reference image and to the deformed image with separate random seeds. For integer images, the noise standard deviation is at least one intensity unit. The comparison that selects the subpixel method uses one trial per noisy condition. The subsequent comparison of spatial processing uses three random seeds at the same noise level for each deformation type.</p>
<p>The results rank the settings for the cropped region and the deformations above. Short-wavelength displacement
amplitude recovery is a value at one wavelength, not a measurement of the effective spatial resolution.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-10"></a>
<h2>10. Run</h2>
<p>Start the analysis with <b>Start analysis</b> on the <b>Run</b> tab. If <b>Process images first</b> is on, image preprocessing
finishes before the analysis starts. If unsaved results exist, a confirmation dialog appears, and <b>Yes</b> discards those
results and continues.</p>
<p>During the analysis and the image preprocessing before it, the analysis settings and the steps on the <b>Image processing</b>
tab cannot be changed. Other settings, such as <b>Frame rate [fps]:</b> and
<b>Time-series filter</b>, can be changed. §23 describes the image processor during this time.</p>
<p>To stop the analysis early, press <b>Stop analysis</b> or <b>Cancel</b> on the progress display. The way the analysis ends
determines the results that remain.</p>
<table>
  <tr><th>Ending</th><th>Results that remain</th></tr>
  <tr><td>Finished</td><td>All frames</td></tr>
  <tr><td>Finished with a warning</td><td>All frames that were read. A <b>Warning</b> dialog with the details appears, for
      example, when the last video frame cannot be read. §2.2</td></tr>
  <tr><td>Stopped</td><td>On the CPU, the frames analyzed before the stop. On the GPU, none</td></tr>
  <tr><td>Error</td><td>None</td></tr>
</table>
<p>§25 describes how to see why <b>Compute device:</b> set to <b>Auto</b> used the CPU.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-11"></a>
<h2>11. Export</h2>
<p>Analysis results exist in three states. <b>Raw</b> results have neither correction nor a time-series filter applied, <b>corrected</b>
results include <b>Post-processing / correction</b>, and <b>filtered</b> results have a time-series filter applied. The state shown in the
right pane is selected with <b>Display:</b>. Which state is written depends on the kind of output.</p>
<table>
  <tr><th>Output</th><th>State written</th></tr>
  <tr><td>Per-subset CSV</td><td>Selected in <b>Output state</b> at each export. §11.4</td></tr>
  <tr><td>Image, video</td><td>The state shown in the right pane.</td></tr>
  <tr><td>Project</td><td>The raw results. For single analysis, the calculated time-series filter results that match the current settings
      are stored as a separate series. A project saved by batch analysis does not contain time-series filter results.</td></tr>
</table>
<p>In Lab Mode, correlation-weighted time-series estimates can also be exported, as described in §17.</p>

<h3>11.1 Default save folders</h3>
<p>The default destinations are folders for each kind of file in <code>User_Analysis_Output</code>, inside the folder where you extracted
the ZIP.</p>
<table>
  <tr><th>Folder</th><th>Contents</th></tr>
  <tr><td><code>Snapshots</code></td><td>Images and time-series graphs</td></tr>
  <tr><td><code>Projects</code></td><td>Projects</td></tr>
  <tr><td><code>Presets</code></td><td>Analysis presets, image-processing presets, and output style presets. An output style preset is named <code>&lt;name&gt;.plot_style.json</code>.</td></tr>
  <tr><td><code>CSV</code></td><td>Per-subset CSV files</td></tr>
  <tr><td><code>Videos</code></td><td>Videos</td></tr>
  <tr><td><code>Processed_Images</code></td><td>Exports from the image processor. §23</td></tr>
  <tr><td><code>Reports</code></td><td>Optimization reports and logs from <b>Batch…</b> in the image processor</td></tr>
</table>
<ul>
  <li>After extracting a new version into a different folder, move the contents of the old
      <code>User_Analysis_Output</code> to <code>User_Analysis_Output</code> in the new folder. They are not carried over automatically.</li>
  <li>If the extracted folder cannot be written to, <code>SHINARI-2D\\User_Analysis_Output</code> in your Documents folder is used until
      SHINARI-2D closes. Plot styles saved there remain available in the style list the next time you open the application.</li>
</ul>

<h3>11.2 Export video</h3>
<p><b>Export video</b> writes the right pane to an AVI video with the <code>XVID</code> codec. Everything drawn in the view appears in the
video. The colorbar itself is not included.</p>

<h4>How to use</h4>
<ol>
  <li>Run an analysis or load a <code>.dicproj</code>.</li>
  <li>Set up the right pane as it should appear in the video.</li>
  <li>Set <b>Speed:</b> in the playback controls of the right pane.</li>
  <li>Press <b>Export video</b> under <b>Export / save</b> on the <b>Run</b> tab.</li>
  <li>Choose the file name and destination.</li>
  <li>Check the output image count and duration in the confirmation dialog, and continue.</li>
</ol>
<p>The window responds slowly while a video of several thousand frames is written.</p>

<h4>Speed and video duration</h4>
<p><b>Speed:</b> in the playback controls applies to both screen playback and video export. Choose the multiplier with the slider, or enter
any positive value in the input box. The ◀◀ and ▶▶ buttons move back or forward by one second of playback at the selected speed, and ◀ and ▶ move by one
image.</p>
<p>The duration follows from the formulas below. The analysis frame interval is the <b>Frame step:</b> value used when the analysis ran.</p>
<ul>
  <li><code>sampling frequency [Hz] = frame rate [fps] ÷ analysis frame interval</code></li>
  <li><code>video duration [s] ≈ playback image count ÷ (sampling frequency × speed multiplier)</code></li>
</ul>
<p>For example, 3000 images captured at 1000 fps and loaded with an analysis frame interval of 1 have a sampling frequency of 1000 Hz and
last 3 seconds at 1x.</p>
<p>The multiplier for a target duration is the capture time divided by that duration. For example, images that span 4 seconds of capture
time become a video of about 10 seconds at 0.4x and about 1 second at 4.0x.</p>
<p>When the frame rate is not set, 1x plays the whole sequence in 10 seconds.</p>
<p>If the settings give more than 60 images per second, images are skipped to keep the rate at 60 or fewer. The video keeps approximately
the intended duration.</p>

<h3>11.3 Export image</h3>
<p><b>Export image</b> saves the current right pane as a PNG without opening a dialog. While a heatmap is displayed, the current colorbar
is added to the right of the image.</p>
<ul>
  <li><b>Choose…</b> under <b>Image output folder:</b> changes the destination. Time-series graphs use the same folder.</li>
  <li>The file name is generated from the input name, the input frame number, the display mode, the field, and the time of the save.</li>
</ul>

<h3>11.4 Per-subset CSV</h3>
<p><b>Per-subset CSV</b> writes the values of every subset and frame to one CSV file for numerical analysis in external programs such as
Excel, Python, or MATLAB. To reopen results in SHINARI-2D, save a project instead.</p>

<h4>How to use</h4>
<ol>
  <li>Press <b>Per-subset CSV</b> on the <b>Run</b> tab.</li>
  <li>Select the <b>Output state</b>.</li>
  <li>Select the components. The ten components are U, V, Exx, Eyy, Exy, ε1, ε2, γ1, θ_p, and correlation coefficient.</li>
  <li>Check the column count and estimated size, and press <b>Save</b>.</li>
  <li>Choose the destination.</li>
</ol>
<p>When <b>Incompressibility mode</b> is on in Lab Mode, the <b>Derived strain</b> group also offers the components that <b>Field:</b> gains: <b>ε_zz (linear)</b> and <b>γ_eq</b> with <b>Linear approximation</b>, or <b>ε_zz (finite)</b> with <b>Finite deformation</b>. If <b>Field:</b> is showing one of these components, that component is selected from the start.</p>

<h4>Output state</h4>
<table>
  <tr><th><b>Output state</b></th><th>Values written</th><th>Available when</th></tr>
  <tr><td><b>Raw</b></td><td>No correction and no time-series filter</td><td>Always</td></tr>
  <tr><td><b>Corrected</b></td><td><b>Post-processing / correction</b> included</td><td><b>Apply correction</b> is on</td></tr>
  <tr><td><b>Filtered</b></td><td>A time-series filter applied to the corrected values while <b>Apply correction</b> is on,
      and to the raw values while it is off.</td><td>At least one time-series filter is on. You do not need to press <b>Apply to all analysis results</b>.</td></tr>
  <tr><td><b>Correlation-weighted time-series estimation (computed)</b> <b>[Lab Mode only]</b></td><td>The correlation-weighted time-series
      estimate</td><td>A calculated result matches the current settings</td></tr>
</table>

<h4>File format</h4>
<p>The encoding is cp932, and lines end with CRLF. The first line, <code>SHINARI-2D-SUBSET-CSV</code>, identifies the file. The second line,
<code>Version,1.4.0.0</code>, is the version of the CSV layout. The items below start on the third line, and a blank line separates them
from the column headings and data rows.</p>
<table>
  <tr><th>Item</th><th>Value</th></tr>
  <tr><td>Type</td><td>With strain, the Japanese term for the strain measure. Without strain, the Japanese term for "displacement" when only displacement is selected,
      for "correlation coefficient" when only correlation is selected, or for "selected components" when both are selected.</td></tr>
  <tr><td>Unit</td><td><code>strain</code> for strain components alone, <code>pixel</code> for displacement alone, and
      <code>mixed</code> otherwise.</td></tr>
  <tr><td>Movie Total Frame</td><td>The total number of input frames. When the results are exported without the source images, it equals the Movie Frame of the last row.</td></tr>
  <tr><td>Movie Base Frame</td><td>The analysis start frame, numbered from 1.</td></tr>
  <tr><td>Subset Count</td><td>The number of subsets.</td></tr>
  <tr><td>Components</td><td>The selected components separated by semicolons, such as <code>u;v;exx</code>.</td></tr>
  <tr><td>Export State</td><td><code>raw</code>, <code>corrected</code>, <code>filtered</code>, or <code>temporal_estimate</code>.</td></tr>
  <tr><td>Component Units</td><td>The unit of each component, such as <code>u=pixel;exx=strain;theta_p=rad;correlation=1</code>.</td></tr>
  <tr><td>Strain Measure</td><td>The strain measure, recorded only when strain is selected.</td></tr>
</table>
<p>A CSV written by batch analysis uses the same layout. Its Export State is <code>raw</code>, <code>corrected</code>, or <code>filtered</code>,
following the correction and time-series filters of the settings in use.</p>
<p>The number of item lines and columns depends on the selected components. In external programs, read the line after the blank line as
the column headings and find columns by name.</p>

<h4>Columns and rows</h4>
<p>The first three columns are Serial No, Strain Frame, and Movie Frame. Serial No and Strain Frame are running numbers that start at 1 on the
reference row. Movie Frame is the input frame number, starting at 1.</p>
<p>The selected components start in the fourth column, in the order <code>u;v;exx;eyy;exy;e1;e2;gamma_max;theta_p;correlation</code>. The <code>ezz</code>, <code>ezz_finite</code>, and <code>gamma_eq</code> columns come before <code>correlation</code>. Each
column heading gives the component and then the subset's row and column in square brackets, with the row and column labeled in Japanese. For example, a heading for U begins with <code>u(pixel)</code>.</p>
<p>Headings use zero-based grid row and column indices, the same as those shown for pinned points on screen. They are not image-pixel coordinates.
The top-left subset is row 0, column 0. Columns increase to the right and rows downward. A grid of 2 rows and 3 columns is written in the
order <code>(0,0) → (0,1) → (0,2) → (1,0) → (1,1) → (1,2)</code>.</p>
<p>Strain component names are in Japanese. εx, εy, and εxy correspond to Exx, Eyy, and Exy. φ is the same angle as the displayed θ_p, shown in
degrees on screen and in radians in the CSV. Principal strains are calculated for each grid point from Mohr's circle:</p>
<ul>
  <li><code>ε1, ε2 = (εx + εy)/2 ± √((εx − εy)²/4 + εxy²)</code></li>
  <li><code>γ1 = ε1 − ε2</code></li>
  <li><code>φ = 0.5 · atan2(2εxy, εx − εy)</code> [rad]</li>
</ul>
<p>The first data row is the reference row, with <code>0.00000000</code> for displacement and strain and <code>nan</code> for correlation. Its
Movie Frame equals the Movie Base Frame with a fixed reference and is <code>0</code> with <b>Custom reference</b>. Missing values are
<code>nan</code>.</p>
<p>The correlation column holds the correlation value of each point and frame as measured. §15.3 describes the correlation values after
correction.</p>
<p>The destination folder keeps <code>.shinari-export.lock</code>, a 1-byte marker that stops two exports to one folder from overlapping. The same file appears where videos and presets are saved, and you can delete it once the export has finished.</p>

<div class="warn"><b>File size</b>: with many subsets and frames, the CSV reaches several GB. Writing can take several minutes.</div>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-12"></a>
<h2>12. Choosing how to save</h2>
<p>There are three ways to save analysis settings and results. All three are under <b>Export / save</b> on the <b>Run</b> tab.</p>

<table>
  <tr>
    <th>Purpose</th><th>Feature</th><th>Extension</th><th>Contents</th>
  </tr>
  <tr>
    <td>Use the same analysis settings on other data</td>
    <td>Analysis preset<br><b>Save preset</b>, <b>Load preset</b></td>
    <td><code>.json</code></td>
    <td>Analysis method, compute device, subset size, step size, search range, reference image settings, ROI, frame range, frame rate, scale, image-processing
        steps, correction and strain settings, time-series filter settings, pinned points, and the <b>Field:</b>, <b>Colormap:</b>, and <b>Draw style:</b> choices. Input data and results
        are not included.</td>
  </tr>
  <tr>
    <td>Analyze values in external programs</td>
    <td><b>Per-subset CSV</b></td>
    <td><code>.csv</code></td>
    <td>The values of the selected components for every subset and frame. §11.4</td>
  </tr>
  <tr>
    <td>Reopen results in SHINARI-2D, or pause work and resume later</td>
    <td>Project<br><b>Save as…</b>, <b>Save</b>, <b>Load project</b></td>
    <td><code>.dicproj</code></td>
    <td>Analysis settings, results, calculated results that match the current settings, the reference image, the path to the input
        data, and the view settings. The input data itself is not included. §12.2</td>
  </tr>
</table>
<p>In Lab Mode, analysis presets also store the values of the Lab Mode boxes.</p>
<p>When an analysis preset contains a value that cannot be used, only that item is skipped, and the reason and the value used instead
 are shown for each item after loading. However, when <b>Analysis method:</b>, <b>Subset:</b>, or <b>Step size:</b> cannot be read
 (or, in batch analysis, when an item without a field on the screen holds a value that cannot be used), the whole preset is not
 loaded and the reason is shown.</p>

<h3>12.1 Saving and loading projects</h3>
<h4>Saving</h4>
<ul>
  <li>Use <b>Save as…</b> or <span class="key">Ctrl</span>+<span class="key">Shift</span>+<span class="key">S</span> to choose a destination.
      Once a destination is set, <b>Save</b> and <span class="key">Ctrl</span>+<span class="key">S</span> save to the same file.
      When no destination is set yet, the default file name is the name of the input being analyzed.</li>
  <li>A project can be saved only when analysis results exist.</li>
  <li>The whole window is locked until saving finishes.</li>
  <li>Even <b>Save</b> needs enough free space on the destination drive for the whole new project. The project is first written to a
      temporary file, and that file then replaces the existing project, so the existing project remains if saving fails partway.</li>
  <li>If space runs short, do not delete the existing project at the destination. Remove other files you no longer need, or use
      <b>Save as…</b> to choose a location with free space.</li>
</ul>
<p>While a project or preset is being saved or loaded, or while a <b>Per-subset CSV</b> is being written, a progress display covers the
view. If SHINARI-2D seems unresponsive while the display is shown, it is still working.</p>

<h4>Loading</h4>
<ul>
  <li>If the input data is not at the saved path, SHINARI-2D looks for a file or folder with the same name next to the project.</li>
  <li>If a <b>Damaged project</b> dialog appears, reopen the project from a backup.</li>
  <li>While a project is open, other applications cannot modify its file, and moving or renaming its folder or parent folders may fail.
      Closing the tab lifts these restrictions.</li>
  <li>The results are loaded even when a saved setting cannot be used in this version. The items that could not be used are shown
      after loading. However, when the image-processing settings cannot be restored, loading is canceled so that the results are not
      misaligned with the images.</li>
</ul>

<h4>When the input data cannot be found</h4>
<p>The saved results are restored even without the input data. Press <b>Show results only</b> in the dialog that follows loading to
show, play, and export the results without the source images. A reference image stored in the project is used as the background;
without one, there is no background (black). Re-analysis and optimization need the source images. Saving keeps the recorded location
of the source images, so they can be used as before once they are moved back or located.</p>
<p>If the input data was moved, choose the new location with <b>Locate…</b> in that dialog, or with
<b>Locate source images…</b> on the <b>Input</b> tab. When the input type, image size, pixel type, and reference image match and enough
frames exist, the source images return as the background and re-analysis becomes available, and the results are kept.
<b>Save</b> records the new location.</p>

<h4>When closing</h4>
<p>In the confirmation shown when closing a tab or the window, <b>Yes</b> closes without saving. <b>No</b> returns you to your work.</p>

<h3>12.2 Project contents and processed-image folders</h3>
<p>A <code>.dicproj</code> file contains the files below.</p>
<table>
  <tr><th>File</th><th>When included, and contents</th></tr>
  <tr><td><code>project.json</code></td><td>Always. Analysis settings, the path to the input data, the view settings, and related information. The view settings are the colorbar min and max you entered, the opacity, the correlation threshold, and the displayed frame; reopening the project restores them. They do not go into analysis preset files. The <b>Display:</b> choice is not saved.</td></tr>
  <tr><td><code>results.npz</code></td><td>Always. The raw results of all analysis frames.</td></tr>
  <tr><td><code>reference.npz</code></td><td>When a reference image exists. The reference image used for the analysis.</td></tr>
  <tr><td><code>rematch_v3.npz</code></td><td>When the analysis used image rematching. Rematch-candidate information, stored separately from the
      raw results. §15</td></tr>
  <tr><td><code>tfilter.npz</code> / <code>tfilter_rematch.npz</code></td><td>When the result matches the current settings. The result of applying the time-series
      filter to all analysis results. §16</td></tr>
  <tr><td><code>temporal_p.npz</code> / <code>temporal_p_rematch.npz</code> <b>[Lab Mode only]</b></td><td>When the result matches the current
      settings. The correlation-weighted time-series estimate. §17</td></tr>
  <tr><td><code>strain.npz</code></td><td>When the result matches the current settings. Calculated strain fields.</td></tr>
</table>
<div class="warn">Input data such as videos and image sequences is not embedded in a <code>.dicproj</code> file. Re-analysis,
optimization, and showing the source images as the background need the input data. In addition to the project, keep the following.
<ul>
  <li>The input data.</li>
  <li>For single analysis with image preprocessing, the processed-image folder. The project records this folder as its input instead of the
      original input. A project saved by batch analysis records the original input.</li>
  <li>If a custom reference came from another file or folder, that reference source.</li>
</ul></div>

<h4>Processed-image folders</h4>
<p>With image preprocessing, the processed images are saved next to the input file or folder, in a folder named
<code>&lt;input name&gt;_preprocessed_&lt;12-character code&gt;</code>. The status line "Processed: …" on the <b>Image processing</b> tab
shows where the folder is.</p>
<ul>
  <li><b>Automatic deletion</b>: the next time image preprocessing runs for the same input, the older processed-image folders of that input are
      deleted automatically. SHINARI-2D keeps the folder used by that run, the three newest folders, folders created or modified within
      the last 24 hours, and folders in use.</li>
  <li><b>Long-term storage</b>: copy a folder you want to keep, together with the project, to a folder other than the one that holds the
      input. A folder next to the project is found by name when the project is loaded.</li>
  <li><b>Recreating a folder</b>: if the original input stays at the same location, open it and run image preprocessing with the same settings
      to recreate a folder with the same name.</li>
</ul>
<p>When a project uses a processed-image folder as its input and you start the analysis with <b>Process images first</b> on, the behavior
depends on the original input and the state of the folder.</p>
<table>
  <tr><th>State</th><th>Behavior</th></tr>
  <tr><td>The original input exists, and the processed-image folder is opened from the location where it was created</td><td>Image processing runs on the original input.</td></tr>
  <tr><td>The processed-image folder was copied or moved to another location, whether or not the original input still exists</td><td>The folder itself is treated as the input. If the image-processing settings match those used to create it and its contents match the record, it is analyzed as it is. If the settings differ, the analysis does not start. Turn off <b>Process images first</b>, or open the original input. If its contents do not match the record, the analysis does not start either. Open the original input, or copy the folder again completely.</td></tr>
  <tr><td>The original input is missing, and the image-processing settings match those used to create the folder</td><td>The folder is
      analyzed as it is.</td></tr>
  <tr><td>The original input is missing, and the image-processing settings differ</td><td>The analysis does not start. Turn off
      <b>Process images first</b>, or open the original input.</td></tr>
  <tr><td>The original input is missing, and the folder contents do not match the record made at creation or cannot be checked</td><td>The
      analysis does not start. Open the original input, or copy the complete folder again.</td></tr>
</table>
<p>When a reference image is built from another file or folder, the same conditions apply to the reference source.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-13"></a>
<h2>13. Display modes</h2>
<p>Under <b>Display:</b> in the right pane, choose which state of the analysis results to draw and in what form. The default is the raw heatmap. Changing the display mode does not change the analysis results or <b>Apply correction</b>.</p>
<table>
  <tr><th>Display mode</th><th>What it draws</th><th>Use it to</th></tr>
  <tr><td><b>Heatmap</b><br><b>Heatmap (before correction)</b></td><td>The raw results, colored by the quantity selected under <b>Field:</b>.</td><td>Check analysis quality and noise. Local structure that correction would remove stays visible.</td></tr>
  <tr><td><b>Heatmap (after correction)</b></td><td>The corrected results. §15</td><td>Check the results with outlier spikes suppressed. Switch to the raw heatmap to compare the effect of correction.</td></tr>
  <tr><td><b>Heatmap (after filtering)</b></td><td>The results of applying the time-series filter to all analysis results. If they have not been calculated yet, they are calculated when you select this mode. §16</td><td>Compare the results with reduced flicker between frames against the unfiltered results.</td></tr>
  <tr><td><b>Heatmap (correlation-weighted time-series estimation)</b> <b>[Lab Mode only]</b></td><td>The results of correlation-weighted time-series estimation. §17</td><td>Switch to the raw heatmap to compare the same time point before and after estimation.</td></tr>
  <tr><td><b>Subset center (tracked position)</b></td><td>A cross at each raw tracked position. The cross color shows the correlation value. §14</td><td>Find outliers that deviate from the surrounding subsets.</td></tr>
  <tr><td><b>Subset center (after correction)</b></td><td>A cross at each corrected tracked position.</td><td>Check which points correction moved.</td></tr>
  <tr><td><b>Displacement vector</b></td><td>Displacement as arrows: the corrected displacement while <b>Apply correction</b> is on, the raw displacement while it is off. §14 describes the arrow colors.</td><td>Check the direction and magnitude of displacement.</td></tr>
</table>
<p>The raw heatmap choice is named <b>Heatmap</b> while <b>Apply correction</b> is off, and <b>Heatmap (before correction)</b> while it is on.</p>
<p>The choices below appear in the <b>Display:</b> list only when their conditions are met. If the selected display mode leaves the list, the view switches as shown in the right column of the table.</p>
<table>
  <tr><th>Choice</th><th>Listed when</th><th>View after it leaves the list</th></tr>
  <tr><td><b>Heatmap (after correction)</b></td><td><b>Apply correction</b> is on</td><td>The raw heatmap</td></tr>
  <tr><td><b>Subset center (after correction)</b></td><td><b>Apply correction</b> is on</td><td><b>Subset center (tracked position)</b></td></tr>
  <tr><td><b>Heatmap (after filtering)</b></td><td>At least one time-series filter is on (with the low-pass filter on, <b>Frame rate [fps]:</b> is also set)</td><td><b>Heatmap (after correction)</b> while <b>Apply correction</b> is on, the raw heatmap while it is off</td></tr>
  <tr><td><b>Heatmap (correlation-weighted time-series estimation)</b> <b>[Lab Mode only]</b></td><td>The result of <b>Run time-series estimation</b> matches the current settings</td><td>The raw heatmap</td></tr>
</table>
<p>In every display mode, hovering over a measurement point in the view shows its position, displacement, selected field value, and correlation value in the status bar. When <b>Scale mm/px:</b> is set, the displacement is also shown in mm.</p>

<h3>13.1 Field selection</h3>
<p>Under <b>Field:</b>, choose the quantity that the heatmap draws. This selector appears only in the heatmap display modes. The nine items are Exx, Eyy, Exy, ε1, ε2, θ_p, Correlation, U, and V. Exx and Eyy are the normal strains in x and y, Exy is the shear strain, ε1 and ε2 are the maximum and minimum principal strains, and θ_p is the principal-axis angle.</p>
<p>In Lab Mode, selecting <b>Small strain</b> and turning on <b>Incompressibility mode</b> adds items such as the out-of-plane strain. §18 describes these items.</p>
<div class="tip"><b>Coordinates, signs, and units</b>: the image origin is at the upper left; x points right and y points down. U and V are the displacements in x and y, in px. Exx, Eyy, and Exy are the components of the selected strain measure in these axes and are dimensionless. For the small-strain measure <b>Small strain</b>, <code>Exx=∂U/∂x</code>, <code>Eyy=∂V/∂y</code>, and <code>Exy=(∂U/∂y+∂V/∂x)/2</code>. Exy is the tensor shear component, a different quantity from the engineering shear strain <code>γxy=2Exy</code>. θ_p is the angle of the axis of the maximum principal strain ε1, measured from +x toward +y, in degrees from −90° to 90°; the two ends describe the same axis. Because y points down, positive angles appear clockwise on the image. The direction of the principal axis cannot be interpreted where ε1 and ε2 are equal or nearly equal.</div>

<h3>13.2 Strain measure</h3>
<p>Under <b>Strain measure:</b>, choose the measure used to calculate strain. The default is <b>Small strain</b>. This selector appears on the <b>Analysis</b> tab and in the controls of the right pane. In the table, <code>F = I + ∇u</code> is the deformation gradient.</p>
<table>
  <tr><th>Strain measure</th><th>Definition</th><th>Properties</th></tr>
  <tr><td><b>Small strain</b></td><td><code>ε = ½(∇u + ∇uᵀ)</code></td><td>The symmetric part of the displacement gradient, for small deformation. Large rigid rotation appears as apparent strain.</td></tr>
  <tr><td><b>Green-Lagrange</b></td><td><code>E = ½(FᵀF − I)</code></td><td>Finite strain defined in the configuration of the reference image. Invariant to rigid rotation.</td></tr>
  <tr><td><b>True</b></td><td><code>E = ½ ln(FᵀF)</code></td><td>Finite strain whose principal values are the logarithms of the principal stretches, also called logarithmic or Hencky strain. Invariant to rigid rotation.</td></tr>
</table>
<p>For results with large deformation or rotation, use <b>Green-Lagrange</b> or <b>True</b>. Changing the measure after analysis recalculates strain without a new analysis.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-14"></a>
<h2>14. Correlation threshold and coloring</h2>
<p><b>Correlation threshold:</b> sets the value that separates high and low correlation on the screen. Set it with the slider or input box in the right pane. The default is 0.50. Changing the threshold changes the colors in the table and the summary below it. Analysis values stay the same, and no point is rejected or corrected.</p>
<table>
  <tr><th>Display</th><th>Points below the threshold</th><th>Points at or above the threshold</th></tr>
  <tr><td>Subset-center crosses</td><td><span class="bad">Red</span>. Points with missing values are also red.</td><td>A continuous scale from <span class="mid">yellow</span> to <span class="good">green</span> according to the correlation value.</td></tr>
  <tr><td>Displacement arrows</td><td>Gray</td><td><span class="mid">Yellow</span></td></tr>
</table>
<p>The summary appears below the controls of the right pane. For example, "Correlation: at or above threshold 234 / 256 (91.4%) @ 0.50 | mean 0.9123" means that 234 of 256 points have a correlation value of 0.50 or higher and that the mean is 0.9123. The denominator of the percentage is every measurement point, including points with missing values. The mean uses all finite correlation values. For example, an IC-GN match that was rejected contributes to the mean if its correlation was recorded as zero, even though its displacement is missing.</p>
<p>A high correlation value indicates pattern agreement but does not guarantee the accuracy of displacement or strain.</p>
<p>In Lab Mode, muDIC results have no pointwise correlation values, so these colors and this summary do not apply. §8 gives the cross color.</p>
<div class="tip">If many points have low correlation, try the following.
<ul>
  <li>Increase <b>Subset:</b>.</li>
  <li>Widen <b>Search range:</b>.</li>
  <li>Review the speckle pattern.</li>
  <li>Narrow the ROI.</li>
</ul></div>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-15"></a>
<h2>15. Post-processing / correction</h2>
<p>The displacement field can contain points matched to the wrong pattern and scatter from subpixel registration. The <b>Post-processing / correction</b> group on the <b>Analysis</b> tab detects and replaces outliers or smooths all points. Turn on <b>Apply correction</b> to use it. It is off by default.</p>
<p>The correction settings can be changed after analysis. Correction also changes local structure, so compare with the raw heatmap before you use corrected values.</p>
<p>Changing a correction setting recalculates the correction of every frame. While it runs, "Calculating" and its progress ("Correction: done/total frames") appear at the top left of the view and stay until it ends. When a corrected view also needs the conversion to the selected strain measure, the progress of "Strain conversion" follows. You can keep working meanwhile, and the displayed frame is calculated first.</p>

<h3>15.1 Processing flow</h3>
<p>When <b>Apply to:</b> is <b>Replace outliers only</b>, correction proceeds in this order. With <b>Refit all points</b>, step 1 is followed directly by step 4 for every point.</p>
<ol>
  <li><b>Neighborhood-median check</b>
    <br>U and V are checked separately. The <b>residual</b> of a point is its value minus the median of the 3×3 window around it, including the point itself. The <b>local residual scale</b> is a second 3×3 median of the absolute residuals plus 0.1 px. The absolute residual divided by this scale is the <b>normalized residual</b>. A point is an outlier when the normalized residual of U or V exceeds <b>Outlier threshold:</b>, or when U or V is a missing value. An additional check at the grid edge detects outliers lined up along the edge.
    <br><i>This check was inspired by the neighborhood-median method in Westerweel &amp; Scarano (2005), "Universal outlier detection for PIV data", Experiments in Fluids 39(6), 1096–1100. The published method uses eight neighbors excluding the center, so this implementation is not the published Universal Median Test or Normalized Median Test itself. The local residual scale also differs in procedure from the conventional median absolute deviation (MAD). Method references are listed in the bundled <code>REFERENCES.md</code>.</i></li>
  <li><b>Apply rematch candidates</b>
    <br>If the analysis has rematch candidates, they are applied together to the points flagged in step 1. Otherwise the flow goes to step 4. Image rematching, described below, prepares the candidates.</li>
  <li><b>Check every point again</b>
    <br>Every point in the updated displacement field undergoes the check in step 1 again.</li>
  <li><b>Replacement by local polynomial fit</b>
    <br>The remaining outliers are replaced using the valid values classified as normal by the final check. A bivariate polynomial of order N is fitted by least squares to the valid values in the <code>(2W+1)×(2W+1)</code> window around the point, and its value at the window center becomes the value of the point. W is <b>Neighborhood size:</b> and N is <b>Polynomial order:</b>.
    <br>A point with no usable values in its window is <b>unresolved</b>: its rematch candidate is not used, and its values return to those before correction. A missing value stays missing.</li>
</ol>
<p><b>Image rematching</b> matches outlier points against the images again during analysis to prepare rematch candidates. Outliers and missing values in each frame are detected with the <b>Outlier threshold:</b> value set when the analysis starts. For every such point, up to the three highest distinct correlation peaks are calculated with <b>IC-GN</b>. The candidate with the highest correlation value is saved if that value is higher than the correlation value of the original match. Candidates are prepared even while <b>Apply correction</b> is off, so they are used if you turn it on after analysis.</p>
<p>Image rematching runs in Lab Mode for analyses that meet all of these conditions. Standard Mode always uses
<b>Incremental initial guess</b>, so it does not run image rematching.</p>
<ul>
  <li><b>Method:</b> in the <b>Subpixel registration</b> group is <b>IC-GN</b>.</li>
  <li>The analysis ran on the CPU, not the GPU.</li>
  <li><b>Incremental initial guess</b> is off.</li>
</ul>
<p><b>Analysis method:</b> must also be ZNCC, and progressive analysis, incremental correlation, and global motion prediction must be off.</p>
<p>When <b>Static artifact removal</b> repairs displacements in a frame, its rematch candidates are discarded. Subsequent outlier correction in that frame uses the surrounding displacements. Changing <b>Outlier threshold:</b> after analysis also disables rematch candidates for a frame if a point outside their original coverage becomes an outlier. To prepare candidates for the new threshold, run the analysis again.</p>

<h3>15.2 Parameters</h3>
<table>
  <tr><th>Item</th><th>Default</th><th>Description</th></tr>
  <tr><td><b>Outlier threshold:</b></td><td>2.00</td>
    <td>Threshold for the normalized residual, not a distance in px. A lower value flags more points.
        <br>1.50: strict. Use it for data with many spikes.
        <br>2.00: the starting value.
        <br>3.00: loose. Only extreme values are flagged.</td></tr>
  <tr><td><b>Polynomial order:</b></td><td><b>2 — Local quadratic</b></td>
    <td>Order of the polynomial fitted in step 4.
        <br><b>0 — Local mean</b>: the smoothest, with lower resolution.
        <br><b>1 — Local plane</b>: preserves linear displacement.
        <br><b>2 — Local quadratic</b>: also preserves curvature.
        <br><b>3 — Local cubic</b>: also preserves changes in curvature, but follows neighboring noise more easily.</td></tr>
  <tr><td><b>Neighborhood size:</b></td><td>2</td>
    <td>Window radius W of the fit, in units of the step size. The window is <code>(2W+1)×(2W+1)</code> points, so 2 gives 5×5 points. Larger values smooth more strongly and remove local variation. Where a window has too few valid values, the order is lowered for that point.</td></tr>
  <tr><td><b>Apply to:</b></td><td><b>Replace outliers only</b></td>
    <td><b>Replace outliers only</b>: replaces only the points flagged by the final check.
        <br><b>Refit all points</b>: uses no rematch candidates and applies the local polynomial fit to every point. The smoothing is strong and also removes local deformation. Try <b>Replace outliers only</b> first, and use this option only to stabilize strain on noisy data.</td></tr>
</table>

<h3>15.3 Corrected values</h3>
<ul>
  <li><b>Strain</b>: recalculated from the corrected displacement with the selected strain measure. In Lab Mode, for results with <b>Strain source:</b> set to <b>Subset shape function</b>, strain uses the four displacement gradients at each corrected point. <b>Replace outliers only</b> selects points from their displacement (u, v). A point with a spike in its gradient alone keeps its measured value.</li>
  <li><b>Tracked position</b>: the position on the reference image plus the corrected displacement.</li>
  <li><b>Correlation value</b>: a point that retains a rematch candidate to the end has the correlation value of that candidate. All other points keep their value from before correction. The correlation value does not describe the quality of a polynomial fit.</li>
  <li><b>Saving</b>: correction is calculated for display and does not replace the raw results stored in the <code>.dicproj</code> file.</li>
</ul>

<h3>15.4 Apply correction and display modes</h3>
<p>§13 gives the results that each display mode draws and the condition for each choice to appear in the list.</p>
<p><b>Heatmap (after filtering)</b> shows the time-series filter applied to the corrected results while <b>Apply correction</b> is on, and to the raw results while it is off. Turning <b>Apply correction</b> on or off, or changing a correction setting, means the filtered result must be recalculated. While <b>Heatmap (after filtering)</b> is displayed, it is recalculated automatically; otherwise it is calculated the next time you select it or press <b>Apply to all analysis results</b>.</p>
<p>The curve in the time-series graph follows the display mode: <b>Corrected</b> in display modes that draw corrected results, <b>Original data</b> in those that draw raw results. Turn off all the curves in the graph, such as <b>Corrected</b> and <b>Filtered</b>, to draw <b>Original data</b>, the values with neither correction nor a time-series filter applied.</p>

<div class="tip">Start with the defaults. If spikes remain in the heatmap, adjust the settings one step at a time, for example by raising <b>Neighborhood size:</b> to 3. If the result is over-smoothed, reduce <b>Neighborhood size:</b> and compare with the raw heatmap. Lowering <b>Polynomial order:</b> removes the ability to represent curvature, so do not use it to reduce blur.</div>

<div class="warn">Correction and the time-series filter do not always restore a result whose tracking moved to another pattern.</div>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-16"></a>
<h2>16. Time-series filter</h2>
<p><b>Post-processing / correction</b> works spatially within each frame, so it cannot suppress flicker between frames. The <b>Time-series filter</b> applies the selected filters, one after another, to the time series of each measurement point and removes spikes and high-frequency noise.</p>
<p>Every filter also weakens or replaces genuine brief changes and local deformation. Compare the results before and after filtering.</p>

<h3>16.1 Filter types and order</h3>
<p>The selected filters run in the order of this table, from top to bottom.</p>
<table>
  <tr><th>Filter</th><th>Processing</th><th>Settings</th></tr>
  <tr><td><b>Hampel outlier removal</b></td><td>Detects values far from the moving median within the window as spikes and replaces them with the moving median. The detection width is the threshold σ times a scale. The scale is 1.4826 times a second moving median of the absolute differences from the first.</td>
      <td>Defaults: window size 7 frames, threshold 3.0 σ. If you enter an even window size, it is raised by 1 to an odd size.</td></tr>
  <tr><td><b>Median filter</b></td><td>Replaces every value with the median of its window. Suppresses isolated spikes.</td>
      <td>Default window size: 5 frames. If you enter an even window size, it is raised by 1 to an odd size.</td></tr>
  <tr><td><b>Moving average</b></td><td>Replaces every value with the simple mean of its window. Suppresses rapid variation.</td>
      <td>Default window size: 5 frames. With an even window size, the result shifts half a frame toward later frames.</td></tr>
  <tr><td><b>Low-pass filter</b></td><td>Removes changes faster than the cutoff. A 4th-order Butterworth filter runs forward and backward, so there is no phase shift and the combined order is 8.</td>
      <td>Default cutoff: 100 Hz. Requires a positive value in <b>Frame rate [fps]:</b> on the <b>Input</b> tab.</td></tr>
</table>
<p>Missing values are filled by linear interpolation from the neighboring values only during the calculation, and they are missing again in the results. The time-series filter needs analysis results for at least three frames.</p>
<p><b>Sampling frequency</b>: the low-pass filter uses the sampling frequency defined in §11.2. The preview in the time-series graph uses the graph's <b>Frame rate:</b> value divided by the analysis frame interval.</p>
<p><b>When the frame rate is not set</b>: with the low-pass filter on, <b>Heatmap (after filtering)</b> is not offered, and <b>Apply to all analysis results</b>, filtered CSV output from batch analysis, and <b>Per-subset CSV</b> export in the <b>Filtered</b> state cannot run. The preview in the time-series graph applies only the filters other than the low-pass filter. Enter a positive value in <b>Frame rate [fps]:</b> or turn off the low-pass filter.</p>
<div class="warn"><b>Upper limit of the cutoff</b>: the upper limit of the cutoff is 99% of the Nyquist frequency, which is half the sampling frequency. A higher value is lowered to this limit for the calculation. The status below <b>Apply to all analysis results</b> then changes to "⚠ Applied with a lowered cutoff", and a line below it gives the cutoff actually used. The status line at the bottom of the time-series graph turns to the warning color.<br>
The default of 100 Hz is lowered whenever the sampling frequency is below 202 Hz. For example, a 30 fps video analyzed with a frame interval of 1 has a Nyquist frequency of 15 Hz, so the filter uses 14.85 Hz and smooths almost nothing.</div>

<h3>16.2 How to use</h3>
<ol>
  <li>Under <b>Time-series filter</b> on the <b>Analysis</b> tab, turn on the filters you need and set their values.</li>
  <li>To try the settings on one curve, press <b>Time-series filter…</b> beside <b>Reset view range</b> in the time-series graph. §27.2 describes how to open the graph. Each setting change appears on the displayed curve at once. While <b>Heatmap (after filtering)</b> is displayed, all analysis results are recalculated too.</li>
  <li>Under <b>Display:</b>, select <b>Heatmap (after filtering)</b>. The calculation for all analysis results starts in the background; if it takes a while, "Calculating" appears at the top left of the view. You can keep working meanwhile. The unfiltered results are shown until it ends, and then the display switches.</li>
  <li>Play the sequence and compare it with the raw heatmap or <b>Heatmap (after correction)</b>.</li>
</ol>
<p>To prepare the values for all analysis results without switching the display (for the <b>Filtered</b> curve in the time-series graph to use the applied values, or to store them in a project), press <b>Apply to all analysis results</b> in the settings window of step 2 or on the <b>Analysis</b> tab.</p>
<p><b>What the calculation for all analysis results does</b>: the filter runs on the displacement, the tracked positions are updated, and strain is recalculated from the filtered displacement. Correlation values do not change. The input is the corrected results if <b>Apply correction</b> is on when the calculation starts, and the raw results if it is off. The corrected results calculated for the display are used, and the filter starts once every frame has been corrected. In Lab Mode, for results with <b>Strain source:</b> set to <b>Subset shape function</b>, the filter also runs on the four stored displacement gradients, and strain is calculated from those gradients.</p>
<p>The preview in the time-series graph filters the values of the displayed curve directly. Values after <b>Apply to all analysis results</b> can differ from the preview. Check the applied values with the <b>Filtered</b> curve in the graph or with <b>Heatmap (after filtering)</b>.</p>
<p><b>Output</b>: <b>Apply to exported results too</b> applies the filter to the CSV files that batch analysis writes automatically, and makes <b>Filtered</b> the initial choice of <b>Output state</b> for <b>Per-subset CSV</b>.</p>
<p><b>Saving</b>: the table in §12.2 gives the condition for storing the result in a project.</p>
<p><b>Status</b>: "✓ Applied" or "⚠ Applied with a lowered cutoff" below <b>Apply to all analysis results</b> means that the result matches the current settings. Changing the time-series filter, <b>Post-processing / correction</b>, <b>Frame rate [fps]:</b>, or the strain calculation settings shows "recalculation required". While <b>Heatmap (after filtering)</b> is displayed, it is recalculated automatically; otherwise press <b>Apply to all analysis results</b>.</p>

<h3>16.3 Typical settings</h3>
<table>
  <tr><th>Situation</th><th>Filter to use</th></tr>
  <tr><td>Strong spikes in frames where DIC failed</td><td><b>Hampel outlier removal</b>: window size 7, threshold 3.0 σ</td></tr>
  <tr><td>Mild flicker</td><td><b>Moving average</b>: window size 5</td></tr>
  <tr><td>Noticeable high-frequency noise</td><td><b>Low-pass filter</b>: start the cutoff at 1/10–1/20 of the sampling frequency</td></tr>
</table>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-17"></a>
<h2>17. Correlation-weighted time-series estimation <b>[Lab Mode only]</b></h2>
<p><b>Correlation-weighted time-series estimation</b> re-estimates the raw displacement from the values at neighboring
times. For each measurement point, SHINARI-2D fits a smooth curve to the time history of displacement inside the temporal
window and takes the value at the center of the window as the estimate.</p>
<p>The weight of the fit is the square of the correlation value, and a time with a correlation value of 0 or below is not
used. Values far from the curve also receive a lower weight.</p>
<p>The inputs are the correlation value and the raw displacement before correction and time-series filtering. muDIC results
have no correlation values, so the estimation cannot run on them.</p>
<p>Tracked positions and strain are recalculated from the estimated displacement. Regardless of <b>Strain source:</b>, the
strain is calculated from the estimated displacement field.</p>
<p><b>Difference from the time-series filter</b>: the time-series filter in §16 applies the operations you select to the
numeric series, one after another. Correlation-weighted time-series estimation also uses the correlation values, and it
fits displacement with a curve that keeps changes up to the cutoff frequency.</p>

<h3>17.1 Where to find it and basic use</h3>
<ol>
  <li>Choose <b>Settings &rarr; Analysis mode &rarr; Lab Mode</b>.</li>
  <li>Run the DIC analysis to completion.</li>
  <li>Under <b>Time-series estimation (Lab Mode)</b> on the <b>Analysis</b> tab, turn on <b>Use time-series estimation</b>.</li>
  <li>Enter <b>Temporal window [images]:</b> and <b>Cutoff frequency [Hz]:</b>. §17.2 explains how to choose them.</li>
  <li>Press <b>Run time-series estimation</b>. If it is unavailable, the reason appears above the button.</li>
  <li>When the status reads "Status: Calculated. …", choose
      <b>Heatmap (correlation-weighted time-series estimation)</b> under <b>Display:</b> in the right pane.</li>
</ol>
<p>After the calculation, changing a setting used in the calculation, such as the temporal window or the cutoff frequency, sets the
status to "Settings changed. Recalculation is required." The view then returns to the raw heatmap.</p>

<h3>17.2 The two settings and their trade-offs</h3>
<p>Choose the temporal window and the cutoff frequency from the frame rate and the time variations you need to keep.</p>
<table>
  <tr><th>Setting</th><th>When smaller</th><th>When larger</th></tr>
  <tr><td><b>Temporal window [images]:</b><br>An odd number of 3 or more.</td>
    <td>Short changes remain, and noise reduction is weaker. Fewer frames at each end keep their raw displacement.</td>
    <td>The estimate is more stable, and real short changes weaken. More frames at each end keep their raw
        displacement.</td></tr>
  <tr><td><b>Cutoff frequency [Hz]:</b><br>Keep it below half the sampling frequency.</td>
    <td>Only slow changes remain, and noise reduction is stronger. Real fast changes also weaken. A value of 0 Hz
        treats the displacement in the window as constant.</td>
    <td>Fast changes remain, and noise reduction is weaker. Near half the sampling frequency, the estimate is almost
        the same as the raw displacement.</td></tr>
</table>
<p>The two settings determine the number of temporal components kept in the estimate, <code>m</code>, as follows. §11.2
defines the sampling frequency.</p>
<p><code>m = floor(2 × temporal window × cutoff frequency ÷ sampling frequency) + 1</code></p>

<h3>17.3 Conditions that keep the raw displacement</h3>
<p>The following points keep their raw displacement instead of the estimate.</p>
<table>
  <tr><th>Target</th><th>Condition</th></tr>
  <tr><td>Start and end of the series</td>
    <td><code>(temporal window − 1)/2</code> frames at each end.</td></tr>
  <tr><td>Points without enough values</td>
    <td>Points whose window holds fewer than <code>m</code> frames with a finite displacement and a positive correlation
        value.</td></tr>
  <tr><td>Points where the estimate is too far</td>
    <td>Points where the estimate is more than 2 px from the raw displacement.</td></tr>
  <tr><td>Points with a missing value</td>
    <td>A point with a missing value at the target time keeps that missing value.</td></tr>
</table>
<p>The strain of a point that keeps its raw displacement still includes the estimates at neighboring points.</p>
<p>The <b>Correlation</b> heatmap keeps the values from the analysis and does not show the reliability of the estimate.</p>
<p>The counts below the button treat one measurement point in one image as one sample.</p>
<div class="warn">
  Correlation-weighted time-series estimation does not reselect matched positions, so it does not repair a false match.
  It also weakens real abrupt changes, such as an impact. After the calculation, compare the result with the raw heatmap,
  and check abrupt events, regions with a poor speckle pattern, and measurement points with missing values.
</div>

<h3>17.4 Comparison, saving, and export</h3>
<table>
  <tr><th>Operation</th><th>Result</th></tr>
  <tr><td>Compare on screen</td>
    <td>Keep <b>Field:</b> and the colorbar range the same, and switch between the raw heatmap and
        <b>Heatmap (correlation-weighted time-series estimation)</b>.</td></tr>
  <tr><td>View graphs, export images and videos</td>
    <td>While <b>Heatmap (correlation-weighted time-series estimation)</b> is selected, the subset time-series graph, the
        images of §11.3, and the videos of §11.2 use the estimate.</td></tr>
  <tr><td>Save a project</td>
    <td>A calculated estimate that matches the current settings is saved in the <code>.dicproj</code> file as a series
        separate from the raw results.</td></tr>
  <tr><td>Export <b>Per-subset CSV</b></td>
    <td>When a calculated estimate matches the current settings, you can choose
        <b>Correlation-weighted time-series estimation (computed)</b> as the output state. §11.4</td></tr>
  <tr><td>Run batch analysis</td>
    <td>When <b>Use time-series estimation</b> is on in the Lab Mode settings, the estimate is saved in the
        <code>.dicproj</code> file. The CSV files from batch analysis do not include it.</td></tr>
</table>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-18"></a>
<h2>18. Incompressibility mode <b>[Lab Mode only]</b></h2>
<p>2D DIC measures in-plane displacement and strain on the specimen surface. If you assume an
<b>incompressible model</b>, in which local volume is preserved and out-of-plane shear is negligible, SHINARI-2D can
calculate the out-of-plane normal strain <code>ε_zz</code>. <code>ε_zz</code> is a model estimate, not a measurement. In the
formulas of this chapter, <code>ε_xx</code>, <code>ε_yy</code>, and <code>ε_xy</code> correspond to Exx, Eyy, and Exy on
screen.</p>
<p>Set the mode up in the following order.</p>
<ol>
  <li>In Lab Mode, set <b>Strain measure:</b> to <b>Small strain</b>. With the other strain measures,
      <b>Incompressibility mode</b> cannot be turned on.</li>
  <li>In the <b>Incompressibility</b> group on the <b>Analysis</b> tab, turn on <b>Incompressibility mode</b>.</li>
  <li>Set <b>Formula:</b> to <b>Linear approximation</b> or <b>Finite deformation</b>. §18.2 explains both.</li>
  <li>Choose an added item in <b>Field:</b>.</li>
</ol>
<p>Standard Mode also shows the out-of-plane strain, but only while the stored results of the bundled sample are displayed.</p>

<h3>18.1 Conditions for use</h3>
<p>Use Incompressibility mode only when all three of the following hold.</p>
<ul>
  <li>Local volume is approximately preserved over the deformation of interest.</li>
  <li>Out-of-plane shear is negligible.</li>
  <li>Separate evidence confirms that the measured surface represents the deformation inside the material.</li>
</ul>
<p>Do not use the mode when local volume changes through pore opening or closure, phase change, damage, density change,
or fluid transport.</p>
<div class="warn">
  On a specimen that breaks the assumption, <code>ε_zz</code> has no physical meaning. If you do not know whether the
  specimen is compressible, leave the mode off. Confirm volume preservation by three-dimensional deformation measurement,
  density or volume measurement, or a validated material model. A two-dimensional tensile test alone cannot confirm it.
</div>

<h3>18.2 Two formulas</h3>
<table>
  <tr><th>Formula</th><th>Definition</th><th>Valid range</th></tr>
  <tr><td><b>Linear approximation</b></td>
    <td><code>ε_zz = −(ε_xx + ε_yy)</code><br>
    Derived from the condition of zero volumetric strain.</td>
    <td>An approximation for small deformation. When deformation is not small, compare the result with that of
        <b>Finite deformation</b>.</td></tr>
  <tr><td><b>Finite deformation</b></td>
    <td><code>ε_zz = 1/det(F_2D) − 1</code><br>
    <code>F_2D = I + ∇u</code> is the in-plane deformation gradient.</td>
    <td>Preserves volume in the incompressible model at points where <code>det(F_2D) &gt; 0</code>.</td></tr>
</table>
<p><code>det(F_2D)</code> uses gradients from the same strain source as the in-plane strains. At points where
<code>det(F_2D)</code> is <code>10⁻⁹</code> or less, the determinant indicates collapse or reversed orientation, and
<b>ε_zz (finite)</b> is a missing value.</p>

<h3>18.3 Behavior when enabled</h3>
<ul>
  <li>With <b>Linear approximation</b>, <b>ε_zz (linear)</b> and <b>γ_eq</b> are added to the <b>Field:</b> list.
      With <b>Finite deformation</b>, only <b>ε_zz (finite)</b> is added.</li>
  <li><b>Per-subset CSV</b> gains the same components under <b>Derived strain</b>. §11.4 explains it.</li>
  <li><code>ε_zz</code> and <code>γ_eq</code> are calculated when they are displayed or exported, so you can change
      <b>Incompressibility mode</b> and <b>Formula:</b> after the analysis.</li>
</ul>

<h3>18.4 Equivalent shear strain γ_eq</h3>
<p><b>γ_eq</b> is the von Mises equivalent shear strain of the 3D strain tensor completed with the <code>ε_zz</code> of
<b>Linear approximation</b>. Under the incompressible small-strain model, it is used to compare strain magnitudes from place to place.</p>
<p><code>γ_eq = sqrt( 2(ε_xx² + ε_yy² + ε_zz²) + 4·ε_xy² )</code></p>
<p><code>ε_xy</code> is the tensor shear component. Two representative deformations give the following values.</p>
<table>
  <tr><th>Deformation</th><th>Strain components</th><th>γ_eq</th></tr>
  <tr><td>Pure shear</td><td><code>ε_xy = γ/2</code> with all three normal strains zero, where <code>γ</code> is the
      engineering shear strain.</td><td><code>|γ|</code></td></tr>
  <tr><td>Uniaxial deformation</td><td><code>ε_xx = ε</code> and <code>ε_yy = ε_zz = −ε/2</code>, where <code>ε</code>
      is the axial strain.</td><td><code>√3·|ε|</code></td></tr>
</table>
<p>γ_eq is never negative, and it does not show the shear direction or separate tension from compression.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-19"></a>
<h2>19. Colorbar</h2>
<p>The colorbar is the scale that relates heatmap colors to values. Other display modes do not show a quantity by color, so
the colorbar shows "(overlay disabled)". <b>Colorbar:</b> and <b>Opacity:</b> in the right pane also appear only in the heatmap display modes.</p>
<p>To change the colors, press <b>Display settings…</b> in the right pane and choose a colormap under <b>Colormap:</b>.
The default is <b>Jet</b>.</p>
<p>The initial color limits are calculated separately for each field from the results over the image sequence. The same color can represent different values in different fields or analyses. To compare the same field across analyses, set <b>Min:</b> and <b>Max:</b> of <b>Colorbar:</b> in the right pane to the same limits in each analysis. Values you enter apply to the
current <b>Field:</b> only.</p>

<p>In Lab Mode, with progressive analysis, points in the same frame can use different subset sizes. If the sizes were saved, hover over a point to see the size used there. muDIC fits the whole region using control points and does not use a subset size.</p>

<h3>19.1 Draw style</h3>
<p>Choose how the heatmap is drawn under <b>Draw style:</b> in the right pane. The default is
<b>Interpolated (reference positions)</b>.</p>
<table>
  <tr><th>Draw style</th><th>Between measurement points</th><th>Position of the colors</th></tr>
  <tr><td><b>Interpolated (reference positions)</b></td><td>Interpolated.</td><td>Fixed at the reference positions.</td></tr>
  <tr><td><b>Interpolated (tracked positions)</b></td><td>Interpolated.</td><td>Moved to the tracked position.</td></tr>
  <tr><td><b>Per-subset (reference positions)</b></td><td>Each value is shown without blending.</td><td>Fixed at the reference positions.</td></tr>
  <tr><td><b>Per-subset (tracked positions)</b></td><td>Each value is shown without blending.</td><td>Moved to the tracked position.</td></tr>
</table>
<p>Exported images and videos use the selected style.</p>
<p>With <b>Interpolated (tracked positions)</b>, the view is drawn more coarsely while you drag the slider or during playback, so thin boundaries
look jagged. Exported images and videos do not use the coarser drawing.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-20"></a>
<h2>20. Zoom and display settings</h2>
<p>Zoom and move the view with the mouse. <b>Reset view</b> and the settings for vectors and crosses are in the window that opens when you press
<b>Display settings…</b> in the right pane.</p>
<table>
  <tr><th>Operation</th><th>Result</th></tr>
  <tr><td>Mouse wheel</td><td>Zooms in or out around the cursor.</td></tr>
  <tr><td>Left drag</td><td>Moves the view.</td></tr>
  <tr><td><b>Reset view</b></td><td>Restores zoom and position and fits the whole image in the view.</td></tr>
  <tr><td><b>Vector scale:</b></td><td>The length multiplier of the displacement arrows. The default is 10×.</td></tr>
  <tr><td><b>Vector spacing (every Nth point):</b></td><td>Draws an arrow at every <code>N</code>th point in each row and column. A value of
      1 draws every arrow. The default, <b>Auto</b>, uses the subset size divided by the step size, rounded, as
      <code>N</code>.</td></tr>
  <tr><td><b>Show only points at or above the displacement threshold</b>, <b>Displacement threshold [px]:</b></td>
    <td>When turned on, only the subset-center crosses whose displacement magnitude is at or above the threshold are
      drawn.</td></tr>
</table>

<h4>Display preparation</h4>
<p>After analysis or project loading, SHINARI-2D prepares the display values in the background. You can keep working during
preparation, and the displayed values do not change.</p>

<h4>Memory and disk limits</h4>
<p>Set the memory and disk limits for prepared display values in <b>Display settings…</b>.</p>
<table>
  <tr><th>Setting</th><th>Meaning</th><th>Default</th><th>When a change takes effect</th></tr>
  <tr><td><b>Display memory cache:</b></td><td>The memory limit for retained display values. Values that do not fit are stored
      temporarily on disk while viewing.</td>
    <td><b>Auto</b>: 25% of available memory, up to 4 GiB.</td><td>At the next analysis or project load</td></tr>
  <tr><td><b>Display disk cache:</b></td><td>The limit on the total size of display-value copies kept to speed up the next viewing.
      Copies are stored under <code>output/view_*/display_cache/</code>.</td>
    <td>20 GiB</td><td>A new limit applies immediately</td></tr>
</table>
<p>When the copies exceed the limit, unused older copies are deleted first.</p>
<p>With <b>Display disk cache:</b> at <b>Do not retain (0 MiB)</b>, no copies are kept from the next analysis or project load, and
the next load recalculates the values.</p>
<p>After you quit SHINARI-2D, you can delete the <code>display_cache</code> folders by hand. Analysis results are not lost;
only the next display preparation takes longer.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-21"></a>
<h2>21. Optimization results</h2>
<p>The <b>Subset comparison</b> results screen opens when the subset comparison in §9 finishes. Use it to check the recommended
value and the other compared candidates, and decide on the subset for the analysis. §9.2 explains how the recommendation is
chosen.</p>
<p>After closing it, reopen it with the button in the <b>Optimization results</b> group on the <b>Optimization</b> tab. The
button reads <b>View comparison results</b> after a comparison and <b>Results report</b> after a saved comparison is
opened.</p>

<h4>Contents of the results screen</h4>
<table>
  <tr><th>Location</th><th>Content</th></tr>
  <tr><td>Top</td><td>The input name, the number of images, and the search range used for the comparison.</td></tr>
  <tr><td>Conclusion line</td><td>The recommended or provisionally recommended subset and the reason for it, or the reason why
      no recommendation was made.</td></tr>
  <tr><td><b>Subset to compare</b></td><td>A list of every compared candidate with its DIC analysis success rate.</td></tr>
  <tr><td>Graph</td><td>The DIC analysis success rate of each subset. Click a point to choose that candidate. A hollow point is
      a candidate whose search range could not be confirmed as sufficient, and the list marks it "(review search
      range)".</td></tr>
</table>

<h4>Entering the value for the analysis</h4>
<p>The recommended value is not entered into the analysis settings automatically. Enter it, or any other compared candidate, in
<b>Subset:</b> on the <b>Analysis</b> tab yourself. Choosing a candidate on the results screen does not change the analysis settings.</p>

<h4>When conditions change after the comparison</h4>
<p>If you change conditions such as the frame range, ROI, reference image, or analysis settings after the comparison, the
results screen and the <b>Optimization</b> tab show "Settings have changed since the calculation". The displayed result is a
record of the conditions at the time of calculation. To compare under the current conditions, run the optimization again.</p>

<h4>Saving and opening</h4>
<p>When the comparison finishes, SHINARI-2D creates a folder named after the input and the date and time inside
<code>output/simple_optimizer/</code>, and saves <code>result.json</code>, <code>report.md</code>, and <code>report.html</code>
automatically. If the automatic save fails, the status bar says so; use <b>Save HTML…</b> or <b>Save JSON…</b> on the results
screen to save to a location you choose.</p>
<p>To review a saved comparison, choose its JSON file with <b>Open saved subset comparison…</b> on the File menu. A saved
comparison is for viewing only: it is not checked against the current input and does not change the analysis settings.</p>

<h4>Results screen of the subpixel and spatial processing comparison <b>[Lab Mode only]</b></h4>
<p>After closing the <b>Subpixel and spatial processing comparison</b> results screen, reopen it with <b>View comparison results</b> in the
<b>Subpixel and spatial processing comparison</b> group on the <b>Optimization</b> tab. §9.3 explains the metrics, and §9.5 explains what each graph
aggregates.</p>
<table>
  <tr><th>Tab</th><th>Content</th></tr>
  <tr><td><b>Subpixel method</b></td><td><b>Recommended</b> and the graphs <b>Displacement RMSE [px]</b>,
      <b>Short-wavelength displacement amplitude recovery [%]</b>, and <b>DIC analysis failure rate [%]</b>.</td></tr>
  <tr><td><b>Spatial processing</b></td><td>The graphs <b>Ground-truth error</b> and <b>Short-wavelength response</b> for each of
      the tabs <b>Displacement smoothing σ</b>, <b>Strain window N×N</b>, and
      <b>90% wavelength [px]</b>.</td></tr>
  <tr><td><b>Ground truth</b></td><td>The size, largest ground-truth strain, and error denominator of the eight deformations,
      which graph uses which deformation, and the shape of the local deformation. The largest ground-truth strain is the
      maximum of the strain magnitude <code>√(εxx²+εyy²+2εxy²)</code>.</td></tr>
</table>
<p>A result labeled <b>Comparison incomplete</b> or <b>Not usable for choosing settings</b> at the upper right is not for
choosing settings.</p>
<p>When the comparison finishes, SHINARI-2D saves the report automatically inside
<code>output/simple_optimizer/position_spatial_comparison/</code>. <b>Save HTML report…</b> and <b>Save JSON…</b> save it to a
location you choose. To review a saved comparison, use <b>Open saved subpixel and spatial processing comparison…</b> on the
File menu. A saved comparison is for viewing only and cannot be used to start a new comparison or to change the analysis settings.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-22"></a>
<h2>22. Status bar and menus</h2>
<p>The status bar at the bottom of the window shows the following items.</p>
<table>
  <tr><th>Item</th><th>Content</th></tr>
  <tr><td>File</td><td>The input name, the number of selected frames, and the total number of frames.</td></tr>
  <tr><td>Compute device</td><td>The GPU or CPU that ran the last analysis.</td></tr>
  <tr><td>Backend</td><td>The selected analysis method.</td></tr>
  <tr><td>Log</td><td>The log-file path. §28</td></tr>
</table>
<p>The File menu has the following main items.</p>
<table>
  <tr><th>Item</th><th>Action</th></tr>
  <tr><td><b>Open video / TIFF</b>, <b>Open image folder</b></td><td>Open input data. §2</td></tr>
  <tr><td><b>Open saved subset comparison…</b></td><td>Opens the JSON file of a saved subset comparison. §21</td></tr>
  <tr><td><b>Open saved subpixel and spatial processing comparison…</b> <b>[Lab Mode only]</b></td>
    <td>Opens the JSON file of a saved subpixel and spatial processing comparison. §21</td></tr>
  <tr><td><b>Per-subset CSV</b></td><td>The same command as the button of the same name on the <b>Run</b> tab. §11.4</td></tr>
  <tr><td><b>Save preset</b>, <b>Load preset</b></td><td>Save or load an analysis preset. §12</td></tr>
  <tr><td><b>Save project</b>, <b>Save project as (.dicproj)…</b>, <b>Load project (.dicproj)…</b></td>
    <td>Save or load a project, including the analysis results. §12</td></tr>
</table>
<p>Choosing <b>Report a bug or request a feature…</b> on the Help menu takes you to the report form on the <b>Help</b> tab. §26 explains the
Settings menu.</p>

<h3>22.1 Bug reports and feedback</h3>
<p>Send bug reports, feature requests, and questions from the report form on the <b>Help</b> tab. You do not need a browser or
a Google sign-in.</p>
<ol>
  <li>Choose the report type.</li>
  <li>Fill in <b>Description (required)</b>. Fill in the optional fields if needed.</li>
  <li>To attach images, press <b>Add images</b> and choose them. You can attach up to 3 PNG or JPEG images, at most 2 MiB each
      and 5 MiB in total.</li>
  <li>Press <b>Send</b> and wait until receipt is confirmed.</li>
</ol>
<p>The report contains what you entered, the images you selected, and the SHINARI-2D version. Screenshots, logs, and analysis
data are never collected automatically.</p>
<p>Press <b>Cancel send</b> to stop sending. The outcome determines the next step, as follows.</p>
<table>
  <tr><th>Outcome</th><th>Next step</th></tr>
  <tr><td>Accepted</td><td>Keep the receipt number. Do not resend, even if the notification email is shown as
      unconfirmed.</td></tr>
  <tr><td>Canceled, or the connection failed</td><td>Your entries are kept. The report may have arrived, so send the same
      content again to check the receipt status.</td></tr>
</table>
<p>Closing the project tab or quitting SHINARI-2D discards the draft, so keep a separate copy of anything you need.</p>
<div class="warn">Review your report before sending it. Image metadata is removed, but any name or unpublished data visible in
the image itself is not. Any name or reply email address you enter is also sent to the developer. Reports and images are stored
privately in Google storage managed by the developer and are not deleted automatically. After storing a report, the service
emails the report and images to the address configured by the developer.</div>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-23"></a>
<h2>23. Image preprocessing</h2>
<p>Image preprocessing adjusts the brightness and noise of the images before analysis. When an analysis starts, every frame of the input goes through the <b>Processing steps</b> list from top to bottom, and the processed images are analyzed.</p>
<ol>
  <li>On the <b>Image processing</b> tab, choose a step under <b>Add:</b> and press <b>+</b>.</li>
  <li>Set the fields of the added step for your own images.</li>
  <li>Turn on <b>Process images first</b>.</li>
  <li>Press <b>Start analysis</b> on the <b>Run</b> tab.</li>
</ol>
<p>Image processing can also change the genuine pattern in the images, so compare the analysis results with and without the processing.</p>

<h4>Processing steps</h4>
<table>
  <tr><th>Step</th><th>Action</th></tr>
  <tr><td><b>Flat-field correction (I/I0)</b></td><td>Divides each image by the flat-field image (I0). The flat-field image is acquired without the specimen and is selected in <b>Flat-field image (I0):</b>. A pixel whose ratio cannot be computed, for example where the flat-field value is 0, is set to 0. This 0 is not a measured value.</td></tr>
  <tr><td><b>Optical density (OD)</b></td><td>Computes <code>OD = ln(B) − ln(max(I, floor))</code> from the background image B and each image I. Select a background image or folder in <b>Background path:</b>. For a folder, the images selected by <b>Start index:</b>, <b>End index:</b>, and <b>Step:</b> are averaged. <b>Sample floor:</b> is the lower limit of the pixel value before the logarithm is taken. If the background contains a value of 0 or less or a value that is not finite, the step stops without processing.</td></tr>
  <tr><td><b>Log transform (Beer-Lambert)</b></td><td>Takes the natural logarithm of the pixel value divided by <b>Reference intensity:</b>. A ratio below <b>Minimum ratio:</b> is replaced by that limit. <b>Direction:</b> selects the sign.</td></tr>
  <tr><td><b>Outlier removal</b></td><td>Within a single image, replaces a pixel with the local median when it differs from that median by more than <b>Threshold:</b>. <b>Radius [px]:</b> sets the neighborhood size, and <b>Target:</b> selects bright points, dark points, or both. <b>Threshold:</b> uses the same intensity unit as the input images. The initial 0.10 suits log-transformed values, so raise it to match the intensity of integer images. Because the test uses one image only, a small threshold can also replace bright or dark points of the speckle.</td></tr>
  <tr><td><b>Temporal outlier removal</b></td><td>Replaces pixels of the images to remove points that appear in a single frame. It is separate from <b>Hampel outlier removal</b>, which acts on the displacement after analysis. Only a pixel brighter than the previous frame, the next frame, and the local median of the same image (its size set by <b>Median width [px]:</b>) by more than <b>Threshold:</b> + ⌊median ÷ <b>Brightness divisor:</b>⌋ is replaced with the local median (where the median is negative, the division term is 0).<br><b>Target:</b> selects whether dark points are also handled. <b>Threshold:</b> uses the same intensity unit as the input images, and its initial value suits integer images of about 10 bits. For images with values from 0 to 1, or after <b>Optical density (OD)</b>, a log transform, or <b>Flat-field correction (I/I0)</b>, lower it to match the size of the values.<br>The first and last frames cannot be judged and pass through unchanged. When used with <b>Time average</b>, place it before that step. In a sequence where the pattern moves about 1 px or more per frame, peaks of the pattern may also be replaced, and in noisy images, peaks of the noise; check them with <b>Replaced pixels</b> in the preview, and raise <b>Threshold:</b> if many are replaced.</td></tr>
  <tr><td><b>Time average</b></td><td>Averages neighboring images. <b>Images:</b> sets the count, <b>Direction:</b> selects which images are used, and <b>Weights:</b> chooses <b>Uniform weights</b> or <b>Gaussian weights</b>. With <b>Centered</b>, an odd count uses equal numbers of past and future images around the current image, and an even count uses one more future image. At the beginning and end, only available images are averaged. When the exported range is narrowed, images outside the range are still used for the average. <b>Gaussian weights</b> is a temporal Gaussian blur. <b>Temporal σ [frame]:</b> sets its spread; set <b>Images:</b> to at least 6σ+1. Averaging reduces noise but makes fast motion look smaller. For a vibration with a period of 10 frames measured on synthetic images, about 37% of the amplitude remained with 7 images of <b>Uniform weights</b> and about 96% with <b>Gaussian weights</b> at σ 0.5.</td></tr>
  <tr><td><b>Gaussian blur</b></td><td>Blurs each image. <b>Sigma σ [px]:</b> sets the width as the standard deviation of the Gaussian.</td></tr>
  <tr><td><b>Gaussian blur subtraction</b></td><td>Subtracts from each image a copy of that image blurred with a Gaussian of large σ. Slow intensity variations, such as uneven illumination or thickness, disappear, and the speckle contrast remains.<br><b>Subtracted σ [px]:</b> sets the spread of the blur; make it much larger than the speckle size. With <b>Blur direction:</b> set to <b>Horizontal only</b>, the image blurred along rows only is subtracted, which also removes variations that are fine in the vertical direction, such as horizontal streaks. Speckle components that vary slowly along rows are subtracted with them, so the error of the vertical displacement is larger than with <b>Both directions</b>, and it grows as <b>Subtracted σ [px]:</b> gets smaller. Within about 2σ of the left and right image edges, the error grows when the image moves.<br><b>Smoothing σ [px]:</b> is a small Gaussian blur that suppresses pixel noise; the initial value 0 applies no smoothing. Use it for noisy images. On synthetic images with little noise, a value of 1.2 increased the displacement error by 10–20% with <b>Method:</b> set to <b>Parabolic fit</b>, and changed it by a few percent at most with <b>IC-GN</b>. See §7.<br>The processed values are positive and negative values centered on 0. Images without slow intensity variations do not need this step. <b>Removed low-frequency background</b> in the preview shows the subtracted image.</td></tr>
  <tr><td><b>Local contrast</b></td><td>Raises local contrast with contrast-limited adaptive histogram equalization (CLAHE). <b>Tile grid size:</b> divides the image into tiles for processing. A larger <b>Clip limit:</b> also amplifies noise.</td></tr>
  <tr><td><b>Fixed 16-bit OD encoding</b></td><td>Saves the processed value S as a 16-bit integer Q in TIFF files, rounding offset + scale × S to the nearest integer (exact halves to the even integer): <code>Q = rint(offset + scale × S)</code>. The initial values are an offset of 32768 and a scale of 4096. <b>Offset:</b>, <b>Scale:</b>, <b>TIFF compression:</b>, <b>Preserve source filenames</b>, and <b>Write processing record to TIFF</b> can be set. Only <b>Display range</b> can follow this step, and a step added with <b>Add:</b> is inserted before it. It cannot be combined with <b>Save as 16-bit integers</b> of <b>Flat-field correction (I/I0)</b>. If Q falls outside the range 0–65535 at any pixel, or a value is not finite, the step stops without saving.</td></tr>
  <tr><td><b>Display range</b></td><td>Measures the minimum and maximum of the specified region in the image selected by <b>Image index:</b>. Images are numbered from 0. Setting all the region fields to 0 measures the whole image. The measured values are used for display and for review AVI files and do not change the pixel values used for analysis. When images are converted to 8-bit for analysis under the conditions in §2.2, these values set the conversion range.</td></tr>
</table>
<p><b>Comparison views and export range in the image processor:</b> Only when <b>Gaussian blur subtraction</b> or <b>Temporal outlier removal</b> is enabled does the <b>Processed</b> pane show a selector with <b>Removed low-frequency background</b> and <b>Replaced pixels</b>. When the exported frames are narrowed with <b>Export (1-based):</b> (<b>Frame range (1-based):</b> in batch processing), temporal steps still use frames outside the range. For X-ray transmission images, order the steps <b>Temporal outlier removal</b>, <b>Time average</b>, <b>Optical density (OD)</b>, <b>Gaussian blur subtraction</b>.</p>

<h4>Processed images</h4>
<p>The processed images are saved as 32-bit floating-point TIFF files in a processed-image folder next to the input. With <b>Save as 16-bit integers</b> of <b>Flat-field correction (I/I0)</b> or with <b>Fixed 16-bit OD encoding</b>, they are 16-bit integer TIFF files. The original video or images are never modified. For the same input and processing steps, these images are reused without processing again. §12.2 explains the folder name, its automatic deletion, and how to keep it.</p>
<p>With <b>Fixed 16-bit OD encoding</b>, the TIFF files in the processed-image folder and those written with <b>Export ▾</b> and <b>Batch…</b> in the image processor hold 16-bit integers (compressed unless <b>TIFF compression:</b> is <b>Uncompressed</b>). A stored value Q is converted back to the processed value by S = (Q − offset) ÷ scale; with the initial values, S = (Q − 32768) ÷ 4096. The restored values are rounded to steps of 1 ÷ scale. When <b>Write processing record to TIFF</b> is turned on, the formula is written to <code>formula</code> in the ImageDescription tag of each TIFF file. Numbered TIFF files written with <b>Export ▾</b> or <b>Batch…</b> also have the offset and scale written to <code>.shinari_preprocess_manifest.json</code> in the output folder, and they keep the source file names when <b>Preserve source filenames</b> is turned on. When such a folder is used as input and an analysis is started with <b>Process images first</b> turned on, a confirmation appears so that the same processing is not applied twice.</p>
<p>When <b>Save as 16-bit integers</b> is turned on in <b>Flat-field correction (I/I0)</b>, the processed images are saved as compressed 16-bit integer TIFF files. Besides the processed-image folder, this setting applies to the TIFF files written with <b>Export ▾</b> and <b>Batch…</b> in the image processor. Each stored value is the ratio to the flat-field image multiplied by a scale and rounded to an integer. The scale is a power of two set by the maximum of the flat-field image, and the image processor shows it when an export or <b>Batch…</b> finishes. The scale is also written to the ImageDescription tag of each TIFF file as <code>shinari_value_scale</code>. Dividing a stored value by the scale gives the ratio to the flat-field image.</p>
<p>Multiplying a stored value by the flat-field value of the same pixel, dividing by the scale, and rounding gives back the original pixel value. Use the flat-field image selected in <b>Flat-field correction (I/I0)</b>. To check that it is the same image, compare <code>shinari_background_sha256</code> in the ImageDescription tag with the SHA-256 of the flat-field image file. The only pixels that cannot be restored are those where the flat-field value is 0 or less or not a finite number, and those whose ratio is too large and is stored as the upper limit, 65535. When there are such pixels, their number is shown when an export finishes and when an analysis starts.</p>
<p><b>Save as 16-bit integers</b> can be used when the input consists of grayscale unsigned integer images of up to 16 bits and the only other enabled step is <b>Display range</b>. It cannot be used with videos or color images. The maximum of the flat-field image must be 16220 or less. While the option is off and another step rules it out, <b>Save as 16-bit integers</b> is unavailable, and hovering over it shows the reason. While the option is on and a condition is not met, the reason appears below <b>Save as 16-bit integers</b>. An export or analysis started in that state stops with the reason instead of saving 32-bit floating-point files.</p>
<p>In an example of 10-bit X-ray transmission images of 5120×1024 px, the scale was 1024 and each saved frame took 3.95 MiB, about 1/5 of the 20.0 MiB taken as 32-bit floating point. The original 10-bit files took 6.25 MiB per frame. A very bright pixel in the flat-field image raises the scale and makes the files larger. The analysis values change only by the rounding of the stored values. In this example, the mean displacement difference was 0.001 px or less. Because the images were noisy, the median difference over the measurement points was 0.05 px, the same as when random changes as large as the rounding were added to the 32-bit floating-point images. At measurement points with a low correlation coefficient, a value can also change greatly or switch between a valid value and a missing value. Reading the compressed images took longer, so the analysis took 7–10 ms more per frame, which made it about 2% longer in total on the GPU and about 0.2% longer on the CPU.</p>
<p>The values are stored as 16-bit integers even for 10-bit images because the stored values can exceed 1023, the 10-bit maximum. With the scale of 1024 in this example, the ratio exceeds 1 at pixels brighter than the flat-field image, and the stored value is 1024 or more. The largest stored value was 2391.</p>

<h4>Presets</h4>
<p><b>Save…</b> saves the processing steps as an image-processing preset. The default destination is <code>Presets</code> in <code>User_Analysis_Output</code>. To load a preset, choose a file with <b>Load preset…</b> or choose from the <b>Saved ▾</b> list.</p>
<p>The <b>Saved ▾</b> list and the <b>Saved settings:</b> list of <b>Batch…</b> show the presets in <code>Presets</code> and the presets in the last save folder when it is a different folder. When names match, the file in the last save folder is read. A folder opened with <b>Load preset…</b> is not added to the lists.</p>
<p>Image-processing presets are separate files from analysis presets. The on/off state of <b>Process images first</b> and the processing steps are also saved in analysis presets and projects.</p>

<h4>Image processor</h4>
<p><b>Open image processing window…</b> opens a separate window with the current processing steps and input. There you compare the images before and after processing, edit the steps, and drag to select a measurement region. Edits appear in both windows. Starting the processor by itself with <code>Start_Preprocess.bat</code> opens an empty list of steps.</p>
<p>During an analysis or an optimization, <b>Open image processing window…</b> and <b>Save…</b> still work, but neither window can change the processing steps or load a preset.</p>

<h4>Exporting a review AVI</h4>
<p><b>Export ▾</b> and <b>Batch…</b> in the image processor can also write the processed images to a review AVI. <b>Batch…</b> processes several TIFF folders together. An AVI requires an enabled <b>Display range</b> step.</p>
<p>The playback rate of a review AVI is unrelated to the recording frame rate. <b>Export ▾</b> always uses 30 images per second, and <b>Batch…</b> uses <b>Review-video playback rate [images/s]:</b>.</p>
<p>Run <b>Batch…</b> only on series of the same image size. Regions of the processing steps are set in pixel positions, so a series whose images are too small for a region is not processed.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-24"></a>
<h2>24. Batch analysis</h2>
<p>Batch analysis runs several inputs with the same analysis settings. Open the <b>Batch analysis</b> tab at the top of the window, then proceed as follows.</p>
<ol>
  <li>Choose a mode in <b>Input mode:</b>.</li>
  <li>Press <b>Choose…</b> beside the input field and select the folder that holds the inputs. The inputs found appear in the table, and one row is one job.</li>
  <li>If needed, edit <b>FPS</b>, <b>Start frame</b>, <b>End frame</b>, and <b>Step</b> in each row.</li>
  <li>Check the analysis settings and the destinations.</li>
  <li>Press <b>Start batch analysis</b>.</li>
</ol>
<table>
  <tr><th><b>Input mode:</b></th><th>One job per</th></tr>
  <tr><td><b>Video files (AVI / MP4 / MOV / MKV)</b></td><td>Video directly inside the parent folder</td></tr>
  <tr><td><b>TIF sequence folders (parent folder → one job per subfolder)</b></td><td>Subfolder that is directly inside the parent folder and contains TIFF images</td></tr>
  <tr><td><b>Multi-page TIFF (one job per .tif/.tiff file in a folder)</b></td><td>Multi-page TIFF file directly inside the folder. A file with a single page is treated as one image of an image sequence and is skipped.</td></tr>
</table>

<h4>Analysis settings</h4>
<p>By default, batch analysis uses the current <b>Single analysis</b> settings. <b>Load from file…</b> loads an analysis preset for batch analysis only. <b>Sync with single analysis</b> returns to the current <b>Single analysis</b> settings.</p>

<h4>Job table</h4>
<p><b>FPS</b> is initially the value read from the video file, or 0 for TIFF images. Applying the low-pass time-series filter to the CSV output requires a positive FPS for every job.</p>
<p><b>Start frame</b> and <b>End frame</b> count from 0, and the frame numbered <b>End frame</b> is not analyzed.</p>

<h4>Destinations</h4>
<p>A project is saved automatically to <b>Project destination:</b> when each job finishes. A file with the same name at the destination is not overwritten; the new file gets a different name.</p>
<p><b>Save per-subset CSV</b> is on by default and exports seven strain components. To choose other values, such as displacement or correlation, switch it off and back on to open the component selector. The selected components appear below the checkbox. Correction and time-series filters are applied as in the settings in use. No CSV is written while <b>Per-subset CSV destination:</b> is empty or while <b>Save per-subset CSV</b> is off.</p>

<h4>With image preprocessing</h4>
<p>If <b>Process images first</b> is on in the settings in use, the input of each job is also processed before analysis. Projects saved by batch analysis record the original input. Processed-image folders are subject to the automatic deletion in §12.2, so keep the original inputs for re-analysis.</p>

<h4>Parallel jobs</h4>
<p><b>Parallel job count:</b> sets how many inputs are analyzed at the same time. Analysis on the GPU runs jobs one at a time. When CPU capacity or free memory is limited, fewer jobs can run at the same time. The status shows the actual number and the reason.</p>

<h4>Failure and stopping</h4>
<table>
  <tr><th>Situation</th><th>Behavior</th></tr>
  <tr><td>CPU parallel processing fails</td><td>The status reports it. Partial results of unfinished jobs are discarded and those jobs restart from their <b>Start frame</b>.</td></tr>
  <tr><td>Reading, checking, or saving an input fails</td><td>No retry. The job fails. No incomplete project is saved. The conditions for saving a readable range with a warning are the same as in §2.2.</td></tr>
  <tr><td>You press <b>Stop batch analysis</b></td><td>No retry. Completed jobs keep their state and output files, and unfinished jobs are not marked as complete.</td></tr>
</table>
<p>To run a failed job again, correct its row and press <b>Start batch analysis</b>. This run analyzes every job in the table, including jobs that succeeded.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-25"></a>
<h2>25. Compute device</h2>
<p><b>Compute device:</b> sets how SHINARI-2D chooses between the GPU and the CPU. The default is <b>Auto</b>.</p>
<table>
  <tr><th>Choice</th><th>Behavior</th></tr>
  <tr><td><b>CPU only</b></td><td>Analyzes on the CPU only.</td></tr>
  <tr><td><b>Auto</b></td><td>Uses the GPU only when the analysis conditions are supported, the workload is large enough, and <code>setup.bat</code> has recorded that the GPU works on this computer. Otherwise uses the CPU. The workload is too small when the number of measurement points multiplied by the number of frames is below 150,000.</td></tr>
  <tr><td><b>GPU required</b></td><td>If the GPU cannot be used or has no check record, the analysis does not start and never switches to the CPU.</td></tr>
</table>

<h4>Conditions for GPU analysis</h4>
<table>
  <tr><th>Item</th><th>Supported on the GPU</th></tr>
  <tr><td><b>Analysis method:</b></td><td>ZNCC</td></tr>
  <tr><td>Reference mode</td><td>Fixed reference, <b>Incremental initial guess</b></td></tr>
  <tr><td>Subpixel method</td><td><b>Parabolic fit</b>, <b>Gaussian fit</b>, <b>IC-GN</b></td></tr>
  <tr><td><b>IC-GN interpolation:</b></td><td><b>bspline5</b>, <b>bspline3</b></td></tr>
  <tr><td><b>Shape function:</b></td><td><b>First order</b>, <b>Second order</b></td></tr>
  <tr><td>Image type</td><td>8-bit and 16-bit integer, 32-bit and 64-bit floating point</td></tr>
</table>
<p>In Lab Mode, incremental correlation, global motion prediction, and progressive analysis, including its combination with <b>Incremental initial guess</b>, are also supported on the GPU. Incremental correlation runs on the GPU only when the subpixel method is <b>IC-GN</b>. muDIC runs on the CPU.</p>
<p>After setup checks the GPU, supported reference modes and subpixel methods can use it. A combination that failed the GPU check can run on the CPU. When progressive analysis is combined with <b>Incremental initial guess</b>, GPU and CPU results can differ slightly. Where matching is unstable, for example in repeating patterns, the results can differ greatly: the GPU and the CPU can match the same point to different patterns, or the point can have a missing value on only one of them.</p>

<h4>Start-up check and failure</h4>
<p>At the start of an analysis, the GPU start-up check waits for up to 2 minutes, and you can stop it while waiting. If the check times out, analysis does not start and does not switch to the CPU, even in <b>Auto</b>. Try again later, or explicitly select <b>CPU only</b> to analyze on the CPU.</p>
<p>If GPU processing fails during analysis with <b>Auto</b>, all partial GPU results are discarded and the analysis restarts from the first frame of the frame range on the CPU. <b>GPU required</b> reports the failure and ends the analysis. In batch analysis with <b>Auto</b>, once the GPU is judged to have failed, the remaining jobs run on the CPU.</p>
<p>GPU processing can fail if GPU memory is insufficient, the ROI contains a region with no texture (a uniform area), or another analysis is using the GPU. Choose <b>CPU only</b> to keep the entire ROI and the same analysis settings. To continue on the GPU, increase the step size or reduce the subset size if memory is insufficient, or exclude uniform areas from the ROI if a region with no texture caused the failure.</p>
<p>When <b>Auto</b> uses the CPU, hover over "Compute device: CPU (see reason)" in the status bar to see the reason.</p>

<h4>GPU setup</h4>
<p><code>setup.bat</code> installs the GPU components and checks the GPU on this computer. GPU processing requires an NVIDIA GPU of the Turing generation or later (compute capability 7.5 or higher) and NVIDIA driver 580 or later. Setup checks that the GPU measures known displacements, including fractions of a pixel, in three images (a reference and two shifted images) analyzed with <b>Incremental initial guess</b> and IC-GN. Setup reuses a valid passing result for this PC. If a previous GPU check still lists failed methods, setup repeats the check, including those methods. Setup also repeats the check when an update of SHINARI-2D changes the GPU calculation, or when you change the runtime environment, such as the GPU driver. CPU analysis works whether or not the check passes.</p>
<p>To skip the GPU preparation and check, open PowerShell in the SHINARI-2D folder that holds <code>setup.ps1</code> and run the following command instead of <code>setup.bat</code>.</p>
<p><code>powershell -NoProfile -ExecutionPolicy Bypass -File .\\setup.ps1 -SkipGpuSetup</code></p>
<p>If a message about the GPU check record appears, close SHINARI-2D and run <code>setup.bat</code> again to repeat the GPU check. If it passes, analysis can use the GPU. On a computer without an NVIDIA GPU, no action is needed; the analysis runs on the CPU.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-26"></a>
<h2>26. Settings menu</h2>
<p>The <b>Settings</b> menu changes the analysis mode, language, theme, and layout.</p>
<table>
  <tr><th>Item</th><th>Behavior</th></tr>
  <tr><td><b>Analysis mode</b></td><td><b>Standard Mode</b> shows only the controls needed for ZNCC analysis. <b>Lab Mode</b> adds the controls of the features listed in §1.2. Switching does not erase the values you entered.</td></tr>
  <tr><td><b>Language</b>, <b>Theme</b></td><td>A change takes effect after a restart. SHINARI-2D asks whether to restart now.</td></tr>
  <tr><td><b>Reset layout to defaults</b></td><td>Restores the widths of the left-hand tabs and the right pane, and the height split between the view and the controls below it.</td></tr>
</table>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-27"></a>
<h2>27. Keyboard and mouse</h2>
<h3>27.1 Keyboard</h3>
<table>
  <tr><th>Key</th><th>Action</th></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">O</span></td><td>Open video / TIFF</td></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">E</span></td><td>Per-subset CSV</td></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">S</span></td><td>Save project</td></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">Shift</span>+<span class="key">S</span></td><td>Save project as (.dicproj)…</td></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">Q</span></td><td>Quit</td></tr>
  <tr><td><span class="key">F1</span> / <span class="key">Shift</span>+<span class="key">F1</span></td><td>Open the Quick manual / Detailed manual</td></tr>
  <tr><td><span class="key">Space</span> / <span class="key">Home</span> / <span class="key">End</span></td><td>Space plays or pauses. Home and End go to the first and last frame.</td></tr>
  <tr><td>← → ↑ ↓</td><td>When a point is pinned, move the pin added or moved last to the neighboring measurement point. When no point is pinned, ← and → go to the previous and next frame.</td></tr>
  <tr><td><span class="key">Esc</span></td><td>Remove all pins. While the time-series graph is in front, Esc returns a zoomed graph to the full view and closes a graph in the full view.</td></tr>
</table>

<h3>27.2 Mouse in the view and the time-series graph</h3>
<table>
  <tr><th>Operation</th><th>Action</th></tr>
  <tr><td>Turn the mouse wheel in the view</td><td>Zoom the view in or out.</td></tr>
  <tr><td>Left-drag in the view</td><td>Pan the view.</td></tr>
  <tr><td>Right-click in the view</td><td>Pin the measurement point nearest the cursor with a red circle and show its time-series graph.</td></tr>
  <tr><td><span class="key">Ctrl</span>+right-click in the view</td><td>Add another measurement point and overlay the time series in different colors.</td></tr>
  <tr><td>Left-click the time-series graph</td><td>Go to the frame at that position.</td></tr>
  <tr><td><span class="key">Ctrl</span>+drag or turn the wheel on the time-series graph</td><td>Ctrl+drag zooms to a rectangle, and the wheel zooms in or out. Double-click or press <span class="key">Esc</span> to return to the full view. When 200 frames or fewer are visible, a point appears for each frame.</td></tr>
  <tr><td>Press <b>Time-series filter…</b> on the time-series graph</td><td>Opens the time-series filter settings. §16</td></tr>
</table>
<p>On the time-series graph, a trial curve is labeled <b>Filter preview</b>, and a curve from applying the filter to all analysis results is labeled <b>Filtered</b>.</p>
<p>Corrected results are prepared in the background after an analysis or a project load. Until they are ready, the graph shows <b>Original data</b>; if a corrected view is selected, it updates when preparation finishes.</p>
<p>During strain measure conversion, the strain of the saved measure remains visible. Until correction or conversion of a frame finishes, the last completed image remains visible with its frame number and values.</p>

<h3>27.3 Tabs</h3>
<table>
  <tr><th>Operation</th><th>Action</th></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">T</span> / <b>+</b> at the top right</td><td>Add a new empty project tab. To open a saved analysis, use <b>Load project</b> in that tab.</td></tr>
  <tr><td><span class="key">Ctrl</span>+<span class="key">W</span></td><td>Close the current tab. Closing the last tab quits SHINARI-2D.</td></tr>
</table>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-28"></a>
<h2>28. Log file</h2>
<p>The log file helps you find and report the cause of an error. Its usual location is <code>%TEMP%\\shinari\\shinari.log</code>. The actual path appears at the right end of the status bar in the first tab opened at startup.</p>
<p>The log records items such as analysis errors, unexpected errors, and the numbers of images that could not be read or compared during optimization.</p>

<h4>Reporting with the log</h4>
<ol>
  <li>Open the log in a text editor such as Notepad, and copy only the relevant lines around the error into <b>Description (required)</b> on the <b>Help</b> tab. <b>Description (required)</b> holds at most 8000 characters, including the rest of your report.</li>
  <li>Remove personal information, unpublished data, and file locations from the copied text.</li>
  <li>Enter <b>Reply email (optional)</b> if you want to receive requests for more information.</li>
</ol>
<p>The form accepts only PNG/JPEG image attachments, not log files. §22.1 explains the form.</p>

<h4>If a log cannot be created</h4>
<p>If a log cannot be created, SHINARI-2D still starts and the status bar shows "File logging unavailable". In that case, include in your report the displayed error message, your last operation, and the drive you were saving to.</p>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-29"></a>
<h2>29. Choosing analysis settings</h2>
<p>Choose the subset size, step size, and search range for your images and deformation. Set them in the following order, then check the results.</p>
<ol>
  <li>Set <b>Frame rate [fps]:</b>, <b>Scale mm/px:</b>, and the ROI from your recording conditions.</li>
  <li>Choose the subset size and step size from the pattern size and the smallest deformation you need to resolve. §6.2 gives a guideline.</li>
  <li>Check the displacement to cover in the table in §6.5, and set <b>Search range:</b> larger than that displacement.</li>
  <li>On representative frames, check the correlation values and the fraction of missing values.</li>
  <li>If you add correction, a time-series filter, or image preprocessing, compare the result with the result without it and check that local deformation remains.</li>
</ol>
<p>To check the accuracy of displacement and strain, analyze images with a known displacement recorded under the same conditions and compare the results. Use the same images to check the effect of correction, a time-series filter, or image preprocessing as well.</p>

<h4>When the results are not as expected</h4>
<table>
  <tr><th>Symptom</th><th>Cause</th><th>Action</th></tr>
  <tr><td>Missing values increase in frames with large motion</td><td>The displacement exceeds the search range and the correlation peak lies on the edge of the range. A measurement point with its peak on that edge becomes a missing value.</td><td>Set <b>Search range:</b> larger than the largest displacement. The displacement to cover depends on the reference mode; see the table in §6.5.</td></tr>
  <tr><td>Some measurement points differ sharply from their neighbors</td><td>When the displacement exceeds the search range, a different pattern inside the range can match. These points do not become missing values.</td><td>Review <b>Search range:</b>. Use the correction in §15 to replace the remaining outliers.</td></tr>
  <tr><td>Many missing values or a mottled displacement field</td><td>The subset is too small to hold enough pattern for matching.</td><td>Increase <b>Subset:</b>.</td></tr>
  <tr><td>Fine deformation looks flat</td><td>The subset is large and averages the deformation.</td><td>Decrease <b>Subset:</b>. If matching becomes unreliable, try the original size with the second-order IC-GN shape function and compare the results. See §7.</td></tr>
  <tr><td>Strain appears without in-plane deformation</td><td>In single-camera 2D images, out-of-plane motion produces apparent in-plane displacement and strain.</td><td>Analysis settings cannot remove this effect. Record again so that the surface does not move in depth.</td></tr>
  <tr><td>Values drift as frames advance <b>[Lab Mode only]</b></td><td>With incremental correlation, matching errors accumulate over time.</td><td>Keep the displacement between adjacent analysis frames within the search range, and check the accumulated error with a known displacement.</td></tr>
  <tr><td><b>Displacement smoothing σ:</b> weakens local deformation <b>[Lab Mode only]</b></td><td>σ is in units of the step size. Smoothing also weakens local deformation.</td><td>Compare candidate values against σ = 0 and choose a value that keeps the known amplitudes and the smallest structures you need. To keep the same standard deviation in pixels when the step size increases, reduce σ by the same factor. §6.8</td></tr>
</table>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-30"></a>
<h2>30. Troubleshooting</h2>
<p>If a message appears, find the row with the same text in the table below.</p>

<h4>Messages and startup problems</h4>
<table>
  <tr><th>Symptom</th><th>Cause</th><th>Action</th></tr>
  <tr><td>The destination is out of space or its storage quota has been reached.</td><td>The drive that holds the destination lacks free space, or the destination has reached its quota. Even an overwrite needs room for both the old file and the new temporary output until the operation is complete.</td><td>Remove other files you no longer need, or choose another destination.</td></tr>
  <tr><td>The specified file or folder cannot be accessed.</td><td>Your access rights are insufficient, or another app has the file open.</td><td>Close that app and try again, or choose a location you can write to.</td></tr>
  <tr><td>The destination is read-only.</td><td>The destination cannot be written to.</td><td>Choose a destination that allows writing.</td></tr>
  <tr><td>There is not enough memory to complete the operation.</td><td>Memory is insufficient.</td><td>Close other apps, or split the frame range and analyze the parts separately. When you split it, also check the reference image and the time-series filter settings.</td></tr>
  <tr><td>The file or device operation could not be completed.</td><td>This message alone does not identify a single cause.</td><td>Check whether another app is using the file and whether the destination is accessible. If the problem persists, report the message and the relevant log excerpt using the method in §28.</td></tr>
  <tr><td>An operation fails unexpectedly</td><td>The message does not identify a cause.</td><td>Follow any next step shown in the dialog. If none is shown, report the message and the relevant log excerpt using the method in §28.</td></tr>
  <tr><td>"ROI is too small" error</td><td>The ROI cannot hold even one subset.</td><td>Reduce the subset size or enlarge the ROI.</td></tr>
  <tr><td>A folder or file path is too long</td><td>The extracted folder or the destination is nested too deeply.</td><td>Use a shallower extracted folder and destination. Do not rename the files inside <code>output/simple_optimizer/</code>.</td></tr>
  <tr><td>First-time setup runs out of disk space even though SHINARI-2D was extracted to another drive</td><td>Besides the extracted folder, setup needs free space for SHINARI-2D's own Python environment in <code>%LOCALAPPDATA%\\SHINARI-2D</code> and for temporary files in <code>%TEMP%</code>.</td><td>Check the free space on the drives that hold these two locations. Both are usually on the C: drive. For details, see "Storage and updates" in <code>README.md</code> in the <code>SHINARI-2D</code> folder.</td></tr>
  <tr><td>An error occurs with muDIC <b>[Lab Mode only]</b></td><td>muDIC is not installed, SHINARI-2D was not restarted after the installation, or a muDIC setting is unsuitable.</td><td>Install muDIC as described in §8 and restart SHINARI-2D. If muDIC is installed, review <b>X control points:</b>, <b>Y control points:</b>, <b>B-spline degree:</b>, and <b>Max iterations:</b>.</td></tr>
</table>

<h4>Analysis and display problems</h4>
<table>
  <tr><th>Symptom</th><th>Cause</th><th>Action</th></tr>
  <tr><td>No displacement is detected</td><td>The motion exceeds the search range, or the pattern is insufficient for matching.</td><td>Widen the search range. Check that the speckle pattern is sufficient, and increase the image contrast if needed.</td></tr>
  <tr><td>Analysis is very slow</td><td>There are too many measurement points and frames.</td><td>Increase the step size, narrow the ROI, or increase <b>Frame step:</b> to analyze fewer frames. §3</td></tr>
  <tr><td>Results are very noisy</td><td>The pattern quality may be low, or the subset may be too small. If you used incremental correlation in Lab Mode, tracking errors can also accumulate.</td><td>Check the pattern and correlation values, then compare a larger subset or the correction in §15 with the raw results. If you used incremental correlation, also compare with the result of <b>Incremental initial guess</b>, which keeps the reference image fixed. Use as little smoothing as possible to preserve local changes.</td></tr>
  <tr><td>Very small vibrations are not visible</td><td>Temporal averaging or a large step size weakens the amplitude.</td><td>First check the raw results. Then reduce the <b>Moving average</b> window of the time-series filter and <b>Images:</b> of the <b>Time average</b> image-processing step, and use a smaller step size if needed. In Lab Mode, also reduce <b>Displacement smoothing σ:</b>.</td></tr>
  <tr><td>Subset-center crosses are too small or too large</td><td>The arm length follows the spacing of the measurement grid.</td><td>Use the mouse wheel over the image to zoom in or out. This changes the display without changing the measurement grid or rerunning the analysis. §20</td></tr>
  <tr><td>The heatmap extends beyond the ROI</td><td>A tracked-position heatmap follows the measurement points, which can move outside the original ROI.</td><td>Choose <b>Interpolated (reference positions)</b> to check the area analyzed. If the area is incorrect, set <b>Enable ROI</b> and its rectangle, then analyze again.</td></tr>
  <tr><td>The displacement field contains spikes that differ sharply from neighboring points</td><td>False matches or jumps produce outliers.</td><td>Turn on <b>Apply correction</b> under <b>Post-processing / correction</b>, then set <b>Display:</b> to <b>Subset center (after correction)</b>. §15 explains the correction steps.</td></tr>
</table>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-31"></a>
<h2>31. Analysis method names</h2>
<p>An analysis preset <code>.json</code> file records the analysis method by the internal identifier in the table below, not by the GUI label.</p>
<table>
  <tr><th>GUI label</th><th>Internal identifier</th><th>Description</th></tr>
  <tr><td>ZNCC</td><td><code>TplMatch</code></td><td>Subset matching by zero-mean normalized cross-correlation. §6.1</td></tr>
  <tr><td>muDIC <b>[Lab Mode only]</b></td><td><code>muDIC</code></td><td>Full-field DIC with B-splines. §8</td></tr>
</table>
"""

# Keep the appendices (compact-label mapping and glossary) separate from the
# main manual body.
DETAILED_MANUAL_EN_BODY += """
<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="method-references"></a>
<h3>31.1 Selected references</h3>
<p>The following publications describe the analysis methods and the external analysis library.</p>
<ul>
  <li>IC-GN: <a href="https://doi.org/10.1023/B:VISI.0000011205.11775.fd">Baker and Matthews (2004). Lucas-Kanade 20 Years On: A Unifying Framework.</a></li>
  <li>IC-GN DIC: <a href="https://doi.org/10.1007/s11340-013-9717-6">Pan, Li and Tong (2013). Fast, Robust and Accurate Digital Image Correlation Calculation Without Redundant Computations.</a></li>
  <li>Second-order shape function: <a href="https://doi.org/10.1007/BF02326485">Lu and Cary (2000). Deformation Measurements by Digital Image Correlation: Implementation of a Second-order Displacement Gradient.</a></li>
  <li>Second-order IC-GN: <a href="https://doi.org/10.1016/j.optlaseng.2014.05.013">Gao, Cheng, Su, Xu, Zhang and Zhang (2015). High-efficiency and High-accuracy Digital Image Correlation for Three-dimensional Measurement.</a></li>
  <li>ZNCC / ZNSSD: <a href="https://doi.org/10.1364/AO.49.005501">Pan, Xie and Wang (2010). Equivalence of digital image correlation criteria for pattern matching.</a></li>
  <li>muDIC: <a href="https://doi.org/10.1016/j.softx.2019.100391">Olufsen, Andersen and Fagerholt (2020). μDIC: An open-source toolkit for digital image correlation.</a></li>
</ul>
<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-a"></a>
<h2 id="gui-labels">Appendix A: GUI labels</h2>
<p>This appendix gives the meaning of the GUI labels, grouped by where they appear. The last table collects the items added in Lab Mode. Most input boxes and buttons show a tooltip when you hover over them.</p>

<h4>Image processing tab</h4>
<table>
  <tr><th>GUI label</th><th>Meaning</th></tr>
  <tr><td><b>Process images first</b></td><td>When on, runs <b>Processing steps</b> before the analysis. §23</td></tr>
  <tr><td><b>Processing steps</b></td><td>List of the steps to run before the analysis. §23</td></tr>
  <tr><td><b>Flat-field correction (I/I0)</b></td><td>Divides each image by the flat-field image (I0). §23</td></tr>
  <tr><td><b>Save as 16-bit integers</b></td><td>In <b>Flat-field correction (I/I0)</b>, selects whether the processed images are saved as compressed 16-bit integer TIFF files. §23</td></tr>
  <tr><td><b>Optical density (OD)</b></td><td>Computes the optical density from the difference of the logarithms of the background image and each image. §23</td></tr>
  <tr><td><b>Log transform (Beer-Lambert)</b></td><td>Takes the logarithm of the ratio of the pixel value to a reference intensity. §23</td></tr>
  <tr><td><b>Outlier removal</b></td><td>Replaces a pixel that deviates from the surrounding median with that median. §23</td></tr>
  <tr><td><b>Temporal outlier removal</b></td><td>Replaces points that appear in a single frame with the local median. §23</td></tr>
  <tr><td><b>Time average</b></td><td>Averages several images close in time. §23</td></tr>
  <tr><td><b>Weights:</b></td><td>In <b>Time average</b>, chooses <b>Uniform weights</b> or <b>Gaussian weights</b>. §23</td></tr>
  <tr><td><b>Gaussian blur</b></td><td>Blurs each image. §23</td></tr>
  <tr><td><b>Gaussian blur subtraction</b></td><td>Subtracts an image blurred with a large σ to remove slow intensity variations. §23</td></tr>
  <tr><td><b>Local contrast</b></td><td>Raises local contrast with CLAHE. §23</td></tr>
  <tr><td><b>Fixed 16-bit OD encoding</b></td><td>Saves the processed values as 16-bit integers in TIFF files with a fixed formula. §23</td></tr>
  <tr><td><b>Display range</b></td><td>Measures the minimum and maximum of a region and uses them as the display range. §23</td></tr>
  <tr><td><b>Load preset…</b></td><td>Loads an image-processing preset from a file. §23</td></tr>
  <tr><td><b>Save…</b></td><td>Saves the image-processing preset. §23</td></tr>
  <tr><td><b>Saved ▾</b></td><td>Loads an image-processing preset from a list. §23</td></tr>
  <tr><td><b>Open image processing window…</b></td><td>Opens the image processor in a separate window. §23</td></tr>
  <tr><td><b>Export (1-based):</b></td><td>In the image processor, sets the range of frames to export, counted from 1. §23</td></tr>
  <tr><td><b>Removed low-frequency background</b></td><td>In the <b>Processed</b> pane of the image processor, shows the image subtracted by <b>Gaussian blur subtraction</b>. §23</td></tr>
  <tr><td><b>Replaced pixels</b></td><td>In the <b>Processed</b> pane of the image processor, shows the pixels replaced by <b>Temporal outlier removal</b>. §23</td></tr>
</table>

<h4>Input tab</h4>
<table>
  <tr><th>GUI label</th><th>Meaning</th></tr>
  <tr><td><b>Open video / TIFF</b></td><td>Opens a video or a multi-page TIFF. §2</td></tr>
  <tr><td><b>Open image folder</b></td><td>Opens a folder that holds an image sequence. §2</td></tr>
  <tr><td><b>Range / scale</b></td><td>Group that sets the frame range to analyze and the values used to convert to time and length. §3</td></tr>
  <tr><td><b>Start:</b>, <b>End:</b>, <b>Frame step:</b></td><td>The frame range and the interval between analyzed frames. §3</td></tr>
  <tr><td><b>Frame rate [fps]:</b></td><td>Frame rate of the recording. §3</td></tr>
  <tr><td><b>Scale mm/px:</b></td><td>Length of 1 px. §3</td></tr>
  <tr><td><b>Reference image</b></td><td>Group that builds the reference image. §4</td></tr>
  <tr><td><b>Source:</b></td><td>Chooses what the reference image is built from. §4</td></tr>
  <tr><td><b>Region of interest (ROI)</b></td><td>Group that sets the ROI. §5</td></tr>
  <tr><td><b>X:</b>, <b>Y:</b>, <b>Width:</b>, <b>Height:</b></td><td>Top-left position and size of the ROI, in px. §5</td></tr>
  <tr><td><b>Pick rectangle</b>, <b>Full image</b></td><td><b>Pick rectangle</b> sets the ROI by dragging on the view, and <b>Full image</b> extends it to the whole image. §5</td></tr>
</table>

<h4>Analysis tab</h4>
<table>
  <tr><th>GUI label</th><th>Meaning</th></tr>
  <tr><td><b>Analysis method:</b></td><td>Chooses the matching method. ZNCC is the only choice in Standard Mode. §6.1</td></tr>
  <tr><td><b>Compute device:</b></td><td>Sets how SHINARI-2D chooses the compute device for the analysis. §25</td></tr>
  <tr><td><b>Subset:</b></td><td>Side length of the square region used for matching, in px. §6.2</td></tr>
  <tr><td><b>Step size:</b></td><td>Distance between adjacent subset centers, in px. §6.4</td></tr>
  <tr><td><b>Search range:</b></td><td>Radius searched in the x and y directions from the search center, in px. §6.5</td></tr>
  <tr><td><b>Strain window N&times;N:</b></td><td>Number of grid points along one side of the strain window. §6.9</td></tr>
  <tr><td><b>1 (diff)</b></td><td>Default of <b>Strain window N&times;N:</b>. Strain comes from central differences. §6.9</td></tr>
  <tr><td><b>Strain measure:</b></td><td>Chooses how strain is calculated from the displacement gradient. §13.2</td></tr>
  <tr><td><b>Regularize displacement</b>, <b>90% wavelength [px]:</b></td><td>Smooths displacement before differentiation. On a uniform grid, enter the wavelength at which a displacement wave along a grid axis retains 90% of its amplitude. §9.4</td></tr>
  <tr><td>VSG size</td><td>Estimate of the width of the image region used to compute one strain value. §6.8</td></tr>
  <tr><td><b>Method:</b></td><td>Chooses the subpixel method in the <b>Subpixel registration</b> group. §7</td></tr>
  <tr><td><b>IC-GN interpolation:</b></td><td>Chooses how <b>IC-GN</b> interpolates the analysis frame. §7</td></tr>
  <tr><td><b>Shape function:</b></td><td>Chooses the order of the expression with which <b>IC-GN</b> describes the deformation within the subset: <b>First order</b> or <b>Second order</b>. §7</td></tr>
  <tr><td><b>Post-processing / correction</b></td><td>Group that detects outliers in the displacement field and replaces them. §15</td></tr>
  <tr><td><b>Outlier threshold:</b></td><td>Threshold on the normalized residual from the surrounding median. §15</td></tr>
  <tr><td><b>Polynomial order:</b></td><td>Order of the local polynomial fit. §15</td></tr>
  <tr><td><b>Neighborhood size:</b></td><td>Radius of the local polynomial fit window, in units of the step size. §15</td></tr>
  <tr><td><b>Apply to:</b></td><td>Chooses whether the local polynomial fit applies to outliers only or to every point. §15</td></tr>
  <tr><td><b>Time-series filter</b></td><td>Group that applies filters to the time series of each measurement point. §16</td></tr>
</table>

<h4>Optimization tab</h4>
<table>
  <tr><th>GUI label</th><th>Meaning</th></tr>
  <tr><td><b>Subset:</b></td><td>The minimum and maximum subset sizes to compare, in px. §9.1</td></tr>
  <tr><td><b>Run optimization</b></td><td>Starts the subset comparison. §9</td></tr>
  <tr><td><b>View comparison results</b></td><td>Reopens the results screen. §21</td></tr>
</table>

<h4>Run tab</h4>
<table>
  <tr><th>GUI label</th><th>Meaning</th></tr>
  <tr><td><b>Per-subset CSV</b></td><td>Writes the values of every subset in every frame to one CSV file. §11.4</td></tr>
  <tr><td><b>Export video</b></td><td>Writes the right pane to an AVI video. §11.2</td></tr>
  <tr><td><b>Export image</b></td><td>Saves the current right pane as a PNG. §11.3</td></tr>
  <tr><td><b>Save preset</b>, <b>Load preset</b></td><td>Saves and loads an analysis preset. §12</td></tr>
  <tr><td><b>Save as…</b></td><td>Saves the project to a chosen destination. §12.1</td></tr>
  <tr><td><b>Save</b></td><td>Saves the project to the current destination. §12.1</td></tr>
  <tr><td><b>Load project</b></td><td>Loads a <code>.dicproj</code> file and restores its settings and results. §12.1</td></tr>
</table>

<h4>Right pane</h4>
<table>
  <tr><th>GUI label</th><th>Meaning</th></tr>
  <tr><td><b>Speed:</b></td><td>Multiplier for the speed of playback and video export. §11.2</td></tr>
  <tr><td><b>Display:</b></td><td>Chooses the display mode. §13</td></tr>
  <tr><td><b>Field:</b></td><td>Chooses the quantity shown by the heatmap colors. §13.1</td></tr>
  <tr><td>Exx, Eyy, Exy</td><td>Normal strain in the x direction, normal strain in the y direction, and shear strain. §13.1</td></tr>
  <tr><td>&epsilon;1, &epsilon;2, &theta;_p</td><td>Maximum principal strain, minimum principal strain, and the angle of the principal axis of the maximum principal strain. §13.1</td></tr>
  <tr><td><b>Correlation</b></td><td>Correlation value of the match. §14</td></tr>
  <tr><td>U, V</td><td>Displacement in the x and y directions, in px. §13.1</td></tr>
  <tr><td><b>Draw style:</b></td><td>Chooses how the heatmap is drawn. The values do not change. §19.1</td></tr>
  <tr><td><b>Colorbar:</b>, <b>Min:</b>, <b>Max:</b></td><td>Range of the colorbar. §19</td></tr>
  <tr><td><b>Opacity:</b></td><td>Opacity of the heatmap drawn over the image.</td></tr>
  <tr><td><b>Correlation threshold:</b></td><td>Threshold used for the coloring and the correlation summary. §14</td></tr>
  <tr><td><b>Display settings…</b></td><td>Opens a window that sets the colormap, vector display, and similar items. §20</td></tr>
</table>

<h4>Additional items <b>[Lab Mode only]</b></h4>
<table>
  <tr><th>GUI label</th><th>Meaning</th></tr>
  <tr><td>muDIC</td><td>Full-field DIC with B-spline interpolation, chosen under <b>Analysis method:</b>. §8</td></tr>
  <tr><td><b>Progressive analysis (Lab Mode)</b></td><td>Group that searches for the displacement again with progressively smaller subsets. §6.3</td></tr>
  <tr><td><b>Incremental correlation</b></td><td>Updates the reference image at every analysis frame and adds up the displacement of each frame. §6.6</td></tr>
  <tr><td><b>Global motion prediction</b></td><td>Predicts the search center of each measurement point from the motion of the whole image. §6.6</td></tr>
  <tr><td><b>Incremental initial guess</b></td><td>Keeps the reference image and starts each measurement point from its solution in the previous analysis frame. Standard Mode always uses it. §6.7</td></tr>
  <tr><td><b>Displacement smoothing &sigma;:</b></td><td>Standard deviation of the Gaussian filter applied to the displacement field before differentiation, in units of the step size. §6.8</td></tr>
  <tr><td><b>Static artifact removal</b></td><td>Removes dirt and uneven brightness fixed to the camera from the images before analysis. §6.10</td></tr>
  <tr><td><b>Strain source:</b></td><td>Chooses what strain is calculated from: <b>Displacement field</b> or <b>Subset shape function</b>. §7</td></tr>
  <tr><td><b>Time-series estimation (Lab Mode)</b></td><td>Group that re-estimates the raw displacement from the values at neighboring times, using correlation values as weights. §17</td></tr>
  <tr><td><b>Incompressibility</b></td><td>Group that calculates out-of-plane strain from an incompressibility model. §18</td></tr>
  <tr><td><b>&epsilon;_zz (linear)</b>, <b>&epsilon;_zz (finite)</b></td><td>Out-of-plane strain added to <b>Field:</b> in <b>Incompressibility mode</b>. §18</td></tr>
  <tr><td><b>&gamma;_eq</b></td><td>Equivalent shear strain added to <b>Field:</b> by <b>Linear approximation</b> in <b>Incompressibility mode</b>. §18.4</td></tr>
  <tr><td><b>Subpixel and spatial processing comparison</b></td><td>Group that compares the subpixel methods and the effects of spatial processing on ground-truth images. §9.5</td></tr>
</table>

<p><a href="#toc">↑ Back to table of contents</a></p>

<a name="sec-b"></a>
<h2>Appendix B: Glossary</h2>
<p>This glossary defines the terms used in this manual and in the GUI. The section at the end of each entry gives the details.</p>
<table>
  <tr><th>Term</th><th>Meaning</th></tr>
  <tr><td>DIC (digital image correlation)</td><td>A measurement method that matches the patterns in images taken before and after deformation to obtain displacement and strain.</td></tr>
  <tr><td>Reference image</td><td>The image that defines zero displacement, which by default is the first frame of the frame range. §4</td></tr>
  <tr><td>Analysis frame</td><td>A frame that is matched against the reference image. §4</td></tr>
  <tr><td>Subset</td><td>The square image region used to match each measurement point. §6.2</td></tr>
  <tr><td>Measurement point</td><td>A point on the grid where displacement is found, located at a subset center. §6.4</td></tr>
  <tr><td>Step size</td><td>The distance between adjacent subset centers, set in <b>Step size:</b>. §6.4</td></tr>
  <tr><td>Search range</td><td>The radius searched in the x and y directions from the search center. §6.5</td></tr>
  <tr><td>ROI (region of interest)</td><td>The rectangular area to be analyzed. §5</td></tr>
  <tr><td>ZNCC (zero-mean normalized cross-correlation)</td><td>A cross-correlation that is insensitive to differences in mean intensity and contrast. §6.1</td></tr>
  <tr><td>ZNSSD (zero-mean normalized sum of squared differences)</td><td>A sum of squared differences that is insensitive to differences in mean intensity and contrast, and the quantity that IC-GN minimizes. §7</td></tr>
  <tr><td>IC-GN (inverse compositional Gauss-Newton method)</td><td>A method that matches images directly while deforming the subset and finds its translation, stretch, shear, and rotation by iteration. §7</td></tr>
  <tr><td>Shape function</td><td>The expression with which IC-GN describes the deformation within the subset. First or second order can be chosen. §7</td></tr>
  <tr><td>Correlation coefficient</td><td>A value from −1 to 1 that expresses the agreement of the matched patterns, where a value closer to 1 means closer agreement. §14</td></tr>
  <tr><td>SNR (signal-to-noise ratio)</td><td>The ratio of the magnitude of the signal to the magnitude of the noise. §4</td></tr>
  <tr><td>Speckle pattern</td><td>The random pattern of spots on the specimen surface that DIC uses as its cue for matching.</td></tr>
  <tr><td>Subpixel registration</td><td>The process that locates the correlation peak, found to the nearest integer pixel, more finely than one pixel. §7</td></tr>
  <tr><td>Peak locking</td><td>A systematic error that shifts estimated displacements toward integer-pixel values and appears as periodic bands in the strain field. §7</td></tr>
  <tr><td>Missing value</td><td>A NaN value at a measurement point. §6.5</td></tr>
  <tr><td>NaN (not-a-number value)</td><td>A value that marks a quantity as undefined and, in analysis results, marks a missing value. §2.2</td></tr>
  <tr><td>Rejection</td><td>The step in which IC-GN discards a match and leaves a missing value at that point. §7</td></tr>
  <tr><td>Outlier</td><td>A point that the <b>Post-processing / correction</b> check judges to deviate from the displacements of the surrounding measurement points. §15</td></tr>
  <tr><td>Neighborhood-median check</td><td>A variant of the normalized median test that detects outliers from the difference between each displacement and the median of the 3×3 window that includes the point. §15.1</td></tr>
  <tr><td>MAD (median absolute deviation)</td><td>A measure of spread given by the median of the absolute differences from the median. §15.1</td></tr>
  <tr><td>Fixed reference</td><td>The default mode, in which every analysis frame is matched against the same reference image. §6</td></tr>
  <tr><td>Incremental correlation <b>[Lab Mode only]</b></td><td>A mode that updates the reference image at every analysis frame and adds up the displacement of each frame. §6.6</td></tr>
  <tr><td>Incremental initial guess</td><td>A mode that keeps the reference image fixed and starts matching from the preceding tracked position. IC-GN also carries over the displacement gradients and any second-order terms. §6.7</td></tr>
  <tr><td>Custom reference</td><td>A feature that builds a reference image separately from the analysis frames. §4</td></tr>
  <tr><td>Strain measure</td><td>The type of strain calculated from the displacement gradient: small strain, Green-Lagrange strain, or true strain. §13.2</td></tr>
  <tr><td>VSG size</td><td>An estimate of the width of the image region used to compute one strain value. §6.8</td></tr>
  <tr><td>VSG (virtual strain gauge)</td><td>The image region that influences one strain value, whose estimated width is the VSG size. §6.8</td></tr>
  <tr><td>Nominal spatial resolution</td><td>The fineness determined by settings such as the subset size. §6.2</td></tr>
  <tr><td>Effective spatial resolution</td><td>The fineness at which a known deformation is actually recovered. §6.8</td></tr>
  <tr><td>RMSE (root-mean-square error)</td><td>The square root of the mean of the squared errors. §9.3</td></tr>
  <tr><td>Flat-field image (I0)</td><td>An image taken without the specimen, which <b>Flat-field correction (I/I0)</b> uses to divide the captured images. §23</td></tr>
  <tr><td>CLAHE (contrast-limited adaptive histogram equalization)</td><td>The process behind <b>Local contrast</b>, which divides the image into tiles and equalizes the brightness distribution of each tile while limiting how much contrast is amplified. §23</td></tr>
  <tr><td>Standard Mode</td><td>The analysis mode that analyzes with ZNCC and does not show the controls of Lab Mode features. §1.2</td></tr>
  <tr><td>Lab Mode</td><td>The analysis mode that shows the Lab Mode features in addition to those of Standard Mode. §1.2</td></tr>
</table>
<p><a href="#toc">↑ Back to table of contents</a></p>
"""
