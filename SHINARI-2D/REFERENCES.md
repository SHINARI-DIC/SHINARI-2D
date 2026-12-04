# References

This file lists the publications behind the methods that SHINARI-2D implements, adapts, or calls, and behind its evaluation. Short citations (author, year, DOI) also appear in the comments and docstrings of the source files concerned.

## Subset matching and subpixel refinement

- Baker, S., and Matthews, I. (2004). Lucas-Kanade 20 Years On: A Unifying Framework. *International Journal of Computer Vision* 56(3), 221–255. https://doi.org/10.1023/B:VISI.0000011205.11775.fd
  Inverse-compositional Gauss–Newton (IC-GN) refinement of the affine subset warp, with the steepest-descent image and Hessian computed once from the reference subset. Method implemented.
- Pan, B., Li, K., and Tong, W. (2013). Fast, Robust and Accurate Digital Image Correlation Calculation Without Redundant Computations. *Experimental Mechanics* 53(7), 1277–1289. https://doi.org/10.1007/s11340-013-9717-6
  IC-GN algorithm for subset-based DIC without redundant computations. Method implemented.
- Lu, H., and Cary, P. D. (2000). Deformation measurements by digital image correlation: Implementation of a second-order displacement gradient. *Experimental Mechanics* 40(4), 393–400. https://doi.org/10.1007/BF02326485
  Second-order (quadratic) subset shape function, which adds the second derivatives of the displacement to the affine warp (the second-order IC-GN shape function option). Idea adapted; independent implementation.
- Gao, Y., Cheng, T., Su, Y., Xu, X., Zhang, Y., and Zhang, Q. (2015). High-efficiency and high-accuracy digital image correlation for three-dimensional measurement. *Optics and Lasers in Engineering* 65, 73–80. https://doi.org/10.1016/j.optlaseng.2014.05.013
  IC-GN with the second-order shape function, whose warp is composed and inverted through a 6 × 6 matrix truncated after the second order. Method implemented.
- Blaber, J., Adair, B., and Antoniou, A. (2015). Ncorr: Open-Source 2D Digital Image Correlation Matlab Software. *Experimental Mechanics* 55(6), 1105–1122. https://doi.org/10.1007/s11340-015-0009-1
  Zero-normalized sum of squared differences (ZNSSD) form of IC-GN with a fixed steepest-descent image and Hessian (Appendix A1); an algorithm reference, not a claim of source-code identity. Method implemented.
- Pan, B., Xie, H., and Wang, Z. (2010). Equivalence of digital image correlation criteria for pattern matching. *Applied Optics* 49(28), 5501. https://doi.org/10.1364/AO.49.005501
  Equivalence of zero-normalized cross-correlation (ZNCC) and ZNSSD, used to score the IC-GN result as ZNCC = 1 − ZNSSD/2. Idea adapted; independent implementation.
- Pan, B., et al. (2008). Study on subset size selection in digital image correlation for speckle patterns. *Optics Express* 16(10), 7037. https://doi.org/10.1364/OE.16.007037
  Sum of squared subset intensity gradients (SSSIG), read from the IC-GN Hessian diagonal, to reject subsets with essentially no intensity gradient (flat or degenerate subsets). Idea adapted; independent implementation.
- Sutton, M. A., et al. (1983). Determination of displacements using an improved digital correlation method. *Image and Vision Computing* 1(3), 133–139. https://doi.org/10.1016/0262-8856(83)90064-1
  Estimation of displacement by correlating image subsets, the principle of the analysis. Idea adapted; independent implementation.
- Willert, C. E., and Gharib, M. (1991). Digital particle image velocimetry. *Experiments in Fluids* 10(4), 181–193. https://doi.org/10.1007/BF00190388
  Three-point Gaussian fit around the integer correlation peak (the Gaussian subpixel option). Idea adapted; independent implementation.
- Debella-Gilo, M., and Kääb, A. (2011). Sub-pixel precision image matching for measuring surface displacements on mass movements using normalized cross-correlation. *Remote Sensing of Environment* 115(1), 130–142. https://doi.org/10.1016/j.rse.2010.08.012
  Three-point parabolic fit around the correlation peak (the default subpixel option) and its integer bias (peak locking). Idea adapted; independent implementation.
- Schreier, H. W., Braasch, J. R., and Sutton, M. A. (2000). Systematic errors in digital image correlation caused by intensity interpolation. *Optical Engineering* 39(11), 2915–2921. https://doi.org/10.1117/1.1314593
  Interpolation of image intensities in IC-GN (B-spline options of order 3 and 5), whose order affects the systematic error. Idea adapted; on the CPU the interpolation is computed by SciPy, and the optional GPU path reproduces the same arithmetic in CUDA (see THIRD_PARTY_LICENSES.md).
- Unser, M., Aldroubi, A., and Eden, M. (1991). Fast B-spline transforms for continuous image representation and interpolation. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 13(3), 277–285. https://doi.org/10.1109/34.75515
  Recursive filter that converts image samples to B-spline coefficients before interpolation, used by the B-spline options of IC-GN; the SciPy source cites this paper. Method implemented (called through SciPy on the CPU; re-implemented from the SciPy source for the cubic and quintic B-spline options of the optional GPU path).
- Keys, R. G. (1981). Cubic convolution interpolation for digital image processing. *IEEE Transactions on Acoustics, Speech, and Signal Processing* 29(6), 1153–1160. https://doi.org/10.1109/TASSP.1981.1163711
  Cubic convolution kernel that interpolates the reference subset of each stage, warped by the point's starting displacement gradients, when progressive analysis is combined with the incremental initial guess and IC-GN (Lab Mode). SHINARI-2D uses a = −0.75, the value of OpenCV's `INTER_CUBIC`, rather than the a = −1/2 derived in the paper. Method implemented (called through OpenCV `warpAffine` on the CPU, which rounds positions to 1/32 px; the optional GPU path evaluates the same weights in double precision at unrounded positions).
- Pan, B. (2009). Reliability-guided digital image correlation for image deformation measurement. *Applied Optics* 48(8), 1535. https://doi.org/10.1364/AO.48.001535
  Retry of points rejected by the first IC-GN pass, seeded from accepted neighbors. Idea adapted from reliability-guided DIC; an independent variant, not a re-implementation.
- Turner, D. Z. (2015). Digital Image Correlation Engine (DICe) Reference Manual. Sandia Report SAND2015-10606 O, Sandia National Laboratories. No DOI.
  Incremental initial guess: the reference image stays fixed and each point starts from its accepted solution in the previous image, following the field-value initialization of DICe (https://github.com/dicengine/dice). Idea adapted; independent implementation (no DICe code is used).

## Global-motion tracking and full-field analysis

Global motion prediction (Lab Mode) tracks image features from the last accepted frame and composes similarity transforms estimated from multiple agreeing matches. It prepares DIC search centers while keeping the original images for final correlation.

- Lucas, B. D., and Kanade, T. (1981). An Iterative Image Registration Technique with an Application to Stereo Vision. *Proceedings of the 7th International Joint Conference on Artificial Intelligence (IJCAI)*, 674–679. No DOI.
  Feature tracking inside global motion prediction (Lab Mode), computed with OpenCV `calcOpticalFlowPyrLK`. It predicts where template matching should search; it is not a selectable displacement-analysis method. Method implemented (called through OpenCV).
- Bouguet, J.-Y. (2001). Pyramidal Implementation of the Lucas Kanade Feature Tracker Description of the algorithm. Intel Corporation, Microprocessor Research Labs (technical report). No DOI.
  The pyramidal tracker behind the same OpenCV function. Method implemented (called through OpenCV).
- Lowe, D. G. (2004). Distinctive Image Features from Scale-Invariant Keypoints. *International Journal of Computer Vision* 60(2), 91–110. https://doi.org/10.1023/B:VISI.0000029664.99615.94
  Scale-invariant feature transform (SIFT) matching for the first update only, when pyramidal feature tracking fails. This fallback is not retried on later updates. Method implemented (called through OpenCV).
- Fischler, M. A., and Bolles, R. C. (1981). Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography. *Communications of the ACM* 24(6), 381–395. https://doi.org/10.1145/358669.358692
  Random sample consensus (RANSAC) fits a similarity transform from agreeing feature matches through OpenCV `estimateAffinePartial2D`, both during feature tracking and in the first-update SIFT fallback. Method implemented (called through OpenCV).
- Olufsen, S. N., Andersen, M. E., and Fagerholt, E. (2020). μDIC: An open-source toolkit for digital image correlation. *SoftwareX* 11, 100391. https://doi.org/10.1016/j.softx.2019.100391
  The optional muDIC analysis method (Lab Mode; B-spline full-field DIC). Method implemented (called through the muDIC library).

## Displacement smoothing, strain, and pattern quality

- Whittaker, E. T. (1922). On a New Method of Graduation. *Proceedings of the Edinburgh Mathematical Society* 41, 63–75. https://doi.org/10.1017/S0013091500077853
  Curvature-penalized smoothing of displacement fields before differentiation (displacement regularization). Idea adapted; independent implementation.
- Eilers, P. H. C. (2003). A Perfect Smoother. *Analytical Chemistry* 75(14), 3631–3636. https://doi.org/10.1021/ac034173t
  Penalized least-squares smoothing of gridded data (the Whittaker smoother), used for displacement regularization. Idea adapted; independent implementation.
- Garcia, D. (2010). Robust smoothing of gridded data in one and higher dimensions with missing values. *Computational Statistics & Data Analysis* 54(4), 1167–1178. https://doi.org/10.1016/j.csda.2009.09.020
  Closed-form solution of that smoothing with the discrete cosine transform. Idea adapted; the missing-value iteration and robust weights of the paper are not used.
- Knutsson, H., and Westin, C.-F. (1993). Normalized and differential convolution. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 515–523. https://doi.org/10.1109/CVPR.1993.341081
  Normalized convolution: missing displacements are filled with Gaussian-weighted averages of valid neighbors before smoothing. Idea adapted; independent implementation.
- Pan, B., Asundi, A., Xie, H., and Gao, J. (2009). Digital image correlation using iterative least squares and pointwise least squares for displacement field and strain field measurements. *Optics and Lasers in Engineering* 47(7–8), 865–874. https://doi.org/10.1016/j.optlaseng.2008.10.014
  Strain from a local least-squares plane fit of the displacement field in a strain window (pointwise least squares), with missing points given zero weight. Idea adapted; independent implementation.
- Holzapfel, G. A. (2000). *Nonlinear Solid Mechanics: A Continuum Approach for Engineering*. John Wiley & Sons, Chichester. No DOI.
  Engineering, Green–Lagrange, and logarithmic (Hencky) strain computed from the deformation gradient and the right Cauchy–Green tensor. Idea adapted: standard definitions.
- Jones, E. M. C., and Iadicola, M. A. (eds.) (2025). A Good Practices Guide for Digital Image Correlation, Edition 2. International Digital Image Correlation Society (iDICs). https://doi.org/10.32720/idics/gpg.ed2
  Nominal width of the virtual strain gauge (VSG) from the subset size, step, and strain window. Idea adapted; the smoothing radius is added by SHINARI-2D.

## Outlier detection, filtering, and robust estimation

- Westerweel, J., and Scarano, F. (2005). Universal outlier detection for PIV data. *Experiments in Fluids* 39(6), 1096–1100. https://doi.org/10.1007/s00348-005-0016-6
  Neighborhood-median outlier check of displacement fields. Idea adapted; the center cell is included, so this is a variant, not the published test.
- Hampel, F. R. (1974). The Influence Curve and its Role in Robust Estimation. *Journal of the American Statistical Association* 69(346), 383–393. https://doi.org/10.1080/01621459.1974.10482962
  Hampel-type outlier identification (rolling median and a scale based on the median absolute deviation, MAD) for spike removal in time series. Idea adapted; an approximation, not a procedure given in the paper.
- Rousseeuw, P. J., and Croux, C. (1993). Alternatives to the Median Absolute Deviation. *Journal of the American Statistical Association* 88(424), 1273–1283. https://doi.org/10.1080/01621459.1993.10476408
  Scaling of the MAD by 1.4826 to estimate a standard deviation. Used in temporal filtering, fixed-pattern removal, and deformation classification in the Optimization tab (`src/core/optimizer_survey.py`). In Lab Mode, “Static artifact removal” and “Correlation-weighted time-series estimation” also use this estimate. Idea adapted from this work.
- Huber, P. J. (1964). Robust Estimation of a Location Parameter. *The Annals of Mathematical Statistics* 35(1), 73–101. https://doi.org/10.1214/aoms/1177703732
  Huber-type weights in the correlation-weighted time-series estimation (Lab Mode). Idea adapted; independent implementation.
- Kabsch, W. (1976). A solution for the best rotation to relate two sets of vectors. *Acta Crystallographica Section A* 32(5), 922–923. https://doi.org/10.1107/S0567739476001873
  Best-fit rigid rotation in the rigid fit of Challenge 1.0 Samples 8 and 9; reflections are excluded by a determinant sign check. Method implemented.

## Image preprocessing and motion estimation

- Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. In P. S. Heckbert (ed.), *Graphics Gems IV*, Academic Press, 474–485. https://doi.org/10.1016/b978-0-12-336156-1.50061-6
  CLAHE in the image preprocessing step and the optional DIC input preprocessing. Method implemented (called through OpenCV).
- Telea, A. (2004). An Image Inpainting Technique Based on the Fast Marching Method. *Journal of Graphics Tools* 9(1), 23–34. https://doi.org/10.1080/10867651.2004.10487596
  Inpainting in fixed-pattern removal (OpenCV `cv2.inpaint`, Telea method). Method implemented (called through OpenCV).
- Kuglin, C. D., and Hines, D. C. (1975). The phase correlation image alignment method. *Proceedings of the IEEE International Conference on Cybernetics and Society*, 163–165. No DOI.
  Phase correlation in “Static artifact removal” (Lab Mode) and in the Optimization tab (`src/core/optimizer_motion.py`). Method implemented (computed with the NumPy FFT in “Static artifact removal”; called through OpenCV `phaseCorrelate` in the Optimization tab).

## Optimization and synthetic-image validation

- Bornert, M., et al. (2009). Assessment of Digital Image Correlation Measurement Errors: Methodology and Results. *Experimental Mechanics* 49(3), 353–370. https://doi.org/10.1007/s11340-008-9204-7
  Error assessment on synthetic images with known analytical deformations (translation, sinusoidal, and local Gaussian fields, with noisy variants), used by the Lab Mode optimization. Idea adapted; independent implementation.

## Evaluation with the iDICs 2D DIC Challenges

- Reu, P. L., et al. (2018). DIC Challenge: Developing Images and Guidelines for Evaluating Accuracy and Resolution of 2D Analyses. *Experimental Mechanics* 58(7), 1067–1099. https://doi.org/10.1007/s11340-017-0349-0
  Scoring of the Challenge 1.0 images in `Validation_Test_Dataset/idics_official_validation_v1`, following the paper and the official MATLAB analysis scripts (re-implemented in Python; the scripts are not redistributed). Used for comparison and validation.
- Reu, P. L., et al. (2022). DIC Challenge 2.0: Developing Images and Guidelines for Evaluating Accuracy and Resolution of 2D Analyses: Focus on the Metrological Efficiency Indicator. *Experimental Mechanics* 62(4), 639–654. https://doi.org/10.1007/s11340-021-00806-6
  Evaluation of the Challenge 2.0 star images: spatial period L10 and the metrological efficiency indicator (MEI). Used for comparison and validation.
- Grédiac, M., and Sur, F. (2014). 50th Anniversary Article: Effect of Sensor Noise on the Resolution and Spatial Resolution of Displacement and Strain Maps Estimated with the Grid Method. *Strain* 50(1), 1–27. https://doi.org/10.1111/str.12070
  Original proposal of the MEI, whose Challenge 2.0 definition the benchmark report uses. Used for comparison and validation.
