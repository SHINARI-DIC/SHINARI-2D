"""Image-only search-centre prediction; final DIC keeps the original images.

Track material features inside the reference ROI between adjacent images and
compose robust similarity transforms.  This is deliberately separate from DIC
results, allowing an inexpensive sequential prepass followed by frame-parallel
fixed-reference analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

# Feature tracking calls OpenCV's pyramidal Lucas-Kanade implementation:
# Lucas & Kanade (1981), IJCAI, pp. 674-679 (no DOI), and Bouguet (2001),
# Intel Corporation technical report (no DOI). This predicts search centres;
# it is not the retired Lucas-Kanade displacement-analysis backend.
# RANSAC fits similarity transforms: Fischler & Bolles (1981), CACM 24(6),
# pp. 381-395, https://doi.org/10.1145/358669.358692
# SIFT is a fallback only on the first update if pyramidal tracking fails:
# Lowe (2004), IJCV 60(2), pp. 91-110,
# https://doi.org/10.1023/B:VISI.0000029664.99615.94


@dataclass(frozen=True)
class GlobalMotionEstimate:
    """Prepared search map and whether it tracks the current image.

    A held map belongs to the last accepted tracking image. Reference-update
    DIC must not attach a newly measured position to that older map.
    """

    transform: np.ndarray
    accepted: bool


class GlobalMotionTracker:
    """Predict reference-to-current positions without accumulating DIC results.

    ``update`` returns a detached 2x3 similarity matrix.  Tracking images alone
    use uint8; non-uint8 inputs use one reference-ROI intensity mapping for the
    entire sequence.  The caller's images are never modified or returned for
    the final correlation calculation.

    A failed frame retains the last accepted image, features *and* transform.
    The next frame can therefore recover directly from the last known image,
    rather than silently dropping the motion across an untracked interval.
    """

    MIN_FEATURES = 6

    def __init__(
        self, reference: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
        *, params=None,
    ) -> None:
        self._preprocess_params = None
        self._preprocess_norm = None
        self._preprocess_dtype = None
        if params is not None and (params.preprocess_blur_sigma > 0
                                   or params.preprocess_static_layer or params.preprocess_clahe):
            self._preprocess_params = params
            # These product image helpers are imported lazily to keep the
            # tracker usable by dic_engine without a module import cycle.
            from .dic_engine import (
                compute_intensity_normalization, intensity_mode_is_native,
                to_native_float32, INTENSITY_STAGE_BEFORE_PREPROCESS,
            )
            if intensity_mode_is_native(params):
                source = np.asarray(reference)
                gray = self._gray(to_native_float32(source))
                self._preprocess_norm = compute_intensity_normalization(
                    gray, roi, integer_source=source.dtype.kind in "ui" and source.ndim == 2,
                    source_dtype=str(source.dtype), stage=INTENSITY_STAGE_BEFORE_PREPROCESS,
                )
        gray = self._prepare_gray(reference)
        self._preprocess_dtype = gray.dtype
        h, w = gray.shape
        x, y, rw, rh = roi if roi is not None else (0, 0, w, h)
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(w, int(x + rw)), min(h, int(y + rh))
        self._roi_corners = np.array(
            [[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]],
            dtype=np.float64,
        )
        self._shape = gray.shape
        self._uint8_input = gray.dtype == np.uint8
        region = gray[y0:y1, x0:x1]
        # Float64 subtraction preserves low contrast on a large DC level.
        self._low = float(np.min(region)) if region.size else 0.0
        high = float(np.max(region)) if region.size else self._low
        self._span = high - self._low
        self._transform = np.eye(3, dtype=np.float64)
        self._previous = self._map_tracking_image(gray)
        self._points = self._detect(self._previous)
        self.last_diagnostics = {
            "accepted": True, "good_features": self._point_count(),
            "inliers": self._point_count(), "fallback": False,
            "reason": "reference", "held_frames": 0,
        }
        self._held_frames = 0
        self._initial_registration_available = True

    @staticmethod
    def _gray(image: np.ndarray) -> np.ndarray:
        image = np.asarray(image)
        if image.ndim == 2:
            return image
        # Match the product's BGR/BGRA channel convention.  Conversion to
        # float32 here is only for feature tracking, not the DIC input.
        source = image if image.dtype in (np.uint8, np.uint16, np.float32) else image.astype(np.float32)
        return cv2.cvtColor(source, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)

    def _tracking_image(self, image: np.ndarray) -> np.ndarray:
        return self._map_tracking_image(self._prepare_gray(image))

    def _prepare_gray(self, image: np.ndarray) -> np.ndarray:
        if self._preprocess_params is None:
            return self._gray(image)
        from .dic_engine import apply_intensity_normalization, preprocess_for_dic, to_native_float32
        if self._preprocess_norm is not None:
            gray = self._gray(to_native_float32(np.asarray(image)))
            # Center native inputs before blur, matching final DIC and avoiding
            # loss of low contrast on a large DC level during float32 filtering.
            gray = apply_intensity_normalization(gray, self._preprocess_norm)
        else:
            gray = self._gray(image)
            if self._preprocess_dtype is not None and gray.dtype != self._preprocess_dtype:
                gray = gray.astype(self._preprocess_dtype)
        return preprocess_for_dic(gray, self._preprocess_params)

    def _map_tracking_image(self, gray: np.ndarray) -> np.ndarray:
        if self._uint8_input:
            return np.array(np.clip(gray, 0, 255), dtype=np.uint8, order="C", copy=True)
        if self._span <= 0.0:
            return np.zeros(gray.shape, dtype=np.uint8)
        scaled = (gray.astype(np.float64) - self._low) * (255.0 / self._span)
        return np.ascontiguousarray(np.clip(scaled, 0, 255).astype(np.uint8))

    def _point_count(self) -> int:
        return 0 if self._points is None else len(self._points)

    def _detect(self, image: np.ndarray) -> Optional[np.ndarray]:
        corners = self._roi_corners @ self._transform[:2, :2].T + self._transform[:2, 2]
        mask = np.zeros(self._shape, np.uint8)
        cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 255)
        return cv2.goodFeaturesToTrack(
            image, maxCorners=120, qualityLevel=0.02, minDistance=8, mask=mask,
        )

    @property
    def transform(self) -> np.ndarray:
        return self._transform[:2].copy()

    def reanchor(self, image: np.ndarray, transform: np.ndarray) -> None:
        """Continue automatic tracking after a caller supplied a known matrix.

        Intensity mapping remains tied to the original reference.  This only
        replaces the image/feature anchor, never the DIC reference or grid.
        """
        self._transform[:2] = np.asarray(transform, dtype=np.float64)
        self._previous = self._tracking_image(image)
        self._points = self._detect(self._previous)
        self._held_frames = 0
        self._initial_registration_available = False

    def _hold(self, reason: str, good: int = 0, inliers: int = 0) -> np.ndarray:
        self._held_frames += 1
        self.last_diagnostics = {
            "accepted": False, "good_features": int(good),
            "inliers": int(inliers), "fallback": True,
            "reason": reason, "held_frames": self._held_frames,
        }
        return self.transform

    def update(self, image: np.ndarray) -> np.ndarray:
        """Track one chronological image; return the predicted similarity map."""
        current = self._tracking_image(image)
        if current.shape != self._shape:
            raise ValueError("Global-motion image shape differs from its reference")
        initial_registration = self._initial_registration_available
        self._initial_registration_available = False
        if self._point_count() < self.MIN_FEATURES:
            self._points = self._detect(self._previous)
        if self._point_count() < self.MIN_FEATURES:
            return self._hold("insufficient_reference_features")
        # OpenCV stops building the pyramid when an image becomes smaller
        # than its LK window.  On small images a 31px window loses the coarse
        # levels needed even for a 20px jump.  Retry failed tracking with a
        # smaller window, retaining the same forward/backward and RANSAC
        # checks; never return to an unbounded reference-template search.
        for window in (31, 9):
            matrix, points, good_count, inliers, reason = self._track_pair(current, window)
            if matrix is not None:
                break
        if matrix is None and initial_registration:
            # A separate reference may already be far from the first analysis
            # image. Use many mutually matched features for this one initial
            # registration, never a single whole-image correlation peak.
            matrix, points, good_count, inliers, reason = self._register_initial(current)
        if matrix is None:
            return self._hold(reason, good_count, inliers)
        self._transform = np.vstack([matrix, [0.0, 0.0, 1.0]]) @ self._transform
        self._points = points
        self._previous = current
        self._held_frames = 0
        self.last_diagnostics = {
            "accepted": True, "good_features": good_count,
            "inliers": inliers, "fallback": False,
            "reason": ("initial_feature_registration" if reason == "initial_feature_registration"
                       else "tracked" if window == 31 else "tracked_small_window"),
            "held_frames": 0,
        }
        return self.transform

    def _track_pair(self, current: np.ndarray, window: int):
        points = self._points
        options = dict(
            winSize=(window, window), maxLevel=4 if window == 31 else 7,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(self._previous, current, points, None, **options)
        if nxt is None or status is None:
            return None, None, 0, 0, "forward_tracking_failed"
        finite = np.isfinite(nxt[:, 0]).all(axis=1)
        # Do not pass NaN coordinates into OpenCV's reverse-flow calculation.
        reverse_seed = nxt.copy()
        reverse_seed[~finite] = points[~finite]
        back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(current, self._previous, reverse_seed, None, **options)
        if back is None or reverse_status is None:
            return None, None, 0, 0, "reverse_tracking_failed"
        good = ((status.ravel() > 0) & (reverse_status.ravel() > 0) & finite
                & (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 0.5))
        good_count = int(good.sum())
        if good_count < self.MIN_FEATURES:
            return None, None, good_count, 0, "insufficient_consistent_features"
        matrix, inlier = cv2.estimateAffinePartial2D(
            points[good, 0], nxt[good, 0], method=cv2.RANSAC,
            ransacReprojThreshold=1.0, maxIters=1000, confidence=0.99,
        )
        inliers = 0 if inlier is None else int(inlier.sum())
        if matrix is None or not np.isfinite(matrix).all() or inliers < self.MIN_FEATURES:
            return None, None, good_count, inliers, "similarity_not_supported"
        return matrix, nxt[good].copy(), good_count, inliers, "tracked"

    def _register_initial(self, current: np.ndarray):
        """Resolve a distant first image from mutually distinctive features."""
        detector = cv2.SIFT_create(nfeatures=1500)
        mask = np.zeros(self._shape, np.uint8)
        cv2.fillConvexPoly(mask, np.rint(self._roi_corners).astype(np.int32), 255)
        reference_keys, reference_desc = detector.detectAndCompute(self._previous, mask)
        current_keys, current_desc = detector.detectAndCompute(current, None)
        if (reference_desc is None or current_desc is None
                or len(reference_desc) < self.MIN_FEATURES or len(current_desc) < 2):
            return None, None, 0, 0, "initial_registration_unavailable"
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        forward = matcher.knnMatch(reference_desc, current_desc, k=2)
        backward = matcher.match(current_desc, reference_desc)
        matches = [
            first for pair in forward if len(pair) == 2 for first, second in [pair]
            if first.distance < 0.75 * second.distance
            and backward[first.trainIdx].trainIdx == first.queryIdx
        ]
        if len(matches) < self.MIN_FEATURES:
            return None, None, len(matches), 0, "initial_registration_ambiguous"
        old = np.float32([reference_keys[match.queryIdx].pt for match in matches])
        new = np.float32([current_keys[match.trainIdx].pt for match in matches])
        matrix, mask = cv2.estimateAffinePartial2D(
            old, new, method=cv2.RANSAC, ransacReprojThreshold=1.0,
            maxIters=1000, confidence=0.99,
        )
        inliers = 0 if mask is None else int(mask.sum())
        if matrix is None or not np.isfinite(matrix).all() or inliers < self.MIN_FEATURES:
            return None, None, len(matches), inliers, "initial_registration_ambiguous"
        points = new[mask.ravel() != 0][:120, None, :].copy()
        return matrix, points, len(matches), inliers, "initial_feature_registration"
