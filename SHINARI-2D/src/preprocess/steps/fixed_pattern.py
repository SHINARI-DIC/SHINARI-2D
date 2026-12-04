"""Reduce stationary image patterns within a selected region of interest (ROI).

``subtract`` estimates a temporal median, subtracts a spatial baseline, and
removes the resulting map from each frame. This assumes an additive unwanted
contribution in the supplied pixel values, for example in log-transformed
data. This step does not perform a logarithmic transform.

``inpaint`` fills the rectangular ROI from neighboring pixels using OpenCV's
Telea method (Telea (2004), https://doi.org/10.1080/10867651.2004.10487596).
``auto_inpaint`` selects pixels within the ROI from deviations
of the temporal median from a local median, then fills the selected pixels.
Both estimation methods can include specimen texture; inspect the estimated
map or mask and the output before quantitative use.

For frame-by-frame processing, ``ProcessingPipeline.measure_fixed_pattern``
prepares ``ctx["fixed_pattern_map"]`` or ``ctx["fixed_pattern_detect_mask"]``.
Without the relevant entry, a 3D input is sampled to estimate it. A 2D input
without that entry is left unchanged in ``subtract`` mode and has its whole
ROI filled in ``auto_inpaint`` mode. Run the measurement helpers before
processing separate frames when the same estimated map or mask must be reused.
Full-stack calls estimate from their input at this step; the results can differ
from a streaming pipeline whose preceding steps require sequence context.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from src.preprocess.steps.base import RoiOutsideImageError, Step, ensure_float32


@dataclass
class FixedPatternRemovalStep(Step):
    """Subtract an estimated stationary pattern or fill selected image pixels."""

    name: str = "fixed_pattern_removal"

    # Rectangular ROI (x, y, width, height), in pixels.
    roi_x: int = 0
    roi_y: int = 0
    roi_width: int = 0
    roi_height: int = 0

    mode: str = "auto_inpaint"

    # Requested sample count for subtract and auto_inpaint temporal medians.
    n_sample_frames: int = 50

    # OpenCV inpainting neighborhood radius, in pixels (both inpaint modes).
    inpaint_radius: float = 3.0

    # Subtract-mode baseline: local median, per-row outside-ROI median,
    # or global outside-ROI median. auto_inpaint always uses a local median.
    baseline_mode: str = "local_median"
    # Local-median window width in pixels, shared by both estimation modes.
    # Nonpositive: twice the ROI's longest side plus one (empty mask: 21).
    # Positive: at least 3, rounded up to an odd integer.
    local_median_size: int = 0

    # Multiplier of the scaled MAD in subtract/auto_inpaint; <= 0 disables
    # thresholding. This is a selection rule, not a test for physical artifacts.
    threshold_sigma: float = 3.0
    # Mask expansion in pixels using a square kernel, clipped to the ROI.
    # Nonpositive values disable expansion.
    threshold_dilate: int = 1

    # ------------------------------------------------------------------
    # ROI helpers
    # ------------------------------------------------------------------

    def _resolve_roi(self, frame_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """Return the pixel rectangle (x, y, width, height) after validation.

        A region past the right or bottom image edge raises
        ``RoiOutsideImageError``. Nonpositive sizes or negative coordinates
        raise ``ValueError``.
        """
        h, w = int(frame_shape[0]), int(frame_shape[1])
        x = int(self.roi_x)
        y = int(self.roi_y)
        rw = int(self.roi_width)
        rh = int(self.roi_height)
        if rw <= 0 or rh <= 0:
            raise ValueError(
                "FixedPatternRemovalStep: roi_width and roi_height must be at least 1 "
                f"(w={rw}, h={rh})"
            )
        if x < 0 or y < 0:
            raise ValueError(
                f"FixedPatternRemovalStep: ROI coordinates must be nonnegative (x={x}, y={y})"
            )
        if x + rw > w or y + rh > h:
            raise RoiOutsideImageError(
                "FixedPatternRemovalStep: ROI extends beyond the image "
                f"(ROI=(x={x}, y={y}, w={rw}, h={rh}), frame={w}x{h})",
                step_name=self.name,
            )
        return x, y, rw, rh

    def make_roi_mask(self, frame_shape: Tuple[int, int]) -> np.ndarray:
        """Return a bool mask that is True inside the ROI and False outside."""
        x, y, rw, rh = self._resolve_roi(frame_shape)
        mask = np.zeros((int(frame_shape[0]), int(frame_shape[1])), dtype=bool)
        mask[y:y + rh, x:x + rw] = True
        return mask

    # ------------------------------------------------------------------
    # Contamination map estimation (subtract mode)
    # ------------------------------------------------------------------

    def estimate_contam_map(
        self, samples: np.ndarray, roi_mask: np.ndarray
    ) -> np.ndarray:
        """Estimate a float32 subtraction map (H, W) from samples (K, H, W).

        Subtract a spatial baseline from the pixelwise temporal median. The
        baseline is a local median (including ROI pixels), a per-row median
        outside the ROI, or a global median outside the ROI. A row or image
        with no outside pixels uses all of its pixels for that median.

        Positive ``threshold_sigma`` selects deviations by their magnitude
        relative to 1.4826 times the median absolute deviation (MAD) outside
        the ROI, or over the whole image if no outside pixels exist. After
        optional dilation, retain values only at selected ROI pixels. With
        thresholding disabled, retain values throughout the ROI. The map is
        zero elsewhere; selected values may include specimen texture.
        """
        if samples.ndim != 3:
            raise ValueError(
                f"estimate_contam_map: samples must have shape (K, H, W) (got {samples.shape})"
            )
        if samples.shape[1:] != roi_mask.shape:
            raise ValueError(
                "estimate_contam_map: samples and roi_mask shapes do not match "
                f"({samples.shape[1:]} vs {roi_mask.shape})"
            )
        # Temporal median (per pixel)
        M = np.median(samples.astype(np.float32, copy=False), axis=0)
        H, W = M.shape

        # Baseline computation
        if self.baseline_mode == "global":
            outside = M[~roi_mask]
            baseline_2d = np.full_like(M, float(np.median(outside))
                                       if outside.size > 0 else float(np.median(M)))
        elif self.baseline_mode == "per_row":
            baseline_per_row = np.zeros(H, dtype=np.float32)
            for y in range(H):
                outside_x = ~roi_mask[y]
                if outside_x.sum() > 0:
                    baseline_per_row[y] = float(np.median(M[y, outside_x]))
                else:
                    baseline_per_row[y] = float(np.median(M[y]))
            baseline_2d = np.broadcast_to(
                baseline_per_row[:, None], M.shape
            ).astype(np.float32, copy=True)
        elif self.baseline_mode == "local_median":
            # Use the k x k neighborhood median, including pixels inside the ROI.
            from scipy.ndimage import median_filter
            if self.local_median_size <= 0:
                # Automatic: ROI's longest side x 2 + 1
                ys, xs = np.where(roi_mask)
                if ys.size > 0:
                    roi_dim = max(ys.max() - ys.min() + 1,
                                  xs.max() - xs.min() + 1)
                    k = 2 * int(roi_dim) + 1
                else:
                    k = 21
            else:
                k = int(self.local_median_size)
            k = max(3, k)
            if k % 2 == 0:
                k += 1  # round up to odd
            baseline_2d = median_filter(M, size=k, mode="reflect").astype(
                np.float32, copy=False
            )
        else:
            raise ValueError(
                "FixedPatternRemovalStep: baseline_mode must be 'local_median', "
                f"'per_row', or 'global' (got {self.baseline_mode!r})"
            )

        deviation = M - baseline_2d

        # Threshold-based contamination detection
        if self.threshold_sigma > 0:
            # Estimate residual spread outside the ROI, including any texture.
            outside_dev = deviation[~roi_mask]
            if outside_dev.size == 0:
                outside_dev = deviation.ravel()
            mad = float(np.median(np.abs(outside_dev - np.median(outside_dev))))
            # MAD-to-sigma factor 1.4826: Rousseeuw & Croux (1993),
            # https://doi.org/10.1080/01621459.1993.10476408
            sigma_robust = 1.4826 * mad  # Normal-distribution scaling of MAD.
            threshold = float(self.threshold_sigma) * sigma_robust
            # Select ROI pixels whose absolute deviation exceeds the threshold.
            contam_mask = (np.abs(deviation) > threshold) & roi_mask
            # Expand the mask with a square kernel, keeping it within the ROI.
            if self.threshold_dilate > 0 and contam_mask.any():
                k = int(self.threshold_dilate)
                kernel = np.ones((2 * k + 1, 2 * k + 1), dtype=np.uint8)
                contam_mask = cv2.dilate(
                    contam_mask.astype(np.uint8), kernel
                ).astype(bool) & roi_mask
            contam_map = np.zeros_like(M)
            contam_map[contam_mask] = deviation[contam_mask]
        else:
            # With thresholding disabled, apply the offset throughout the ROI.
            contam_map = np.zeros_like(M)
            contam_map[roi_mask] = deviation[roi_mask]
        return contam_map.astype(np.float32, copy=False)

    def _estimate_contam_map_from_3d_stack(
        self, stack: np.ndarray
    ) -> np.ndarray:
        """Estimate a subtraction map from samples spaced across a 3D sequence."""
        T = int(stack.shape[0])
        K = max(2, min(int(self.n_sample_frames), T))
        indices = np.linspace(0, T - 1, K, dtype=int)
        samples = ensure_float32(stack[indices])
        roi_mask = self.make_roi_mask(tuple(stack.shape[1:]))
        return self.estimate_contam_map(samples, roi_mask)

    # ------------------------------------------------------------------
    # subtract mode implementation
    # ------------------------------------------------------------------

    def _apply_subtract(
        self, stack: np.ndarray, ctx: Dict[str, Any]
    ) -> np.ndarray:
        s = ensure_float32(stack)
        contam_map = ctx.get("fixed_pattern_map")
        if contam_map is None:
            # A sequence can provide an estimate; a lone frame needs a supplied map.
            if s.ndim == 2:
                return s
            if s.ndim == 3:
                contam_map = self._estimate_contam_map_from_3d_stack(s)
            else:
                raise ValueError(f"Unsupported ndim: {s.ndim}")
        contam_map = np.asarray(contam_map, dtype=np.float32)
        if s.ndim == 2:
            if contam_map.shape != s.shape:
                raise ValueError(
                    "fixed_pattern_map shape does not match the input frame "
                    f"({contam_map.shape} vs {s.shape})"
                )
            return (s - contam_map).astype(np.float32, copy=False)
        if s.ndim == 3:
            if contam_map.shape != s.shape[1:]:
                raise ValueError(
                    "fixed_pattern_map shape does not match the input stack frames "
                    f"({contam_map.shape} vs {s.shape[1:]})"
                )
            return (s - contam_map[None]).astype(np.float32, copy=False)
        raise ValueError(f"Unsupported ndim: {s.ndim}")

    # ------------------------------------------------------------------
    # inpaint mode implementation
    # ------------------------------------------------------------------

    def _inpaint_one(
        self, frame: np.ndarray, mask_u8: np.ndarray
    ) -> np.ndarray:
        """Scale a frame to uint16, fill masked pixels, and restore float32 values.

        The full-frame rescaling can introduce quantization outside the mask.
        Constant frames are returned without inpainting.
        """
        lo, hi = float(np.min(frame)), float(np.max(frame))
        if hi <= lo:
            return frame.astype(np.float32, copy=False)
        # Map the frame range to 0..65535 before OpenCV inpainting.
        scaled = np.clip(
            ((frame - lo) / (hi - lo)) * 65535.0, 0, 65535
        ).astype(np.uint16)
        inpainted = cv2.inpaint(
            scaled, mask_u8, float(self.inpaint_radius), cv2.INPAINT_TELEA
        )
        return (
            inpainted.astype(np.float32) / 65535.0 * (hi - lo) + lo
        ).astype(np.float32, copy=False)

    def _apply_inpaint(
        self, stack: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Fill masked pixels in a frame or sequence.

        ``mask`` is an optional (H, W) boolean array. Without it, select the
        full rectangular ROI. An empty mask returns a copy without rescaling.
        """
        s = ensure_float32(stack)
        if s.ndim == 2:
            shape = s.shape
        elif s.ndim == 3:
            shape = tuple(s.shape[1:])
        else:
            raise ValueError(f"Unsupported ndim: {s.ndim}")

        if mask is None:
            mask = self.make_roi_mask(shape)
        elif mask.shape != shape:
            raise ValueError(
                f"auto_inpaint mask shape {mask.shape} != frame shape {shape}"
            )
        if not mask.any():
            return s.copy()

        mask_u8 = (mask * 255).astype(np.uint8)
        if s.ndim == 2:
            return self._inpaint_one(s, mask_u8)
        out = np.empty_like(s)
        for i in range(s.shape[0]):
            out[i] = self._inpaint_one(s[i], mask_u8)
        return out

    def detect_contam_mask(
        self, samples: np.ndarray, roi_mask: np.ndarray
    ) -> np.ndarray:
        """Select candidate pixels from samples (K, H, W); return an (H, W) mask.

        Threshold the temporal median minus its local median. The threshold
        uses the scaled MAD outside the ROI, or all pixels if none lie
        outside. Selected pixels are optionally dilated and restricted to
        the ROI. A nonpositive threshold multiplier selects the whole ROI.
        With a positive multiplier and zero MAD, only nonzero residuals are
        selected. This mask does not distinguish artifacts from specimen texture.
        """
        from scipy.ndimage import median_filter
        M = np.median(samples.astype(np.float32, copy=False), axis=0)
        H, W = M.shape

        # Choose the local-median window from the ROI extent or an explicit width.
        if self.local_median_size <= 0:
            ys, xs = np.where(roi_mask)
            if ys.size > 0:
                roi_dim = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
                k = 2 * int(roi_dim) + 1
            else:
                k = 21
        else:
            k = int(self.local_median_size)
        k = max(3, k)
        if k % 2 == 0:
            k += 1

        baseline = median_filter(M, size=k, mode="reflect")
        deviation = M - baseline

        # Estimate residual spread outside the ROI; texture also contributes.
        outside_dev = deviation[~roi_mask]
        if outside_dev.size == 0:
            outside_dev = deviation.ravel()
        mad = float(np.median(np.abs(outside_dev - np.median(outside_dev))))
        # MAD-to-sigma factor 1.4826: Rousseeuw & Croux (1993),
        # https://doi.org/10.1080/01621459.1993.10476408
        sigma = 1.4826 * mad
        threshold = float(self.threshold_sigma) * sigma if self.threshold_sigma > 0 else 0

        if self.threshold_sigma > 0:
            contam = (np.abs(deviation) > threshold) & roi_mask
        else:
            contam = roi_mask.copy()

        if self.threshold_dilate > 0 and contam.any():
            kk = int(self.threshold_dilate)
            kernel = np.ones((2 * kk + 1, 2 * kk + 1), dtype=np.uint8)
            contam = cv2.dilate(
                contam.astype(np.uint8), kernel
            ).astype(bool) & roi_mask
        return contam

    # ------------------------------------------------------------------
    # apply (dispatch)
    # ------------------------------------------------------------------

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        if self.mode == "subtract":
            return self._apply_subtract(stack, ctx)
        if self.mode == "inpaint":
            return self._apply_inpaint(stack)
        if self.mode == "auto_inpaint":
            # Use a supplied mask or estimate one from a sequence.
            # Without either, _apply_inpaint selects the full rectangular ROI.
            detect_mask = ctx.get("fixed_pattern_detect_mask")
            if detect_mask is None and stack.ndim == 3:
                roi_mask = self.make_roi_mask(tuple(stack.shape[1:]))
                T = int(stack.shape[0])
                K = max(2, min(int(self.n_sample_frames), T))
                idxs = np.linspace(0, T - 1, K, dtype=int)
                detect_mask = self.detect_contam_mask(
                    ensure_float32(stack[idxs]), roi_mask
                )
            return self._apply_inpaint(stack, detect_mask)
        raise ValueError(
            "FixedPatternRemovalStep: mode must be 'subtract', 'inpaint', or "
            f"'auto_inpaint' (got {self.mode!r})"
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "roi_x": int(self.roi_x),
            "roi_y": int(self.roi_y),
            "roi_width": int(self.roi_width),
            "roi_height": int(self.roi_height),
            "mode": str(self.mode),
            "n_sample_frames": int(self.n_sample_frames),
            "inpaint_radius": float(self.inpaint_radius),
            "baseline_mode": str(self.baseline_mode),
            "local_median_size": int(self.local_median_size),
            "threshold_sigma": float(self.threshold_sigma),
            "threshold_dilate": int(self.threshold_dilate),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FixedPatternRemovalStep":
        """Restore parameters from a dictionary.

        Missing ``mode`` defaults to ``"subtract"`` and missing
        ``local_median_size`` to 15, unlike direct construction.
        """
        return cls(
            roi_x=int(d.get("roi_x", 0)),
            roi_y=int(d.get("roi_y", 0)),
            roi_width=int(d.get("roi_width", 0)),
            roi_height=int(d.get("roi_height", 0)),
            mode=str(d.get("mode", "subtract")),
            n_sample_frames=int(d.get("n_sample_frames", 50)),
            inpaint_radius=float(d.get("inpaint_radius", 3.0)),
            baseline_mode=str(d.get("baseline_mode", "local_median")),
            local_median_size=int(d.get("local_median_size", 15)),
            threshold_sigma=float(d.get("threshold_sigma", 3.0)),
            threshold_dilate=int(d.get("threshold_dilate", 1)),
        )
