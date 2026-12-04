"""Convert CPU/CUDA zero-mean normalized cross-correlation (ZNCC) results.

The adapter returns displacements and matched centers in image pixel coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import CompactZNCCResult, ZNCCGeometry
from .cpu_backend import OpenCVCPUZNCCMatcher
from .reference import matched_centers_from_compact, refine_image_edge_axes
from .fused_backend import CupyFusedZNCCMatcher, FusedZNCCOptions


IMAGE_EDGE_POLICIES = ("one_sided", "legacy_zero")


def require_image_edge_policy(value):
    """Validate product-specific interpolation at a clipped physical edge."""
    if type(value) is not str or value not in IMAGE_EDGE_POLICIES:
        raise ValueError("image_edge_policy must be one_sided or legacy_zero")
    return value


@dataclass(frozen=True)
class ZNCCIntegrationMode:
    """Declare reference and motion modes; this adapter requires all flags false."""

    update_reference: bool = False
    global_motion: bool = False
    adaptive_reference: bool = False
    progressive: bool = False

    def require_supported(self) -> None:
        """Raise ValueError if a mode outside fixed-reference matching is enabled."""
        enabled = [
            name for name in (
                "update_reference", "global_motion", "adaptive_reference", "progressive"
            ) if getattr(self, name)
        ]
        if enabled:
            raise ValueError(
                "ZNCC matching supports fixed reference only; unsupported: "
                + ", ".join(enabled)
            )


@dataclass(frozen=True)
class ShinariZNCCFrame:
    """Store one frame's results in arrays of shape ``(N,)`` in input-center order.

    Displacements ``u, v`` and matched positions ``center_x, center_y`` are in
    pixels, with x increasing rightward and y downward. ``correlation`` holds
    the integer-peak ZNCC score; ``valid`` identifies computed matches.
    Arrays are copied and marked read-only. ``compact`` retains the underlying
    integer peaks, neighboring scores, and execution metadata.
    """

    u: np.ndarray
    v: np.ndarray
    center_x: np.ndarray
    center_y: np.ndarray
    correlation: np.ndarray
    valid: np.ndarray
    compact: CompactZNCCResult

    def __post_init__(self) -> None:
        arrays = {
            "u": np.array(self.u, dtype=np.float64, copy=True, order="C"),
            "v": np.array(self.v, dtype=np.float64, copy=True, order="C"),
            "center_x": np.array(
                self.center_x, dtype=np.float64, copy=True, order="C"
            ),
            "center_y": np.array(
                self.center_y, dtype=np.float64, copy=True, order="C"
            ),
            "correlation": np.array(
                self.correlation, dtype=np.float64, copy=True, order="C"
            ),
            "valid": np.array(self.valid, dtype=bool, copy=True, order="C"),
        }
        n = arrays["valid"].size
        for name, array in arrays.items():
            if array.shape != (n,):
                raise ValueError(f"{name} shape mismatch")
            array.flags.writeable = False
            object.__setattr__(self, name, array)
        if not np.array_equal(arrays["valid"], self.compact.valid):
            raise ValueError("frame/compact valid masks differ")
        if np.any(~np.isfinite(arrays["u"][arrays["valid"]])) or np.any(
            ~np.isfinite(arrays["v"][arrays["valid"]])
        ):
            raise ValueError("valid frame rows must have finite displacement")

    def as_tuples(self) -> list[tuple[int, float, float, float, float, float]]:
        """Return valid rows as ``(index, u, v, center_x, center_y, correlation)``.

        The zero-based index refers to the original center array. Invalid rows
        are omitted, so the returned indices need not be consecutive.
        """
        rows: list[tuple[int, float, float, float, float, float]] = []
        for i in np.flatnonzero(self.valid):
            rows.append((
                int(i), float(self.u[i]), float(self.v[i]),
                float(self.center_x[i]), float(self.center_y[i]),
                float(self.correlation[i]),
            ))
        return rows


class ShinariZNCCAdapter:
    """Match frames to a fixed reference without importing application modules.

    Use as a context manager or call ``close()`` to release matcher resources.
    """

    def __init__(
        self,
        reference: np.ndarray,
        centers: np.ndarray,
        *,
        subset_size: int,
        search_range: int,
        mode: ZNCCIntegrationMode,
        backend: str = "cuda",
        cpu_workers: int = 0,
        track_outside_max: bool = False,
        fused_options: FusedZNCCOptions | None = None,
        cuda_engine: str = "auto",
        image_edge_policy: str = "one_sided",
    ) -> None:
        """Create a CPU matcher (uint8 or float32 reference) or a CUDA matcher (float32 only).

        ``centers`` has shape ``(N, 2)`` and contains reference ``(x, y)`` pixel
        coordinates. ``subset_size`` is the odd square subset width in pixels;
        ``search_range`` is the non-negative search radius in pixels.
        ``mode`` must describe fixed-reference matching with all flags false.
        ``backend`` selects OpenCV CPU or CuPy CUDA. For CUDA, both ``auto`` and
        ``fused`` select CuPy; workload planning belongs to AdaptiveZNCCSession.
        Centers are rounded to the nearest integer (ties to even) for matching;
        returned center coordinates are the supplied (possibly fractional)
        center moved by the measured displacement, evaluated in the same order
        of operations as the product CPU path.
        cpu_workers=0 selects workers automatically. fused_options configures CUDA.
        Do not overlap processing or closing calls on the same adapter.
        """
        if not isinstance(mode, ZNCCIntegrationMode):
            raise TypeError("mode must be an explicit ZNCCIntegrationMode")
        mode.require_supported()
        self.mode = mode
        self.image_edge_policy = require_image_edge_policy(image_edge_policy)
        self.centers = np.array(centers, dtype=np.float64, copy=True, order="C")
        if self.centers.ndim != 2 or self.centers.shape[1] != 2:
            raise ValueError("centers must have shape (N, 2)")
        if not np.all(np.isfinite(self.centers)):
            raise ValueError("centers must be finite")
        self.centers.flags.writeable = False
        self.geometry = ZNCCGeometry(subset_size, search_range)
        if backend == "cuda":
            if cuda_engine not in ("auto", "fused"):
                raise ValueError("cuda_engine must be auto or fused")
            # CuPy is the CUDA engine for both selections. Run-level workload
            # checks and CPU fallback are handled by AdaptiveZNCCSession.
            self.matcher = CupyFusedZNCCMatcher(
                reference, self.centers, self.geometry, options=fused_options
            )
            self.selected_engine = "fused"
        elif backend == "cpu":
            self.matcher = OpenCVCPUZNCCMatcher(
                reference, self.centers, self.geometry, n_workers=cpu_workers,
                track_outside_max=track_outside_max,
            )
            self.selected_engine = "opencv-cpu"
        else:
            raise ValueError("backend must be cuda or cpu")

    def process_frame(
        self, current: np.ndarray, *, subpixel_method: str = "parabola"
    ) -> ShinariZNCCFrame:
        """Match a same-shape, same-dtype image and refine its correlation peaks.

        ``subpixel_method`` accepts ``parabola`` or ``gaussian``. Invalid rows
        retain NaN displacements and positions and are excluded by ``as_tuples``.
        The stored reference is unchanged; no image preprocessing is applied.
        """
        compact = self.matcher.match(current)
        # The matched centre uses the product CPU's arithmetic order so that
        # identical five-point scores reproduce the CPU engine's float64 bits.
        center_x, center_y, u, v = matched_centers_from_compact(
            compact, self.geometry, subpixel_method, self.centers
        )
        reference = getattr(self.matcher, "reference_cpu", None)
        if reference is None:
            reference = self.matcher.reference
        if self.image_edge_policy == "one_sided":
            refine_image_edge_axes(
                reference, current, self.centers, self.geometry, subpixel_method,
                compact, center_x, center_y, u, v,
            )
        return ShinariZNCCFrame(
            u=u,
            v=v,
            center_x=center_x,
            center_y=center_y,
            correlation=np.asarray(compact.score, dtype=np.float64),
            valid=np.asarray(compact.valid, dtype=bool),
            compact=compact,
        )

    def close(self) -> None:
        """Release the CPU/CUDA resources owned by the matcher."""
        close = getattr(self.matcher, "close", None)
        if close is not None:
            close()

    def __enter__(self) -> "ShinariZNCCAdapter":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()
