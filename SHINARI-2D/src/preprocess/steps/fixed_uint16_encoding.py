"""Fixed-scale affine uint16 quantization step for signed OD residuals."""

from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from src.preprocess.steps.base import (
    FixedUint16CombinationError,
    FixedUint16RangeError,
    Step,
    ensure_float32,
)
from src.preprocess.steps.bc_adjust import BCAdjustStep
from src.preprocess.steps.i0_correction import I0CorrectionStep

COMPRESSION_MODES = ("deflate_pred2", "deflate", "none")


@dataclass(frozen=True)
class FixedUint16OutputPlan:
    """Writer contract derived from an enabled ``FixedUint16EncodingStep``."""

    offset: float
    scale: float
    fail_on_clip: bool
    compression_mode: str
    deflate_level: int
    rows_per_strip: int
    preserve_source_filenames: bool
    embed_provenance_description: bool
    recipe_id: str
    already_encoded_in_pipeline: bool = True
    bc_after_encoding: bool = False


def has_imagecodecs() -> bool:
    """Return whether the optional imagecodecs package can be imported."""
    if importlib.util.find_spec("imagecodecs") is None:
        return False
    try:
        import imagecodecs  # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class FixedUint16EncodingStep(Step):
    """Quantize signed OD residuals with a global fixed scale/offset to uint16 codes."""

    name: str = "fixed_uint16_encoding"
    offset: float = 32768.0
    scale: float = 4096.0
    fail_on_clip: bool = True
    compression_mode: str = "deflate_pred2"  # "deflate_pred2" | "deflate" | "none"
    deflate_level: int = 3
    rows_per_strip: int = 32
    preserve_source_filenames: bool = True
    embed_provenance_description: bool = True
    recipe_id: str = "common16-v1-fullres-OD"

    def _validate(self) -> None:
        off = float(self.offset)
        sc = float(self.scale)
        if not np.isfinite(off):
            raise ValueError(f"FixedUint16EncodingStep: offset must be finite (got {self.offset!r})")
        if not np.isfinite(sc) or sc <= 0.0:
            raise ValueError(f"FixedUint16EncodingStep: scale must be finite > 0 (got {self.scale!r})")
        if self.compression_mode not in COMPRESSION_MODES:
            raise ValueError(
                f"FixedUint16EncodingStep: compression_mode must be in {COMPRESSION_MODES} "
                f"(got {self.compression_mode!r})"
            )
        lvl = int(self.deflate_level)
        if not (1 <= lvl <= 9):
            raise ValueError(f"FixedUint16EncodingStep: deflate_level must be 1..9 (got {lvl})")
        rps = int(self.rows_per_strip)
        if rps < 1:
            raise ValueError(f"FixedUint16EncodingStep: rows_per_strip must be >= 1 (got {rps})")

    def _encode_one(self, frame: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        s = ensure_float32(frame)
        if not np.all(np.isfinite(s)):
            raise FixedUint16RangeError(
                "FixedUint16EncodingStep encountered non-finite values.",
                reason="nonfinite",
            )
        q = np.rint(np.float32(self.offset) + np.float32(self.scale) * s)
        lo = float(np.min(q))
        hi = float(np.max(q))
        if self.fail_on_clip and (lo < 0.0 or hi > 65535.0):
            raise FixedUint16RangeError(
                f"Fixed uint16 encoding out of range [0, 65535]: q_min={lo:g}, q_max={hi:g}",
                reason="out_of_range",
                q_min=lo,
                q_max=hi,
            )
        codes = np.clip(q, 0.0, 65535.0).astype(np.uint16)
        ctx["s_min"] = float(np.min(s))
        ctx["s_max"] = float(np.max(s))
        ctx["code_min"] = int(np.min(codes))
        ctx["code_max"] = int(np.max(codes))
        ctx["pixel_sha256"] = hashlib.sha256(np.ascontiguousarray(codes).tobytes(order="C")).hexdigest()
        return codes.astype(np.float32)

    def apply(self, stack: np.ndarray, ctx: Dict[str, Any]) -> np.ndarray:
        self._validate()
        s = ensure_float32(stack)
        if s.ndim == 2:
            return self._encode_one(s, ctx)
        if s.ndim == 3:
            out = np.empty_like(s)
            for t in range(int(s.shape[0])):
                try:
                    out[t] = self._encode_one(s[t], ctx)
                except FixedUint16RangeError as exc:
                    raise FixedUint16RangeError(
                        str(exc),
                        reason=exc.reason,
                        q_min=exc.q_min,
                        q_max=exc.q_max,
                        frame_index=t,
                    ) from exc
            return out
        raise ValueError(f"Unsupported ndim: {s.ndim}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "offset": float(self.offset),
            "scale": float(self.scale),
            "fail_on_clip": bool(self.fail_on_clip),
            "compression_mode": str(self.compression_mode),
            "deflate_level": int(self.deflate_level),
            "rows_per_strip": int(self.rows_per_strip),
            "preserve_source_filenames": bool(self.preserve_source_filenames),
            "embed_provenance_description": bool(self.embed_provenance_description),
            "recipe_id": str(self.recipe_id),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FixedUint16EncodingStep":
        step = cls(
            offset=float(d.get("offset", 32768.0)),
            scale=float(d.get("scale", 4096.0)),
            fail_on_clip=bool(d.get("fail_on_clip", True)),
            compression_mode=str(d.get("compression_mode", "deflate_pred2")),
            deflate_level=int(d.get("deflate_level", 3)),
            rows_per_strip=int(d.get("rows_per_strip", 32)),
            preserve_source_filenames=bool(d.get("preserve_source_filenames", True)),
            embed_provenance_description=bool(d.get("embed_provenance_description", True)),
            recipe_id=str(d.get("recipe_id", "common16-v1-fullres-OD")),
        )
        step._validate()
        return step


def fixed_uint16_requested(pipeline: Any) -> bool:
    """Whether an enabled ``FixedUint16EncodingStep`` is present (Pipeline or dict)."""
    if isinstance(pipeline, dict):
        steps = pipeline.get("steps", [])
        if not isinstance(steps, list):
            return False
        return any(
            isinstance(step, dict)
            and step.get("name") == FixedUint16EncodingStep.name
            and bool(step.get("enabled", True))
            for step in steps
        )
    return any(
        isinstance(step, FixedUint16EncodingStep) and step.enabled
        for step in getattr(pipeline, "steps", ())
    )


def resolve_fixed_uint16_plan(
    pipeline: Any,
    *,
    require_codec: bool = True,
) -> Optional[FixedUint16OutputPlan]:
    """Validate and build the writer plan for ``FixedUint16EncodingStep``, or None."""
    enabled = [s for s in getattr(pipeline, "steps", ()) if s.enabled]
    fixed_steps = [s for s in enabled if isinstance(s, FixedUint16EncodingStep)]
    if not fixed_steps:
        return None
    if len(fixed_steps) > 1:
        raise FixedUint16CombinationError(
            "Only one enabled FixedUint16EncodingStep is allowed.",
            reason=FixedUint16CombinationError.REASON_MULTIPLE_FIXED,
        )
    step = fixed_steps[0]
    step._validate()

    for s in enabled:
        if isinstance(s, I0CorrectionStep) and s.save_uint16 is True:
            raise FixedUint16CombinationError(
                "I0CorrectionStep(save_uint16=True) cannot be enabled together with FixedUint16EncodingStep.",
                reason=FixedUint16CombinationError.REASON_CONFLICT_I0_UINT16,
                conflict_step_name=s.name,
            )

    pos = enabled.index(step)
    bc_after = False
    for later in enabled[pos + 1 :]:
        if isinstance(later, BCAdjustStep):
            bc_after = True
            continue
        raise FixedUint16CombinationError(
            f"FixedUint16EncodingStep cannot precede value-changing step {later.name!r}.",
            reason=FixedUint16CombinationError.REASON_OTHER_STEP_AFTER,
            conflict_step_name=later.name,
        )

    if require_codec and step.compression_mode in ("deflate_pred2", "deflate"):
        if not has_imagecodecs():
            raise FixedUint16CombinationError(
                f"compression_mode={step.compression_mode!r} requires the imagecodecs package.",
                reason=FixedUint16CombinationError.REASON_IMAGECODECS_UNAVAILABLE,
                conflict_step_name=str(step.compression_mode),
            )

    return FixedUint16OutputPlan(
        offset=float(step.offset),
        scale=float(step.scale),
        fail_on_clip=bool(step.fail_on_clip),
        compression_mode=str(step.compression_mode),
        deflate_level=int(step.deflate_level),
        rows_per_strip=int(step.rows_per_strip),
        preserve_source_filenames=bool(step.preserve_source_filenames),
        embed_provenance_description=bool(step.embed_provenance_description),
        recipe_id=str(step.recipe_id),
        already_encoded_in_pipeline=True,
        bc_after_encoding=bc_after,
    )
