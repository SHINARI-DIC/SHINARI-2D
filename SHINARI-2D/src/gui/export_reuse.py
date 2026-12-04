"""Reuse display-prepared corrections and strain conversions in result exports.

The display prepares the corrected series and finite-strain conversions with
the unchanged numerical functions in its persistent child process. An export
takes such a value instead of calculating it again only when it is the value
the export itself would calculate, bit for bit:

* The child limits BLAS and OpenCV to one thread. With a multi-threaded BLAS,
  the matrix-vector products of the polynomial correction round a few values
  differently (for example all-point fits with a window radius of three).
  Nothing is reused unless every loaded BLAS also runs one thread in this
  process, which is the product default set in ``src/main.py``. OpenCV's
  thread count did not change any value.
* Corrections are taken only under the display cache key computed for the
  export's own input and settings: from the complete series, from the running
  correction worker when its own arguments equal the export's, or from the
  single displayed frame.
* Strain conversions are taken only when both sides pass the same
  ``force_recompute``: the display converts with ``measure == source`` and the
  export always forces, so only a same-measure conversion qualifies. The
  float32 project-file seed is never used, and every carried-over field must be
  the very object of the export's input frame.
* The export worker checks the arguments and the identity of every input frame
  again, then recalculates up to four reused frames and compares every field
  bit for bit. Any difference discards that stage's reuse, and every frame is
  calculated in the original order.

Values from the persistent display cache of an earlier session carry no record
of the libraries or processor that produced them; the recalculated sample is
the guard against such a difference.
"""
from __future__ import annotations

import logging
import struct
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Callable, List, Optional, Sequence

import numpy as np

from src.core.dic_engine import DICResult

logger = logging.getLogger(__name__)

# A strain conversion replaces only these fields and carries the others over.
_STRAIN_OUTPUT_FIELDS = frozenset(
    {"exx", "eyy", "exy", "inplane_jacobian", "strain_from_affine"})


@dataclass(frozen=True)
class SeriesReuse:
    """Prepared values for one export stage, aligned with the stage's input.

    ``values[i]`` was prepared from exactly ``sources[i]``; ``None`` marks a
    frame the export calculates itself. ``settings`` holds the arguments of
    the calculation the values replace.
    """

    settings: tuple
    sources: tuple
    values: tuple


@dataclass(frozen=True)
class ExportReuse:
    """Prepared values handed from the GUI thread to one export worker.

    The tuples are fixed when the export starts, so later display requests
    with other settings cannot change what this export receives.
    """

    correction: Optional[SeriesReuse] = None
    strain: Optional[SeriesReuse] = None


def correction_settings(params, step_size, sigma, strain_window,
                        disp_reg_lambda, source_measure) -> tuple:
    """Arguments of one ``apply_correction_to_result`` call, comparably."""
    return ("correction", params, step_size, sigma, strain_window,
            disp_reg_lambda, source_measure)


def strain_settings(measure, step_size, sigma, strain_window, disp_reg_lambda,
                    source_measure, force_recompute) -> tuple:
    """Arguments of one ``recompute_result_strain_measure`` call, comparably."""
    return ("strain", measure, step_size, sigma, strain_window,
            disp_reg_lambda, source_measure, bool(force_recompute))


def blas_is_single_threaded() -> bool:
    """Whether every loaded BLAS runs one thread, as in the display child."""
    try:
        from threadpoolctl import threadpool_info
        blas = [info for info in threadpool_info() if info.get("user_api") == "blas"]
    except Exception:
        logger.debug("BLAS thread count is unavailable", exc_info=True)
        return False
    return bool(blas) and all(int(info.get("num_threads") or 0) == 1 for info in blas)


def results_identical(first: Any, second: Any) -> bool:
    """Whether two values have the same types, dtypes, shapes and bits.

    Dataclasses such as DICResult compare every field; attributes outside the
    fields, such as attached display views, are ignored.
    """
    if first is second:
        return True
    if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
        return (isinstance(first, np.ndarray) and isinstance(second, np.ndarray)
                and first.dtype == second.dtype and first.shape == second.shape
                and not first.dtype.hasobject
                and first.tobytes() == second.tobytes())
    if type(first) is not type(second):
        return False
    if is_dataclass(first) and not isinstance(first, type):
        return all(results_identical(getattr(first, item.name), getattr(second, item.name))
                   for item in fields(first))
    if isinstance(first, np.generic):
        return first.dtype == second.dtype and first.tobytes() == second.tobytes()
    if isinstance(first, float):
        return struct.pack("<d", first) == struct.pack("<d", second)
    if isinstance(first, dict):
        return (list(first) == list(second)
                and all(results_identical(first[key], second[key]) for key in first))
    if isinstance(first, (list, tuple)):
        return (len(first) == len(second)
                and all(results_identical(a, b) for a, b in zip(first, second)))
    return first == second


# ---------------------------------------------------------------------------
# Export worker side
# ---------------------------------------------------------------------------

def prepared_series(
    results: Sequence[DICResult],
    reuse: Optional[SeriesReuse],
    settings: tuple,
    compute: Callable[[DICResult], DICResult],
    *,
    compared: Sequence[str],
) -> List[DICResult]:
    """Return ``[compute(r) for r in results]``, using verified prepared values.

    A prepared value is used only when ``reuse.settings`` equals ``settings``
    and its source is the very object at the same position. Up to four used
    frames are calculated again and compared field by field: the first, the
    middle and the last one, and the one whose ``compared`` fields differ from
    the input at the most positions (the frame that exercises the calculation
    most). A difference or an error discards all prepared values, and
    ``compute`` then runs for every frame in order, as before.
    """
    results = list(results)
    usable = _usable_indices(results, reuse, settings)
    if usable:
        try:
            for index in _verification_indices(results, reuse.values, usable, compared):
                if not results_identical(compute(results[index]), reuse.values[index]):
                    logger.warning(
                        "Prepared display value of export frame %d differs from "
                        "the export calculation; calculating every frame", index)
                    usable = []
                    break
        except Exception:
            logger.warning("Prepared display values could not be verified; "
                           "calculating every frame", exc_info=True)
            usable = []
    if not usable:
        return [compute(result) for result in results]
    chosen = set(usable)
    logger.info("Export reuses %d of %d prepared frames (%s)",
                len(chosen), len(results), settings[0])
    return [reuse.values[index] if index in chosen else compute(result)
            for index, result in enumerate(results)]


def _usable_indices(results, reuse, settings) -> List[int]:
    if (reuse is None or reuse.settings != settings
            or len(reuse.values) != len(results) or len(reuse.sources) != len(results)):
        return []
    return [index for index, (result, source, value)
            in enumerate(zip(results, reuse.sources, reuse.values))
            if value is not None and source is result]


def _verification_indices(results, values, usable, compared) -> List[int]:
    picks = [usable[0], usable[len(usable) // 2], usable[-1]]
    busiest, most = None, 0
    for index in usable:
        count = 0
        for name in compared:
            prepared = getattr(values[index], name, None)
            source = getattr(results[index], name, None)
            if prepared is None or source is None or np.shape(prepared) != np.shape(source):
                continue
            count += int(np.count_nonzero(np.asarray(prepared) != np.asarray(source)))
        if count > most:
            busiest, most = index, count
    if busiest is not None:
        picks.append(busiest)
    return list(dict.fromkeys(picks))


# ---------------------------------------------------------------------------
# GUI thread side
# ---------------------------------------------------------------------------

def collect_export_reuse(window, results: Sequence[DICResult], *,
                         correction: Optional[tuple] = None,
                         strain: Optional[tuple] = None) -> Optional[ExportReuse]:
    """Collect prepared display values that equal the export's own values.

    ``correction`` and ``strain`` are the settings tuples of the stages the
    export runs on ``results``, or None. When both run, the strain stage
    converts the corrected frames. This reads caches only; it never starts,
    waits for or changes a calculation. An unexpected state disables reuse.
    """
    if not results or (correction is None and strain is None):
        return None
    try:
        if strain is not None and not _same_force(strain):
            strain = None
        if correction is None and strain is None:
            return None
        if not blas_is_single_threaded():
            logger.info("Export calculates every frame: BLAS is not single-threaded")
            return None
        corrected = (_correction_reuse(window, results, correction)
                     if correction is not None else None)
        converted = None
        if strain is not None:
            if correction is None:
                bases = tuple(results)
            else:
                bases = corrected.values if corrected is not None else ()
            if any(base is not None for base in bases):
                converted = _strain_reuse(window, bases, strain)
        if corrected is None and converted is None:
            return None
        return ExportReuse(correction=corrected, strain=converted)
    except Exception:
        logger.warning("Prepared display values were not collected; "
                       "the export calculates them", exc_info=True)
        return None


def _same_force(settings) -> bool:
    """The display passes force_recompute=(measure == source); exports force."""
    _, measure, _step, _sigma, _window, _lam, source, force = settings
    return bool(force) and measure == source


def _correction_reuse(window, results, settings) -> Optional[SeriesReuse]:
    _, params, step, sigma, strain_window, lam, source = settings
    key = window._corrected_dialog_cache_key(results)
    # After the generation, count and endpoints, the key records the display's
    # correction settings. Bind them to the export's own arguments.
    if tuple(key[3:]) != (params, sigma, step, strain_window, float(lam), source):
        return None
    count = len(results)
    values = [None] * count
    completed = getattr(window, "_subset_dialog_corrected_cache", None)
    if completed is not None and completed[0] == key and len(completed[1]) == count:
        values = list(completed[1])
    else:
        worker = getattr(window, "_corrected_worker", None)
        if (worker is not None
                and getattr(window, "_corrected_worker_key", None) == key
                and getattr(window, "_corrected_worker_cancel_requested", True) is False
                and getattr(window, "_pending_corrected_worker_request", True) is None
                and _same_correction_arguments(worker, settings)):
            values = [worker.queue.get(raw) for raw in results]
    frame = getattr(window, "_display_corrected_frame", None)
    if frame is not None and frame[0] == key:
        values = [frame[2] if value is None and raw is frame[1] else value
                  for raw, value in zip(results, values)]
    values = [value if isinstance(value, DICResult)
              and np.shape(value.displacements) == np.shape(raw.displacements) else None
              for raw, value in zip(results, values)]
    if all(value is None for value in values):
        return None
    return SeriesReuse(settings=settings, sources=tuple(results), values=tuple(values))


def _same_correction_arguments(worker, settings) -> bool:
    _, params, step, sigma, strain_window, lam, source = settings
    return (getattr(worker, "_params", None) == params
            and getattr(worker, "_step_size", None) == step
            and getattr(worker, "_sigma", None) == sigma
            and getattr(worker, "_strain_window", None) == strain_window
            and getattr(worker, "_disp_reg_lambda", None) == lam
            and getattr(worker, "_source_measure", None) == source)


def _strain_reuse(window, bases, settings) -> Optional[SeriesReuse]:
    _, measure, step, sigma, strain_window, lam, source, _force = settings
    sig = tuple(window._strain_measure_params())
    if sig != (step, sigma, strain_window, lam) or window._result_strain_measure() != source:
        return None
    # The project-file seed holds float32 values and another backend label.
    seeded = {id(value) for value in getattr(window, "_loaded_strain_cache", {}).values()}
    session = getattr(window, "_strain_measure_cache", {})
    worker = getattr(window, "_strain_cache_worker", None)
    if not (worker is not None and not worker.isInterruptionRequested()
            and getattr(worker, "_generation", None)
            == getattr(window, "_results_generation", None)
            and getattr(worker, "_measure", None) == measure
            and tuple(getattr(worker, "_sig", ())) == sig
            and getattr(worker, "_source_measure", None) == source):
        worker = None
    values = []
    for base in bases:
        value = None
        if isinstance(base, DICResult):
            value = session.get((window._strain_result_identity(base), measure, sig))
            if value is None and worker is not None:
                value = worker.queue.get(base)
            if value is not None and (id(value) in seeded or not _carries_over(value, base)):
                value = None
        values.append(value)
    if all(value is None for value in values):
        return None
    return SeriesReuse(settings=settings, sources=tuple(bases), values=tuple(values))


def _carries_over(value, base) -> bool:
    """A conversion of exactly ``base`` keeps all other fields as its objects."""
    return isinstance(value, DICResult) and all(
        getattr(value, item.name) is getattr(base, item.name)
        for item in fields(DICResult) if item.name not in _STRAIN_OUTPUT_FIELDS)
