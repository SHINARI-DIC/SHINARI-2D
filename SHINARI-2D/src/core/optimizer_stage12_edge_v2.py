"""Classify search-boundary peaks during subset-size comparison.

The optimizer first estimates the motion range (Stage 1), then compares
subset sizes (Stage 2).  Peaks at the adopted search boundary are missing
points in that comparison.  This SHINARI-specific rule decides whether to
retain those missing points, expand the search, or exclude a subset size.

Spatially or temporally connected boundary hits are rechecked with a wider
search window.  A "confirmed" shortage means that, for every point of at
least one connected witness triple or temporal pair, the wider-window peak
lies beyond the current search boundary, or within the configured edge margin
(1 px by default) of it, in the recorded direction; passes the configured
correlation, peak separation and backward-match checks; and agrees with the
match at an adjacent subset size within the configured tolerance (0.5 px by
default).
Groups skipped by count/time limits remain unverified, and unverified groups
request expansion or exclusion.  Isolated hits and groups rejected by the
recheck remain missing points.  This is not a measurement against known
displacement.

This module operates on records and does not read images or execute digital
image correlation (DIC).  The caller performs the local matches, enforces the
time limit, and supplies :class:`EdgeVerificationRecord` instances.  An anchor
is a point selected for rechecking; a witness is a connected triple in one
frame or a nearby pair in consecutive recording frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable, Mapping, Optional, Sequence, Tuple


class CandidateEdgeState(str, Enum):
    """The only three actions that search-edge evidence may request."""

    MISSING_ONLY = "missing_only"
    EXPAND_SEARCH = "expand_search"
    EXCLUDE_CANDIDATE = "exclude_candidate"


class EdgeVerificationOutcome(str, Enum):
    """Auditable result of one wider-window local recheck."""

    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    UNVERIFIED = "unverified"


class EdgeWitnessKind(str, Enum):
    """Spatial or temporal connectivity used to select a group for rechecking."""

    SPATIAL_CONNECTED = "spatial_connected"
    TEMPORAL_CONSECUTIVE = "temporal_consecutive"


@dataclass(frozen=True, order=True)
class EdgePointKey:
    """Stable identity of one subset/grid point on one recording frame."""

    subset_size: int
    frame_index: int
    grid_row: int
    grid_col: int

    def __post_init__(self) -> None:
        if int(self.subset_size) <= 0:
            raise ValueError("subset_size must be positive")
        if min(int(self.frame_index), int(self.grid_row), int(self.grid_col)) < 0:
            raise ValueError("frame and grid indices must be non-negative")


@dataclass(frozen=True)
class EdgeHit:
    """A correlation peak at the boundary of the common search window.

    ``edge_x`` and ``edge_y`` indicate its negative (-1) or positive (+1)
    boundary; zero means that axis is not at a boundary.  At least one axis
    must be non-zero.  Coordinates and displacement are in pixels; ``zncc``
    is zero-mean normalized cross-correlation, with values in [-1, 1].
    """

    subset_size: int
    frame_index: int
    grid_row: int
    grid_col: int
    reference_x_px: float
    reference_y_px: float
    u_px: float
    v_px: float
    zncc: float
    edge_x: int = 0
    edge_y: int = 0

    def __post_init__(self) -> None:
        # Validate point indices, boundary direction, and numeric values.
        EdgePointKey(
            int(self.subset_size), int(self.frame_index),
            int(self.grid_row), int(self.grid_col),
        )
        if int(self.edge_x) not in (-1, 0, 1) or int(self.edge_y) not in (-1, 0, 1):
            raise ValueError("edge direction components must be -1, 0, or 1")
        if int(self.edge_x) == 0 and int(self.edge_y) == 0:
            raise ValueError("an edge hit must identify at least one edge")
        values = (
            self.reference_x_px, self.reference_y_px,
            self.u_px, self.v_px, self.zncc,
        )
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("edge-hit numeric evidence must be finite")
        if not -1.0 <= float(self.zncc) <= 1.0:
            raise ValueError("zncc must be within [-1, 1]")

    @property
    def key(self) -> EdgePointKey:
        return EdgePointKey(
            int(self.subset_size), int(self.frame_index),
            int(self.grid_row), int(self.grid_col),
        )

    @property
    def direction(self) -> Tuple[int, int]:
        return int(self.edge_x), int(self.edge_y)


@dataclass(frozen=True)
class EdgeEvidenceConfig:
    """Thresholds and recheck limits for this search-boundary rule.

    Spatial connectivity uses three points and temporal connectivity uses
    two consecutive frames.  These counts define this implementation's rule.
    The caller enforces ``max_verification_seconds``; this module plans the
    point-count limits and interprets incomplete rechecks. Spatial radius is
    capped at one grid cell; larger configured values do not expand connectivity.

    ``candidate_subset_sizes`` lists the evaluated subset sizes in ascending
    order.  When supplied, a size's immediate neighbours are the previous and
    next entries of that list, whatever their spacing.  When empty, the
    neighbours are the sizes ``subset_step`` below and above.
    """

    min_spatial_cluster_points: int = 3
    min_temporal_frames: int = 2
    spatial_grid_radius: int = 1
    temporal_grid_radius: int = 1
    # Zero disables temporal linking; one links consecutive recording frames.
    # Larger gaps are unsupported by this rule.
    max_temporal_frame_gap: int = 1
    min_zncc: float = 0.60
    min_peak_gap: float = 0.04
    max_backward_closure_px: float = 1.0
    max_adjacent_difference_px: float = 0.50
    subset_step: int = 2
    current_edge_margin_px: float = 1.0
    max_verification_anchors_total: int = 64
    max_verification_anchors_per_candidate: int = 8
    max_verification_seconds: float = 30.0
    peak_gap_consistency_tolerance: float = 1.0e-6
    candidate_subset_sizes: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        candidate_sizes = tuple(
            int(value) for value in self.candidate_subset_sizes)
        if any(value <= 0 for value in candidate_sizes) or any(
            later <= earlier
            for earlier, later in zip(candidate_sizes, candidate_sizes[1:])
        ):
            raise ValueError(
                "candidate_subset_sizes must be positive and strictly "
                "increasing")
        integer_positive = (
            "min_spatial_cluster_points", "min_temporal_frames",
            "subset_step", "max_verification_anchors_total",
            "max_verification_anchors_per_candidate",
        )
        for name in integer_positive:
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if int(self.min_spatial_cluster_points) != 3:
            raise ValueError(
                "min_spatial_cluster_points must be 3 for this check")
        if int(self.min_temporal_frames) != 2:
            raise ValueError(
                "min_temporal_frames must be 2 for this check")
        for name in (
            "spatial_grid_radius", "temporal_grid_radius",
            "max_temporal_frame_gap",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be non-negative")
        if int(self.max_temporal_frame_gap) > 1:
            raise ValueError(
                "max_temporal_frame_gap cannot exceed one recording frame")
        for name in ("min_zncc", "min_peak_gap"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")
        for name in (
            "max_backward_closure_px", "max_adjacent_difference_px",
            "current_edge_margin_px", "max_verification_seconds",
            "peak_gap_consistency_tolerance",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class EdgeCluster:
    """One connected group sharing one signed search-boundary axis.

    Exactly one of ``edge_x`` and ``edge_y`` is non-zero.  A corner hit may
    consequently belong to two clusters, but its physical point key remains
    unique for local verification and budget accounting.
    """

    cluster_id: str
    subset_size: int
    edge_x: int
    edge_y: int
    hits: Tuple[EdgeHit, ...]
    maximum_same_frame_component: int
    distinct_frame_count: int
    coherent: bool

    def __post_init__(self) -> None:
        if not self.hits:
            raise ValueError("an edge cluster cannot be empty")
        if (
            int(self.edge_x) not in (-1, 0, 1)
            or int(self.edge_y) not in (-1, 0, 1)
            or (int(self.edge_x) == 0) == (int(self.edge_y) == 0)
        ):
            raise ValueError(
                "an edge cluster must identify exactly one signed axis")
        if tuple(sorted(self.hits, key=_hit_sort_key)) != tuple(self.hits):
            raise ValueError("cluster hits must use deterministic ordering")
        for hit in self.hits:
            if int(hit.subset_size) != int(self.subset_size):
                raise ValueError("cluster contains a different subset size")
            if (
                int(self.edge_x) != 0
                and int(hit.edge_x) != int(self.edge_x)
            ) or (
                int(self.edge_y) != 0
                and int(hit.edge_y) != int(self.edge_y)
            ):
                raise ValueError(
                    "cluster hit does not share the signed boundary axis")


@dataclass(frozen=True)
class EdgeWitnessBundle:
    """One minimal spatial or temporal witness retained for audit."""

    kind: EdgeWitnessKind
    point_keys: Tuple[EdgePointKey, ...]

    def __post_init__(self) -> None:
        kind = EdgeWitnessKind(self.kind)
        keys = tuple(self.point_keys)
        required = 3 if kind is EdgeWitnessKind.SPATIAL_CONNECTED else 2
        if len(keys) != required or len(set(keys)) != required:
            raise ValueError("witness bundle has an invalid point-key count")
        if keys != tuple(sorted(keys)):
            raise ValueError("witness point keys must use deterministic ordering")


@dataclass(frozen=True)
class ClusterVerificationPlan:
    """Required local rechecks for one coherent cluster."""

    cluster_id: str
    subset_size: int
    anchors: Tuple[EdgeHit, ...]
    deferred_by_count_cap: bool = False
    # Generated plans use one-based round indices; zero means unspecified.
    round_index: int = 0
    witness_bundles: Tuple[EdgeWitnessBundle, ...] = ()
    cluster_hit_count: int = 0

    def __post_init__(self) -> None:
        if int(self.round_index) < 0:
            raise ValueError("round_index must be non-negative")
        if int(self.cluster_hit_count) < 0:
            raise ValueError("cluster_hit_count must be non-negative")


@dataclass(frozen=True)
class EdgeVerificationPlan:
    """Deterministic, count-bounded local recheck plan."""

    clusters: Tuple[ClusterVerificationPlan, ...]
    scheduled_anchor_count: int
    deferred_cluster_ids: Tuple[str, ...]
    count_cap_reached: bool
    round_count: int = 0
    deferred_round_indices: Tuple[int, ...] = ()

    @property
    def scheduled_anchors(self) -> Tuple[EdgeHit, ...]:
        # A corner point can support both its signed x-axis cluster and its
        # signed y-axis cluster.  Execute the physical local match only on its
        # first occurrence; both cluster summaries reuse the keyed record.
        output = []
        seen: set[EdgePointKey] = set()
        for cluster in self.clusters:
            if bool(cluster.deferred_by_count_cap):
                continue
            for anchor in cluster.anchors:
                if anchor.key in seen:
                    continue
                seen.add(anchor.key)
                output.append(anchor)
        return tuple(output)

    @property
    def scheduled_round_indices(self) -> Tuple[int, ...]:
        """Return scheduled round identifiers in execution order."""

        return tuple(dict.fromkeys(
            int(cluster.round_index)
            for cluster in self.clusters
            if not bool(cluster.deferred_by_count_cap)
        ))


@dataclass(frozen=True)
class AdjacentSubsetVerification:
    """Wider-window match at one immediate neighbouring subset size."""

    subset_size: int
    completed: bool
    best_zncc: Optional[float] = None
    second_zncc: Optional[float] = None
    peak_gap: Optional[float] = None
    u_px: Optional[float] = None
    v_px: Optional[float] = None
    peak_on_expanded_edge: bool = False
    backward_closure_px: Optional[float] = None
    failure_reason: str = ""

    def __post_init__(self) -> None:
        if int(self.subset_size) <= 0:
            raise ValueError("adjacent subset_size must be positive")


@dataclass(frozen=True)
class EdgeVerificationRecord:
    """Recorded result of one wider-window local recheck.

    ``peak_gap`` is ``best_zncc - second_zncc``; the caller obtains the second
    peak outside the best peak's neighbourhood.  ``backward_closure_px`` is
    the return-match distance from the reference point.  Search ranges are
    half-widths in pixels.  Optional numeric values are None when unavailable.
    """

    key: EdgePointKey
    current_search_range_px: int
    expanded_search_range_px: int
    completed: bool
    input_valid: bool
    best_zncc: Optional[float] = None
    second_zncc: Optional[float] = None
    peak_gap: Optional[float] = None
    u_px: Optional[float] = None
    v_px: Optional[float] = None
    peak_on_expanded_edge: bool = False
    backward_closure_px: Optional[float] = None
    adjacent: Tuple[AdjacentSubsetVerification, ...] = ()
    failure_reason: str = ""

    def __post_init__(self) -> None:
        if int(self.current_search_range_px) <= 0:
            raise ValueError("current search range must be positive")
        if int(self.expanded_search_range_px) <= int(self.current_search_range_px):
            raise ValueError("expanded search range must exceed current range")
        adjacent_sizes = tuple(int(item.subset_size) for item in self.adjacent)
        if len(set(adjacent_sizes)) != len(adjacent_sizes):
            raise ValueError("adjacent subset records must be unique")
        if adjacent_sizes != tuple(sorted(adjacent_sizes)):
            raise ValueError("adjacent subset records must be sorted")


@dataclass(frozen=True)
class ClusterVerificationSummary:
    """Aggregated state of one coherent cluster's required rechecks."""

    cluster_id: str
    subset_size: int
    required_anchor_keys: Tuple[EdgePointKey, ...]
    confirmed_anchor_keys: Tuple[EdgePointKey, ...]
    failed_anchor_keys: Tuple[EdgePointKey, ...]
    unverified_anchor_keys: Tuple[EdgePointKey, ...]
    confirmed_shortage: bool
    unverified_fail_safe: bool
    reason: str
    round_index: int = 0
    witness_bundles: Tuple[EdgeWitnessBundle, ...] = ()
    confirmed_witnesses: Tuple[EdgeWitnessBundle, ...] = ()
    unverified_witnesses: Tuple[EdgeWitnessBundle, ...] = ()


@dataclass(frozen=True)
class CandidateEdgeEvidence:
    """Boundary evidence for one subset size before selecting an action.

    ``edge_hit_fraction`` divides the unique boundary-hit count by the
    caller's evaluated-point count.  It is zero when that count is omitted
    or zero, so it is not a measured fraction in those cases.
    """

    subset_size: int
    evaluated_point_count: int
    edge_hit_count: int
    edge_hit_fraction: float
    isolated_cluster_count: int
    coherent_cluster_count: int
    confirmed_cluster_ids: Tuple[str, ...]
    rejected_cluster_ids: Tuple[str, ...]
    unverified_cluster_ids: Tuple[str, ...]
    confirmation_summaries: Tuple[ClusterVerificationSummary, ...]
    verification_count_cap_reached: bool
    verification_time_cap_reached: bool
    incomplete_round_indices: Tuple[int, ...] = ()

    @property
    def has_confirmed_shortage(self) -> bool:
        return bool(self.confirmed_cluster_ids)

    @property
    def has_unverified_coherent_evidence(self) -> bool:
        return bool(self.unverified_cluster_ids)


@dataclass(frozen=True)
class CandidateEdgeDecision:
    """One candidate's three-state decision for one of the two allowed sweeps."""

    subset_size: int
    state: CandidateEdgeState
    reason: str
    confirmed_cluster_ids: Tuple[str, ...]
    unverified_cluster_ids: Tuple[str, ...]
    sweep_index: int
    third_sweep_allowed: bool = False


@dataclass(frozen=True)
class EdgeAssessment:
    """Complete output of the convenience assessment function."""

    clusters: Tuple[EdgeCluster, ...]
    verification_plan: EdgeVerificationPlan
    candidate_evidence: Tuple[CandidateEdgeEvidence, ...]
    decisions: Tuple[CandidateEdgeDecision, ...]


def _hit_sort_key(hit: EdgeHit) -> tuple:
    return (
        int(hit.subset_size), int(hit.frame_index),
        int(hit.grid_row), int(hit.grid_col),
        int(hit.edge_x), int(hit.edge_y),
        float(hit.reference_x_px), float(hit.reference_y_px),
        float(hit.u_px), float(hit.v_px), float(hit.zncc),
    )


def _normalise_hits(hits: Iterable[EdgeHit]) -> Tuple[EdgeHit, ...]:
    ordered = tuple(sorted(tuple(hits), key=_hit_sort_key))
    by_key: dict[EdgePointKey, EdgeHit] = {}
    for hit in ordered:
        previous = by_key.get(hit.key)
        if previous is not None and previous != hit:
            raise ValueError(f"conflicting edge-hit evidence for {hit.key}")
        by_key[hit.key] = hit
    return tuple(sorted(by_key.values(), key=_hit_sort_key))


def _signed_axis_memberships(hit: EdgeHit) -> Tuple[Tuple[int, int], ...]:
    """Return every signed boundary axis reached by one physical point."""

    output = []
    if int(hit.edge_x) != 0:
        output.append((int(hit.edge_x), 0))
    if int(hit.edge_y) != 0:
        output.append((0, int(hit.edge_y)))
    return tuple(output)


def _connected_components(
    hits: Sequence[EdgeHit],
    cfg: EdgeEvidenceConfig,
) -> Tuple[Tuple[EdgeHit, ...], ...]:
    # Coordinate lookups avoid comparing every pair of grid points.  At the
    # default radii, each point has up to 8 same-frame and 18 adjacent-frame
    # lookup positions.
    ordered = tuple(hits)
    indexed = {
        (int(hit.frame_index), int(hit.grid_row), int(hit.grid_col)): index
        for index, hit in enumerate(ordered)
    }
    if len(indexed) != len(ordered):
        raise ValueError("connected-component input has duplicate grid keys")
    remaining = set(range(len(ordered)))
    components = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        stack = [seed]
        members = []
        while stack:
            index = stack.pop()
            members.append(index)
            hit = ordered[index]
            keys = []
            spatial_radius = min(1, int(cfg.spatial_grid_radius))
            if spatial_radius > 0:
                keys.extend(
                    (
                        int(hit.frame_index),
                        int(hit.grid_row) + row_delta,
                        int(hit.grid_col) + col_delta,
                    )
                    for row_delta in range(-spatial_radius, spatial_radius + 1)
                    for col_delta in range(-spatial_radius, spatial_radius + 1)
                    if row_delta or col_delta
                )
            if int(cfg.max_temporal_frame_gap) >= 1:
                temporal_radius = int(cfg.temporal_grid_radius)
                keys.extend(
                    (
                        int(hit.frame_index) + frame_delta,
                        int(hit.grid_row) + row_delta,
                        int(hit.grid_col) + col_delta,
                    )
                    for frame_delta in (-1, 1)
                    for row_delta in range(-temporal_radius, temporal_radius + 1)
                    for col_delta in range(-temporal_radius, temporal_radius + 1)
                )
            neighbours = tuple(sorted({
                candidate
                for key in keys
                for candidate in (indexed.get(key),)
                if candidate is not None and candidate in remaining
            }))
            for candidate in neighbours:
                remaining.remove(candidate)
                stack.append(candidate)
        components.append(tuple(
            sorted((ordered[index] for index in members), key=_hit_sort_key)))
    return tuple(components)


def _maximum_same_frame_component(
    hits: Sequence[EdgeHit],
    cfg: EdgeEvidenceConfig,
) -> int:
    maximum = 0
    frames = sorted({int(hit.frame_index) for hit in hits})
    for frame_index in frames:
        frame_hits = tuple(
            hit for hit in hits if int(hit.frame_index) == frame_index)
        # Reuse the graph helper with temporal edges disabled by the identical
        # frame index.  All hits already share candidate and direction.
        for component in _connected_components(frame_hits, cfg):
            maximum = max(maximum, len(component))
    return int(maximum)


def _temporal_witness_pairs(
    hits: Sequence[EdgeHit],
    cfg: EdgeEvidenceConfig,
) -> Tuple[Tuple[EdgeHit, EdgeHit], ...]:
    """Return deterministic local pairs on consecutive recording images."""

    if int(cfg.max_temporal_frame_gap) < 1:
        return ()
    ordered = tuple(sorted(hits, key=_hit_sort_key))
    indexed = {
        (int(hit.frame_index), int(hit.grid_row), int(hit.grid_col)): hit
        for hit in ordered
    }
    pairs = []
    radius = int(cfg.temporal_grid_radius)
    for first in ordered:
        for row_delta in range(-radius, radius + 1):
            for col_delta in range(-radius, radius + 1):
                second = indexed.get((
                    int(first.frame_index) + 1,
                    int(first.grid_row) + row_delta,
                    int(first.grid_col) + col_delta,
                ))
                if second is not None:
                    pairs.append((first, second))
    return tuple(pairs)


def cluster_edge_hits(
    hits: Iterable[EdgeHit],
    config: Optional[EdgeEvidenceConfig] = None,
) -> Tuple[EdgeCluster, ...]:
    """Group hits by signed axis, adjacency, and frame persistence.

    A group is coherent when it contains either at least three spatially
    connected points in one frame or the same local region/direction in at
    least two consecutive recording frames.  A corner hit participates in
    both of its signed-axis groups, while a pure x hit and a pure y hit never
    become one witness merely because a corner lies between them.  Three
    disconnected hits therefore remain isolated missing points regardless of
    their aggregate rate.
    """

    cfg = config or EdgeEvidenceConfig()
    ordered = _normalise_hits(hits)
    groups: dict[Tuple[int, int, int], list[EdgeHit]] = {}
    for hit in ordered:
        for edge_x, edge_y in _signed_axis_memberships(hit):
            groups.setdefault(
                (int(hit.subset_size), int(edge_x), int(edge_y)),
                [],
            ).append(hit)

    clusters = []
    for group_key in sorted(groups):
        subset_size, edge_x, edge_y = group_key
        components = _connected_components(tuple(groups[group_key]), cfg)
        for component in components:
            first = component[0]
            same_frame = _maximum_same_frame_component(component, cfg)
            distinct_frames = len({int(hit.frame_index) for hit in component})
            temporal_pairs = _temporal_witness_pairs(component, cfg)
            coherent = bool(
                same_frame >= int(cfg.min_spatial_cluster_points)
                or (
                    distinct_frames >= int(cfg.min_temporal_frames)
                    and bool(temporal_pairs)
                )
            )
            cluster_id = (
                f"s{subset_size}:d{edge_x:+d},{edge_y:+d}:"
                f"f{int(first.frame_index)}:r{int(first.grid_row)}:"
                f"c{int(first.grid_col)}:n{len(component)}"
            )
            clusters.append(EdgeCluster(
                cluster_id=cluster_id,
                subset_size=int(subset_size),
                edge_x=int(edge_x),
                edge_y=int(edge_y),
                hits=tuple(component),
                maximum_same_frame_component=int(same_frame),
                distinct_frame_count=int(distinct_frames),
                coherent=bool(coherent),
            ))
    return tuple(sorted(clusters, key=lambda item: item.cluster_id))


def _representative_spatial_witness(
    hits: Sequence[EdgeHit],
    cfg: EdgeEvidenceConfig,
) -> Tuple[EdgeHit, ...]:
    """Return the first connected triple in sorted frame and grid order."""

    if int(cfg.spatial_grid_radius) < 1:
        return ()
    by_frame: dict[int, dict[Tuple[int, int], EdgeHit]] = {}
    for hit in sorted(hits, key=_hit_sort_key):
        by_frame.setdefault(int(hit.frame_index), {})[
            (int(hit.grid_row), int(hit.grid_col))] = hit
    for frame_index in sorted(by_frame):
        indexed = by_frame[frame_index]
        for cell in sorted(indexed):
            root = indexed[cell]
            neighbours = tuple(
                indexed[(cell[0] + row_delta, cell[1] + col_delta)]
                for row_delta in (-1, 0, 1)
                for col_delta in (-1, 0, 1)
                if (row_delta or col_delta)
                and (cell[0] + row_delta, cell[1] + col_delta) in indexed
            )
            if len(neighbours) >= 2:
                return tuple(sorted((root, neighbours[0], neighbours[1]),
                                    key=_hit_sort_key))
    return ()


def _representative_temporal_witness(
    hits: Sequence[EdgeHit],
    cfg: EdgeEvidenceConfig,
) -> Tuple[EdgeHit, ...]:
    """Return the first consecutive-frame pair within the configured radius."""

    if int(cfg.max_temporal_frame_gap) < 1:
        return ()
    indexed = {
        (int(hit.frame_index), int(hit.grid_row), int(hit.grid_col)): hit
        for hit in sorted(hits, key=_hit_sort_key)
    }
    for frame, row, col in sorted(indexed):
        for row_delta in range(
                -int(cfg.temporal_grid_radius),
                int(cfg.temporal_grid_radius) + 1):
            for col_delta in range(
                    -int(cfg.temporal_grid_radius),
                    int(cfg.temporal_grid_radius) + 1):
                other = indexed.get(
                    (frame + 1, row + row_delta, col + col_delta))
                if other is not None:
                    return tuple(sorted(
                        (indexed[(frame, row, col)], other),
                        key=_hit_sort_key))
    return ()


def _cluster_witness_bundles(
    cluster: EdgeCluster,
    cfg: EdgeEvidenceConfig,
) -> Tuple[EdgeWitnessBundle, ...]:
    """Return at most one spatial triple and one consecutive-frame pair."""

    output = []
    spatial = _representative_spatial_witness(cluster.hits, cfg)
    if spatial:
        output.append(EdgeWitnessBundle(
            kind=EdgeWitnessKind.SPATIAL_CONNECTED,
            point_keys=tuple(sorted(hit.key for hit in spatial)),
        ))
    temporal = _representative_temporal_witness(cluster.hits, cfg)
    if temporal:
        output.append(EdgeWitnessBundle(
            kind=EdgeWitnessKind.TEMPORAL_CONSECUTIVE,
            point_keys=tuple(sorted(hit.key for hit in temporal)),
        ))
    return tuple(output)


def _required_cluster_anchors(
    cluster: EdgeCluster,
    cfg: EdgeEvidenceConfig,
) -> Tuple[EdgeHit, ...]:
    if not bool(cluster.coherent):
        return ()
    # Every hit is checked only when the entire cluster fits the hard
    # per-candidate cap.  Larger clusters retain a bounded representative for
    # audit and are atomically deferred as unverified by the planner.
    if len(cluster.hits) <= int(cfg.max_verification_anchors_per_candidate):
        return tuple(cluster.hits)
    witnesses = _cluster_witness_bundles(cluster, cfg)
    representative_keys = {
        key for witness in witnesses for key in witness.point_keys
    }
    by_key = {hit.key: hit for hit in cluster.hits}
    return tuple(by_key[key] for key in sorted(representative_keys))


def _cluster_priority(cluster: EdgeCluster) -> tuple:
    return (
        -int(cluster.distinct_frame_count),
        -int(cluster.maximum_same_frame_component),
        -len(cluster.hits),
        str(cluster.cluster_id),
    )


def plan_edge_verification(
    clusters: Sequence[EdgeCluster],
    config: Optional[EdgeEvidenceConfig] = None,
) -> EdgeVerificationPlan:
    """Plan local rechecks in rounds that are scheduled or deferred together.

    One whole cluster bundle per remaining candidate forms a round.  A round
    runs only if every bundle fits both the remaining total budget and each
    candidate's budget.  Once a round cannot fit, that complete round and all
    later rounds are deferred and treated as unverified.
    """

    cfg = config or EdgeEvidenceConfig()
    coherent = tuple(sorted(
        (cluster for cluster in clusters if bool(cluster.coherent)),
        key=lambda item: (int(item.subset_size), _cluster_priority(item)),
    ))
    queues: dict[int, list[EdgeCluster]] = {}
    for cluster in coherent:
        queues.setdefault(int(cluster.subset_size), []).append(cluster)
    for subset_size in queues:
        queues[subset_size].sort(key=_cluster_priority)

    # Plan clusters and scheduled anchors retain round order for execution.
    rounds: list[Tuple[EdgeCluster, ...]] = []
    while any(queues.values()):
        current_round = []
        for subset_size in sorted(queues):
            if not queues[subset_size]:
                continue
            current_round.append(queues[subset_size].pop(0))
        if current_round:
            rounds.append(tuple(current_round))

    used_keys: set[EdgePointKey] = set()
    used_by_candidate: dict[int, set[EdgePointKey]] = {
        subset_size: set() for subset_size in queues
    }
    planned: list[ClusterVerificationPlan] = []
    deferred_round_indices: list[int] = []
    scheduling_stopped = False
    for round_index, clusters_in_round in enumerate(rounds, start=1):
        bundles = tuple(
            (
                cluster,
                _required_cluster_anchors(cluster, cfg),
                _cluster_witness_bundles(cluster, cfg),
            )
            for cluster in clusters_in_round
        )
        round_keys_by_candidate: dict[int, set[EdgePointKey]] = {}
        round_keys: set[EdgePointKey] = set()
        for cluster, anchors, _witnesses in bundles:
            keys = {anchor.key for anchor in anchors}
            round_keys.update(keys)
            round_keys_by_candidate.setdefault(
                int(cluster.subset_size), set()).update(keys)
        candidate_caps_fit = all(
            bool(anchors)
            and len(cluster.hits)
            <= int(cfg.max_verification_anchors_per_candidate)
            and bool(witnesses)
            for cluster, anchors, witnesses in bundles
        ) and all(
            len(used_by_candidate[subset_size] | keys)
            <= int(cfg.max_verification_anchors_per_candidate)
            for subset_size, keys in round_keys_by_candidate.items()
        )
        total_cap_fits = bool(
            len(used_keys | round_keys)
            <= int(cfg.max_verification_anchors_total))
        schedule_round = bool(
            not scheduling_stopped
            and candidate_caps_fit
            and total_cap_fits
        )
        if not schedule_round:
            # Defer this whole round and all later rounds when any limit fails.
            scheduling_stopped = True
            deferred_round_indices.append(int(round_index))
        else:
            used_keys.update(round_keys)
            for subset_size, keys in round_keys_by_candidate.items():
                used_by_candidate[subset_size].update(keys)
        for cluster, anchors, witnesses in bundles:
            planned.append(ClusterVerificationPlan(
                cluster_id=str(cluster.cluster_id),
                subset_size=int(cluster.subset_size),
                anchors=tuple(anchors),
                deferred_by_count_cap=bool(not schedule_round),
                round_index=int(round_index),
                witness_bundles=tuple(witnesses),
                cluster_hit_count=len(cluster.hits),
            ))
    deferred_ids = tuple(
        item.cluster_id for item in planned if item.deferred_by_count_cap)
    return EdgeVerificationPlan(
        clusters=tuple(planned),
        scheduled_anchor_count=len(used_keys),
        deferred_cluster_ids=tuple(deferred_ids),
        count_cap_reached=bool(deferred_ids),
        round_count=len(rounds),
        deferred_round_indices=tuple(deferred_round_indices),
    )


def _finite_optional(value: Optional[float]) -> bool:
    return value is not None and math.isfinite(float(value))


def _quality_match(
    *,
    completed: bool,
    best_zncc: Optional[float],
    second_zncc: Optional[float],
    peak_gap: Optional[float],
    peak_on_expanded_edge: bool,
    backward_closure_px: Optional[float],
    cfg: EdgeEvidenceConfig,
) -> bool:
    if not bool(completed) or bool(peak_on_expanded_edge):
        return False
    if not all(_finite_optional(value) for value in (
        best_zncc, second_zncc, peak_gap, backward_closure_px,
    )):
        return False
    best = float(best_zncc)
    second = float(second_zncc)
    gap = float(peak_gap)
    closure = float(backward_closure_px)
    if not math.isclose(
        best - second, gap, rel_tol=0.0,
        abs_tol=float(cfg.peak_gap_consistency_tolerance),
    ):
        return False
    return bool(
        best >= float(cfg.min_zncc)
        and gap >= float(cfg.min_peak_gap)
        and 0.0 <= closure <= float(cfg.max_backward_closure_px)
    )


_VERIFICATION_CONFIRMED = "confirmed"
_VERIFICATION_REJECTED = "rejected"
_VERIFICATION_UNVERIFIED = "unverified"
_MECHANICAL_FAILURE_REASONS = frozenset({
    "cancelled",
    "confirmation_unavailable",
    "count_cap_exceeded",
    "frame_load_failed",
    "image_unavailable",
    "incomplete_search_window",
    "input_invalid",
    "low_texture",
    "nonfinite_response",
    "opencv_error",
    "time_cap_exceeded",
})


def _mechanically_unverified_reason(reason: str) -> bool:
    return str(reason).strip().lower() in _MECHANICAL_FAILURE_REASONS


def immediate_neighbour_subset_sizes(
    subset_size: int,
    config: Optional[EdgeEvidenceConfig] = None,
) -> Tuple[int, ...]:
    """Return the subset sizes compared with ``subset_size`` in a recheck.

    The result is ascending and may include sizes that were not evaluated
    when ``candidate_subset_sizes`` is empty.  A size missing from a supplied
    candidate list has no neighbours.
    """

    cfg = config or EdgeEvidenceConfig()
    subset = int(subset_size)
    candidates = tuple(int(value) for value in cfg.candidate_subset_sizes)
    if not candidates:
        return (subset - int(cfg.subset_step), subset + int(cfg.subset_step))
    if subset not in candidates:
        return ()
    position = candidates.index(subset)
    return tuple(
        candidates[index] for index in (position - 1, position + 1)
        if 0 <= index < len(candidates)
    )


def _verification_outcome(
    hit: EdgeHit,
    record: EdgeVerificationRecord,
    cfg: EdgeEvidenceConfig,
    *,
    signed_axis: Optional[Tuple[int, int]] = None,
) -> str:
    """Classify a recheck as passing, failing, or unavailable for this rule.

    A peak on the expanded boundary may still have a higher peak outside that
    window.  Such records, invalid inputs, and incomplete searches are
    unverified; they are not treated as rechecks that reject a shortage.
    """

    if hit.key != record.key:
        return _VERIFICATION_UNVERIFIED
    if (
        not bool(record.completed)
        or not bool(record.input_valid)
        or bool(record.peak_on_expanded_edge)
        or _mechanically_unverified_reason(record.failure_reason)
    ):
        return _VERIFICATION_UNVERIFIED
    if not all(_finite_optional(value) for value in (
        record.best_zncc,
        record.second_zncc,
        record.peak_gap,
        record.backward_closure_px,
        record.u_px,
        record.v_px,
    )):
        return _VERIFICATION_UNVERIFIED
    if float(hit.zncc) < float(cfg.min_zncc):
        return _VERIFICATION_REJECTED
    if not _quality_match(
        completed=record.completed,
        best_zncc=record.best_zncc,
        second_zncc=record.second_zncc,
        peak_gap=record.peak_gap,
        peak_on_expanded_edge=record.peak_on_expanded_edge,
        backward_closure_px=record.backward_closure_px,
        cfg=cfg,
    ):
        return _VERIFICATION_REJECTED

    u_px = float(record.u_px)
    v_px = float(record.v_px)
    current_limit = max(
        0.0,
        float(record.current_search_range_px)
        - float(cfg.current_edge_margin_px),
    )
    if signed_axis is None:
        edge_x, edge_y = hit.direction
    else:
        edge_x, edge_y = int(signed_axis[0]), int(signed_axis[1])
        if (
            edge_x not in (-1, 0, 1)
            or edge_y not in (-1, 0, 1)
            or (edge_x == 0) == (edge_y == 0)
            or (edge_x != 0 and int(hit.edge_x) != edge_x)
            or (edge_y != 0 and int(hit.edge_y) != edge_y)
        ):
            return _VERIFICATION_UNVERIFIED
    outside_in_recorded_direction = bool(
        (edge_x != 0 and edge_x * u_px >= current_limit)
        or (edge_y != 0 and edge_y * v_px >= current_limit)
    )
    if not outside_in_recorded_direction:
        return _VERIFICATION_REJECTED

    immediate_sizes = immediate_neighbour_subset_sizes(hit.subset_size, cfg)
    immediate = tuple(
        adjacent for adjacent in record.adjacent
        if int(adjacent.subset_size) in immediate_sizes
    )
    if not immediate:
        return _VERIFICATION_REJECTED

    adjacent_unverified = False
    for adjacent in immediate:
        if (
            not bool(adjacent.completed)
            or bool(adjacent.peak_on_expanded_edge)
            or _mechanically_unverified_reason(adjacent.failure_reason)
            or not all(_finite_optional(value) for value in (
                adjacent.best_zncc,
                adjacent.second_zncc,
                adjacent.peak_gap,
                adjacent.backward_closure_px,
                adjacent.u_px,
                adjacent.v_px,
            ))
        ):
            adjacent_unverified = True
            continue
        if not _quality_match(
            completed=adjacent.completed,
            best_zncc=adjacent.best_zncc,
            second_zncc=adjacent.second_zncc,
            peak_gap=adjacent.peak_gap,
            peak_on_expanded_edge=adjacent.peak_on_expanded_edge,
            backward_closure_px=adjacent.backward_closure_px,
            cfg=cfg,
        ):
            continue
        difference = math.hypot(
            u_px - float(adjacent.u_px),
            v_px - float(adjacent.v_px),
        )
        if difference <= float(cfg.max_adjacent_difference_px):
            return _VERIFICATION_CONFIRMED
    return (
        _VERIFICATION_UNVERIFIED
        if adjacent_unverified else _VERIFICATION_REJECTED
    )


def _normalise_records(
    records: Iterable[EdgeVerificationRecord],
) -> Mapping[EdgePointKey, EdgeVerificationRecord]:
    by_key: dict[EdgePointKey, EdgeVerificationRecord] = {}
    for record in sorted(tuple(records), key=lambda item: item.key):
        previous = by_key.get(record.key)
        if previous is not None and previous != record:
            raise ValueError(f"conflicting verification records for {record.key}")
        by_key[record.key] = record
    return by_key


def _witness_state_from_outcomes(
    cluster: EdgeCluster,
    outcomes: Mapping[EdgePointKey, EdgeVerificationOutcome],
    cfg: EdgeEvidenceConfig,
) -> Tuple[
    EdgeVerificationOutcome,
    Tuple[EdgeWitnessBundle, ...],
    Tuple[EdgeWitnessBundle, ...],
]:
    """Accept a cluster if either a spatial or temporal witness is confirmed.

    A witness made entirely of confirmed points confirms the cluster.  If no
    such witness exists but a witness survives after adding unverified points,
    the cluster remains unverified.  Otherwise every possible witness contains
    at least one rejected point and the cluster is rejected.
    """

    def available(*accepted: EdgeVerificationOutcome) -> Tuple[EdgeHit, ...]:
        allowed = set(accepted)
        return tuple(
            hit for hit in cluster.hits if outcomes.get(
                hit.key, EdgeVerificationOutcome.UNVERIFIED) in allowed)

    def representatives(hits: Sequence[EdgeHit]) -> Tuple[EdgeWitnessBundle, ...]:
        output = []
        spatial = _representative_spatial_witness(hits, cfg)
        if spatial:
            output.append(EdgeWitnessBundle(
                kind=EdgeWitnessKind.SPATIAL_CONNECTED,
                point_keys=tuple(sorted(hit.key for hit in spatial)),
            ))
        temporal = _representative_temporal_witness(hits, cfg)
        if temporal:
            output.append(EdgeWitnessBundle(
                kind=EdgeWitnessKind.TEMPORAL_CONSECUTIVE,
                point_keys=tuple(sorted(hit.key for hit in temporal)),
            ))
        return tuple(output)

    confirmed = representatives(available(EdgeVerificationOutcome.CONFIRMED))
    if confirmed:
        return EdgeVerificationOutcome.CONFIRMED, confirmed, ()
    unresolved = representatives(available(
        EdgeVerificationOutcome.CONFIRMED,
        EdgeVerificationOutcome.UNVERIFIED,
    ))
    if unresolved:
        return EdgeVerificationOutcome.UNVERIFIED, (), unresolved
    return EdgeVerificationOutcome.REJECTED, (), ()


def aggregate_candidate_edge_evidence(
    hits: Iterable[EdgeHit],
    clusters: Sequence[EdgeCluster],
    plan: EdgeVerificationPlan,
    records: Iterable[EdgeVerificationRecord],
    *,
    candidate_point_counts: Optional[Mapping[int, int]] = None,
    candidate_subsets: Sequence[int] = (),
    verification_time_cap_reached: bool = False,
    incomplete_round_indices: Sequence[int] = (),
    config: Optional[EdgeEvidenceConfig] = None,
) -> Tuple[CandidateEdgeEvidence, ...]:
    """Aggregate raw hits and atomic-round rechecks without a pass decision.

    ``incomplete_round_indices`` identifies a round interrupted by the
    wall-clock cap.  Its completed prefix is deliberately ignored, and the
    interrupted round plus every later round remain unverified because later
    rounds cannot execute after the stop.
    """

    cfg = config or EdgeEvidenceConfig()
    ordered_hits = _normalise_hits(hits)
    hit_by_key = {hit.key: hit for hit in ordered_hits}
    record_by_key = _normalise_records(records)
    cluster_by_id = {cluster.cluster_id: cluster for cluster in clusters}
    if len(cluster_by_id) != len(tuple(clusters)):
        raise ValueError("cluster identifiers must be unique")
    expected_plan = plan_edge_verification(tuple(clusters), cfg)
    if plan != expected_plan:
        raise ValueError(
            "verification plan does not match the deterministic bounded plan")
    plan_ids = tuple(str(item.cluster_id) for item in plan.clusters)
    if len(set(plan_ids)) != len(plan_ids):
        raise ValueError("verification plan cluster identifiers must be unique")
    coherent_ids = {
        str(cluster.cluster_id) for cluster in clusters if bool(cluster.coherent)
    }
    if set(plan_ids) != coherent_ids:
        raise ValueError(
            "verification plan must cover every coherent cluster exactly once")
    for item in plan.clusters:
        cluster = cluster_by_id[str(item.cluster_id)]
        if int(item.subset_size) != int(cluster.subset_size):
            raise ValueError("verification plan subset does not match cluster")
    declared_incomplete_rounds = tuple(sorted({
        int(value) for value in incomplete_round_indices
    }))
    if any(value <= 0 for value in declared_incomplete_rounds):
        raise ValueError("incomplete round indices must be positive")
    known_rounds = tuple(sorted({
        int(item.round_index) for item in plan.clusters
        if int(item.round_index) > 0
    }))
    if any(value not in known_rounds for value in declared_incomplete_rounds):
        raise ValueError("incomplete round index is not present in the plan")
    if declared_incomplete_rounds and any(
        int(item.round_index) <= 0 for item in plan.clusters
    ):
        raise ValueError(
            "atomic time-cap handling requires round-indexed plan entries")
    affected_incomplete_rounds = (
        tuple(
            value for value in known_rounds
            if value >= min(declared_incomplete_rounds)
        )
        if declared_incomplete_rounds else ()
    )
    incomplete_round_set = set(affected_incomplete_rounds)

    summaries: list[ClusterVerificationSummary] = []
    for cluster_plan in sorted(plan.clusters, key=lambda item: item.cluster_id):
        cluster = cluster_by_id.get(cluster_plan.cluster_id)
        if cluster is None or not bool(cluster.coherent):
            raise ValueError("verification plan references a non-coherent cluster")
        required_keys = tuple(anchor.key for anchor in cluster_plan.anchors)
        confirmed_keys = []
        failed_keys = []
        unverified_keys = []
        round_is_incomplete = bool(
            int(cluster_plan.round_index) in incomplete_round_set)
        if bool(cluster_plan.deferred_by_count_cap) or round_is_incomplete:
            unverified_keys.extend(required_keys)
        else:
            for key in required_keys:
                hit = hit_by_key.get(key)
                record = record_by_key.get(key)
                if hit is None:
                    raise ValueError("verification anchor has no matching edge hit")
                if record is None:
                    unverified_keys.append(key)
                else:
                    outcome = _verification_outcome(
                        hit,
                        record,
                        cfg,
                        signed_axis=(
                            int(cluster.edge_x), int(cluster.edge_y)),
                    )
                    if outcome == _VERIFICATION_CONFIRMED:
                        confirmed_keys.append(key)
                    elif outcome == _VERIFICATION_UNVERIFIED:
                        unverified_keys.append(key)
                    else:
                        failed_keys.append(key)

        outcome_by_key = {
            key: EdgeVerificationOutcome.CONFIRMED for key in confirmed_keys
        }
        outcome_by_key.update({
            key: EdgeVerificationOutcome.REJECTED for key in failed_keys
        })
        outcome_by_key.update({
            key: EdgeVerificationOutcome.UNVERIFIED for key in unverified_keys
        })
        for hit in cluster.hits:
            outcome_by_key.setdefault(
                hit.key, EdgeVerificationOutcome.UNVERIFIED)
        witness_state, confirmed_witnesses, unverified_witnesses = (
            _witness_state_from_outcomes(cluster, outcome_by_key, cfg)
        )
        confirmed = bool(witness_state is EdgeVerificationOutcome.CONFIRMED)
        pending = bool(
            witness_state is EdgeVerificationOutcome.UNVERIFIED
            or (
                bool(verification_time_cap_reached)
                and bool(unverified_keys)
            )
        )
        if confirmed:
            reason = "confirmed_coherent_search_shortage"
        elif pending:
            reason = "unverified_coherent_evidence"
        else:
            reason = "local_recheck_did_not_confirm_shortage"
        summaries.append(ClusterVerificationSummary(
            cluster_id=str(cluster.cluster_id),
            subset_size=int(cluster.subset_size),
            required_anchor_keys=tuple(required_keys),
            confirmed_anchor_keys=tuple(sorted(confirmed_keys)),
            failed_anchor_keys=tuple(sorted(failed_keys)),
            unverified_anchor_keys=tuple(sorted(unverified_keys)),
            confirmed_shortage=bool(confirmed),
            unverified_fail_safe=bool(pending),
            reason=str(reason),
            round_index=int(cluster_plan.round_index),
            witness_bundles=tuple(cluster_plan.witness_bundles),
            confirmed_witnesses=tuple(confirmed_witnesses),
            unverified_witnesses=tuple(unverified_witnesses),
        ))

    point_counts = {
        int(key): int(value)
        for key, value in (candidate_point_counts or {}).items()
    }
    if any(key <= 0 or value < 0 for key, value in point_counts.items()):
        raise ValueError("candidate point counts must use positive subsets and non-negative counts")
    subsets = sorted(
        {int(value) for value in candidate_subsets}
        | {int(hit.subset_size) for hit in ordered_hits}
        | set(point_counts)
    )
    if any(value <= 0 for value in subsets):
        raise ValueError("candidate subsets must be positive")

    output = []
    for subset_size in subsets:
        subset_hits = tuple(
            hit for hit in ordered_hits if int(hit.subset_size) == subset_size)
        subset_clusters = tuple(
            cluster for cluster in clusters
            if int(cluster.subset_size) == subset_size)
        subset_summaries = tuple(
            summary for summary in summaries
            if int(summary.subset_size) == subset_size)
        confirmed_ids = tuple(
            summary.cluster_id for summary in subset_summaries
            if bool(summary.confirmed_shortage))
        unverified_ids = tuple(
            summary.cluster_id for summary in subset_summaries
            if bool(summary.unverified_fail_safe))
        rejected_ids = tuple(
            summary.cluster_id for summary in subset_summaries
            if not summary.confirmed_shortage and not summary.unverified_fail_safe)
        evaluated = int(point_counts.get(subset_size, 0))
        if evaluated and len(subset_hits) > evaluated:
            raise ValueError("edge hit count exceeds evaluated point count")
        fraction = (
            float(len(subset_hits) / evaluated) if evaluated > 0 else 0.0)
        count_cap = any(
            item.deferred_by_count_cap
            for item in plan.clusters
            if int(item.subset_size) == subset_size)
        candidate_incomplete_rounds = tuple(sorted({
            int(summary.round_index)
            for summary in subset_summaries
            if int(summary.round_index) in incomplete_round_set
        }))
        time_cap = bool(
            (verification_time_cap_reached or candidate_incomplete_rounds)
            and unverified_ids)
        output.append(CandidateEdgeEvidence(
            subset_size=int(subset_size),
            evaluated_point_count=int(evaluated),
            edge_hit_count=len(subset_hits),
            edge_hit_fraction=float(fraction),
            isolated_cluster_count=sum(
                not bool(cluster.coherent) for cluster in subset_clusters),
            coherent_cluster_count=sum(
                bool(cluster.coherent) for cluster in subset_clusters),
            confirmed_cluster_ids=tuple(sorted(confirmed_ids)),
            rejected_cluster_ids=tuple(sorted(rejected_ids)),
            unverified_cluster_ids=tuple(sorted(unverified_ids)),
            confirmation_summaries=tuple(sorted(
                subset_summaries, key=lambda item: item.cluster_id)),
            verification_count_cap_reached=bool(count_cap),
            verification_time_cap_reached=bool(time_cap),
            incomplete_round_indices=tuple(candidate_incomplete_rounds),
        ))
    return tuple(output)


def decide_candidate_edge_state(
    evidence: CandidateEdgeEvidence,
    *,
    sweep_index: int,
    expansion_available: bool,
) -> CandidateEdgeDecision:
    """Select missing points, search expansion, or exclusion for sweep 1 or 2."""

    if int(sweep_index) not in (1, 2):
        raise ValueError("edge-v2 supports exactly sweep 1 and sweep 2")
    unsafe = bool(
        evidence.has_confirmed_shortage
        or evidence.has_unverified_coherent_evidence)
    if unsafe and int(sweep_index) == 1 and bool(expansion_available):
        state = CandidateEdgeState.EXPAND_SEARCH
        reason = (
            "confirmed_coherent_search_shortage"
            if evidence.has_confirmed_shortage
            else "unverified_coherent_evidence"
        )
    elif unsafe:
        state = CandidateEdgeState.EXCLUDE_CANDIDATE
        reason = (
            ("confirmed_shortage_without_expansion"
             if int(sweep_index) == 1
             else "confirmed_shortage_after_final_allowed_sweep")
            if evidence.has_confirmed_shortage
            else ("unverified_coherent_evidence_without_expansion"
                  if int(sweep_index) == 1
                  else "unverified_coherent_evidence_after_final_allowed_sweep")
        )
    else:
        state = CandidateEdgeState.MISSING_ONLY
        reason = (
            "no_search_edge_evidence"
            if int(evidence.edge_hit_count) == 0
            else "isolated_or_recheck_rejected_edge_points"
        )
    return CandidateEdgeDecision(
        subset_size=int(evidence.subset_size),
        state=state,
        reason=str(reason),
        confirmed_cluster_ids=tuple(evidence.confirmed_cluster_ids),
        unverified_cluster_ids=tuple(evidence.unverified_cluster_ids),
        sweep_index=int(sweep_index),
        third_sweep_allowed=False,
    )


def assess_edge_candidates(
    hits: Iterable[EdgeHit],
    records: Iterable[EdgeVerificationRecord] = (),
    *,
    candidate_point_counts: Optional[Mapping[int, int]] = None,
    candidate_subsets: Sequence[int] = (),
    sweep_index: int = 1,
    expansion_available: bool = True,
    verification_time_cap_reached: bool = False,
    incomplete_round_indices: Sequence[int] = (),
    config: Optional[EdgeEvidenceConfig] = None,
    plan: Optional[EdgeVerificationPlan] = None,
    clusters: Optional[Sequence[EdgeCluster]] = None,
) -> EdgeAssessment:
    """Convenience wrapper for clustering, aggregation, and decision making."""

    cfg = config or EdgeEvidenceConfig()
    ordered_hits = _normalise_hits(hits)
    chosen_clusters = (
        tuple(clusters) if clusters is not None
        else cluster_edge_hits(ordered_hits, cfg)
    )
    chosen_plan = plan or plan_edge_verification(chosen_clusters, cfg)
    evidence = aggregate_candidate_edge_evidence(
        ordered_hits,
        chosen_clusters,
        chosen_plan,
        records,
        candidate_point_counts=candidate_point_counts,
        candidate_subsets=candidate_subsets,
        verification_time_cap_reached=verification_time_cap_reached,
        incomplete_round_indices=incomplete_round_indices,
        config=cfg,
    )
    decisions = tuple(
        decide_candidate_edge_state(
            item,
            sweep_index=int(sweep_index),
            expansion_available=bool(expansion_available),
        )
        for item in evidence
    )
    return EdgeAssessment(
        clusters=tuple(chosen_clusters),
        verification_plan=chosen_plan,
        candidate_evidence=tuple(evidence),
        decisions=tuple(decisions),
    )


__all__ = [
    "AdjacentSubsetVerification",
    "CandidateEdgeDecision",
    "CandidateEdgeEvidence",
    "CandidateEdgeState",
    "ClusterVerificationPlan",
    "ClusterVerificationSummary",
    "EdgeAssessment",
    "EdgeCluster",
    "EdgeEvidenceConfig",
    "EdgeHit",
    "EdgePointKey",
    "EdgeVerificationPlan",
    "EdgeVerificationRecord",
    "EdgeVerificationOutcome",
    "EdgeWitnessBundle",
    "EdgeWitnessKind",
    "aggregate_candidate_edge_evidence",
    "assess_edge_candidates",
    "cluster_edge_hits",
    "decide_candidate_edge_state",
    "immediate_neighbour_subset_sizes",
    "plan_edge_verification",
]
