"""Local, residual-checked reference inversion for moving muDIC meshes.

Only the sequential-reference adapter uses this module. The installed muDIC
module, its public fixed-reference path and its correlation solver are unchanged.
"""
from __future__ import annotations

import logging
from math import comb
from types import FunctionType

import numpy as np


logger = logging.getLogger(__name__)


def _map(element, nodes, parameters):
    return element.Nn(parameters[:, 0], parameters[:, 1]) @ nodes


def _jacobian(element, nodes, parameters):
    return np.stack([
        element.dxNn(parameters[:, 0], parameters[:, 1]) @ nodes,
        element.dyNn(parameters[:, 0], parameters[:, 1]) @ nodes,
    ], axis=-1)


def _check_jacobian(jacobian):
    determinant = (jacobian[:, 0, 0] * jacobian[:, 1, 1]
                   - jacobian[:, 0, 1] * jacobian[:, 1, 0])
    scale = np.linalg.norm(jacobian[:, :, 0], axis=1) * np.linalg.norm(jacobian[:, :, 1], axis=1)
    if (not np.all(np.isfinite(jacobian)) or np.any(scale <= 0.)
            or np.any(determinant <= 1.e-10 * scale)):
        raise RuntimeError("The moving spline mesh is folded or locally singular")
    return determinant


def _boundary_polygon(element, nodes, tolerance):
    """Approximate each polynomial boundary span with a bounded chord error.

    Converting span samples to Bernstein controls lets the convex-hull bound
    certify each chord's error. Merely sampling the midpoint of a curved edge
    would not bound an inflected span. Both knot vectors are used because the
    installed element's parameter/degree naming is transposed internally.
    """
    degree = int(max(element.degree_e, element.degree_n))
    breaks = np.unique(np.concatenate([
        element._knotvector_e_, element._knotvector_n_, [0., 1.],
    ]))
    breaks = breaks[(breaks >= 0.) & (breaks <= 1.)]
    t = np.linspace(0., 1., degree + 1)
    bernstein = np.column_stack([
        comb(degree, j) * t ** j * (1. - t) ** (degree - j)
        for j in range(degree + 1)
    ])
    points = []

    def append_span(controls, depth=0):
        chord = controls[-1] - controls[0]
        length_squared = float(chord @ chord)
        if length_squared <= np.finfo(float).tiny:
            distance = np.linalg.norm(controls - controls[0], axis=1)
        else:
            fraction = np.clip((controls - controls[0]) @ chord / length_squared, 0., 1.)
            distance = np.linalg.norm(controls - controls[0] - fraction[:, None] * chord, axis=1)
        if np.max(distance) <= tolerance:
            points.append(controls[0])
            return
        if depth >= 24:
            raise RuntimeError("Cannot bound the moving spline boundary accurately")
        levels = [controls]
        for _ in range(degree):
            levels.append(.5 * (levels[-1][:-1] + levels[-1][1:]))
        left = np.stack([level[0] for level in levels])
        right = np.stack([level[-1] for level in levels[::-1]])
        append_span(left, depth + 1)
        append_span(right, depth + 1)

    for edge in range(4):
        for lower, upper in zip(breaks[:-1], breaks[1:]):
            variable = lower + (upper - lower) * t
            if edge == 0:
                parameters = np.column_stack([variable, np.zeros_like(variable)])
            elif edge == 1:
                parameters = np.column_stack([np.ones_like(variable), variable])
            elif edge == 2:
                parameters = np.column_stack([1. - variable, np.ones_like(variable)])
            else:
                parameters = np.column_stack([np.zeros_like(variable), 1. - variable])
            controls = np.linalg.solve(bernstein, _map(element, nodes, parameters))
            append_span(controls)
    return np.asarray(points, dtype=np.float64)


def _certainly_outside(points, polygon, uncertainty):
    """Exclude only points outside a boundary's explicit uncertainty band."""
    if points.size == 0:
        return np.zeros(0, dtype=bool)
    start, end = polygon, np.roll(polygon, -1, axis=0)
    inside = np.zeros(len(points), dtype=bool)
    order = np.argsort(points[:, 1])
    groups = np.split(order, np.flatnonzero(np.diff(points[order, 1])) + 1)
    for group in groups:
        y = points[group[0], 1]
        crosses = (start[:, 1] > y) != (end[:, 1] > y)
        a, b = start[crosses], end[crosses]
        intersections = np.sort(a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]))
        inside[group] = np.searchsorted(intersections, points[group, 0], side="right") % 2 == 1
    outside_indices = np.flatnonzero(~inside)
    if not outside_indices.size:
        return ~inside
    query = points[outside_indices]
    distance_squared = np.full(len(query), np.inf)
    for a, b in zip(start, end):
        direction = b - a
        norm_squared = float(direction @ direction)
        if norm_squared <= np.finfo(float).tiny:
            distance = np.sum((query - a) ** 2, axis=1)
        else:
            position = np.clip((query - a) @ direction / norm_squared, 0., 1.)
            distance = np.sum((query - a - position[:, None] * direction) ** 2, axis=1)
        distance_squared = np.minimum(distance_squared, distance)
    result = np.zeros(len(points), dtype=bool)
    result[outside_indices] = distance_squared > (2. * uncertainty) ** 2
    return result


def _invert_points(element, nodes, points, seeds, max_iter, tolerance):
    """Damped full-Jacobian Newton, retaining failures for outside diagnosis."""
    parameters = np.clip(np.asarray(seeds, dtype=np.float64), 0., 1.)
    error = np.max(np.abs(points - _map(element, nodes, parameters)), axis=1)
    converged = error <= tolerance
    active = ~converged
    iteration_count = np.zeros(len(points), dtype=int)
    for iteration in range(max_iter):
        indices = np.flatnonzero(active)
        if not indices.size:
            break
        current = parameters[indices]
        residual = points[indices] - _map(element, nodes, current)
        jacobian = _jacobian(element, nodes, current)
        _check_jacobian(jacobian)
        step = np.linalg.solve(jacobian, residual[..., None])[..., 0]
        waiting = np.ones(len(indices), dtype=bool)
        fraction = np.ones(len(indices))
        for _ in range(24):
            local = np.flatnonzero(waiting)
            if not local.size:
                break
            trial = np.clip(current[local] + fraction[local, None] * step[local], 0., 1.)
            trial_error = np.max(np.abs(points[indices[local]] - _map(element, nodes, trial)), axis=1)
            accepted = (trial_error < error[indices[local]]) | (trial_error <= tolerance)
            selected = local[accepted]
            parameters[indices[selected]] = trial[accepted]
            error[indices[selected]] = trial_error[accepted]
            waiting[selected] = False
            fraction[local[~accepted]] *= .5
        iteration_count[indices] = iteration + 1
        converged[indices] = error[indices] <= tolerance
        # Stagnation is not accepted as convergence. Boundary diagnosis or a
        # separate bounded least-squares refinement handles these candidates.
        active[indices] = ~converged[indices] & ~waiting
    return parameters, error, converged, iteration_count


def find_covered_pixel_blocks(node_x, node_y, element, xs=None, ys=None,
                              keep_all=False, max_iter=200, block_size=1.e5, tol=1.e-6):
    """Find covered pixels with image-space residual verification.

    Rounded raster candidates can lie just outside the curved mesh. Such
    candidates are excluded only by an independent boundary test with a
    bounded approximation error. Unresolved interior/ambiguous points cause
    an error rather than silently reducing the reference support.
    ``tol`` is a residual in image pixels, not a parameter-step tolerance.
    """
    from muDIC.solver.reference import identify_pixels_within_frame
    from scipy.optimize import least_squares

    nodes = np.column_stack([node_x, node_y]).astype(np.float64)
    if not np.all(np.isfinite(nodes)) or max_iter < 1 or tol <= 0.:
        raise RuntimeError("Invalid moving-mesh inverse-map inputs")
    grid = np.unique(np.concatenate([
        np.linspace(0., 1., 21), element._knotvector_e_, element._knotvector_n_,
    ]))
    e, n = np.meshgrid(grid, grid)
    _check_jacobian(_jacobian(element, nodes, np.column_stack([e.ravel(), n.ravel()])))
    if xs is None and ys is None:
        x, y, e, n = identify_pixels_within_frame(node_x, node_y, element)
        points, seeds = np.column_stack([x, y]), np.column_stack([e, n])
    elif xs is not None and ys is not None:
        points = np.column_stack([np.asarray(xs).ravel(), np.asarray(ys).ravel()])
        # A coarse forward map supplies orientation-independent seeds even
        # for a 90-degree rotated rectangle or a curved mesh.
        from scipy.spatial import cKDTree
        coarse_e, coarse_n = np.meshgrid(np.linspace(0., 1., 31), np.linspace(0., 1., 31))
        coarse = np.column_stack([coarse_e.ravel(), coarse_n.ravel()])
        _, nearest = cKDTree(_map(element, nodes, coarse)).query(points)
        seeds = coarse[nearest]
    else:
        raise RuntimeError("Both image coordinate arrays are required")
    if not len(points) or not np.all(np.isfinite(points)):
        raise RuntimeError("The moving mesh covers no finite image pixels")
    boundary_tolerance = max(1.e-4, tol * 10.)
    polygon = _boundary_polygon(element, nodes, boundary_tolerance)
    outside = _certainly_outside(points, polygon, boundary_tolerance)
    if keep_all and np.any(outside):
        raise RuntimeError("Requested pixels are outside the moving mesh")
    retained = ~outside
    candidates, seeds = points[retained], seeds[retained]
    found_e, found_n, found_x, found_y = [], [], [], []
    largest_error, largest_iteration, fallback_calls = 0., 0, 0
    accepted_total = 0
    # muDIC's DICInput may pass 1e7 here; its original finder internally caps
    # candidate blocks at 1e5. Keep that memory bound for basis matrices.
    block_size = min(100000, max(1, int(block_size)))
    for first in range(0, len(candidates), block_size):
        target = candidates[first:first + block_size]
        initial = seeds[first:first + block_size]
        parameters, error, success, counts = _invert_points(
            element, nodes, target, initial, int(max_iter), float(tol),
        )
        largest_iteration = max(largest_iteration, int(counts.max(initial=0)))
        unresolved = np.flatnonzero(~success)
        excluded = np.zeros(len(target), dtype=bool)
        # Refine only if coarse-boundary candidates remained unresolved.
        for precision in (boundary_tolerance * .1, max(tol * .1, 1.e-9)):
            if not unresolved.size:
                break
            boundary = _boundary_polygon(element, nodes, precision)
            diagnosed = _certainly_outside(target[unresolved], boundary, precision)
            excluded[unresolved[diagnosed]] = True
            unresolved = unresolved[~diagnosed]
        for index in unresolved:
            fallback_calls += 1

            def residual(p):
                return _map(element, nodes, p[None, :])[0] - target[index]

            def jacobian(p):
                values = _jacobian(element, nodes, p[None, :])
                _check_jacobian(values)
                return values[0]

            fit = least_squares(residual, parameters[index], jac=jacobian,
                                bounds=(0., 1.), max_nfev=int(max_iter),
                                ftol=1.e-12, xtol=1.e-12, gtol=1.e-12, x_scale="jac")
            parameters[index] = fit.x
            error[index] = np.max(np.abs(residual(fit.x)))
            success[index] = error[index] <= tol
            if not success[index]:
                raise RuntimeError("Unresolved image pixel inside or near the moving spline boundary")
        if keep_all and np.any(excluded):
            raise RuntimeError("Requested pixels are outside the moving mesh")
        accepted = success & ~excluded
        if np.any(accepted):
            # Re-evaluate every accepted point independently of step sizes or
            # optimizer status before it enters muDIC's reference matrices.
            verified = np.max(np.abs(target[accepted] - _map(element, nodes, parameters[accepted])), axis=1)
            if not np.all(np.isfinite(verified)) or np.any(verified > tol):
                raise RuntimeError("Moving-mesh inverse residual check failed")
            _check_jacobian(_jacobian(element, nodes, parameters[accepted]))
            largest_error = max(largest_error, float(verified.max()))
            accepted_total += int(accepted.sum())
            found_e.append(parameters[accepted, 0])
            found_n.append(parameters[accepted, 1])
            found_x.append(target[accepted, 0].astype(int))
            found_y.append(target[accepted, 1].astype(int))
    if not accepted_total:
        raise RuntimeError("The moving mesh covers no verified image pixels")
    logger.info("Moving reference inverse: accepted=%d candidates=%d max_residual_px=%.9g max_newton_iterations=%d fallback_points=%d",
                accepted_total, len(points), largest_error, largest_iteration, fallback_calls)
    return found_e, found_n, found_x, found_y


def moving_reference_generator():
    """Clone only this function's globals; do not patch the installed module."""
    from muDIC.solver.reference import generate_reference

    namespace = dict(generate_reference.__globals__)
    namespace["find_covered_pixel_blocks"] = find_covered_pixel_blocks
    return FunctionType(generate_reference.__code__, namespace,
                        name=generate_reference.__name__, argdefs=generate_reference.__defaults__,
                        closure=generate_reference.__closure__)
