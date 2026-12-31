"""Exact Multi-Objective Pareto Sorting, Hypervolume & Analytical EHVI Utilities.

Pure-Python, zero-dependency exact multi-objective optimization primitives powering
PepPilot's Track #2 Phase 2 Multi-Objective Pareto-Hypervolume MCTS engine:

- Pareto dominance, NSGA-II non-dominated sorting (`non_dominated_sort`), and crowding distance.
- Exact dominated hypervolume (`exact_hypervolume`) for 1D, 2D, 3D (O(m^2) z-slicing), and
  general d-D via Hypervolume by Slicing Objectives (HSO), plus incremental HVI & exclusive HV.
- Exact disjoint non-dominated box decomposition (`non_dominated_box_decomposition`) for 1D/2D/3D.
- Exact analytical Expected Hypervolume Improvement (`expected_hypervolume_improvement`) under
  independent per-objective Gaussian posteriors (zero Monte Carlo variance for d <= 3, with
  numerically stable `math.erfc` tail evaluation and deterministic Halton QMC fallback for d >= 4).

All functions follow the maximization convention (higher objective values are better).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_HALTON_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)


def _validate_point(pt: Sequence[float], dim: int | None = None) -> tuple[float, ...]:
    vals = tuple(float(v) for v in pt)
    if not vals:
        raise ValueError("Objective vector must be non-empty.")
    if dim is not None and len(vals) != dim:
        raise ValueError(f"Expected objective vector of dimension {dim}, got {len(vals)}.")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"Objective vector contains non-finite value: {vals}")
    return vals


def is_dominated(
    point: Sequence[float],
    others: Sequence[Sequence[float]],
    *,
    eps: float = 1e-12,
) -> bool:
    """Return True iff `point` is Pareto-dominated by at least one vector in `others` (maximization)."""
    p = _validate_point(point)
    d = len(p)
    for other in others:
        o = _validate_point(other, d)
        ge_all = True
        gt_any = False
        for k in range(d):
            if o[k] < p[k] - eps:
                ge_all = False
                break
            if o[k] > p[k] + eps:
                gt_any = True
        if ge_all and gt_any:
            return True
    return False


def _exact_non_dominated_unique(points: Sequence[tuple[float, ...]]) -> list[tuple[float, ...]]:
    """Return unique exact non-dominated points (eps=0) for exact geometric HV/box operations."""
    unique = list(dict.fromkeys(points))
    if len(unique) <= 1:
        return unique
    d = len(unique[0])
    # Sort descending lexicographically so potential dominators appear earlier
    ordered = sorted(unique, reverse=True)
    nd: list[tuple[float, ...]] = []
    for p in ordered:
        dominated = False
        for q in nd:
            ge_all = True
            gt_any = False
            for k in range(d):
                if q[k] < p[k]:
                    ge_all = False
                    break
                if q[k] > p[k]:
                    gt_any = True
            if ge_all and gt_any:
                dominated = True
                break
        if not dominated:
            nd.append(p)
    return nd


def non_dominated_sort(
    points: Sequence[Sequence[float]],
    *,
    eps: float = 1e-12,
) -> list[list[int]]:
    """Fast NSGA-II non-dominated sorting returning rank-ordered lists of 0-based indices."""
    n = len(points)
    if n == 0:
        return []
    pts = [_validate_point(points[0])]
    d = len(pts[0])
    for i in range(1, n):
        pts.append(_validate_point(points[i], d))

    dominates: list[list[int]] = [[] for _ in range(n)]
    dom_count = [0] * n
    first_front: list[int] = []

    for i in range(n):
        pi = pts[i]
        for j in range(i + 1, n):
            pj = pts[j]
            i_ge_j = True
            i_gt_j = False
            j_ge_i = True
            j_gt_i = False
            for k in range(d):
                if pi[k] < pj[k] - eps:
                    i_ge_j = False
                elif pi[k] > pj[k] + eps:
                    i_gt_j = True
                if pj[k] < pi[k] - eps:
                    j_ge_i = False
                elif pj[k] > pi[k] + eps:
                    j_gt_i = True
            if i_ge_j and i_gt_j:
                dominates[i].append(j)
                dom_count[j] += 1
            elif j_ge_i and j_gt_i:
                dominates[j].append(i)
                dom_count[i] += 1

    for i in range(n):
        if dom_count[i] == 0:
            first_front.append(i)

    fronts: list[list[int]] = []
    cur = first_front
    while cur:
        fronts.append(cur)
        nxt: list[int] = []
        for i in cur:
            for j in dominates[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    nxt.append(j)
        cur = nxt
    return fronts


def pareto_front_indices(
    points: Sequence[Sequence[float]],
    *,
    eps: float = 1e-12,
) -> list[int]:
    """Return 0-based indices of all rank-0 non-dominated points."""
    fronts = non_dominated_sort(points, eps=eps)
    return fronts[0] if fronts else []


def pareto_front(
    points: Sequence[Sequence[float]],
    *,
    eps: float = 1e-12,
) -> list[tuple[float, ...]]:
    """Return rank-0 non-dominated objective vectors as tuples."""
    if not points:
        return []
    idxs = pareto_front_indices(points, eps=eps)
    return [tuple(float(v) for v in points[i]) for i in idxs]


def crowding_distance(
    points: Sequence[Sequence[float]],
    indices: Sequence[int] | None = None,
) -> dict[int, float]:
    """Compute NSGA-II crowding distance for a front subset (or all points)."""
    idxs = list(range(len(points))) if indices is None else list(indices)
    if not idxs:
        return {}
    if len(idxs) <= 2:
        return {i: float("inf") for i in idxs}

    d = len(points[idxs[0]])
    dist: dict[int, float] = {i: 0.0 for i in idxs}
    for k in range(d):
        ordered = sorted(idxs, key=lambda idx: (float(points[idx][k]), idx))
        dist[ordered[0]] = float("inf")
        dist[ordered[-1]] = float("inf")
        v_min = float(points[ordered[0]][k])
        v_max = float(points[ordered[-1]][k])
        span = v_max - v_min
        if span <= 1e-12:
            continue
        for pos in range(1, len(ordered) - 1):
            if math.isinf(dist[ordered[pos]]):
                continue
            prev_v = float(points[ordered[pos - 1]][k])
            next_v = float(points[ordered[pos + 1]][k])
            dist[ordered[pos]] += (next_v - prev_v) / span
    return dist


def _hv_2d_exact(nd_pts: Sequence[tuple[float, float]], ref_0: float, ref_1: float) -> float:
    if not nd_pts:
        return 0.0
    ordered = sorted(nd_pts, key=lambda p: p[0])
    area = 0.0
    prev_x = ref_0
    for x, y in ordered:
        dx = x - prev_x
        if dx > 0.0:
            area += dx * (y - ref_1)
            prev_x = x
    return area


def _exact_hv_nd(nd_pts: Sequence[tuple[float, ...]], ref: tuple[float, ...]) -> float:
    """Exact hypervolume for pre-filtered, unique, non-dominated points strictly dominating `ref`."""
    if not nd_pts:
        return 0.0
    d = len(ref)
    if d == 1:
        return max(p[0] - ref[0] for p in nd_pts)
    if d == 2:
        return _hv_2d_exact(nd_pts, ref[0], ref[1])  # type: ignore[arg-type]

    # Exact HSO (Hypervolume by Slicing Objectives) along the last dimension
    ordered = sorted(nd_pts, key=lambda p: p[-1], reverse=True)
    ref_proj = ref[:-1]
    ref_last = ref[-1]
    total = 0.0
    active_proj: list[tuple[float, ...]] = []
    idx = 0
    n = len(ordered)
    while idx < n:
        z_hi = ordered[idx][-1]
        while idx < n and ordered[idx][-1] == z_hi:
            active_proj.append(ordered[idx][:-1])
            idx += 1
        z_lo = ordered[idx][-1] if idx < n else ref_last
        dz = z_hi - z_lo
        if dz > 0.0:
            active_proj = _exact_non_dominated_unique(active_proj)
            total += dz * _exact_hv_nd(active_proj, ref_proj)
    return total


def exact_hypervolume(
    points: Sequence[Sequence[float]],
    ref_point: Sequence[float],
) -> float:
    """Compute exact dominated hypervolume relative to `ref_point` (maximization)."""
    ref = _validate_point(ref_point)
    d = len(ref)
    if not points:
        return 0.0
    valid: list[tuple[float, ...]] = []
    for raw in points:
        p = _validate_point(raw, d)
        if all(p[k] > ref[k] for k in range(d)):
            valid.append(p)
    if not valid:
        return 0.0
    nd = _exact_non_dominated_unique(valid)
    return _exact_hv_nd(nd, ref)


def hypervolume_improvement(
    point: Sequence[float],
    front: Sequence[Sequence[float]],
    ref_point: Sequence[float],
) -> float:
    """Exact incremental hypervolume gain HV(front U {point}, ref) - HV(front, ref)."""
    ref = _validate_point(ref_point)
    d = len(ref)
    p = _validate_point(point, d)
    if any(p[k] <= ref[k] for k in range(d)):
        return 0.0
    valid_front = [
        fp for fp in (_validate_point(f, d) for f in front) if all(fp[k] > ref[k] for k in range(d))
    ]
    if not valid_front:
        vol = 1.0
        for k in range(d):
            vol *= p[k] - ref[k]
        return vol
    for fp in valid_front:
        if all(fp[k] >= p[k] for k in range(d)):
            return 0.0
    nd_before = _exact_non_dominated_unique(valid_front)
    hv_before = _exact_hv_nd(nd_before, ref)
    nd_after = _exact_non_dominated_unique([*nd_before, p])
    hv_after = _exact_hv_nd(nd_after, ref)
    return max(0.0, hv_after - hv_before)


def exclusive_hypervolume_contributions(
    front: Sequence[Sequence[float]],
    ref_point: Sequence[float],
) -> list[float]:
    """Compute exclusive hypervolume contribution HV(F) - HV(F \\ {p_i}) for each point in `front`."""
    ref = _validate_point(ref_point)
    d = len(ref)
    if not front:
        return []
    pts = [_validate_point(p, d) for p in front]
    total_hv = exact_hypervolume(pts, ref)
    contribs: list[float] = []
    for i in range(len(pts)):
        without_i = [pts[j] for j in range(len(pts)) if j != i]
        contribs.append(max(0.0, total_hv - exact_hypervolume(without_i, ref)))
    return contribs


def _boxes_2d(
    nd_pts: Sequence[tuple[float, float]],
    ref_0: float,
    ref_1: float,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Partition [ref_0, inf) x [ref_1, inf) \\ dominated(nd_pts) into m+1 disjoint vertical strips."""
    inf = float("inf")
    if not nd_pts:
        return [((ref_0, ref_1), (inf, inf))]
    ordered = sorted(nd_pts, key=lambda p: p[0])
    boxes: list[tuple[tuple[float, float], tuple[float, float]]] = []
    prev_x = ref_0
    for x, y in ordered:
        if x > prev_x:
            boxes.append(((prev_x, y), (x, inf)))
            prev_x = x
    boxes.append(((prev_x, ref_1), (inf, inf)))
    return boxes


def non_dominated_box_decomposition(
    front: Sequence[Sequence[float]],
    ref_point: Sequence[float],
) -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
    """Exact disjoint axis-aligned box partition of [ref_point, +inf)^d \\ D(front, ref_point) for d <= 3."""
    ref = _validate_point(ref_point)
    d = len(ref)
    if d > 3:
        raise ValueError(f"Exact box decomposition supports d <= 3, got d={d}.")
    inf = float("inf")
    valid = [
        fp for fp in (_validate_point(f, d) for f in front) if all(fp[k] > ref[k] for k in range(d))
    ]
    if not valid:
        return [(ref, (inf,) * d)]

    nd = _exact_non_dominated_unique(valid)
    if d == 1:
        max_x = max(p[0] for p in nd)
        return [((max_x,), (inf,))]
    if d == 2:
        return _boxes_2d(nd, ref[0], ref[1])  # type: ignore[arg-type, return-value]

    # Exact 3D z-slab extrusion of 2D non-dominated strips
    ordered = sorted(nd, key=lambda p: p[2], reverse=True)
    boxes: list[tuple[tuple[float, ...], tuple[float, ...]]] = [
        ((ref[0], ref[1], ordered[0][2]), (inf, inf, inf))
    ]
    active_2d: list[tuple[float, float]] = []
    idx = 0
    n = len(ordered)
    while idx < n:
        z_hi = ordered[idx][2]
        while idx < n and ordered[idx][2] == z_hi:
            active_2d.append((ordered[idx][0], ordered[idx][1]))
            idx += 1
        z_lo = ordered[idx][2] if idx < n else ref[2]
        if z_hi > z_lo:
            active_nd = _exact_non_dominated_unique(active_2d)
            for (l0, l1), (u0, u1) in _boxes_2d(active_nd, ref[0], ref[1]):  # type: ignore[arg-type]
                boxes.append(((l0, l1, z_lo), (u0, u1, z_hi)))
    return boxes


def _ei_above(c: float, mu: float, sigma: float) -> float:
    """Exact E[(Y - c)_+] for Y ~ N(mu, sigma^2) with cancellation-free tail handling."""
    if not math.isfinite(c):
        return 0.0 if c > 0.0 else float("inf")
    if sigma <= 1e-12:
        return max(0.0, mu - c)
    z = (mu - c) / sigma
    if z > 0.0:
        return (mu - c) + _ei_below(c, mu, sigma)
    cdf = 0.5 * math.erfc(-z / _SQRT2)
    pdf = math.exp(-0.5 * z * z) * _INV_SQRT2PI
    return max(0.0, (mu - c) * cdf + sigma * pdf)


def _ei_below(c: float, mu: float, sigma: float) -> float:
    """Exact E[(c - Y)_+] for Y ~ N(mu, sigma^2) with cancellation-free tail handling."""
    if not math.isfinite(c):
        return float("inf") if c > 0.0 else 0.0
    if sigma <= 1e-12:
        return max(0.0, c - mu)
    z = (c - mu) / sigma
    if z > 0.0:
        return (c - mu) + _ei_above(c, mu, sigma)
    cdf = 0.5 * math.erfc(-z / _SQRT2)
    pdf = math.exp(-0.5 * z * z) * _INV_SQRT2PI
    return max(0.0, (c - mu) * cdf + sigma * pdf)


def _psi_1d(lower: float, upper: float, mu: float, sigma: float) -> float:
    """Exact E[(min(Y, upper) - lower)_+] for Y ~ N(mu, sigma^2), lower < upper <= +inf."""
    if upper <= lower:
        return 0.0
    if sigma <= 1e-12:
        return max(0.0, min(mu, upper) - lower)
    if math.isinf(upper):
        return _ei_above(lower, mu, sigma)
    if mu >= upper:
        return max(0.0, (upper - lower) + _ei_below(lower, mu, sigma) - _ei_below(upper, mu, sigma))
    return max(0.0, _ei_above(lower, mu, sigma) - _ei_above(upper, mu, sigma))


def _radical_inverse(index: int, base: int) -> float:
    result = 0.0
    f = 1.0 / base
    i = index
    while i > 0:
        result += f * (i % base)
        i //= base
        f /= base
    return result


def _inv_norm_cdf(p: float) -> float:
    """Acklam's rational approximation to the standard normal quantile (max error < 1.15e-9)."""
    p = min(1.0 - 1e-12, max(1e-12, p))
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def qmc_expected_hypervolume_improvement(
    means: Sequence[float],
    stds: Sequence[float],
    front: Sequence[Sequence[float]],
    ref_point: Sequence[float],
    *,
    n_samples: int = 256,
    seed: int = 0,
) -> float:
    """Deterministic Halton Quasi-Monte Carlo EHVI estimate for arbitrary dimension d."""
    ref = _validate_point(ref_point)
    d = len(ref)
    mu = _validate_point(means, d)
    sig = _validate_point(stds, d)
    if any(s < 0.0 for s in sig):
        raise ValueError(f"Posterior standard deviations must be >= 0, got {sig}.")
    if d > len(_HALTON_PRIMES):
        raise ValueError(f"QMC EHVI supports up to {len(_HALTON_PRIMES)} objectives, got {d}.")
    m = max(1, int(n_samples))
    valid_front = _exact_non_dominated_unique(
        [fp for fp in (_validate_point(f, d) for f in front) if all(fp[k] > ref[k] for k in range(d))]
    )
    hv_base = _exact_hv_nd(valid_front, ref)
    offset = max(0, int(seed)) * 17 + 1

    total = 0.0
    for s_idx in range(m):
        sample = tuple(
            mu[k] + sig[k] * _inv_norm_cdf(_radical_inverse(offset + s_idx, _HALTON_PRIMES[k]))
            for k in range(d)
        )
        if any(sample[k] <= ref[k] for k in range(d)):
            continue
        if any(all(fp[k] >= sample[k] for k in range(d)) for fp in valid_front):
            continue
        nd_after = _exact_non_dominated_unique([*valid_front, sample])
        total += max(0.0, _exact_hv_nd(nd_after, ref) - hv_base)
    return total / m


def expected_hypervolume_improvement(
    means: Sequence[float],
    stds: Sequence[float],
    front: Sequence[Sequence[float]],
    ref_point: Sequence[float],
    *,
    boxes: Sequence[tuple[tuple[float, ...], tuple[float, ...]]] | None = None,
    qmc_samples: int = 128,
) -> float:
    """Exact analytical EHVI via box decomposition (d <= 3) or deterministic Halton QMC (d >= 4)."""
    ref = _validate_point(ref_point)
    d = len(ref)
    mu = _validate_point(means, d)
    sig = _validate_point(stds, d)
    if any(s < 0.0 for s in sig):
        raise ValueError(f"Posterior standard deviations must be >= 0, got {sig}.")

    if d <= 3:
        decomp = boxes if boxes is not None else non_dominated_box_decomposition(front, ref)
        ehvi = 0.0
        for lower, upper in decomp:
            prod = 1.0
            for k in range(d):
                term = _psi_1d(lower[k], upper[k], mu[k], sig[k])
                if term <= 0.0:
                    prod = 0.0
                    break
                prod *= term
            ehvi += prod
        return max(0.0, ehvi)

    return qmc_expected_hypervolume_improvement(mu, sig, front, ref, n_samples=qmc_samples)


def pareto_knee_index(
    front: Sequence[Sequence[float]],
    *,
    utopia: Sequence[float] | None = None,
) -> int | None:
    """Return index of the knee point on `front` minimizing Euclidean distance to `utopia`."""
    if not front:
        return None
    d = len(front[0])
    pts = [_validate_point(p, d) for p in front]
    target = _validate_point(utopia, d) if utopia is not None else tuple(max(p[k] for p in pts) for k in range(d))
    return min(
        range(len(pts)),
        key=lambda i: (sum((target[k] - pts[i][k]) ** 2 for k in range(d)), i),
    )


__all__ = [
    "crowding_distance",
    "exact_hypervolume",
    "exclusive_hypervolume_contributions",
    "expected_hypervolume_improvement",
    "hypervolume_improvement",
    "is_dominated",
    "non_dominated_box_decomposition",
    "non_dominated_sort",
    "pareto_front",
    "pareto_front_indices",
    "pareto_knee_index",
    "qmc_expected_hypervolume_improvement",
]
