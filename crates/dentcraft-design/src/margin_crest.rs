//! Settle a detected margin loop on the crest of its finish line.
//!
//! Ridge strength is evidence smoothed over two one-rings and scaled by triangle
//! size, so next to a sharp edge the strongest vertex is often one row of
//! triangles beside it: the loop then runs 0.05–0.2 mm below (or above) the edge.
//! Here every sample looks at the scan's profile across the loop. The crest is
//! where the profile stands highest over the chord joining its ends: the corner of
//! a sharp edge, the middle of a rounded one.

use dentcraft_mesh::{Bvh, TriMesh};
use glam::DVec3;

/// Half-width (mm) of the profile: under the width of a finish line, so its inner
/// corner stays out, and wide enough to see both sides of a rounded edge.
const REACH_MM: f64 = 0.45;
/// Profile samples each side.
const SIDE: usize = 24;
/// Farthest a sample may move in total: the loop is on the right ridge already.
const MAX_MOVE_MM: f64 = 0.45;
/// A profile standing less than this over its chord shows no edge to settle on.
const MIN_PROMINENCE_MM: f64 = 0.03;
/// Part of the profile's height whose middle is taken as the crest: averaging the
/// two sides of the edge instead of taking its highest sample evens out noise.
const CREST_SHARE: f64 = 0.04;
/// Rounds of centring the profile on the crest found.
const ROUNDS: usize = 4;

/// `points` (closed, about 0.1 mm apart, on `mesh`) moved across the loop onto the
/// crest. Samples without a clear edge follow their neighbours that have one;
/// `None` when fewer than half of the samples have an edge.
pub(super) fn settle(mesh: &TriMesh, bvh: &Bvh, points: &[DVec3]) -> Option<Vec<DVec3>> {
    let n = points.len();
    let found: Vec<Option<DVec3>> = (0..n)
        .map(|i| {
            let tangent = (points[(i + 3) % n] - points[(i + n - 3 % n) % n]).try_normalize()?;
            let mut at = points[i];
            for _ in 0..ROUNDS {
                let next = crest(mesh, bvh, at, tangent)?;
                let moved = next.distance(at);
                at = next;
                if moved < 0.01 {
                    break;
                }
            }
            (at.distance(points[i]) <= MAX_MOVE_MM).then_some(at)
        })
        .collect();
    let known: Vec<usize> = (0..n).filter(|&i| found[i].is_some()).collect();
    if 2 * known.len() < n || known.is_empty() {
        return None;
    }
    let mut out = points.to_vec();
    for (k, &a) in known.iter().enumerate() {
        let b = known[(k + 1) % known.len()];
        let gap = (b + n - a - 1) % n + 1;
        let shift = |i: usize| found[i].map_or(DVec3::ZERO, |p| p - points[i]);
        for step in 0..gap {
            let i = (a + step) % n;
            let t = step as f64 / gap as f64;
            let p = points[i] + shift(a).lerp(shift(b), t);
            out[i] = if step == 0 {
                p
            } else {
                bvh.closest_point(mesh, p).map_or(p, |hit| hit.point)
            };
        }
    }
    Some(out)
}

/// The crest of the profile through `p` across `tangent`.
fn crest(mesh: &TriMesh, bvh: &Bvh, p: DVec3, tangent: DVec3) -> Option<DVec3> {
    let normal_at = |q: DVec3| {
        bvh.closest_point(mesh, q).map(|hit| {
            mesh.triangle_cross(hit.triangle as usize)
                .normalize_or_zero()
        })
    };
    // Outward direction: the middle of the surface normals either side.
    let own = normal_at(p)?
        .reject_from_normalized(tangent)
        .try_normalize()?;
    let mut up = own;
    for _ in 0..2 {
        let across = tangent.cross(up);
        let mut sum = DVec3::ZERO;
        for side in [-1.0, 1.0] {
            for share in [0.5, 0.75, 1.0] {
                sum += normal_at(p + across * (side * share * REACH_MM))?;
            }
        }
        up = sum.reject_from_normalized(tangent).try_normalize()?;
    }
    let across = tangent.cross(up);
    let step = REACH_MM / SIDE as f64;
    let above = 0.5 * REACH_MM;
    // The profile as heights over the tangent plane, seen from outside.
    let mut height = [0.0; 2 * SIDE + 1];
    for (k, h) in height.iter_mut().enumerate() {
        let s = (k as f64 - SIDE as f64) * step;
        let hit = bvh.raycast(mesh, p + across * s + up * above, -up)?;
        if hit.t > above + 1.5 * REACH_MM
            || mesh.triangle_cross(hit.triangle as usize).dot(up) <= 0.0
        {
            return None;
        }
        *h = above - hit.t;
    }
    let last = height.len() - 1;
    let over = |k: usize| {
        let t = k as f64 / last as f64;
        height[k] - (height[0] * (1.0 - t) + height[last] * t)
    };
    let top = (0..=last).max_by(|&a, &b| over(a).total_cmp(&over(b)))?;
    let prominence = over(top);
    if prominence < MIN_PROMINENCE_MM {
        return None;
    }
    // The run of samples around the top within the share of its height.
    let high = |k: &usize| over(*k) >= (1.0 - CREST_SHARE) * prominence;
    let from = (0..=top).rev().take_while(high).last()?;
    let to = (top..=last).take_while(high).last()?;
    let (mut sum, mut weight) = (0.0, 0.0);
    for k in from..=to {
        let w = over(k) - (1.0 - CREST_SHARE) * prominence;
        sum += w * (k as f64 - SIDE as f64) * step;
        weight += w;
    }
    let s = if weight > 0.0 {
        sum / weight
    } else {
        (top as f64 - SIDE as f64) * step
    };
    let hit = bvh.raycast(mesh, p + across * s + up * above, -up)?;
    Some(hit.point)
}
