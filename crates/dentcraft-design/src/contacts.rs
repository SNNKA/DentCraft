//! Compactly supported contact adjustment, in mm, of crowns made by `build_crown`.
//!
//! A signed distance is negative only when two things agree: the closest
//! triangle's normal puts the crown point behind the other scan, and the
//! closest point of that scan lies inside the closed crown (ray parity). The
//! normal alone is unreliable on open scans: a contact patch that also holds
//! gingiva, a scan edge or a flipped triangle faces away from the crown and
//! reported false penetrations of 1–2 mm. Without the scan reaching into the
//! crown there is no penetration, whatever its normals say. When it does reach
//! in at least a quarter as deep as the crown point is from it, the normal
//! picks which side of the scan the crown point is on. This assumes
//! penetrations shallower than about three quarters of the other surface's
//! curvature radius.
//! If the crown mesh is not closed, only the normal sign is available.

use dentcraft_mesh::{Bvh, TriMesh};
use glam::DVec3;
use rayon::prelude::*;

use super::{
    Crown, CrownParams, Polar, centroid, check_crossings, check_faces, face_samples,
    validate_surface,
};
use crate::{DesignError, InnerSurface, geometry::unit_axis};

/// Residual distance accepted by the contact solver, in millimetres.
pub const CONTACT_TOLERANCE_MM: f64 = 0.001;

/// Contact distances and bounded deformation controls, all in mm.
#[derive(Clone, Copy, Debug)]
pub struct AdaptParams {
    /// Desired minimum proximal signed distance; negative means light contact.
    pub proximal_contact: f64,
    /// Lower bound on antagonist distance; negative means into occlusion.
    pub occlusal_clearance: f64,
    /// Compact smoothstep falloff radius in original Euclidean coordinates.
    pub influence_radius: f64,
    /// Maximum total displacement of any vertex from its input position.
    pub max_move: f64,
}

impl Default for AdaptParams {
    fn default() -> Self {
        Self {
            proximal_contact: -0.02,
            occlusal_clearance: 0.0,
            influence_radius: 1.5,
            max_move: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AdaptReport {
    /// Minimum sampled outer-surface distance; None when no mesial scan is given.
    pub mesial_contact: Option<f64>,
    /// Minimum sampled outer-surface distance; None when no distal scan is given.
    pub distal_contact: Option<f64>,
    /// Minimum sampled outer-surface distance; None when no antagonist is given.
    pub min_occlusal_distance: Option<f64>,
    /// Original area (mm²) of outer triangles incident to moved vertices.
    pub moved_area: f64,
    /// False if a thickness constraint left an unmet contact. The returned mesh
    /// still respects the crown builder's 1 µm thickness tolerance. Inspect the
    /// distances for residual contact error, including unreachable/max_move cases.
    pub thickness_ok: bool,
}

/// A closed, consistently oriented surface that can classify points as inside:
/// one mesh, or the fixed intaglio of a crown and the rest of its faces. A dense
/// intaglio holds nearly all faces of a crown, so its tree is built once and only
/// the few moving faces are indexed again for every trial shape.
struct Solid<'a> {
    parts: Vec<(&'a TriMesh, std::borrow::Cow<'a, Bvh>)>,
    lo: DVec3,
    hi: DVec3,
}

impl<'a> Solid<'a> {
    fn new(mesh: &'a TriMesh) -> Option<Self> {
        if !mesh.is_closed() || !mesh.is_consistently_oriented() {
            return None;
        }
        let bounds = mesh.bounds()?;
        Some(Self {
            parts: vec![(mesh, std::borrow::Cow::Owned(Bvh::build(mesh)))],
            lo: bounds.min,
            hi: bounds.max,
        })
    }

    /// The crown made of `inner` (with its tree) and `shell`, its remaining
    /// faces. The caller has checked that the assembly is closed and
    /// consistently oriented; moving vertices changes neither.
    fn assembled(inner: &'a TriMesh, inner_bvh: &'a Bvh, shell: &'a TriMesh) -> Option<Self> {
        let (a, b) = (inner.bounds()?, shell.bounds()?);
        Some(Self {
            parts: vec![
                (inner, std::borrow::Cow::Borrowed(inner_bvh)),
                (shell, std::borrow::Cow::Owned(Bvh::build(shell))),
            ],
            lo: a.min.min(b.min),
            hi: a.max.max(b.max),
        })
    }

    /// Distance from `p` to the surface.
    fn depth(&self, p: DVec3) -> Option<f64> {
        self.parts
            .iter()
            .filter_map(|(mesh, bvh)| bvh.closest_point(mesh, p).map(|c| c.distance))
            .min_by(f64::total_cmp)
    }

    /// Whether `q`, the scan point closest to a crown point `depth` away, is a
    /// penetration seen from that crown point: inside the crown and at least a
    /// quarter of `depth` below its surface. Shallow penetrations meet this
    /// (the scan lies about `depth` inside, under the crown point); a crown
    /// point across the crown whose projection lands in a small overlap does
    /// not, as that overlap is only shallowly inside.
    fn holds(&self, q: DVec3, depth: f64) -> bool {
        self.contains(q) && self.depth(q).is_some_and(|d| d >= 0.25 * depth)
    }

    /// Majority vote of crossing parity along three skew rays.
    fn contains(&self, p: DVec3) -> bool {
        if !p.cmpge(self.lo).all() || !p.cmple(self.hi).all() {
            return false;
        }
        const DIRECTIONS: [DVec3; 3] = [
            DVec3::new(0.577, 0.578, 0.577),
            DVec3::new(-0.62, 0.21, 0.755),
            DVec3::new(0.13, -0.81, -0.57),
        ];
        DIRECTIONS
            .iter()
            .filter(|&&dir| {
                let mut crossings = 0;
                for (mesh, bvh) in &self.parts {
                    let mut from = p;
                    let mut own = 0;
                    while let Some(hit) = bvh.raycast(mesh, from, dir) {
                        own += 1;
                        from = hit.point + dir * 1e-7;
                        if own > 1000 {
                            break;
                        }
                    }
                    crossings += own;
                }
                crossings % 2 == 1
            })
            .count()
            >= 2
    }
}

/// The faces of `crown` after those of its intaglio (`inner_faces`, on the first
/// `offset` vertices), on their own vertices: the outer cap's in order, then the
/// margin's, which the closing faces use.
fn shell_of(crown: &TriMesh, offset: usize, inner_faces: usize) -> TriMesh {
    let cap = crown.positions.len() - offset;
    let mut positions = crown.positions[offset..].to_vec();
    let mut margin = std::collections::HashMap::new();
    let triangles = crown.triangles[inner_faces..]
        .iter()
        .map(|t| {
            t.map(|v| {
                if v as usize >= offset {
                    return v - offset as u32;
                }
                *margin.entry(v).or_insert_with(|| {
                    positions.push(crown.positions[v as usize]);
                    (positions.len() - 1) as u32
                })
            })
        })
        .collect();
    debug_assert!(positions.len() >= cap);
    TriMesh::new(positions, triangles)
}

/// Signed distance and its gradient. See the module documentation for the sign.
fn distance(point: DVec3, other: &TriMesh, bvh: &Bvh, solid: Option<&Solid>) -> (f64, DVec3) {
    let Some(hit) = bvh.closest_point(other, point) else {
        return (f64::NAN, DVec3::ZERO);
    };
    let normal = other
        .triangle_cross(hit.triangle as usize)
        .normalize_or_zero();
    let delta = point - hit.point;
    let behind = delta.dot(normal) < 0.0;
    let sign = if behind && solid.is_none_or(|s| s.holds(hit.point, hit.distance)) {
        -1.0
    } else {
        1.0
    };
    let gradient = if hit.distance > 1e-12 {
        delta * (sign / hit.distance)
    } else {
        normal
    };
    (hit.distance * sign, gradient)
}

/// Distances in the order of `vertices`. When `crown` is closed and
/// consistently oriented the sign also needs `other` to reach inside it (see
/// the module documentation); otherwise it is the closest-face normal sign.
/// `other_bvh` must have been built on unmodified `other`.
/// This infallible API returns NaN for an invalid index/nonfinite query or an
/// empty/invalid other mesh; an empty vertex selection returns an empty vector.
pub fn signed_distance_map(
    crown: &TriMesh,
    vertices: &[u32],
    other: &TriMesh,
    other_bvh: &Bvh,
) -> Vec<f64> {
    if validate_mesh(other).is_err() {
        return vec![f64::NAN; vertices.len()];
    }
    let solid = if vertices.is_empty() || validate_mesh(crown).is_err() {
        None
    } else {
        Solid::new(crown)
    };
    vertices
        .par_iter()
        .map(|&v| {
            crown.positions.get(v as usize).map_or(f64::NAN, |&p| {
                if p.is_finite() {
                    distance(p, other, other_bvh, solid.as_ref()).0
                } else {
                    f64::NAN
                }
            })
        })
        .collect()
}

fn validate_mesh(mesh: &TriMesh) -> Result<(), DesignError> {
    if mesh.positions.is_empty() || mesh.triangles.is_empty() {
        return Err(DesignError::EmptyRegion);
    }
    if mesh.positions.iter().any(|p| !p.is_finite())
        || mesh
            .triangles
            .iter()
            .flatten()
            .any(|&v| v as usize >= mesh.positions.len())
    {
        return Err(DesignError::InvalidMesh);
    }
    for i in 0..mesh.triangles.len() {
        let area = mesh.triangle_cross(i).length_squared();
        if !area.is_finite() || area < 1e-24 {
            return Err(DesignError::DegenerateRegion);
        }
    }
    Ok(())
}

struct Kernel {
    point: DVec3,
    amplitude: f64,
}

struct KernelTree {
    lo: DVec3,
    hi: DVec3,
    amplitude: f64,
    children: Option<Box<[KernelTree; 2]>>,
    range: std::ops::Range<usize>,
}

impl KernelTree {
    fn build(seeds: &mut [Kernel], offset: usize) -> Self {
        let mut node = Self {
            lo: DVec3::INFINITY,
            hi: DVec3::NEG_INFINITY,
            amplitude: 0.0,
            children: None,
            range: offset..offset + seeds.len(),
        };
        for seed in seeds.iter() {
            node.lo = node.lo.min(seed.point);
            node.hi = node.hi.max(seed.point);
            node.amplitude = node.amplitude.max(seed.amplitude);
        }
        if seeds.len() > 8 {
            let axis = (node.hi - node.lo).max_position();
            let mid = seeds.len() / 2;
            seeds.select_nth_unstable_by(mid, |a, b| a.point[axis].total_cmp(&b.point[axis]));
            let (a, b) = seeds.split_at_mut(mid);
            node.children = Some(Box::new([
                Self::build(a, offset),
                Self::build(b, offset + mid),
            ]));
        }
        node
    }

    fn bound(&self, point: DVec3, radius: f64) -> f64 {
        self.amplitude * falloff(point.distance(point.clamp(self.lo, self.hi)) / radius)
    }

    fn query(&self, point: DVec3, radius: f64, seeds: &[Kernel], best: &mut f64) {
        if self.bound(point, radius) <= *best {
            return;
        }
        if let Some(children) = &self.children {
            let (first, second) =
                if children[0].bound(point, radius) >= children[1].bound(point, radius) {
                    (0, 1)
                } else {
                    (1, 0)
                };
            children[first].query(point, radius, seeds, best);
            children[second].query(point, radius, seeds, best);
        } else {
            for seed in &seeds[self.range.clone()] {
                *best = best.max(seed.amplitude * falloff(point.distance(seed.point) / radius));
            }
        }
    }
}

fn falloff(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

// Maximum of compact C1 kernels in original Euclidean coordinates. A spatial
// tree prunes kernels whose upper bound cannot improve the current value.
// Unlike graph-path distances, this field stays continuous across skinny faces.
fn spread(values: &mut [f64], original: &TriMesh, locked: &[bool], radius: f64) {
    let mut seeds: Vec<_> = values
        .iter()
        .enumerate()
        .filter(|&(v, a)| !locked[v] && *a > 0.00001)
        .map(|(v, &amplitude)| Kernel {
            point: original.positions[v],
            amplitude,
        })
        .collect();
    if seeds.is_empty() {
        values.fill(0.0);
        return;
    }
    let tree = KernelTree::build(&mut seeds, 0);
    values.par_iter_mut().enumerate().for_each(|(v, a)| {
        if locked[v] {
            *a = 0.0;
        } else {
            tree.query(original.positions[v], radius, &seeds, a);
        }
    });
}
struct Thickness<'a> {
    inner: &'a InnerSurface,
    bvh: &'a Bvh,
    margin: Vec<DVec3>,
    axis: DVec3,
    params: &'a CrownParams,
    cache: Vec<Option<ThicknessFace>>,
}

#[derive(Clone, Copy)]
struct ThicknessFace {
    positions: [DVec3; 3],
    normals: [DVec3; 3],
    result: FaceThickness,
}

#[derive(Clone, Copy)]
struct FaceThickness {
    /// Smallest clearance over the measured samples.
    minimum: f64,
    /// Largest shortfall against the required thickness, never below 0.
    deficit: f64,
    /// Lower bound on the clearance of the samples left unmeasured because it
    /// meets any thickness they may require.
    skipped: f64,
}

impl FaceThickness {
    const NONE: Self = Self {
        minimum: f64::INFINITY,
        deficit: 0.0,
        skipped: f64::INFINITY,
    };

    fn merge(self, other: Self) -> Self {
        Self {
            minimum: self.minimum.min(other.minimum),
            deficit: self.deficit.max(other.deficit),
            skipped: self.skipped.min(other.skipped),
        }
    }
}

impl Thickness<'_> {
    /// Smallest clearance and largest shortfall. Identical quadrature and
    /// normal interpolation to the crown builder.
    fn measure(&mut self, outer: &TriMesh) -> (f64, f64) {
        let quick = self.pass(outer, true);
        if quick.minimum <= quick.skipped {
            return (quick.minimum, quick.deficit);
        }
        // The thinnest spot may be among the samples left out.
        self.cache.clear();
        let full = self.pass(outer, false);
        self.cache.clear();
        (full.minimum, full.deficit)
    }

    fn pass(&mut self, outer: &TriMesh, skip: bool) -> FaceThickness {
        let normals = outer.vertex_normals();
        self.cache.resize(outer.triangles.len(), None);
        let mut cache = std::mem::take(&mut self.cache);
        let this = &*self;
        let result = outer
            .triangles
            .par_iter()
            .zip(cache.par_iter_mut())
            .map(|(tri, cache)| {
                let p = tri.map(|v| outer.positions[v as usize]);
                let n = tri.map(|v| normals[v as usize]);
                if let Some(cached) = cache
                    && cached.positions == p
                    && cached.normals == n
                {
                    return cached.result;
                }
                let result = this.face(p, n, skip);
                *cache = Some(ThicknessFace {
                    positions: p,
                    normals: n,
                    result,
                });
                result
            })
            .reduce(|| FaceThickness::NONE, FaceThickness::merge);
        self.cache = cache;
        result
    }

    /// The most any point with this normal may need, near the margin or not.
    fn most_required(&self, normal: DVec3) -> f64 {
        let full = self.params.full_thickness(normal, self.axis);
        full.max(self.params.margin_thickness)
    }

    /// One query at the centre bounds the clearance of every sample from both
    /// sides. The lower bound settles, without a query of its own, a sample
    /// that is thick enough whatever its distance from the margin; the upper
    /// one shortens the other queries. Neither changes a measured value.
    fn face(&self, p: [DVec3; 3], n: [DVec3; 3], skip: bool) -> FaceThickness {
        const ROUNDING: f64 = 1e-9;
        let mut result = FaceThickness::NONE;
        let centre = (p[0] + p[1] + p[2]) / 3.0;
        let clearance = self
            .bvh
            .closest_point(&self.inner.mesh, centre)
            .unwrap()
            .distance;
        for w in face_samples(p) {
            let point = p[0] * w[0] + p[1] * w[1] + p[2] * w[2];
            let normal = (n[0] * w[0] + n[1] * w[1] + n[2] * w[2]).normalize();
            let inside = self
                .bvh
                .raycast(&self.inner.mesh, point + self.axis * 1e-8, self.axis)
                .is_some();
            let away = point.distance(centre);
            let at_least = clearance - away - ROUNDING;
            if skip && !inside && at_least >= self.most_required(normal) {
                result.skipped = result.skipped.min(at_least);
                continue;
            }
            let hit = self
                .bvh
                .closest_point_within(&self.inner.mesh, point, clearance + away + ROUNDING)
                .unwrap();
            let d = if inside { -hit.distance } else { hit.distance };
            result.minimum = result.minimum.min(d);
            result.deficit = result.deficit.max(
                self.params
                    .required_thickness(hit.point, normal, self.axis, &self.margin)
                    - d,
            );
        }
        result
    }
}

#[derive(Clone, Copy)]
struct ScanFace {
    positions: [DVec3; 3],
    corrections: [f64; 3],
    minimum: f64,
}

struct Scan<'a> {
    mesh: &'a TriMesh,
    bvh: Bvh,
    target: f64,
    grow: bool,
    faces: Vec<Option<ScanFace>>,
    vertices: Vec<(DVec3, (f64, DVec3))>,
}

struct ContactField {
    queries: Vec<(f64, DVec3)>,
    amounts: Vec<f64>,
    minimum: f64,
}

impl Scan<'_> {
    fn inspect(&mut self, outer: &TriMesh, locked: &[bool], solid: &Solid) -> ContactField {
        self.vertices
            .resize(outer.positions.len(), (DVec3::NAN, (f64::NAN, DVec3::ZERO)));
        self.vertices
            .par_iter_mut()
            .zip(&outer.positions)
            .for_each(|(cached, &p)| {
                if cached.0 != p {
                    *cached = (p, distance(p, self.mesh, &self.bvh, Some(solid)));
                }
            });
        let queries: Vec<_> = self.vertices.iter().map(|v| v.1).collect();
        let mut amounts: Vec<_> = queries
            .iter()
            .map(|q| (self.target - q.0).max(0.0))
            .collect();
        self.faces.resize(outer.triangles.len(), None);
        // Cache validity depends on positions only: the other scan and target
        // stay fixed, and closest-point gradients do not use crown normals.
        // The inside test does see the whole crown, but a sample's closest
        // scan point is close to the sample, so moves elsewhere rarely change
        // its sign; the final report clears the caches and measures afresh.
        self.faces
            .par_iter_mut()
            .zip(&outer.triangles)
            .for_each(|(cache, tri)| {
                let p = tri.map(|v| outer.positions[v as usize]);
                if cache.is_some_and(|c| c.positions == p) {
                    return;
                }
                let mut corrections = [0.0_f64; 3];
                let mut minimum = f64::INFINITY;
                for w in face_samples(p) {
                    let point = p[0] * w[0] + p[1] * w[1] + p[2] * w[2];
                    let (d, gradient) = distance(point, self.mesh, &self.bvh, Some(solid));
                    minimum = minimum.min(d);
                    let missing = self.target - d;
                    if missing <= 0.0001 {
                        continue;
                    }
                    let slopes = tri.map(|v| queries[v as usize].1.dot(gradient).max(0.0));
                    let covered: f64 = (0..3)
                        .map(|i| w[i] * amounts[tri[i] as usize] * slopes[i])
                        .sum();
                    let denominator: f64 = (0..3)
                        .filter(|&i| !locked[tri[i] as usize])
                        .map(|i| (w[i] * slopes[i]).powi(2))
                        .sum();
                    if denominator > 1e-12 {
                        for i in 0..3 {
                            corrections[i] = corrections[i]
                                .max((missing - covered).max(0.0) * w[i] * slopes[i] / denominator);
                        }
                    }
                }
                *cache = Some(ScanFace {
                    positions: p,
                    corrections,
                    minimum,
                });
            });
        let mut minimum = f64::INFINITY;
        for (tri, cache) in outer.triangles.iter().zip(&self.faces) {
            let face = cache.unwrap();
            minimum = minimum.min(face.minimum);
            for (&vertex, &correction) in tri.iter().zip(&face.corrections) {
                let v = vertex as usize;
                amounts[v] = amounts[v].max((self.target - queries[v].0).max(0.0) + correction);
            }
        }
        ContactField {
            queries,
            amounts,
            minimum,
        }
    }

    fn proposal(
        &mut self,
        outer: &TriMesh,
        original: &TriMesh,
        locked: &[bool],
        adapt: &AdaptParams,
        solid: &Solid,
    ) -> Vec<DVec3> {
        let ContactField {
            queries,
            mut amounts,
            minimum,
        } = self.inspect(outer, locked, solid);
        let growing = self.grow && minimum > self.target + 0.0001;
        if growing
            && let Some((v, q)) = queries
                .iter()
                .enumerate()
                .filter(|(v, _)| !locked[*v])
                .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
        {
            // A gap wider than `max_move` still closes as far as allowed.
            amounts[v] = (q.0 - self.target).min(adapt.max_move);
        }
        spread(&mut amounts, original, locked, adapt.influence_radius);
        amounts
            .into_iter()
            .zip(queries)
            .enumerate()
            .map(|(v, (a, q))| {
                if locked[v] || a <= 0.00001 {
                    DVec3::ZERO
                } else {
                    q.1 * a.min(adapt.max_move) * if growing { -1.0 } else { 1.0 }
                }
            })
            .collect()
    }
}
/// Adapt the outer cap, preserving inner and cervical vertices bit-for-bit.
/// Input must be an unmodified `build_crown` assembly for this `inner` (or an
/// earlier adaptation). Invalid inputs/errors leave the entire crown unchanged.
/// Unreachable or conflicting contacts retain their measured residual distances;
/// a proximal gap wider than `max_move` closes by `max_move`.
/// A conservative line search stops at the first thickness/fold constraint;
/// this does not promise a global optimum for mutually incompatible scans.
#[allow(clippy::too_many_arguments)]
pub fn adapt_to_neighbours(
    crown: &mut Crown,
    inner: &InnerSurface,
    params: &CrownParams,
    adapt: &AdaptParams,
    mesial: Option<&TriMesh>,
    distal: Option<&TriMesh>,
    antagonist: Option<&TriMesh>,
) -> Result<AdaptReport, DesignError> {
    if !adapt.proximal_contact.is_finite()
        || !adapt.occlusal_clearance.is_finite()
        || !adapt.influence_radius.is_finite()
        || adapt.influence_radius <= 0.0
        || !adapt.max_move.is_finite()
        || adapt.max_move < 0.0
        || [
            params.margin_thickness,
            params.min_wall,
            params.min_occlusal,
            params.thickness_ramp,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
        || params.margin_thickness > params.min_wall.min(params.min_occlusal)
    {
        return Err(DesignError::InvalidParameter("contact adaptation controls"));
    }
    validate_mesh(&crown.mesh)?;
    validate_mesh(&inner.mesh)?;
    for scan in [mesial, distal, antagonist].into_iter().flatten() {
        validate_mesh(scan)?;
    }
    let axis = unit_axis(inner.axis)?;
    let inner_edges = validate_surface(&inner.mesh, &inner.boundary)?;
    let offset = inner.mesh.positions.len();
    if crown.mesh.positions.len() <= offset
        || crown.mesh.positions[..offset] != inner.mesh.positions
        || !crown.mesh.triangles.starts_with(&inner.mesh.triangles)
        || crown.margin_vertices != inner.boundary
        || !crown.mesh.is_closed()
        || !crown.mesh.is_consistently_oriented()
        || crown.mesh.signed_volume() <= 0.0
    {
        return Err(DesignError::InvalidCrownSurface);
    }
    let mut outer = TriMesh::new(
        crown.mesh.positions[offset..].to_vec(),
        crown
            .mesh
            .triangles
            .iter()
            .filter(|t| t.iter().all(|&v| v as usize >= offset))
            .map(|t| t.map(|v| v - offset as u32))
            .collect(),
    );
    let loops = outer.boundary_loops();
    if loops.len() != 1 {
        return Err(DesignError::InvalidCrownSurface);
    }
    let edges = validate_surface(&outer, &loops[0])?;
    let original = outer.clone();
    let mut locked = vec![false; outer.positions.len()];
    for &v in &loops[0] {
        locked[v as usize] = true;
    }
    let reference: Vec<_> = (0..outer.triangles.len())
        .map(|i| outer.triangle_cross(i))
        .collect();
    // The shallowest pole on the axis, from the margin centroid down, that
    // certifies the input: a crown whose band was grown by [`contact_band`]
    // can need one below the centroid.
    let center = centroid(&inner.mesh, &inner.boundary).unwrap();
    let polar = pole_origins(center, axis, crown)
        .map(|origin| Polar {
            origin,
            x: DVec3::X,
            y: DVec3::Y,
            z: axis,
        })
        .find(|&polar| check_faces(&outer, &reference, polar).is_ok())
        .ok_or(DesignError::CrownIntersection)?;
    let inner_bvh = Bvh::build(&inner.mesh);
    let mut thickness = Thickness {
        inner,
        bvh: &inner_bvh,
        margin: inner
            .boundary
            .iter()
            .map(|&v| inner.mesh.positions[v as usize])
            .collect(),
        axis,
        params,
        cache: Vec::new(),
    };
    let initial = thickness.measure(&outer);
    if initial.1 > 0.001 {
        return Err(DesignError::CrownThickness { deficit: initial.1 });
    }
    let mut scans: Vec<_> = [mesial, distal, antagonist]
        .into_iter()
        .enumerate()
        .map(|(i, mesh)| {
            mesh.map(|mesh| Scan {
                mesh,
                bvh: Bvh::build(mesh),
                target: if i == 2 {
                    adapt.occlusal_clearance
                } else {
                    adapt.proximal_contact
                },
                grow: i != 2,
                faces: Vec::new(),
                vertices: Vec::new(),
            })
        })
        .collect();

    // The current closed crown, whose inside decides penetration signs: its
    // faces outside the intaglio, which alone move.
    let mut shell = shell_of(&crown.mesh, offset, inner.mesh.triangles.len());
    let cap = outer.positions.len();
    let mut thickness_ok = true;
    let mut minimum = initial.0;
    for _ in 0..8 {
        let mut progress = 0.0_f64;
        for scan in scans.iter_mut().flatten() {
            shell.positions[..cap].copy_from_slice(&outer.positions);
            let solid = Solid::assembled(&inner.mesh, &inner_bvh, &shell)
                .ok_or(DesignError::InvalidCrownSurface)?;
            let moves = scan.proposal(&outer, &original, &locked, adapt, &solid);
            let previous = outer.positions.clone();
            let proposed: Vec<_> = previous
                .iter()
                .zip(&moves)
                .zip(&original.positions)
                .map(|((&p, &d), &start)| {
                    if d == DVec3::ZERO {
                        p
                    } else {
                        start + (p + d - start).clamp_length_max(adapt.max_move)
                    }
                })
                .collect();
            if previous
                .iter()
                .zip(&proposed)
                .all(|(a, b)| a.distance(*b) < 1e-7)
            {
                continue;
            }
            let mut lo = 0.0;
            let mut hi = 1.0;
            let mut alpha = 1.0;
            let mut accepted_min = minimum;
            // First try the whole field; bisect only when a safety constraint binds.
            for _ in 0..13 {
                for v in 0..previous.len() {
                    outer.positions[v] = if proposed[v] == previous[v] {
                        previous[v]
                    } else {
                        previous[v].lerp(proposed[v], alpha)
                    };
                }
                let valid_faces = check_faces(&outer, &reference, polar).is_ok();
                let measured = if valid_faces {
                    thickness.measure(&outer)
                } else {
                    (0.0, f64::INFINITY)
                };
                if valid_faces && measured.1 <= 0.001 {
                    lo = alpha;
                    accepted_min = measured.0;
                    if alpha == 1.0 {
                        break;
                    }
                } else {
                    if valid_faces {
                        thickness_ok = false;
                    }
                    hi = alpha;
                }
                alpha = (lo + hi) * 0.5;
            }
            for v in 0..previous.len() {
                outer.positions[v] = if lo == 0.0 || proposed[v] == previous[v] {
                    previous[v]
                } else {
                    previous[v].lerp(proposed[v], lo)
                };
                progress = progress.max(previous[v].distance(outer.positions[v]));
            }
            minimum = accepted_min;
        }
        if progress < 0.0001 {
            break;
        }
    }
    check_faces(&outer, &reference, polar)?;
    check_crossings(&outer, &inner.mesh, &inner_bvh, &edges, &inner_edges)?;
    shell.positions[..cap].copy_from_slice(&outer.positions);
    let solid = Solid::assembled(&inner.mesh, &inner_bvh, &shell)
        .ok_or(DesignError::InvalidCrownSurface)?;
    // Signs depend on the whole crown, so the report measures afresh.
    let distances: Vec<_> = scans
        .iter_mut()
        .map(|s| {
            s.as_mut().map(|s| {
                s.faces.clear();
                s.vertices.clear();
                s.inspect(&outer, &locked, &solid).minimum
            })
        })
        .collect();
    if scans.iter().zip(&distances).all(|(scan, measured)| {
        scan.as_ref().is_none_or(|s| {
            measured.is_some_and(|d| {
                if s.grow {
                    (d - s.target).abs() <= CONTACT_TOLERANCE_MM
                } else {
                    d >= s.target - CONTACT_TOLERANCE_MM
                }
            })
        })
    }) {
        thickness_ok = true;
    }
    let moved_area = original
        .triangles
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            t.iter()
                .any(|&v| original.positions[v as usize] != outer.positions[v as usize])
        })
        .map(|(i, _)| original.triangle_cross(i).length() * 0.5)
        .sum();
    // Commit only after every geometric check succeeds.
    let mut result = crown.mesh.clone();
    result.positions[offset..].copy_from_slice(&outer.positions);
    if result.signed_volume() <= 0.0 {
        return Err(DesignError::CrownIntersection);
    }
    crown.mesh = result;
    crown.report.min_thickness = minimum;
    Ok(AdaptReport {
        mesial_contact: distances[0],
        distal_contact: distances[1],
        min_occlusal_distance: distances[2],
        moved_area,
        thickness_ok,
    })
}

/// Height slice (mm) of the contact height search in [`contact_band`].
const CONTACT_SLICE: f64 = 0.25;
/// Share of `max_bulge` a contact height candidate may need: the radial gap
/// of a slice underestimates the distance the band has to cover (pole rays
/// tilt up), so a candidate at the full limit tends to stay open.
const CONTACT_REACH: f64 = 0.85;

/// Step (mm) of the bulge march in [`contact_band`].
const MARCH_STEP: f64 = 0.1;

/// Candidate pole depths (mm below the margin centroid, along the axis), shallowest first.
fn pole_depths() -> impl Iterator<Item = f64> {
    (0..=24).map(|k| 0.25 * f64::from(k))
}

/// Pole candidates for certifying `crown`'s cap: from the margin centroid down,
/// then the pole [`super::build_crown`] certified it about. The latter can lie
/// beside the centroid (margin not star-shaped about it) or above it (deep
/// scallop), where no pole on the way down would do.
fn pole_origins(center: DVec3, axis: DVec3, crown: &Crown) -> impl Iterator<Item = DVec3> {
    let built = crown.report.pole;
    pole_depths()
        .map(move |depth| center - axis * depth)
        .chain((built.is_finite() && built != DVec3::ZERO).then_some(built))
}

/// Proximal contour of the cervical band, in mm.
#[derive(Clone, Copy, Debug)]
pub struct ContactBand {
    /// Desired minimum signed distance to each neighbour; negative means light contact.
    pub target: f64,
    /// Arc half-width, at the contact radius, over which the bulge fades around the axis.
    pub width: f64,
    /// Axial span above the contact height over which the bulge fades out.
    pub fade: f64,
    /// Largest displacement of any vertex.
    pub max_bulge: f64,
    /// Emergence profile limit: within `emergence_height` mm above the
    /// cervical loop a vertex moves out at most `slope · h` (mm per mm of
    /// height `h`); above it the cap keeps rising at 1 mm per mm, so the
    /// profile stays continuous. `None` — no limit (only `max_bulge`). On a
    /// low preparation the band would otherwise bulge out right above the
    /// margin (overcontour).
    pub max_emergence_slope: Option<f64>,
    /// Height above the cervical loop governed by `max_emergence_slope` (mm).
    pub emergence_height: f64,
    /// Lowest contact height as a fraction of the local crown height: the
    /// highest outer vertex above the cervical loop within half the band
    /// width of the contact's angle (the proximal marginal ridge). Clinically
    /// the proximal contact of a posterior tooth sits in the occlusal third or
    /// at the junction of the occlusal and middle thirds, so about 0.6–0.7.
    /// A fraction rather than millimetres, because the crown height over the
    /// proximal margin ranges from ~3 mm on a short preparation to ~7 mm, and
    /// a fixed height is either too low on a tall crown or reaches the ridge
    /// on a short one. The band then rises gently from the loop to the
    /// contact (smoothstep, flat at the loop) and fades out above it before
    /// the ridge. `None` — the contact sits where the neighbour comes closest
    /// to the axis (on a low preparation often right above the margin).
    pub contact_height_ratio: Option<f64>,
}

impl Default for ContactBand {
    fn default() -> Self {
        Self {
            target: -0.02,
            width: 3.0,
            fade: 2.5,
            max_bulge: 1.5,
            max_emergence_slope: None,
            emergence_height: 1.0,
            contact_height_ratio: None,
        }
    }
}

/// Residual distances after [`contact_band`]; `None` where no neighbour was given.
#[derive(Clone, Copy, Debug, Default)]
pub struct ContactBandReport {
    pub mesial_contact: Option<f64>,
    pub distal_contact: Option<f64>,
    /// Displacement of the mesial and distal contact points (0 when untouched).
    pub mesial_bulge: f64,
    pub distal_bulge: f64,
    /// Whether the emergence limit held some vertex below `bulge · weight`
    /// (the contact may then stay open: the report keeps the residual gap).
    pub mesial_emergence_capped: bool,
    pub distal_emergence_capped: bool,
    /// Contact height above the cervical loop the band peaked at (mm; 0 when untouched).
    pub mesial_contact_height: f64,
    pub distal_contact_height: f64,
}

/// Grow the cervical band of a `build_crown` assembly toward its neighbours.
///
/// On a low preparation the proximal contact sits about 1 mm above the margin,
/// where the cap's shape is set by the fitted cervical loop, not by the library
/// tooth: scaling the template does not move it and the compact bump of
/// [`adapt_to_neighbours`] folds the steep band next to the locked loop. Here
/// the emergence profile itself is reshaped: every outer vertex moves along
/// its own unit ray from the certificate pole by `A·a(arc)·h(height)`, where
/// `h` rises by smoothstep from 0 on the cervical loop to
/// 1 at the contact height (where the neighbour comes closest to the axis near
/// the crown's closest point) and falls back to 0 over `fade` above it, and `a`
/// fades over `width` of arc around the axis. `A` is bisected until the
/// minimum signed distance (vertices and face samples) meets `target` within
/// 5 µm. Moving along pole rays scales each face's radial Jacobian
/// det(a, b, c) by positive factors, so the radial certificate of the crown
/// builder holds exactly; a face may still turn more than 90° from its input
/// normal (as after fitting in `build_crown`) and is certified by the radial
/// Jacobian alone. No thickness deficit and no crossing of the intaglio are
/// allowed. A gap wider than `max_bulge` closes by
/// `max_bulge`; a side already at or inside its target is left to
/// [`adapt_to_neighbours`]. Inner and cervical vertices stay bit-for-bit; on
/// error the crown is unchanged.
pub fn contact_band(
    crown: &mut Crown,
    inner: &InnerSurface,
    params: &CrownParams,
    band: &ContactBand,
    mesial: Option<&TriMesh>,
    distal: Option<&TriMesh>,
) -> Result<ContactBandReport, DesignError> {
    contact_band_guarded(crown, inner, params, band, mesial, distal, [None, None])
}

/// [`contact_band`] with obstacles: for each side, the whole neighbour around
/// the contact. The signed distance needs a patch that faces the crown (the
/// sign comes from the nearest face normal), so the measured neighbour lacks
/// its ridge and top; a large bulge could pass through them unseen. No vertex
/// may travel along its ray across an obstacle face by more than the contact
/// depth (`-target`) plus 0.03 mm; the bulge stops growing before that.
pub fn contact_band_guarded(
    crown: &mut Crown,
    inner: &InnerSurface,
    params: &CrownParams,
    band: &ContactBand,
    mesial: Option<&TriMesh>,
    distal: Option<&TriMesh>,
    obstacles: [Option<&TriMesh>; 2],
) -> Result<ContactBandReport, DesignError> {
    if [
        band.target,
        band.width,
        band.fade,
        band.max_bulge,
        band.emergence_height,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || band.width <= 0.0
        || band.fade <= 0.0
        || band.max_bulge < 0.0
        || band.emergence_height < 0.0
        || band
            .max_emergence_slope
            .is_some_and(|k| !k.is_finite() || k < 0.0)
        || band
            .contact_height_ratio
            .is_some_and(|r| !(0.0..=0.9).contains(&r))
    {
        return Err(DesignError::InvalidParameter("contact band controls"));
    }
    validate_mesh(&crown.mesh)?;
    validate_mesh(&inner.mesh)?;
    for scan in [mesial, distal].into_iter().chain(obstacles).flatten() {
        validate_mesh(scan)?;
    }
    let axis = unit_axis(inner.axis)?;
    let inner_edges = validate_surface(&inner.mesh, &inner.boundary)?;
    let offset = inner.mesh.positions.len();
    if crown.mesh.positions.len() <= offset
        || crown.mesh.positions[..offset] != inner.mesh.positions
        || !crown.mesh.triangles.starts_with(&inner.mesh.triangles)
        || crown.margin_vertices != inner.boundary
        || !crown.mesh.is_closed()
        || !crown.mesh.is_consistently_oriented()
        || crown.mesh.signed_volume() <= 0.0
    {
        return Err(DesignError::InvalidCrownSurface);
    }
    let mut outer = TriMesh::new(
        crown.mesh.positions[offset..].to_vec(),
        crown
            .mesh
            .triangles
            .iter()
            .filter(|t| t.iter().all(|&v| v as usize >= offset))
            .map(|t| t.map(|v| v - offset as u32))
            .collect(),
    );
    let loops = outer.boundary_loops();
    if loops.len() != 1 {
        return Err(DesignError::InvalidCrownSurface);
    }
    let edges = validate_surface(&outer, &loops[0])?;
    let mut locked = vec![false; outer.positions.len()];
    for &v in &loops[0] {
        locked[v as usize] = true;
    }
    let reference: Vec<_> = (0..outer.triangles.len())
        .map(|i| outer.triangle_cross(i))
        .collect();
    let (x, y, _) = super::frame(axis, DVec3::X).or_else(|_| super::frame(axis, DVec3::Y))?;
    // Any pole that certifies the input cap proves it radially single-valued;
    // take the shallowest on the axis, from the margin centroid down (deeper
    // poles tilt the rays and lift the band as it grows).
    let center = centroid(&inner.mesh, &inner.boundary).unwrap();
    let polar = pole_origins(center, axis, crown)
        .map(|origin| Polar {
            origin,
            x,
            y,
            z: axis,
        })
        .find(|&polar| check_faces(&outer, &reference, polar).is_ok())
        .ok_or(DesignError::CrownIntersection)?;
    // Height of every outer vertex above the cervical loop at its own angle.
    let cervical = polar.ordered(&outer, &loops[0])?;
    let heights: Vec<f64> = outer
        .positions
        .iter()
        .map(|&p| {
            let angle = polar.angle(p);
            let (a, b) = super::bracket(&cervical, angle);
            let (pa, pb) = (
                outer.positions[cervical[a].1 as usize],
                outer.positions[cervical[b].1 as usize],
            );
            let base = pa.lerp(pb, super::angular_fraction(polar, pa, pb, angle));
            (p - base).dot(axis)
        })
        .collect();
    let inner_bvh = Bvh::build(&inner.mesh);
    let mut thickness = Thickness {
        inner,
        bvh: &inner_bvh,
        margin: inner
            .boundary
            .iter()
            .map(|&v| inner.mesh.positions[v as usize])
            .collect(),
        axis,
        params,
        cache: Vec::new(),
    };
    if thickness.measure(&outer).1 > 0.001 {
        return Err(DesignError::CrownThickness {
            deficit: thickness.measure(&outer).1,
        });
    }
    let mut shell = shell_of(&crown.mesh, offset, inner.mesh.triangles.len());
    let cap = outer.positions.len();
    let mut report = ContactBandReport::default();
    for (side, scan) in [mesial, distal].into_iter().enumerate() {
        let Some(scan) = scan else { continue };
        let bvh = Bvh::build(scan);
        shell.positions[..cap].copy_from_slice(&outer.positions);
        let base = outer.positions.clone();
        let triangles = outer.triangles.clone();
        // Minimum signed distance over vertices and the samples of faces that
        // touch a moved vertex (all faces when nothing moved yet).
        let gap = |positions: &[DVec3], moved: &[bool]| -> Option<f64> {
            let mut shell = shell.clone();
            shell.positions[..cap].copy_from_slice(positions);
            let solid = Solid::assembled(&inner.mesh, &inner_bvh, &shell)?;
            let vertices = positions
                .par_iter()
                .map(|&p| distance(p, scan, &bvh, Some(&solid)).0)
                .reduce(|| f64::INFINITY, f64::min);
            let faces = triangles
                .par_iter()
                .filter(|t| moved.is_empty() || t.iter().any(|&v| moved[v as usize]))
                .map(|t| {
                    let p = t.map(|v| positions[v as usize]);
                    face_samples(p)
                        .map(|w| {
                            let q = p[0] * w[0] + p[1] * w[1] + p[2] * w[2];
                            distance(q, scan, &bvh, Some(&solid)).0
                        })
                        .fold(f64::INFINITY, f64::min)
                })
                .reduce(|| f64::INFINITY, f64::min);
            Some(vertices.min(faces))
        };
        let solid = Solid::assembled(&inner.mesh, &inner_bvh, &shell)
            .ok_or(DesignError::InvalidCrownSurface)?;
        let Some((seed, start)) = (0..base.len())
            .filter(|&v| !locked[v])
            .map(|v| (v, distance(base[v], scan, &bvh, Some(&solid)).0))
            .filter(|v| v.1.is_finite())
            .min_by(|a, b| a.1.total_cmp(&b.1))
        else {
            continue;
        };
        let measured = gap(&base, &[]).unwrap_or(start);
        let mut residual = measured;
        let mut bulge = 0.0;
        let mut capped = false;
        let mut contact_height = 0.0;
        if measured > band.target + 0.005 {
            let seed_angle = polar.angle(base[seed]);
            let seed_radius = (base[seed] - polar.origin).reject_from(axis).length();
            let turn = |p: DVec3| {
                (polar.angle(p) - seed_angle + std::f64::consts::PI)
                    .rem_euclid(std::f64::consts::TAU)
                    - std::f64::consts::PI
            };
            let height_at = |p: DVec3| {
                let angle = polar.angle(p);
                let (a, b) = super::bracket(&cervical, angle);
                let (pa, pb) = (base[cervical[a].1 as usize], base[cervical[b].1 as usize]);
                (p - pa.lerp(pb, super::angular_fraction(polar, pa, pb, angle))).dot(axis)
            };
            // Contact height: where the neighbour, within half the band width
            // of the seed's angle, comes closest to the axis. The crown's own
            // closest point can sit right on the locked loop, where growing
            // out would overhang.
            let window = 0.5 * band.width / seed_radius.max(1.0);
            let contact = scan
                .positions
                .iter()
                .filter(|&&q| turn(q).abs() <= window)
                .map(|&q| ((q - polar.origin).reject_from(axis).length(), height_at(q)))
                .filter(|v| v.1 > 0.0)
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map_or(heights[seed], |v| v.1)
                .max(heights[seed])
                .max(0.2);
            let (contact, fade) = match band.contact_height_ratio {
                None => (contact, band.fade),
                Some(ratio) => {
                    let radius = |p: DVec3| (p - polar.origin).reject_from(axis).length();
                    // the proximal marginal ridge: the highest vertex in the window
                    let top = base
                        .iter()
                        .enumerate()
                        .filter(|&(v, &p)| !locked[v] && turn(p).abs() <= window)
                        .map(|(v, _)| heights[v])
                        .fold(0.0, f64::max);
                    // Radial gap between the neighbour and the crown in height
                    // slices of the window: the band has to grow by about
                    // `gap` at the contact, so `gap / height` is the emergence
                    // slope it needs there.
                    let slices = (top / CONTACT_SLICE).ceil() as usize;
                    let mut near = vec![f64::INFINITY; slices];
                    let mut out = vec![f64::NEG_INFINITY; slices];
                    for &q in &scan.positions {
                        let h = height_at(q);
                        if h >= 0.0 && h < top && turn(q).abs() <= window {
                            let k = (h / CONTACT_SLICE) as usize;
                            near[k] = near[k].min(radius(q));
                        }
                    }
                    for (v, &p) in base.iter().enumerate() {
                        let h = heights[v];
                        if !locked[v] && h >= 0.0 && h < top && turn(p).abs() <= window {
                            let k = (h / CONTACT_SLICE) as usize;
                            out[k] = out[k].max(radius(p));
                        }
                    }
                    // a coarse mesh leaves slices without vertices
                    fill_gaps(&mut near);
                    fill_gaps(&mut out);
                    // (slice middle, gap); the middle rather than the neighbour's
                    // closest point keeps the contact as high as the slice allows
                    let candidates: Vec<(f64, f64)> = (0..slices)
                        .map(|k| ((k as f64 + 0.5) * CONTACT_SLICE, near[k] - out[k]))
                        .filter(|&(h, gap)| {
                            h >= 0.2 && gap.is_finite() && gap <= CONTACT_REACH * band.max_bulge
                        })
                        .collect();
                    let slope = |c: &&(f64, f64)| c.1.max(0.0) / c.0;
                    let floor = ratio * top;
                    let contact = candidates
                        .iter()
                        .filter(|c| c.0 >= floor)
                        .min_by(|a, b| slope(a).total_cmp(&slope(b)))
                        .or_else(|| {
                            candidates
                                .iter()
                                .min_by(|a, b| slope(a).total_cmp(&slope(b)))
                        })
                        .map_or(contact, |c| c.0);
                    // fade out before the ridge: pole rays there point up and
                    // would lift the occlusal table
                    (contact, band.fade.min(top - contact).max(0.5))
                }
            };
            contact_height = contact;
            let weights: Vec<f64> = base
                .iter()
                .enumerate()
                .map(|(v, &p)| {
                    if locked[v] {
                        return 0.0;
                    }
                    let around = falloff(turn(p).abs() * seed_radius / band.width);
                    let h = heights[v];
                    let along = if h <= contact {
                        let t = (h / contact).clamp(0.0, 1.0);
                        t * t * (3.0 - 2.0 * t)
                    } else {
                        falloff((h - contact) / fade)
                    };
                    around * along
                })
                .collect();
            // Each vertex moves `amount·weight` along its own unit ray from the
            // certificate pole. Next to the locked loop band faces hold the
            // pole almost in their plane; any other direction would flip them
            // at the first micrometre. (Scaling the ray to a fixed horizontal
            // part instead blows up next to the axis.)
            let pole = polar.origin - axis * 0.01;
            let rays: Vec<DVec3> = base
                .iter()
                .map(|&p| (p - pole).normalize_or_zero())
                .collect();
            // Certified by the radial Jacobian alone: the reference of each
            // face is its own ray from the pole.
            let radial_reference: Vec<DVec3> = (0..triangles.len())
                .map(|i| {
                    let [a, b, c] = outer.triangle(i);
                    (a + b + c) / 3.0 - pole
                })
                .collect();
            let moved: Vec<bool> = weights.iter().map(|&w| w > 0.0).collect();
            // Emergence limit: the largest move of each vertex at its height.
            // Any non-negative move along the pole ray keeps the radial
            // certificate, so a per-vertex cap is as safe as the common amount.
            let caps: Vec<f64> = heights
                .iter()
                .map(|&h| match band.max_emergence_slope {
                    Some(k) => {
                        let h = h.max(0.0);
                        k * h.min(band.emergence_height) + (h - band.emergence_height).max(0.0)
                    }
                    None => f64::INFINITY,
                })
                .collect();
            let shift = |amount: f64, v: usize| (amount * weights[v]).min(caps[v]);
            // How far each moved vertex may travel along its ray before it
            // crosses the obstacle deeper than the contact itself.
            let free: Vec<f64> = match obstacles[side] {
                None => vec![f64::INFINITY; base.len()],
                Some(obstacle) => {
                    let obstacle_bvh = Bvh::build(obstacle);
                    let allowance = (-band.target).max(0.0) + 0.03;
                    (0..base.len())
                        .into_par_iter()
                        .map(|v| {
                            if !moved[v] {
                                return f64::INFINITY;
                            }
                            obstacle_bvh
                                .raycast(obstacle, base[v], rays[v])
                                .map_or(f64::INFINITY, |hit| hit.t + allowance)
                        })
                        .collect()
                }
            };
            let mut trial = |amount: f64, outer: &mut TriMesh| -> Option<f64> {
                if (0..base.len()).any(|v| shift(amount, v) > free[v]) {
                    return None;
                }
                for (v, p) in outer.positions.iter_mut().enumerate() {
                    *p = base[v] + rays[v] * shift(amount, v);
                }
                if check_faces(outer, &radial_reference, polar).is_err()
                    || thickness.measure(outer).1 > 0.001
                {
                    return None;
                }
                gap(&outer.positions, &moved)
            };
            // March the bulge up in 0.1 mm steps to the first step that
            // reaches the target or fails a certificate, then bisect that
            // step. A plain bisection over the whole range can land on an
            // invalid trial early and never grow the band at all.
            let mut best = (0.0, measured);
            let (mut lo, mut hi) = (0.0, None);
            while lo < band.max_bulge {
                let amount = (lo + MARCH_STEP).min(band.max_bulge);
                match trial(amount, &mut outer) {
                    Some(d) if d > band.target + 0.005 => {
                        best = (amount, d);
                        lo = amount;
                    }
                    _ => {
                        hi = Some(amount);
                        break;
                    }
                }
            }
            if let Some(mut hi) = hi {
                for _ in 0..20 {
                    let amount = 0.5 * (lo + hi);
                    match trial(amount, &mut outer) {
                        Some(d) if d > band.target + 0.005 => {
                            best = (amount, d);
                            lo = amount;
                        }
                        Some(d) if d >= band.target - 0.005 => {
                            best = (amount, d);
                            break;
                        }
                        _ => hi = amount,
                    }
                    if hi - lo < 1e-4 {
                        break;
                    }
                }
            }
            for (v, p) in outer.positions.iter_mut().enumerate() {
                *p = base[v] + rays[v] * shift(best.0, v);
            }
            capped = (0..base.len()).any(|v| best.0 * weights[v] > caps[v] + 1e-9);
            (bulge, residual) = best;
        }
        if side == 0 {
            report.mesial_contact = Some(residual);
            report.mesial_bulge = bulge;
            report.mesial_emergence_capped = capped;
            report.mesial_contact_height = contact_height;
        } else {
            report.distal_contact = Some(residual);
            report.distal_bulge = bulge;
            report.distal_emergence_capped = capped;
            report.distal_contact_height = contact_height;
        }
    }
    if !radial_ok(&outer, polar.origin - axis * 0.01) {
        return Err(DesignError::CrownIntersection);
    }
    check_crossings(&outer, &inner.mesh, &inner_bvh, &edges, &inner_edges)?;
    let mut result = crown.mesh.clone();
    result.positions[offset..].copy_from_slice(&outer.positions);
    if result.signed_volume() <= 0.0 {
        return Err(DesignError::CrownIntersection);
    }
    crown.mesh = result;
    Ok(report)
}

/// Non-finite entries between two finite ones, linearly interpolated; the
/// ends stay as they are.
fn fill_gaps(values: &mut [f64]) {
    let known: Vec<usize> = (0..values.len())
        .filter(|&k| values[k].is_finite())
        .collect();
    for pair in known.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        for k in a + 1..b {
            let t = (k - a) as f64 / (b - a) as f64;
            values[k] = values[a] + (values[b] - values[a]) * t;
        }
    }
}

/// Positive, non-degenerate radial Jacobian of every face about `pole`.
fn radial_ok(mesh: &TriMesh, pole: DVec3) -> bool {
    (0..mesh.triangles.len()).into_par_iter().all(|i| {
        let cross = mesh.triangle_cross(i);
        let [a, b, c] = mesh.triangle(i);
        cross.is_finite()
            && cross.length_squared() >= 1e-24
            && cross.dot((a + b + c) / 3.0 - pole) > 0.0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic::crown_template;
    use crate::testutil::Lcg;
    use crate::{InnerSurfaceParams, StumpParams, auto_placement, inner_surface, prepared_stump};

    fn crown_on_a_stump() -> (InnerSurface, Crown, CrownParams) {
        let die = prepared_stump(&StumpParams {
            segments: 96,
            wall_steps: 12,
            ..Default::default()
        })
        .unwrap();
        let options = InnerSurfaceParams {
            grid_step: 0.08,
            ..Default::default()
        };
        let inner = inner_surface(&die.mesh, &die.region, &die.margin, die.axis, &options).unwrap();
        let (template, cervical) = crown_template(4.0, 5.5, 48, 14).unwrap();
        let params = CrownParams::new(0.8, 0.5);
        let mut placement = auto_placement(&inner, &template, &cervical, die.axis, None);
        placement.scale *= DVec3::new(1.35, 1.35, 1.12);
        let crown =
            super::super::build_crown(&inner, &template, &cervical, placement, &params).unwrap();
        (inner, crown, params)
    }

    /// The crown split into its fixed intaglio and the rest classifies points
    /// and measures depths as the whole closed mesh does.
    #[test]
    fn assembled_solid_matches_the_whole_crown() {
        let (inner, crown, _) = crown_on_a_stump();
        let whole = Solid::new(&crown.mesh).unwrap();
        let bvh = Bvh::build(&inner.mesh);
        let offset = inner.mesh.positions.len();
        let shell = shell_of(&crown.mesh, offset, inner.mesh.triangles.len());
        assert_eq!(
            shell.positions[..crown.mesh.positions.len() - offset],
            crown.mesh.positions[offset..]
        );
        let split = Solid::assembled(&inner.mesh, &bvh, &shell).unwrap();
        let mut rng = Lcg::new(0x501d);
        let (centre, size) = ((whole.lo + whole.hi) / 2.0, whole.hi - whole.lo);
        let mut inside = 0;
        for _ in 0..4000 {
            let u = DVec3::new(rng.unit(), rng.unit(), rng.unit()) - 0.5;
            let p = centre + u * size * 1.1;
            assert_eq!(split.contains(p), whole.contains(p), "{p}");
            assert_eq!(split.depth(p), whole.depth(p), "{p}");
            inside += usize::from(split.contains(p));
        }
        assert!((400..3600).contains(&inside), "{inside} points inside");
    }

    /// Leaving out samples that are surely thick enough changes neither the
    /// smallest clearance nor the shortfall, on a sound crown and a thin one.
    #[test]
    fn quick_thickness_equals_the_full_measurement() {
        let (inner, crown, params) = crown_on_a_stump();
        let bvh = Bvh::build(&inner.mesh);
        let offset = inner.mesh.positions.len();
        let faces = inner.mesh.triangles.len();
        let mut outer = shell_of(&crown.mesh, offset, faces);
        let cap = crown.mesh.positions.len() - offset;
        outer
            .triangles
            .retain(|t| t.iter().all(|&v| (v as usize) < cap));
        let axis = unit_axis(inner.axis).unwrap();
        let margin: Vec<DVec3> = inner
            .boundary
            .iter()
            .map(|&v| inner.mesh.positions[v as usize])
            .collect();
        let mut skipped = false;
        for sink in [0.0, 0.3, 0.9, 1.6] {
            for p in &mut outer.positions {
                *p -= axis * sink;
            }
            let mut thickness = Thickness {
                inner: &inner,
                bvh: &bvh,
                margin: margin.clone(),
                axis,
                params: &params,
                cache: Vec::new(),
            };
            let full = thickness.pass(&outer, false);
            thickness.cache.clear();
            skipped |= thickness.pass(&outer, true).skipped.is_finite();
            thickness.cache.clear();
            assert_eq!(thickness.measure(&outer), (full.minimum, full.deficit));
            for p in &mut outer.positions {
                *p += axis * sink;
            }
        }
        assert!(skipped, "nothing was left out");
    }
}
