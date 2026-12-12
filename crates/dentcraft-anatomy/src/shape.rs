//! Internal surface machinery for the parametric crown library.
//!
//! One crown is a single regular grid: `n` columns (angular, counter-clockwise seen from the
//! occlusal side, column 0 exactly at the facial midline) of `m` rows (cervical to occlusal)
//! plus a pole fan that closes the occlusal side. Each column has three parts:
//!
//! - **Wall**: from the cervical outline to the height-of-contour outline. Both outlines are
//!   ray-cast from the origin, so the wall is a radial graph and cannot fold. The radial blend
//!   `Oc + sin(pi/2 t)(O - Oc)` puts the widest point exactly at the height of contour, where
//!   the silhouette has a vertical tangent.
//! - **Shoulder**: from the height-of-contour outline `O` to the occlusal rim `R`, both on the
//!   same ray. Height `z = z_hoc + phi(D_R - z_hoc)` with `phi = (1 - (1 - lambda)^a)^(1/b)`,
//!   which leaves the wall vertically and arrives at the rim horizontally; a small cubic term
//!   matches the table's radial slope at the rim so no crease runs around the crown.
//! - **Table**: from `R` to the pole. `R` lies on a ray from the pole, so the whole table is a
//!   graph over XY and cannot self-intersect. Its height is the anatomical field `D`, guarded
//!   to stay at least `0.4 mm` above the height of contour (`softplus` clamp).
//!
//! Everything above the height of contour is a graph over XY and the wall/shoulder are radial
//! graphs on strictly shrinking radii, so the surface has no self-intersections by
//! construction.

use glam::DVec3;

pub(crate) const TAU: f64 = std::f64::consts::TAU;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// Smooth maximum (log-sum-exp) with sharpness `k` in 1/mm.
pub(crate) fn softmax(values: &[f64], k: f64) -> f64 {
    let m = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    m + values.iter().map(|v| (k * (v - m)).exp()).sum::<f64>().ln() / k
}

/// `ln(1 + e^{k x}) / k`: near 0 well below zero, near `x` above.
pub(crate) fn softplus(x: f64, k: f64) -> f64 {
    if k * x > 30.0 {
        x
    } else {
        (1.0 + (k * x).exp()).ln() / k
    }
}

/// `|x|` with the corner rounded at scale `eps`.
pub(crate) fn softabs(x: f64, eps: f64) -> f64 {
    (x * x + eps * eps).sqrt() - eps
}

pub(crate) fn wrap_angle(x: f64) -> f64 {
    let r = (x + std::f64::consts::PI).rem_euclid(TAU) - std::f64::consts::PI;
    if r > std::f64::consts::PI - 1e-12 {
        -std::f64::consts::PI
    } else {
        r
    }
}

/// Weights of the mesial, distal, facial and lingual directions at angle `theta`
/// (0 = mesial, pi/2 = facial). The four weights sum to 1 for every angle.
pub(crate) fn side_weights(theta: f64) -> [f64; 4] {
    let (c, s) = (theta.cos(), theta.sin());
    [
        c.max(0.0) * c.max(0.0),
        (-c).max(0.0) * (-c).max(0.0),
        s.max(0.0) * s.max(0.0),
        (-s).max(0.0) * (-s).max(0.0),
    ]
}

// ---------------------------------------------------------------------------
// Outlines
// ---------------------------------------------------------------------------

/// Tuning of one horizontal outline (cervical or height-of-contour).
#[derive(Clone, Copy, Debug)]
pub(crate) struct OutlineParams {
    /// Half mesiodistal extents, mesial and distal of the origin, before exact scaling.
    pub a_m: f64,
    pub a_d: f64,
    /// Half buccolingual extents, facial and lingual.
    pub b_f: f64,
    pub b_l: f64,
    /// Superellipse exponents of the facial and lingual halves (2 = ellipse, more = squarer).
    pub n_f: f64,
    pub n_l: f64,
    /// Mesiodistal narrowing toward the lingual (fraction of the mesiodistal width).
    pub taper_x: f64,
    /// Buccolingual narrowing toward the distal.
    pub taper_y: f64,
    /// Millimetres the lingual half slides along +X (positive = mesial, negative = distal).
    pub shear: f64,
}

impl OutlineParams {
    /// The outline as a dense closed polyline, exactly `target_x` by `target_y` millimetres.
    fn polyline(&self, target_x: f64, target_y: f64, samples: usize) -> Vec<(f64, f64)> {
        let mut pts = Vec::with_capacity(samples);
        for k in 0..samples {
            let t = TAU * k as f64 / samples as f64;
            let (c, s) = (t.cos(), t.sin());
            let n = if s >= 0.0 { self.n_f } else { self.n_l };
            let a = if c >= 0.0 { self.a_m } else { self.a_d };
            let b = if s >= 0.0 { self.b_f } else { self.b_l };
            pts.push((
                a * c.signum() * c.abs().powf(2.0 / n),
                b * s.signum() * s.abs().powf(2.0 / n),
            ));
        }
        // Trapezoid (lingual narrowing), rhomboid shear and distal depth taper.
        let mut shaped = Vec::with_capacity(samples);
        for &(x, y) in &pts {
            let eta = ((y + self.b_l) / (self.b_f + self.b_l)).clamp(0.0, 1.0); // 0 lingual, 1 facial
            let xi = ((x + self.a_d) / (self.a_m + self.a_d)).clamp(0.0, 1.0); // 0 distal, 1 mesial
            let x = x * (1.0 - self.taper_x * (1.0 - eta)) + self.shear * (1.0 - eta);
            let y = y * (1.0 - self.taper_y * (1.0 - xi));
            shaped.push((x, y));
        }
        // Exact overall extents: the outline measures exactly target_x by target_y.
        let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for &(x, y) in &shaped {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
        let (sx, sy) = (target_x / (x1 - x0), target_y / (y1 - y0));
        shaped.iter().map(|&(x, y)| (x * sx, y * sy)).collect()
    }
}

/// A ray-castable outline: radius as a function of the angle, from a dense polyline.
pub(crate) struct Outline {
    angles: Vec<f64>,
    radii: Vec<f64>,
}

impl Outline {
    pub fn new(params: &OutlineParams, target_x: f64, target_y: f64) -> Self {
        let pts = params.polyline(target_x, target_y, 2048);
        let mut angles = Vec::with_capacity(pts.len());
        let mut radii = Vec::with_capacity(pts.len());
        for &(x, y) in &pts {
            angles.push(y.atan2(x).rem_euclid(TAU));
            radii.push((x * x + y * y).sqrt());
        }
        Self { angles, radii }
    }

    /// True when the polyline points wind once around the origin in increasing angle, i.e. the
    /// outline is star-shaped with respect to the origin and ray casting is well defined.
    pub fn is_star_shaped(&self) -> bool {
        self.angles
            .windows(2)
            .all(|w| w[1] > w[0] && (w[1] - w[0]) < 1.0)
    }

    /// Radius of the outline along the ray at `theta`.
    pub fn radial(&self, theta: f64) -> f64 {
        let t = theta.rem_euclid(TAU);
        let n = self.angles.len();
        // Binary search for the bracketing sample.
        let mut lo = 0usize;
        let mut hi = n; // angles[0] <= t (angle 0 exists); wrap case handled below
        if t < self.angles[0] {
            // Between the last sample (angle just under tau) and the first (0).
            let (a0, r0) = (self.angles[n - 1], self.radii[n - 1]);
            let span = TAU - a0 + self.angles[0];
            let f = (t + TAU - a0) / span;
            return r0 + (self.radii[0] - r0) * f;
        }
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.angles[mid] <= t {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (a0, r0) = (self.angles[lo], self.radii[lo]);
        if lo + 1 == n {
            return r0;
        }
        let (a1, r1) = (self.angles[lo + 1], self.radii[lo + 1]);
        r0 + (r1 - r0) * ((t - a0) / (a1 - a0)).clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// Height fields (the anatomical part of the surface)
// ---------------------------------------------------------------------------

/// Everything the fields need to know about the tooth being built. Units: millimetres.
pub(crate) struct FieldCtx {
    pub half_md: f64,
    pub half_bl: f64,
    pub height: f64,
    pub pole: (f64, f64),
    pub wear: f64,
    pub cusp_factor: f64,
    /// Groove and pit depth factor.
    pub groove: f64,
    /// Relief sharpness factor.
    pub sharp: f64,
    /// Incisal mamelons on incisors.
    pub mamelons: bool,
    /// Occlusal rim at the mesial, distal, facial and lingual midlines, as fractions of the half
    /// widths (the marginal ridges stand on its mesial and distal parts).
    pub rim: [f64; 4],
}

impl FieldCtx {
    /// A context with the textbook relief (no wear, default grooves and sharpness).
    pub fn reference(half_md: f64, half_bl: f64, height: f64, pole: (f64, f64)) -> Self {
        Self {
            half_md,
            half_bl,
            height,
            pole,
            wear: 0.0,
            cusp_factor: 1.0,
            groove: 1.0,
            sharp: 1.0,
            mamelons: false,
            rim: [1.0; 4],
        }
    }
}

/// One occlusal cusp: a cone with a superelliptic, anisotropic base.
///
/// `fx`/`fy` place the tip as fractions of the half mesiodistal / half buccolingual widths,
/// `z_frac` is the tip height as a fraction of the crown height, `a_long`/`b_short` are the
/// base radii in millimetres along the triangular ridge (towards the centre of the table) and
/// across it, `slope` the drop in mm per mm.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CuspSpec {
    pub name: &'static str,
    pub fx: f64,
    pub fy: f64,
    pub z_frac: f64,
    pub a_long: f64,
    pub b_short: f64,
    pub slope: f64,
}

/// An elevated segment (marginal ridges, the oblique ridge): the crest runs from
/// (`a` to `b`) (xy as fractions), its height interpolating `za` to `zb` (fractions of the
/// crown height) plus a `bump` (mm) that peaks mid-segment and fades towards the ends.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RidgeSpec {
    pub a: [f64; 2],
    pub b: [f64; 2],
    pub za: f64,
    pub zb: f64,
    pub bump: f64,
    pub sigma: f64,
}

/// A groove: a trench of `depth` mm along a segment, fading out at both ends.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GrooveSpec {
    pub a: [f64; 2],
    pub b: [f64; 2],
    pub depth: f64,
    pub sigma: f64,
}

/// A local elevation (`height` > 0) or depression (`height` < 0) with gaussian extent.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlobSpec {
    pub at: [f64; 2],
    pub height: f64,
    pub sx: f64,
    pub sy: f64,
}

/// A tubercle on the shoulder (the cusp of Carabelli): a raised bump of the sloping shoulder
/// centred on angle `theta` at shoulder parameter `lambda` (0 = height of contour, 1 =
/// occlusal rim), `height` mm at its centre. Only `z` changes, so each shoulder column stays a
/// graph over its strictly shrinking radius and the extents stay exact.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TubercleSpec {
    pub theta: f64,
    pub lambda: f64,
    pub sigma_theta: f64,
    pub sigma_lambda: f64,
    pub height: f64,
}

/// A shallow vertical depression of the wall (labial developmental depressions, buccal and
/// lingual grooves crossing onto the shoulder), centred on angle `theta`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DepressionSpec {
    pub theta: f64,
    pub sigma: f64,
    pub depth: f64,
}

/// Posterior occlusal anatomy: a soft-max of cusp cones and ridges, minus grooves and fossae.
#[derive(Clone, Debug)]
pub(crate) struct PosteriorField {
    pub fossa_frac: f64,
    pub cusps: Vec<CuspSpec>,
    pub ridges: Vec<RidgeSpec>,
    pub grooves: Vec<GrooveSpec>,
    pub blobs: Vec<BlobSpec>,
}

/// Anterior anatomy: an incisal crest line with a lingual drop profile, plus ridges, fossae,
/// the cingulum and labial developmental depressions.
#[derive(Clone, Debug)]
pub(crate) struct AnteriorField {
    /// y of the crest line at x = 0 (mm); the crest is `crest_y - crest_c * x^2`.
    pub crest_y: f64,
    pub crest_c: f64,
    /// x of the cusp tip (mm); incisors are nearly flat, canines pointed.
    pub tip_x: f64,
    /// Crest drop per mm of x, mesial and distal of the tip (dimensionless).
    pub slope_m: f64,
    pub slope_d: f64,
    /// Height of the lingual fossa floor as a fraction of the crown height.
    pub fossa_frac: f64,
    /// Lingual drop profile `A (1 - e^{-s/lambda}) + B s` (mm, mm, mm/mm).
    pub drop_a: f64,
    pub drop_lambda: f64,
    pub drop_b: f64,
    /// Drop per mm on the labial side of the crest (the rounded incisal edge).
    pub labial_slope: f64,
    /// Canines carry one cusp; incisors do not.
    pub has_cusp: bool,
    pub ridges: Vec<RidgeSpec>,
    pub grooves: Vec<GrooveSpec>,
    pub blobs: Vec<BlobSpec>,
}

#[derive(Clone, Debug)]
pub(crate) enum Field {
    Posterior(PosteriorField),
    Anterior(AnteriorField),
}

/// Index of the mesial (0) and distal (1) marginal ridge among `ridges`: a short ridge running
/// buccolingually along one proximal border (both ends on the same side, a third of the half width
/// or more from the centre), the outermost when there are several. The oblique ridge crosses the
/// centre and is never one.
pub(crate) fn marginal_ridge_indices(ridges: &[RidgeSpec]) -> [Option<usize>; 2] {
    let mut found = [None::<(usize, f64)>; 2];
    for (i, r) in ridges.iter().enumerate() {
        let mid = 0.5 * (r.a[0] + r.b[0]);
        if r.a[0] * r.b[0] <= 0.0 || mid.abs() < 0.3 || (r.a[0] - r.b[0]).abs() > 0.35 {
            continue;
        }
        let side = usize::from(mid < 0.0);
        if found[side].is_none_or(|(_, m)| mid.abs() > m) {
            found[side] = Some((i, mid.abs()));
        }
    }
    found.map(|f| f.map(|(i, _)| i))
}

impl Field {
    /// Plan position (mm, the tooth frame) of the middle of the mesial (0) and distal (1)
    /// marginal ridge crests of a posterior table. Anterior lingual ridges blend into the incisal
    /// crest and carry no handle of their own: `None`.
    pub(crate) fn marginal_ridge_mids(&self, ctx: &FieldCtx) -> [Option<(f64, f64)>; 2] {
        let Field::Posterior(f) = self else {
            return [None; 2];
        };
        marginal_ridge_indices(&f.ridges).map(|i| {
            i.map(|i| {
                let r = &f.ridges[i];
                let x = 0.5 * (r.a[0] + r.b[0]) * ctx.half_md;
                let y = 0.5 * (r.a[1] + r.b[1]) * ctx.half_bl;
                (x, ctx.pole.1 + (y - ctx.pole.1) * OCCLUSAL_SPREAD)
            })
        })
    }
}

const LSE_K: f64 = 4.5;
/// Groove width as a fraction of the spec `sigma` at sharpness 1 (the V's decay length).
const GROOVE_WIDTH: f64 = 0.55;
/// Groove depth multiplier over the spec depth at groove factor 1.
const GROOVE_DEPTH: f64 = 0.6;
/// Pit depth multiplier over the spec blob depth at groove factor 1.
const PIT_DEPTH: f64 = 1.0;
/// Decay length (mm) of a fissure's V across its seam, at sharpness 1.
const FISSURE_WIDTH: f64 = 0.3;
/// Steepest mean wall of a fissure (depth over decay length).
const FISSURE_SLOPE: f64 = 1.1;
/// Fissure depth (mm) along a seam between two lobes, at groove factor 1.
const FISSURE_DEPTH: f64 = 0.55;
/// Fraction of a cusp cone's drop that its triangular ridge holds up along its axis.
const RIDGE_HOLD: f64 = 0.38;
/// Depth (mm) of the supplementary grooves flanking each triangular ridge.
const SUPPLEMENTARY: f64 = 0.22;
const CONE_EXP: f64 = 1.6;
/// Buccolingual spread of the whole posterior occlusal pattern about the pole: the specs place
/// cusp tips at about 45 % of the half width, which leaves an occlusal table far narrower than
/// the 55-65 % of the buccolingual diameter that young teeth show.
pub(crate) const OCCLUSAL_SPREAD: f64 = 1.28;
/// Millimetres a cusp cone drops at its base radius per unit of its spec `slope`: young cusp
/// tips stand 1.5-2.5 mm above the central fossa.
const CUSP_DROP: f64 = 3.6;

/// Adjusted height of a structure that stands `z_frac` crown heights above the fossa floor.
fn relief(fossa_z: f64, span: f64, z_frac: f64, ctx: &FieldCtx) -> f64 {
    let wear = 1.0 - 0.45 * ctx.wear;
    fossa_z + ctx.cusp_factor * wear * (z_frac * span - fossa_z)
}

/// Height of a ridge crest at `(x, y)`. `sag`: the crest dips at mid-length instead of
/// bulging (posterior marginal and oblique ridges run between two cusps lower at their middle,
/// so they never form a summit of their own).
fn ridge_height(r: &RidgeSpec, x: f64, y: f64, ctx: &FieldCtx, fossa_z: f64, sag: bool) -> f64 {
    let span = ctx.height;
    let a = (r.a[0] * ctx.half_md, r.a[1] * ctx.half_bl);
    let b = (r.b[0] * ctx.half_md, r.b[1] * ctx.half_bl);
    let ab = (b.0 - a.0, b.1 - a.1);
    let len2 = ab.0 * ab.0 + ab.1 * ab.1;
    if len2 < 1e-12 {
        return f64::NEG_INFINITY;
    }
    let t = (((x - a.0) * ab.0 + (y - a.1) * ab.1) / len2).clamp(0.0, 1.0);
    let px = a.0 + t * ab.0;
    let py = a.1 + t * ab.1;
    let dist = ((x - px) * (x - px) + (y - py) * (y - py)).sqrt();
    let za = relief(fossa_z, span, r.za, ctx);
    let zb = relief(fossa_z, span, r.zb, ctx);
    let bump = r.bump * ctx.cusp_factor * (1.0 - 0.45 * ctx.wear);
    let mid = 4.0 * t * (1.0 - t);
    let crest = if sag {
        za + (zb - za) * t + bump * (0.5 - 0.3 * mid)
    } else {
        za + (zb - za) * t + bump * (0.35 + 0.65 * mid)
    };
    // Falls off quadratically past the crest width; far away it sinks below the cusps, so the
    // soft-max never sees it.
    crest - 1.2 * (dist - r.sigma).max(0.0).powi(2)
}

fn groove_depth(g: &GrooveSpec, x: f64, y: f64, ctx: &FieldCtx) -> f64 {
    let a = (g.a[0] * ctx.half_md, g.a[1] * ctx.half_bl);
    let b = (g.b[0] * ctx.half_md, g.b[1] * ctx.half_bl);
    let ab = (b.0 - a.0, b.1 - a.1);
    let len2 = ab.0 * ab.0 + ab.1 * ab.1;
    if len2 < 1e-12 {
        return 0.0;
    }
    let t = (((x - a.0) * ab.0 + (y - a.1) * ab.1) / len2).clamp(0.0, 1.0);
    let px = a.0 + t * ab.0;
    let py = a.1 + t * ab.1;
    let dist = ((x - px) * (x - px) + (y - py) * (y - py)).sqrt();
    // A V-shaped trench with a rounded bottom (fissure), narrower with sharpness; grooves
    // fade with wear like every other sharp feature.
    let w = GROOVE_WIDTH * g.sigma / ctx.sharp;
    let e = 0.35 * w;
    let v = (-((dist * dist + e * e).sqrt() - e) / w).exp();
    g.depth
        * GROOVE_DEPTH
        * ctx.groove
        * (1.0 - 0.6 * ctx.wear)
        * v
        * (std::f64::consts::PI * t).sin().sqrt()
}

fn blob_height(b: &BlobSpec, x: f64, y: f64, ctx: &FieldCtx) -> f64 {
    let bx = b.at[0] * ctx.half_md;
    let by = b.at[1] * ctx.half_bl;
    // Pits (depressions) deepen with the groove factor and narrow with sharpness.
    let (scale, narrow) = if b.height >= 0.0 {
        (ctx.cusp_factor * (1.0 - 0.45 * ctx.wear), 1.0)
    } else {
        (
            PIT_DEPTH * ctx.groove * (1.0 - 0.6 * ctx.wear),
            ctx.sharp.sqrt(),
        )
    };
    let dx = (x - bx) * narrow / b.sx;
    let dy = (y - by) * narrow / b.sy;
    b.height * scale * (-(dx * dx + dy * dy)).exp()
}

/// The three incisal mamelons: lobes at the centre and a third of the way to each corner,
/// separated by shallow notches, flattening with wear.
fn mamelons(x: f64, ctx: &FieldCtx) -> f64 {
    let amp = 0.38 * ctx.cusp_factor * (1.0 - ctx.wear).max(0.0);
    let pitch = 0.62 * ctx.half_md;
    let w = 0.30 * pitch;
    let lobes: f64 = [-1.0, 0.0, 1.0]
        .iter()
        .map(|k| (-((x - k * pitch) / w).powi(2)).exp())
        .sum();
    // Zero-mean over the edge: lobes rise, notches sink, the corners stay put.
    amp * (lobes - 0.55) * (-(x / (1.6 * ctx.half_md)).powi(4)).exp()
}

/// Height of one cusp cone (with its triangular ridge and supplementary grooves) at `(x, y)`,
/// `y` already in the spread-corrected frame of [`Field::height`].
fn cone_height(c: &CuspSpec, x: f64, y: f64, ctx: &FieldCtx, fossa_z: f64) -> f64 {
    let tip = (c.fx * ctx.half_md, c.fy * ctx.half_bl);
    let ztip = relief(fossa_z, ctx.height, c.z_frac, ctx);
    // Long axis towards the centre of the table: the triangular ridge.
    let mut du = ctx.pole.0 - tip.0;
    let mut dv = ctx.pole.1 - tip.1;
    let dl = (du * du + dv * dv).sqrt();
    if dl < 1e-9 {
        du = 0.0;
        dv = 1.0;
    } else {
        du /= dl;
        dv /= dl;
    }
    let (rx, ry) = (x - tip.0, y - tip.1);
    let u = rx * du + ry * dv;
    let v = -rx * dv + ry * du;
    let d = ((u.abs() / c.a_long).powf(CONE_EXP) + (v.abs() / c.b_short).powf(CONE_EXP))
        .powf(1.0 / CONE_EXP);
    let tip_round = 0.45 * (1.0 + 2.0 * ctx.wear) / ctx.sharp;
    let slope = CUSP_DROP * c.slope * (1.0 - 0.4 * ctx.wear);
    let drop = slope * ((d * d + tip_round * tip_round).sqrt() - tip_round);
    let (hold, supplementary) = cusp_relief(u, v, c, ctx);
    // Supplementary grooves end on the cusp slope, short of the central pit, where the radial
    // sampling around the pole could not carry them.
    let t = ((x - ctx.pole.0).hypot((y - ctx.pole.1) * OCCLUSAL_SPREAD) / 1.4).clamp(0.0, 1.0);
    let away = t * t * (3.0 - 2.0 * t);
    ztip - drop * hold - supplementary * away * (1.0 - (-drop / 0.6).exp())
}

/// Relief of a cusp cone at `(u, v)` (along / across its triangular ridge, mm from the tip):
/// the drop multiplier (the ridge axis holds up part of the drop) and the depth (mm, scaled
/// by how far the cone has already dropped) of the supplementary grooves on either flank. Near
/// the tip (`u` < 0.1 mm) and on the outer slope (`u` < 0) the cone is untouched, so the tip
/// stays the only summit; along any line of constant `v` the multiplier stays positive and
/// the groove depth only grows, so the cone keeps falling away from the tip.
fn cusp_relief(u: f64, v: f64, c: &CuspSpec, ctx: &FieldCtx) -> (f64, f64) {
    let ramp = ((u - 0.1) / 0.8).clamp(0.0, 1.0);
    let ramp = ramp * ramp * (3.0 - 2.0 * ramp);
    // The ridge fades before the central groove.
    let fade = (-((u / (0.95 * c.a_long)).max(0.0)).powi(4)).exp();
    let window = ramp * fade;
    if ramp <= 0.0 {
        return (1.0, 0.0);
    }
    let w = 0.30 * c.b_short / ctx.sharp.sqrt();
    let ridge = (-(v / w).powi(2)).exp();
    let off = (v.abs() - 1.6 * w) / (0.7 * w);
    let flank = (-off * off).exp();
    let worn = 1.0 - 0.5 * ctx.wear;
    let hold = (RIDGE_HOLD * ctx.sharp.sqrt()).min(0.6) * worn;
    // The flanking grooves run on to the end of the cone (fading them would let the cone rise
    // again along its axis and raise a false summit).
    // Never deeper than they are wide, or the mesh cannot carry them.
    let depth = (SUPPLEMENTARY * ctx.groove * worn).min(0.7 * w);
    (1.0 - hold * ridge * window, depth * flank * ramp)
}

impl Field {
    /// Height of the crown surface at `(x, y)` (mm), ignoring the shoulder guard.
    pub fn height(&self, x: f64, y: f64, ctx: &FieldCtx) -> f64 {
        match self {
            Field::Posterior(f) => {
                let y = ctx.pole.1 + (y - ctx.pole.1) / OCCLUSAL_SPREAD;
                let fossa_z = f.fossa_frac * ctx.height;
                let mut hs: Vec<f64> = f
                    .cusps
                    .iter()
                    .map(|c| cone_height(c, x, y, ctx, fossa_z))
                    .collect();
                // The three highest cusp cones here, highest first. Where two of them tie, two
                // lobes meet, and that seam is a valley of the soft-max surface: developmental
                // grooves are carved only along such seams, so a groove never leaves a lip on
                // a cusp slope.
                let mut top: Vec<usize> = (0..hs.len()).collect();
                top.sort_by(|&a, &b| hs[b].total_cmp(&hs[a]));
                top.truncate(3);
                let mut ridge_top = f64::NEG_INFINITY;
                for r in &f.ridges {
                    let h = ridge_height(r, x, y, ctx, fossa_z, true);
                    ridge_top = ridge_top.max(h);
                    hs.push(h);
                }
                // The fossa floor: steep cones must not dig below it where few cusps meet.
                hs.push(fossa_z + 0.06 * ctx.height);
                let mut z = softmax(&hs, LSE_K * (0.75 + 0.25 * ctx.sharp));
                if top.len() >= 2 {
                    let h1 = hs[top[0]];
                    // Marginal and oblique ridges standing above both lobes stay whole.
                    let over = (ridge_top - h1).max(0.0);
                    let whole = (-(over / 0.3).powi(2)).exp();
                    // Elliptic position against the rim: 1 on it. Fissures fade out before
                    // the mesial and distal rims (the marginal ridges) and to a shallow notch
                    // across the facial and lingual rims (where the buccal and lingual grooves
                    // cross the cusp ridges).
                    let rx = x / (ctx.half_md * if x >= 0.0 { ctx.rim[0] } else { ctx.rim[1] });
                    let ry = (y - ctx.pole.1) * OCCLUSAL_SPREAD
                        / (ctx.half_bl
                            * if y >= ctx.pole.1 {
                                ctx.rim[2]
                            } else {
                                ctx.rim[3]
                            });
                    let q = rx.hypot(ry);
                    let t = ((q - 0.55) / 0.4).clamp(0.0, 1.0);
                    let fade = t * t * (3.0 - 2.0 * t);
                    let md_share = rx * rx / (rx * rx + ry * ry).max(1e-12);
                    let marginal = 1.0 - fade * (0.55 + 0.45 * md_share);
                    // Lobes meet in a shallow valley even with the grooves switched off; the
                    // textbook groove paths deepen the seams they follow.
                    let mut depth =
                        FISSURE_DEPTH * (0.2 + 0.8 * ctx.groove) * (1.0 - 0.6 * ctx.wear);
                    for g in &f.grooves {
                        depth += groove_depth(g, x, y, ctx);
                    }
                    // A V with a rounded floor; deeper fissures open wider so their walls stay
                    // within what the mesh can carry.
                    let w = (FISSURE_WIDTH / ctx.sharp.sqrt()).max(depth / FISSURE_SLOPE);
                    let e = 0.3 * w;
                    // Each pair of the top lobes: distance (mm) to its seam, the height
                    // difference over its gradient, weighted down as a third lobe rises over
                    // the lower of the pair. The maximum over pairs is continuous where the
                    // ranking of the lobes changes.
                    let mut profile = 0.0f64;
                    let mut near = 0.0f64;
                    for (k, &ia) in top.iter().enumerate() {
                        for &ib in &top[k + 1..] {
                            let (ca, cb) = (&f.cusps[ia], &f.cusps[ib]);
                            let diff = |x: f64, y: f64| {
                                cone_height(ca, x, y, ctx, fossa_z)
                                    - cone_height(cb, x, y, ctx, fossa_z)
                            };
                            const H: f64 = 0.02;
                            let gx = (diff(x + H, y) - diff(x - H, y)) / (2.0 * H);
                            let gy =
                                (diff(x, y + H) - diff(x, y - H)) / (2.0 * H) / OCCLUSAL_SPREAD;
                            let dist = (hs[ia] - hs[ib]).abs() / gx.hypot(gy).max(0.3);
                            let rank = (-((h1 - hs[ia].min(hs[ib])) / 0.35).powi(2)).exp();
                            let v = (-((dist * dist + e * e).sqrt() - e) / w).exp();
                            profile = profile.max(v * rank);
                            near = near.max((-(dist / (2.5 * w)).powi(2)).exp() * rank);
                        }
                    }
                    // Round off the seams where they meet at the centre of the table: a
                    // rounded central pit there, which the radial sampling around the pole
                    // carries, instead of crossing V creases it cannot.
                    let r_pole = (x - ctx.pole.0).hypot((y - ctx.pole.1) * OCCLUSAL_SPREAD);
                    let t = (r_pole / 1.0).clamp(0.0, 1.0);
                    let away = t * t * (3.0 - 2.0 * t);
                    let floor_depth = 0.5 * depth * (-(r_pole / 1.1).powi(2)).exp();
                    z -= (depth * profile * away + floor_depth * (1.0 - away)) * whole * marginal;
                    // Pits sit where seams meet.
                    let near = near.max(0.5 * (1.0 - away));
                    for b in &f.blobs {
                        let pit = blob_height(b, x, y, ctx);
                        z += if pit < 0.0 { pit * near } else { pit };
                    }
                } else {
                    for b in &f.blobs {
                        z += blob_height(b, x, y, ctx);
                    }
                }
                if ctx.wear > 0.0 {
                    // Attrition: the cusp tips are ground into flat facets below the tallest
                    // (worn) tip, the facet plane sinking with wear.
                    let top = f
                        .cusps
                        .iter()
                        .map(|c| relief(fossa_z, ctx.height, c.z_frac, ctx))
                        .fold(f64::NEG_INFINITY, f64::max);
                    let cap = top - 0.32 * ctx.wear * (top - fossa_z);
                    z = -softmax(&[-z, -cap], 6.0);
                }
                z
            }
            Field::Anterior(f) => {
                let fossa_z = f.fossa_frac * ctx.height;
                let crest_y = f.crest_y - f.crest_c * x * x;
                let crest_top = relief(fossa_z, ctx.height, 1.0, ctx);
                let (dx, eps) = (x - f.tip_x, 0.35 * (1.0 + 2.0 * ctx.wear));
                let slope = if dx >= 0.0 { f.slope_m } else { f.slope_d }
                    * ctx.cusp_factor
                    * (1.0 - 0.45 * ctx.wear);
                let mut crest = crest_top - slope * softabs(dx, eps);
                if ctx.mamelons && !f.has_cusp {
                    crest += mamelons(x, ctx);
                }
                let s = y - crest_y;
                // The incisal edge is rounded, not a knife: both sides of the crest are smoothed
                // over about a quarter millimetre (softplus), the crest height kept.
                let lingual =
                    |s: f64| f.drop_a * (1.0 - (-(s / f.drop_lambda)).exp()) + f.drop_b * s;
                const EDGE_K: f64 = 4.0;
                let s0 = std::f64::consts::LN_2 / EDGE_K;
                let drop = lingual(softplus(s, EDGE_K)) + f.labial_slope * softplus(-s, EDGE_K)
                    - lingual(s0)
                    - f.labial_slope * s0;
                let mut z = crest - drop;
                // Ridges join the soft structure of the crest, so use them additively here.
                let mut ridge_z = f64::NEG_INFINITY;
                for r in &f.ridges {
                    ridge_z = ridge_z.max(ridge_height(r, x, y, ctx, fossa_z, false));
                }
                if ridge_z.is_finite() {
                    // Soft union: a hard max leaves a crease the mesh cannot carry.
                    z = softmax(&[z, ridge_z - 2.0 * softabs(s - 1.2, 1.0)], 8.0);
                }
                for g in &f.grooves {
                    z -= groove_depth(g, x, y, ctx);
                }
                for b in &f.blobs {
                    z += blob_height(b, x, y, ctx);
                }
                z
            }
        }
    }

    /// Designed cusp-tip positions in millimetres, with names, for landmark search.
    pub fn cusp_tips(&self, ctx: &FieldCtx) -> Vec<(&'static str, f64, f64)> {
        match self {
            Field::Posterior(f) => f
                .cusps
                .iter()
                .map(|c| {
                    let y = ctx.pole.1 + (c.fy * ctx.half_bl - ctx.pole.1) * OCCLUSAL_SPREAD;
                    (c.name, c.fx * ctx.half_md, y)
                })
                .collect(),
            Field::Anterior(f) => {
                if !f.has_cusp {
                    vec![]
                } else {
                    vec![("cusp", f.tip_x, f.crest_y - f.crest_c * f.tip_x * f.tip_x)]
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Grid assembly
// ---------------------------------------------------------------------------

/// Tuning that is constant per tooth but not per tooth type.
#[derive(Clone, Debug)]
pub(crate) struct SurfaceTuning {
    pub outline: OutlineParams,
    pub z_hoc: [f64; 4],
    pub kappa: [f64; 4],
    pub cej: [f64; 4],
    pub cej_power: f64,
    pub pole: [f64; 2],
    pub shoulder: [f64; 2],
    pub depressions: Vec<DepressionSpec>,
    pub tubercles: Vec<TubercleSpec>,
}

pub(crate) struct SurfaceRequest<'a> {
    pub columns: usize,
    pub rows: usize,
    pub wall_weight: f64,
    pub md: f64,
    pub bl: f64,
    pub height: f64,
    pub cervix_md: f64,
    pub cervix_bl: f64,
    pub tuning: &'a SurfaceTuning,
    pub field: &'a Field,
    pub wear: f64,
    pub cusp_factor: f64,
    pub groove: f64,
    pub sharp: f64,
    pub mamelons: bool,
    /// Facial face convexity factor (1 = textbook) and facial marginal ridges (0 = none).
    pub labial_convexity: f64,
    pub labial_ridges: f64,
}

/// Bulge of the facial face at the textbook convexity (mm): `labial_convexity` k moves the
/// middle of the facial shoulder out by `(k - 1)` times this.
const LABIAL_BULGE: f64 = 0.45;
/// Height of the facial marginal ridges at `labial_ridges` 1 (mm), their angle from mid-facial
/// and their angular half-width (rad).
const LABIAL_RIDGE: f64 = 0.12;
const LABIAL_RIDGE_ANGLE: f64 = 0.82;
const LABIAL_RIDGE_SIGMA: f64 = 0.17;

/// Radial offset of the facial shoulder at angle `theta` and shoulder parameter `lambda` (0 at
/// the height of contour, 1 at the rim): convexity and the facial marginal ridges. Zero at both
/// ends of the shoulder, so the height of contour and the table rim are untouched.
fn labial_offset(theta: f64, lambda: f64, convexity: f64, ridges: f64) -> f64 {
    if convexity == 1.0 && ridges == 0.0 {
        return 0.0;
    }
    let facial = theta.sin().max(0.0).powi(2);
    let profile = (std::f64::consts::PI * lambda).sin();
    let mut r = (convexity - 1.0) * LABIAL_BULGE * facial * profile;
    for side in [-1.0, 1.0] {
        let d = wrap_angle(theta - std::f64::consts::FRAC_PI_2 - side * LABIAL_RIDGE_ANGLE)
            / LABIAL_RIDGE_SIGMA;
        r += ridges * LABIAL_RIDGE * (-d * d).exp() * profile.powf(0.7);
    }
    r
}

/// A built surface: positions, triangles, the cervical loop, the pole vertex, and the row
/// layout (for tests that check the table and wall separately).
pub(crate) struct BuiltSurface {
    pub positions: Vec<DVec3>,
    pub triangles: Vec<[u32; 3]>,
    pub cervical: Vec<u32>,
    pub pole: u32,
    /// Row index of the first shoulder row (rows below are wall).
    pub shoulder_start: usize,
    /// Row index of the first table row.
    pub table_start: usize,
    pub rows: usize,
    pub columns: usize,
    /// One vertex per tubercle, at its designed centre.
    pub tubercle_tips: Vec<u32>,
}

/// Resample a polyline at `n` points (endpoints included), equally spaced by chord length.
fn arc_resample(poly: &[DVec3], n: usize) -> Vec<DVec3> {
    assert!(n >= 2, "resampling needs at least two points");
    let mut cum = vec![0.0f64; poly.len()];
    for i in 1..poly.len() {
        cum[i] = cum[i - 1] + (poly[i] - poly[i - 1]).length();
    }
    let total = cum[cum.len() - 1];
    if total <= 1e-12 {
        return vec![poly[0]; n];
    }
    let mut out = Vec::with_capacity(n);
    let mut seg = 1usize;
    for k in 0..n {
        let s = total * k as f64 / (n - 1) as f64;
        while seg + 1 < poly.len() && cum[seg] < s {
            seg += 1;
        }
        let span = cum[seg] - cum[seg - 1];
        let t = if span > 1e-12 {
            ((s - cum[seg - 1]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(poly[seg - 1] + (poly[seg] - poly[seg - 1]) * t);
    }
    out
}

fn polyline_length(pts: &[DVec3]) -> f64 {
    pts.windows(2).map(|w| (w[1] - w[0]).length()).sum()
}

/// Guard on the table height: stay at least `margin` above the local height of contour.
fn guarded(d: f64, z_hoc: f64, margin: f64) -> f64 {
    z_hoc + margin + softplus(d - z_hoc - margin, 8.0)
}

pub(crate) fn build_surface(req: &SurfaceRequest) -> BuiltSurface {
    let n = req.columns;
    let tuning = req.tuning;
    let ctx = FieldCtx {
        half_md: req.md / 2.0,
        half_bl: req.bl / 2.0,
        height: req.height,
        pole: (tuning.pole[0] * req.md / 2.0, tuning.pole[1] * req.bl / 2.0),
        wear: req.wear,
        cusp_factor: req.cusp_factor,
        groove: req.groove,
        sharp: req.sharp,
        mamelons: req.mamelons,
        rim: tuning.kappa,
    };

    // Cervical outline: rounder than the height-of-contour outline, same character.
    let cervix_params = OutlineParams {
        a_m: req.cervix_md / 2.0,
        a_d: req.cervix_md / 2.0,
        b_f: req.cervix_bl / 2.0,
        b_l: req.cervix_bl / 2.0,
        n_f: (tuning.outline.n_f - 0.35).max(1.9),
        n_l: (tuning.outline.n_l - 0.3).max(1.9),
        taper_x: tuning.outline.taper_x * 0.6,
        taper_y: tuning.outline.taper_y * 0.6,
        shear: tuning.outline.shear * 0.5,
    };
    let hoc = Outline::new(&tuning.outline, req.md, req.bl);
    let cervix = Outline::new(&cervix_params, req.cervix_md, req.cervix_bl);
    assert!(
        hoc.is_star_shaped() && cervix.is_star_shaped(),
        "outlines must be star-shaped"
    );

    let (a_sh, b_sh) = (tuning.shoulder[0], tuning.shoulder[1]);

    // Per-column radii, heights and angles.
    let mut thetas = Vec::with_capacity(n);
    let mut r_oc = Vec::with_capacity(n);
    let mut r_o = Vec::with_capacity(n);
    let mut r_r = Vec::with_capacity(n);
    let mut z_cej = Vec::with_capacity(n);
    let mut z_hoc = Vec::with_capacity(n);
    for i in 0..n {
        let theta = std::f64::consts::FRAC_PI_2 + TAU * i as f64 / n as f64;
        let w = side_weights(theta);
        let ro = hoc.radial(theta);
        let rc = cervix.radial(theta).min(0.985 * ro);
        let rr = (w[0] * tuning.kappa[0]
            + w[1] * tuning.kappa[1]
            + w[2] * tuning.kappa[2]
            + w[3] * tuning.kappa[3])
            * ro;
        let rr = rr.clamp(0.30 * ro, 0.97 * ro);
        let zh = (w[0] * tuning.z_hoc[0]
            + w[1] * tuning.z_hoc[1]
            + w[2] * tuning.z_hoc[2]
            + w[3] * tuning.z_hoc[3])
            * req.height;
        let p = tuning.cej_power;
        let zc = tuning.cej[0] * theta.cos().max(0.0).powf(p)
            + tuning.cej[1] * (-theta.cos()).max(0.0).powf(p)
            + tuning.cej[2] * theta.sin().max(0.0).powf(p)
            + tuning.cej[3] * (-theta.sin()).max(0.0).powf(p);
        thetas.push(theta);
        r_oc.push(rc);
        r_o.push(ro);
        r_r.push(rr);
        z_cej.push(zc);
        z_hoc.push(zh);
    }

    // Rim heights and the table slope at the rim (for the shoulder's tangent matching).
    let mut d_rim = vec![0.0f64; n];
    let mut sigma_t = vec![0.0f64; n];
    for i in 0..n {
        let (ct, st) = (thetas[i].cos(), thetas[i].sin());
        let (rx, ry) = (ct * r_r[i], st * r_r[i]);
        let dr = guarded(req.field.height(rx, ry, &ctx), z_hoc[i], 0.4);
        d_rim[i] = dr;
        // Slope of the table along the rim-to-pole direction, one small step inwards.
        let (mut ux, mut uy) = (ctx.pole.0 - rx, ctx.pole.1 - ry);
        let ul = (ux * ux + uy * uy).sqrt().max(1e-9);
        ux /= ul;
        uy /= ul;
        let step = 0.4f64.min(0.4 * ul);
        let d_in = guarded(
            req.field.height(rx + step * ux, ry + step * uy, &ctx),
            z_hoc[i],
            0.4,
        );
        sigma_t[i] = ((d_in - dr) / step).clamp(-3.0, 3.0);
    }

    // Dense samples of each column, and mean arc lengths per segment.
    const WALL_SAMPLES: usize = 48;
    const SHOULDER_SAMPLES: usize = 24;
    const TABLE_SAMPLES: usize = 64;
    let mut wall_polys: Vec<Vec<DVec3>> = Vec::with_capacity(n);
    let mut shoulder_polys: Vec<Vec<DVec3>> = Vec::with_capacity(n);
    let mut table_polys: Vec<Vec<DVec3>> = Vec::with_capacity(n);
    // The pole carries the field's own height (a pit there is sampled, not flattened into the
    // lowest ring vertex), guarded like the inner table.
    let z_floor_all = z_hoc.iter().copied().fold(f64::INFINITY, f64::min);
    let pole_vertex_z = guarded(
        req.field.height(ctx.pole.0, ctx.pole.1, &ctx),
        z_floor_all,
        0.4,
    );
    let z_floor = z_hoc.iter().copied().fold(f64::INFINITY, f64::min);
    for i in 0..n {
        let (ct, st) = (thetas[i].cos(), thetas[i].sin());
        let (rc, ro, rr) = (r_oc[i], r_o[i], r_r[i]);
        let mut wall = Vec::with_capacity(WALL_SAMPLES);
        for k in 0..WALL_SAMPLES {
            let t = k as f64 / (WALL_SAMPLES - 1) as f64;
            let r = rc + (std::f64::consts::FRAC_PI_2 * t).sin() * (ro - rc);
            wall.push(DVec3::new(
                ct * r,
                st * r,
                z_cej[i] + t * (z_hoc[i] - z_cej[i]),
            ));
        }
        let mut shoulder = Vec::with_capacity(SHOULDER_SAMPLES);
        for k in 0..SHOULDER_SAMPLES {
            let lambda = k as f64 / (SHOULDER_SAMPLES - 1) as f64;
            let r = ro
                + lambda * (rr - ro)
                + labial_offset(thetas[i], lambda, req.labial_convexity, req.labial_ridges);
            let phi = (1.0 - (1.0 - lambda).powf(a_sh)).powf(1.0 / b_sh);
            let mut z = z_hoc[i] + phi * (d_rim[i] - z_hoc[i]);
            // Tangent matching with the table at the rim, plus wall depressions.
            z += sigma_t[i] * (ro - rr) * lambda * lambda * (lambda - 1.0);
            for d in &tuning.depressions {
                let dth = wrap_angle(thetas[i] - d.theta);
                z -= d.depth
                    * (-(dth / d.sigma).powi(2)).exp()
                    * (std::f64::consts::PI * lambda).sin().powi(2);
            }
            for tb in &tuning.tubercles {
                let dth = wrap_angle(thetas[i] - tb.theta) / tb.sigma_theta;
                let dl = (lambda - tb.lambda) / tb.sigma_lambda;
                // Fades to nothing at both ends of the shoulder.
                let ends = (std::f64::consts::PI * lambda).sin();
                // The tubercle, and the groove that parts it from the cusp above it.
                let above = (lambda - tb.lambda - 1.8 * tb.sigma_lambda) / tb.sigma_lambda;
                z += tb.height
                    * (-dth * dth).exp()
                    * ((-dl * dl).exp() - 0.45 * (-above * above).exp())
                    * ends;
            }
            shoulder.push(DVec3::new(ct * r, st * r, z));
        }
        let (rx, ry) = (ct * rr, st * rr);
        let dist_pole = ((ctx.pole.0 - rx).hypot(ctx.pole.1 - ry)).max(0.5);
        let offset = 0.2f64.clamp(0.15 * dist_pole, 0.85 * dist_pole);
        let u_end = 1.0 - offset / dist_pole;
        let mut table = Vec::with_capacity(TABLE_SAMPLES);
        for k in 0..TABLE_SAMPLES {
            let u = u_end * k as f64 / (TABLE_SAMPLES - 1) as f64;
            let x = rx + u * (ctx.pole.0 - rx);
            let y = ry + u * (ctx.pole.1 - ry);
            // The guard keeps the rim above this column's height of contour; towards the pole,
            // where all columns meet, it relaxes to one common level so neighbouring columns agree.
            let fade = (u / 0.45).clamp(0.0, 1.0);
            let fade = fade * fade * (3.0 - 2.0 * fade);
            let level = z_hoc[i] + (z_floor - z_hoc[i]) * fade;
            table.push(DVec3::new(
                x,
                y,
                guarded(req.field.height(x, y, &ctx), level, 0.4),
            ));
        }
        wall_polys.push(wall);
        shoulder_polys.push(shoulder);
        table_polys.push(table);
    }

    // Row budget: proportional to the mean arc length, the wall weighted down.
    let mean = |polys: &Vec<Vec<DVec3>>| {
        polys.iter().map(|p| polyline_length(p)).sum::<f64>() / polys.len() as f64
    };
    let (lw, ls, lt) = (mean(&wall_polys), mean(&shoulder_polys), mean(&table_polys));
    let budget =
        |w: f64| ((req.rows as f64) * w / (req.wall_weight * lw + ls + lt)).round() as usize;
    let n_wall = budget(req.wall_weight * lw).clamp(14, 28);
    let n_shoulder = budget(ls).clamp(8, 16);
    let n_table = budget(lt).clamp(20, 34);

    // Vertices, row by row, column by column: v(i, j) = i * rows + j.
    let rows = n_wall + n_shoulder + n_table - 2;
    let shoulder_start = n_wall - 1;
    let table_start = n_wall + n_shoulder - 2;
    let mut positions: Vec<DVec3> = Vec::with_capacity(n * rows + 1);
    let mut cervical: Vec<u32> = Vec::with_capacity(n);
    for i in 0..n {
        let wall = arc_resample(&wall_polys[i], n_wall);
        let shoulder = arc_resample(&shoulder_polys[i], n_shoulder);
        let table = arc_resample(&table_polys[i], n_table);
        let mut column: Vec<DVec3> = Vec::with_capacity(rows);
        column.extend_from_slice(&wall);
        column.extend_from_slice(&shoulder[1..]);
        column.extend_from_slice(&table[1..]);
        debug_assert_eq!(column.len(), rows);
        cervical.push((i * rows) as u32);
        positions.extend_from_slice(&column);
    }
    let pole = (n * rows) as u32;
    positions.push(DVec3::new(ctx.pole.0, ctx.pole.1, pole_vertex_z));

    // Triangles: counter-clockwise seen from outside (columns run counter-clockwise, rows
    // rise), plus the pole fan on the last table ring.
    let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(n * (rows - 1) * 2 + n);
    let v = |i: usize, j: usize| -> u32 { ((i % n) * rows + j) as u32 };
    for i in 0..n {
        for j in 0..rows - 1 {
            let (a, b, c, d) = (v(i, j), v(i + 1, j), v(i, j + 1), v(i + 1, j + 1));
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
        triangles.push([v(i, rows - 1), v(i + 1, rows - 1), pole]);
    }

    smooth_pole(&mut positions, n, rows, table_start, ctx.pole);

    let tubercle_tips = tuning
        .tubercles
        .iter()
        .map(|tb| {
            let i = (0..n)
                .min_by(|&a, &b| {
                    wrap_angle(thetas[a] - tb.theta)
                        .abs()
                        .total_cmp(&wrap_angle(thetas[b] - tb.theta).abs())
                })
                .unwrap_or(0);
            let target = r_o[i] + tb.lambda * (r_r[i] - r_o[i]);
            let j = (shoulder_start..table_start)
                .min_by(|&a, &b| {
                    let r = |j: usize| positions[i * rows + j].truncate().length();
                    (r(a) - target).abs().total_cmp(&(r(b) - target).abs())
                })
                .unwrap_or(shoulder_start);
            (i * rows + j) as u32
        })
        .collect();

    BuiltSurface {
        tubercle_tips,
        positions,
        triangles,
        cervical,
        pole,
        shoulder_start,
        table_start,
        rows,
        columns: n,
    }
}

/// Radius (mm, in XY about the pole) of the table cap whose heights are relaxed.
const POLE_SMOOTH_RADIUS: f64 = 1.6;

/// Relax the table heights next to the pole. Every column ends on its own ray a fraction of a
/// millimetre from the pole, where the seams of neighbouring lobes cross at different depths:
/// the rays sample them out of step and the pole fan turns that into a star of creases in the
/// central fossa. Heights only (the table stays a graph over XY) and with a weight falling to
/// zero by [`POLE_SMOOTH_RADIUS`], so the lobes, ridges and cusp tips further out keep their
/// field heights exactly; the pole itself is relaxed too.
fn smooth_pole(
    positions: &mut [DVec3],
    n: usize,
    rows: usize,
    table_start: usize,
    pole: (f64, f64),
) {
    let pole_index = n * rows;
    let weight = |p: DVec3| {
        let t = ((p.x - pole.0).hypot(p.y - pole.1) / POLE_SMOOTH_RADIUS).clamp(0.0, 1.0);
        1.0 - t * t * (3.0 - 2.0 * t)
    };
    let cells: Vec<(usize, f64)> = (0..n)
        .flat_map(|i| (table_start..rows).map(move |j| i * rows + j))
        .chain(std::iter::once(pole_index))
        .map(|v| (v, weight(positions[v])))
        .filter(|&(_, w)| w > 0.0)
        .collect();
    for _ in 0..40 {
        let z: Vec<f64> = positions.iter().map(|p| p.z).collect();
        for &(v, w) in &cells {
            let mean = if v == pole_index {
                (0..n).map(|i| z[i * rows + rows - 1]).sum::<f64>() / n as f64
            } else {
                let (i, j) = (v / rows, v % rows);
                let up = if j + 1 < rows {
                    z[v + 1]
                } else {
                    z[pole_index]
                };
                let side = z[((i + 1) % n) * rows + j] + z[((i + n - 1) % n) * rows + j];
                (z[v - 1] + up + side) / 4.0
            };
            positions[v].z += 0.5 * w * (mean - z[v]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_is_close_to_the_maximum() {
        let m = softmax(&[1.0, 0.0, -1.0], LSE_K);
        assert!((1.0..=1.7).contains(&m));
        assert!(softmax(&[], LSE_K).is_infinite());
    }

    #[test]
    fn softplus_stays_near_zero_below_and_identity_above() {
        assert!(softplus(-10.0, 8.0).abs() < 1e-4);
        assert!((softplus(10.0, 8.0) - 10.0).abs() < 1e-9);
        assert!((softplus(0.0, 8.0) - std::f64::consts::LN_2 / 8.0).abs() < 1e-4);
    }

    #[test]
    fn softabs_is_rounded_not_pointed() {
        assert!(softabs(0.0, 0.2).abs() < 1e-12);
        assert!((softabs(5.0, 0.2) - 4.8).abs() < 1e-2);
    }

    #[test]
    fn side_weights_partition_unity() {
        for k in 0..360 {
            let theta = TAU * k as f64 / 360.0;
            let w = side_weights(theta);
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(w.iter().all(|x| *x >= 0.0));
        }
        let w = side_weights(0.0);
        assert!((w[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn outline_is_ray_castable_and_exact() {
        let params = OutlineParams {
            a_m: 5.0,
            a_d: 5.0,
            b_f: 4.0,
            b_l: 4.0,
            n_f: 2.5,
            n_l: 2.1,
            taper_x: 0.18,
            taper_y: 0.06,
            shear: -0.9,
        };
        let o = Outline::new(&params, 10.0, 8.0);
        assert!(o.is_star_shaped());
        // With shear the extreme x moves off the mesial ray, so sweep the angles: the outline
        // must still measure exactly 10 mm wide and 8 mm deep.
        let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for k in 0..720 {
            let t = TAU * k as f64 / 720.0;
            let r = o.radial(t);
            let (x, y) = (r * t.cos(), r * t.sin());
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
        assert!((x1 - x0 - 10.0).abs() < 0.03, "width {}", x1 - x0);
        assert!((y1 - y0 - 8.0).abs() < 0.03, "depth {}", y1 - y0);
        assert!(o.radial(1.0) > 0.0);
    }

    #[test]
    fn arc_resample_keeps_endpoints_and_length() {
        let poly = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(3.0, 4.0, 0.0),
            DVec3::new(3.0, 4.0, 5.0),
        ];
        let out = arc_resample(&poly, 11);
        assert_eq!(out.len(), 11);
        assert_eq!(out[0], poly[0]);
        assert_eq!(out[10], poly[2]);
        // Equal spacing along the first (straight, 5 mm) segment: 10 mm total in 1.0 mm steps.
        assert!(((out[1] - out[0]).length() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn wrap_angle_stays_in_range() {
        assert!(wrap_angle(0.0).abs() < 1e-12);
        assert!(wrap_angle(TAU + 0.25) - 0.25 < 1e-12);
        assert!(wrap_angle(-TAU - 0.25) + 0.25 < 1e-12);
    }
}
