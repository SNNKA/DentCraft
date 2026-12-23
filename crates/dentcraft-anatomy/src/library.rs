//! The library itself: one anatomy spec per tooth (16 right-side teeth; quadrants 2 and 4 are
//! mirrored, see the frame in the crate docs), assembly into a [`CrownTemplate`], and landmark
//! search.
//!
//! Morphology guidance for the occlusal fields (cusp counts, which cusps are tallest, groove
//! patterns, ridge locations) comes from the same public textbook as the dimensions:
//! Nelson & Ash, *Wheeler's Dental Anatomy, Physiology and Occlusion*, 9th ed., 2010, plus
//! standard FDI / ISO 3950 notation. All coordinates below are in the generation frame
//! (+X mesial, +Y facial, +Z occlusal; the in-mouth handedness of quadrants 1 and 3); xy positions are fractions of the half
//! mesiodistal / half buccolingual widths, sizes and heights as documented in `shape`.

use crate::dimensions::dimensions;
use crate::shape::{
    AnteriorField, BlobSpec, BuiltSurface, CuspSpec, DepressionSpec, Field, FieldCtx, GrooveSpec,
    OCCLUSAL_SPREAD, OutlineParams, PosteriorField, RidgeSpec, SurfaceRequest, SurfaceTuning, TAU,
    TubercleSpec, build_surface, marginal_ridge_indices,
};
use crate::{CrownLandmarks, CrownParams, CrownTemplate, CuspLandmark, FeatureAdjust};
use dentcraft_case::Fdi;
use glam::DVec3;

pub(crate) const COLUMNS: usize = 160;
/// 62 row budget across the three segments share two rows, giving about 60 rows and ~19k
/// triangles; the smooth wall is weighted down so the grooved table gets the rows.
pub(crate) const ROW_BUDGET: usize = 62;
pub(crate) const WALL_WEIGHT: f64 = 0.5;

// ---------------------------------------------------------------------------
// Spec types and shorthands
// ---------------------------------------------------------------------------

pub(crate) struct ToothSpec {
    outline: OutlineParams,
    /// Height of contour as a fraction of crown height, mesial / distal / facial / lingual.
    z_hoc: [f64; 4],
    /// Occlusal rim as a fraction of the height-of-contour radius, mesial / distal / facial /
    /// lingual.
    kappa: [f64; 4],
    /// Lingual CEJ curvature (mm, usually below the mid-facial CEJ datum).
    cej_lingual: f64,
    /// Centre of the occlusal table / incisal field, fractions of the half widths.
    pole: [f64; 2],
    /// Shoulder profile exponents (a, b).
    shoulder: [f64; 2],
    /// Wall depressions: labial developmental depressions, buccal / lingual grooves that cross
    /// onto the shoulder.
    depressions: Vec<DepressionSpec>,
    field: Field,
}

fn outline(n_f: f64, n_l: f64, taper_x: f64, taper_y: f64, shear: f64) -> OutlineParams {
    OutlineParams {
        a_m: 1.0,
        a_d: 1.0,
        b_f: 1.0,
        b_l: 1.0,
        n_f,
        n_l,
        taper_x,
        taper_y,
        shear,
    }
}

fn cusp(
    name: &'static str,
    fx: f64,
    fy: f64,
    z_frac: f64,
    a_long: f64,
    b_short: f64,
    slope: f64,
) -> CuspSpec {
    CuspSpec {
        name,
        fx,
        fy,
        z_frac,
        a_long,
        b_short,
        slope,
    }
}

/// A ridge from `a` to `b`, each `[x, y, z]`: xy as fractions of the half widths, z as a fraction of
/// the crown height.
fn ridge(a: [f64; 3], b: [f64; 3], bump: f64, sigma: f64) -> RidgeSpec {
    RidgeSpec {
        a: [a[0], a[1]],
        b: [b[0], b[1]],
        za: a[2],
        zb: b[2],
        bump,
        sigma,
    }
}

fn groove(ax: f64, ay: f64, bx: f64, by: f64, depth: f64, sigma: f64) -> GrooveSpec {
    GrooveSpec {
        a: [ax, ay],
        b: [bx, by],
        depth,
        sigma,
    }
}

fn blob(at: [f64; 2], height: f64, sx: f64, sy: f64) -> BlobSpec {
    BlobSpec { at, height, sx, sy }
}

fn dep(theta: f64, sigma: f64, depth: f64) -> DepressionSpec {
    DepressionSpec {
        theta,
        sigma,
        depth,
    }
}

/// The incisal crest line of an anterior tooth: `y = y0 - c x^2` (mm), highest at `tip_x`, dropping
/// `slope_m` / `slope_d` mm per mm mesially / distally of the tip.
struct Crest {
    y0: f64,
    c: f64,
    tip_x: f64,
    slope_m: f64,
    slope_d: f64,
}

fn anterior(
    crest: Crest,
    fossa: f64,
    drop: [f64; 3],
    labial_slope: f64,
    has_cusp: bool,
    ridges: Vec<RidgeSpec>,
    blobs: Vec<BlobSpec>,
) -> Field {
    Field::Anterior(AnteriorField {
        crest_y: crest.y0,
        crest_c: crest.c,
        tip_x: crest.tip_x,
        slope_m: crest.slope_m,
        slope_d: crest.slope_d,
        fossa_frac: fossa,
        drop_a: drop[0],
        drop_lambda: drop[1],
        drop_b: drop[2],
        labial_slope,
        has_cusp,
        ridges,
        grooves: Vec::new(),
        blobs,
    })
}

fn posterior(
    fossa: f64,
    cusps: Vec<CuspSpec>,
    ridges: Vec<RidgeSpec>,
    grooves: Vec<GrooveSpec>,
    blobs: Vec<BlobSpec>,
) -> Field {
    Field::Posterior(PosteriorField {
        fossa_frac: fossa,
        cusps,
        ridges,
        grooves,
        blobs,
    })
}

// ---------------------------------------------------------------------------
// One spec per right-side tooth
// ---------------------------------------------------------------------------

/// Anatomy spec of the right-side counterpart of `fdi` (11-18 for uppers, 41-48 for lowers).
pub(crate) fn tooth_spec(fdi: Fdi) -> ToothSpec {
    let upper = fdi.arch() == dentcraft_case::Arch::Upper;
    match (upper, fdi.position()) {
        // ----- upper anteriors -------------------------------------------------
        (true, 1) => ToothSpec {
            // High facial exponent: the labial face is flat; the mesial-incisal corner is
            // sharper than the rounded distal one (drop per mm mesial << distal).
            outline: outline(3.2, 2.2, 0.08, 0.02, 0.0),
            z_hoc: [0.68, 0.60, 0.24, 0.26],
            kappa: [0.72, 0.66, 0.18, 0.50],
            cej_lingual: -1.35,
            pole: [0.05, -0.17],
            shoulder: [2.3, 1.4],
            depressions: vec![dep(1.121, 0.16, 0.07), dep(2.020, 0.16, 0.07)],
            field: anterior(
                Crest {
                    y0: 0.6,
                    c: 0.035,
                    tip_x: 0.0,
                    slope_m: 0.012,
                    slope_d: 0.06,
                },
                0.24,
                [5.0, 1.8, 0.4],
                0.9,
                false,
                vec![
                    ridge([0.50, -0.30, 0.42], [0.71, 0.10, 0.90], 0.30, 0.55),
                    ridge([-0.44, -0.28, 0.42], [-0.65, 0.10, 0.88], 0.28, 0.55),
                ],
                vec![
                    blob([0.0, -0.15], -0.25, 1.3, 0.8),
                    blob([0.0, -0.36], 0.55, 1.3, 0.75),
                ],
            ),
        },
        (true, 2) => ToothSpec {
            outline: outline(2.6, 2.2, 0.10, 0.02, 0.0),
            z_hoc: [0.65, 0.55, 0.24, 0.25],
            kappa: [0.70, 0.62, 0.18, 0.48],
            cej_lingual: -1.15,
            pole: [0.05, -0.18],
            shoulder: [2.3, 1.4],
            depressions: vec![dep(1.071, 0.15, 0.06), dep(2.071, 0.15, 0.06)],
            field: anterior(
                Crest {
                    y0: 0.45,
                    c: 0.045,
                    tip_x: 0.1,
                    slope_m: 0.04,
                    slope_d: 0.07,
                },
                0.24,
                [4.4, 1.6, 0.4],
                0.9,
                false,
                vec![
                    ridge([0.52, -0.33, 0.40], [0.70, 0.08, 0.88], 0.26, 0.50),
                    ridge([-0.46, -0.30, 0.40], [-0.63, 0.08, 0.86], 0.24, 0.50),
                ],
                vec![
                    blob([0.02, -0.15], -0.22, 1.0, 0.7),
                    blob([0.0, -0.35], 0.45, 1.1, 0.7),
                ],
            ),
        },
        (true, 3) => ToothSpec {
            outline: outline(2.45, 2.2, 0.10, 0.02, 0.0),
            z_hoc: [0.55, 0.46, 0.28, 0.27],
            kappa: [0.62, 0.55, 0.22, 0.46],
            cej_lingual: -0.9,
            pole: [0.09, -0.15],
            shoulder: [2.2, 1.35],
            depressions: vec![dep(1.021, 0.15, 0.10), dep(2.121, 0.15, 0.10)],
            field: anterior(
                Crest {
                    y0: 0.7,
                    c: 0.03,
                    tip_x: 0.35,
                    slope_m: 0.60,
                    slope_d: 0.45,
                },
                0.26,
                [4.6, 1.7, 0.5],
                0.85,
                true,
                vec![ridge([0.09, -0.25, 0.42], [0.09, 0.15, 0.93], 0.40, 0.45)],
                vec![
                    blob([0.08, -0.33], 0.6, 1.3, 0.8),
                    blob([0.37, -0.10], -0.28, 0.8, 0.7),
                    blob([-0.35, -0.09], -0.25, 0.8, 0.7),
                ],
            ),
        },
        // ----- upper premolars -------------------------------------------------
        (true, 4) => ToothSpec {
            // Hexagonal occlusal outline: a broad, flat buccal half, mesial and distal sides
            // converging to a narrower, rounded lingual half, its cusp a little mesial.
            outline: outline(2.8, 3.0, 0.26, 0.03, 0.25),
            z_hoc: [0.65, 0.62, 0.24, 0.45],
            kappa: [0.62, 0.58, 0.74, 0.74],
            cej_lingual: -0.25,
            pole: [0.02, -0.01],
            shoulder: [2.4, 1.6],
            depressions: Vec::new(),
            field: posterior(
                0.50,
                vec![
                    cusp("buccal", 0.08, 0.42, 1.00, 2.2, 1.55, 0.68),
                    cusp("lingual", -0.04, -0.44, 0.87, 2.0, 1.45, 0.55),
                ],
                vec![
                    ridge([0.44, 0.16, 0.86], [0.36, -0.14, 0.72], 0.22, 0.50),
                    ridge([-0.44, 0.16, 0.80], [-0.44, -0.14, 0.68], 0.20, 0.50),
                ],
                vec![groove(0.60, 0.0, -0.55, 0.0, 0.45, 0.40)],
                vec![
                    blob([0.32, 0.01], -0.12, 0.6, 0.5),
                    blob([-0.32, 0.01], -0.12, 0.6, 0.5),
                ],
            ),
        },
        (true, 5) => ToothSpec {
            outline: outline(2.35, 2.1, 0.12, 0.03, 0.25),
            z_hoc: [0.65, 0.62, 0.24, 0.45],
            kappa: [0.62, 0.58, 0.74, 0.74],
            cej_lingual: -0.25,
            pole: [0.0, -0.01],
            shoulder: [2.4, 1.6],
            depressions: Vec::new(),
            field: posterior(
                0.52,
                vec![
                    cusp("buccal", 0.05, 0.42, 1.00, 2.1, 1.50, 0.50),
                    cusp("lingual", 0.0, -0.44, 0.86, 2.0, 1.45, 0.45),
                ],
                vec![
                    ridge([0.44, 0.15, 0.86], [0.38, -0.13, 0.76], 0.20, 0.50),
                    ridge([-0.44, 0.14, 0.80], [-0.42, -0.13, 0.72], 0.18, 0.50),
                ],
                vec![groove(0.55, 0.0, -0.50, 0.0, 0.42, 0.40)],
                vec![
                    blob([0.32, 0.0], -0.10, 0.55, 0.5),
                    blob([-0.32, 0.0], -0.10, 0.55, 0.5),
                ],
            ),
        },
        // ----- upper molars ----------------------------------------------------
        (true, 6) => ToothSpec {
            // Rhomboid table: square outlines (n ~ 3) with the lingual half sheared
            // distally, giving the acute mesiobuccal and distolingual angles.
            outline: outline(3.0, 2.9, 0.16, 0.06, -0.35),
            z_hoc: [0.62, 0.58, 0.22, 0.46],
            kappa: [0.60, 0.55, 0.74, 0.74],
            cej_lingual: -0.25,
            pole: [0.0, -0.02],
            shoulder: [2.5, 1.7],
            depressions: vec![dep(1.40, 0.10, 0.22)],
            field: posterior(
                0.56,
                vec![
                    cusp("mesiobuccal", 0.42, 0.36, 0.96, 2.5, 1.8, 0.52),
                    cusp("distobuccal", -0.30, 0.42, 0.93, 2.3, 1.7, 0.52),
                    cusp("mesiolingual", 0.44, -0.48, 1.00, 2.9, 1.9, 0.48),
                    cusp("distolingual", -0.48, -0.40, 0.85, 2.3, 1.7, 0.55),
                ],
                vec![
                    // The oblique ridge, mesiolingual to distobuccal (Carabelli's omitted).
                    ridge([0.44, -0.48, 0.96], [-0.30, 0.42, 0.86], 0.40, 0.70),
                    // Mesial and distal marginal ridges along the table border, joining the
                    // buccal and lingual cusps; the cusp cones carry the triangular ridges.
                    ridge([0.56, 0.34, 0.88], [0.56, -0.46, 0.92], 0.15, 0.75),
                    ridge([-0.51, 0.38, 0.80], [-0.51, -0.42, 0.74], 0.12, 0.75),
                ],
                vec![
                    groove(0.36, 0.02, 0.12, 0.04, 0.42, 0.42),
                    groove(0.12, 0.04, -0.05, 0.62, 0.40, 0.38),
                    groove(-0.10, 0.05, -0.30, 0.06, 0.40, 0.42),
                ],
                vec![
                    blob([0.36, 0.02], -0.18, 0.6, 0.5),
                    blob([0.02, 0.04], -0.20, 0.65, 0.55),
                    blob([-0.30, 0.06], -0.15, 0.5, 0.5),
                ],
            ),
        },
        (true, 7) => ToothSpec {
            outline: outline(3.0, 2.85, 0.19, 0.06, -0.40),
            z_hoc: [0.62, 0.57, 0.22, 0.46],
            kappa: [0.58, 0.54, 0.74, 0.74],
            cej_lingual: -0.25,
            pole: [-0.02, -0.02],
            shoulder: [2.5, 1.7],
            depressions: vec![dep(1.53, 0.10, 0.24)],
            field: posterior(
                0.56,
                vec![
                    cusp("mesiobuccal", 0.40, 0.40, 0.94, 2.4, 1.7, 0.55),
                    cusp("distobuccal", -0.38, 0.42, 0.86, 2.2, 1.6, 0.55),
                    cusp("mesiolingual", 0.42, -0.48, 1.00, 2.7, 1.8, 0.50),
                    cusp("distolingual", -0.44, -0.42, 0.77, 2.1, 1.6, 0.55),
                ],
                vec![
                    ridge([0.42, -0.48, 0.95], [-0.38, 0.42, 0.80], 0.42, 0.70),
                    ridge([0.54, 0.36, 0.86], [0.54, -0.46, 0.90], 0.15, 0.75),
                    ridge([-0.50, 0.38, 0.76], [-0.50, -0.42, 0.68], 0.12, 0.75),
                ],
                vec![
                    groove(0.34, 0.02, 0.10, 0.03, 0.42, 0.42),
                    groove(0.10, 0.03, 0.0, 0.62, 0.42, 0.40),
                    groove(-0.12, 0.04, -0.30, 0.05, 0.40, 0.42),
                ],
                vec![
                    blob([0.34, 0.02], -0.16, 0.6, 0.5),
                    blob([0.0, 0.03], -0.18, 0.65, 0.55),
                    blob([-0.30, 0.05], -0.16, 0.5, 0.5),
                ],
            ),
        },
        (true, 8) => ToothSpec {
            // Third molars vary widely; modelled as a rounder, smaller second molar.
            outline: outline(2.9, 2.75, 0.22, 0.07, -0.45),
            z_hoc: [0.60, 0.56, 0.22, 0.44],
            kappa: [0.56, 0.52, 0.74, 0.74],
            cej_lingual: -0.25,
            pole: [0.0, -0.02],
            shoulder: [2.5, 1.7],
            depressions: vec![dep(1.571, 0.10, 0.20)],
            field: posterior(
                0.55,
                vec![
                    cusp("mesiobuccal", 0.38, 0.40, 0.93, 2.2, 1.6, 0.60),
                    cusp("distobuccal", -0.35, 0.40, 0.86, 2.0, 1.5, 0.62),
                    cusp("mesiolingual", 0.40, -0.46, 1.00, 2.5, 1.7, 0.55),
                    cusp("distolingual", -0.40, -0.42, 0.78, 1.9, 1.4, 0.55),
                ],
                vec![
                    ridge([0.40, -0.46, 0.94], [-0.35, 0.40, 0.78], 0.35, 0.70),
                    ridge([0.52, 0.36, 0.84], [0.52, -0.44, 0.88], 0.14, 0.75),
                    ridge([-0.48, 0.36, 0.74], [-0.48, -0.40, 0.64], 0.10, 0.75),
                ],
                vec![
                    groove(0.35, 0.0, -0.35, 0.0, 0.40, 0.45),
                    groove(0.0, 0.03, 0.0, 0.60, 0.38, 0.40),
                ],
                vec![blob([0.0, 0.02], -0.18, 0.6, 0.55)],
            ),
        },
        // ----- lower anteriors -------------------------------------------------
        (false, 1) => ToothSpec {
            outline: outline(2.5, 2.3, 0.06, 0.02, 0.0),
            z_hoc: [0.60, 0.50, 0.22, 0.24],
            kappa: [0.70, 0.62, 0.20, 0.46],
            cej_lingual: -1.15,
            pole: [0.0, -0.15],
            shoulder: [2.3, 1.4],
            depressions: vec![dep(1.171, 0.16, 0.04), dep(1.971, 0.16, 0.04)],
            field: anterior(
                Crest {
                    y0: 0.35,
                    c: 0.04,
                    tip_x: 0.0,
                    slope_m: 0.05,
                    slope_d: 0.07,
                },
                0.22,
                [3.4, 1.5, 0.4],
                0.95,
                false,
                vec![
                    ridge([0.56, -0.33, 0.42], [0.70, 0.10, 0.88], 0.20, 0.45),
                    ridge([-0.52, -0.30, 0.42], [-0.64, 0.10, 0.86], 0.20, 0.45),
                ],
                vec![
                    blob([0.0, -0.13], -0.15, 0.8, 0.6),
                    blob([0.0, -0.33], 0.25, 0.9, 0.6),
                ],
            ),
        },
        (false, 2) => ToothSpec {
            outline: outline(2.5, 2.3, 0.06, 0.02, 0.0),
            z_hoc: [0.62, 0.52, 0.22, 0.24],
            kappa: [0.70, 0.62, 0.20, 0.46],
            cej_lingual: -1.15,
            pole: [0.0, -0.15],
            shoulder: [2.3, 1.4],
            depressions: vec![dep(1.171, 0.16, 0.04), dep(1.971, 0.16, 0.04)],
            field: anterior(
                Crest {
                    y0: 0.40,
                    c: 0.04,
                    tip_x: 0.05,
                    slope_m: 0.05,
                    slope_d: 0.06,
                },
                0.22,
                [3.6, 1.5, 0.4],
                0.95,
                false,
                vec![
                    ridge([0.55, -0.32, 0.42], [0.68, 0.10, 0.88], 0.20, 0.45),
                    ridge([-0.50, -0.30, 0.42], [-0.62, 0.10, 0.86], 0.20, 0.45),
                ],
                vec![
                    blob([0.02, -0.13], -0.16, 0.85, 0.6),
                    blob([0.0, -0.33], 0.30, 0.95, 0.6),
                ],
            ),
        },
        (false, 3) => ToothSpec {
            outline: outline(2.45, 2.25, 0.08, 0.02, 0.0),
            z_hoc: [0.52, 0.44, 0.26, 0.26],
            kappa: [0.62, 0.55, 0.22, 0.45],
            cej_lingual: -0.9,
            pole: [0.06, -0.15],
            shoulder: [2.2, 1.35],
            depressions: vec![dep(1.071, 0.15, 0.09), dep(2.071, 0.15, 0.09)],
            field: anterior(
                Crest {
                    y0: 0.55,
                    c: 0.03,
                    tip_x: 0.20,
                    slope_m: 0.46,
                    slope_d: 0.30,
                },
                0.25,
                [4.4, 1.6, 0.5],
                0.85,
                true,
                vec![ridge([0.06, -0.23, 0.42], [0.06, 0.13, 0.94], 0.35, 0.45)],
                vec![
                    blob([0.04, -0.32], 0.5, 1.2, 0.75),
                    blob([0.37, -0.10], -0.25, 0.8, 0.7),
                    blob([-0.34, -0.09], -0.22, 0.8, 0.7),
                ],
            ),
        },
        // ----- lower premolars -------------------------------------------------
        (false, 4) => ToothSpec {
            // First premolar: dominant buccal cusp; the small lingual cusp (tip near
            // two thirds of the buccal height) is shifted mesially.
            outline: outline(2.35, 2.15, 0.12, 0.03, 0.45),
            z_hoc: [0.66, 0.62, 0.24, 0.44],
            kappa: [0.62, 0.58, 0.74, 0.74],
            cej_lingual: -0.25,
            pole: [0.10, -0.02],
            shoulder: [2.4, 1.6],
            depressions: Vec::new(),
            field: posterior(
                0.50,
                vec![
                    cusp("buccal", 0.06, 0.42, 1.00, 1.6, 1.30, 0.75),
                    cusp("lingual", 0.18, -0.40, 0.72, 1.5, 1.10, 0.60),
                ],
                vec![
                    ridge([0.46, 0.18, 0.84], [0.28, -0.14, 0.66], 0.20, 0.50),
                    ridge([-0.46, 0.16, 0.78], [-0.40, -0.12, 0.62], 0.16, 0.50),
                ],
                vec![groove(0.50, 0.02, -0.40, 0.0, 0.45, 0.40)],
                vec![
                    blob([0.32, 0.0], -0.12, 0.55, 0.5),
                    blob([-0.32, 0.01], -0.12, 0.55, 0.5),
                ],
            ),
        },
        (false, 5) => ToothSpec {
            // Three-cusp form with the Y groove pattern, the most common mandibular second
            // premolar variant (Wheeler's, mandibular premolars chapter).
            outline: outline(2.35, 2.1, 0.13, 0.03, 0.20),
            z_hoc: [0.65, 0.62, 0.24, 0.45],
            kappa: [0.62, 0.58, 0.74, 0.74],
            cej_lingual: -0.25,
            pole: [0.02, -0.04],
            shoulder: [2.4, 1.6],
            depressions: vec![dep(4.71, 0.09, 0.12)],
            field: posterior(
                0.52,
                vec![
                    cusp("buccal", 0.04, 0.42, 1.00, 2.2, 1.5, 0.55),
                    cusp("mesiolingual", 0.32, -0.40, 0.86, 1.9, 1.35, 0.58),
                    cusp("distolingual", -0.34, -0.38, 0.85, 1.8, 1.3, 0.62),
                ],
                vec![
                    ridge([0.44, 0.16, 0.86], [0.28, -0.16, 0.74], 0.22, 0.50),
                    ridge([-0.44, 0.14, 0.80], [-0.36, -0.15, 0.70], 0.18, 0.50),
                ],
                vec![
                    groove(0.45, 0.04, -0.35, 0.02, 0.45, 0.40),
                    // The lingual arm of the Y starts on the central groove, between the
                    // two lingual cusps.
                    groove(0.03, 0.03, 0.0, -0.62, 0.40, 0.38),
                ],
                vec![blob([0.0, 0.02], -0.15, 0.6, 0.5)],
            ),
        },
        // ----- lower molars ----------------------------------------------------
        (false, 6) => ToothSpec {
            // The crown converges lingually: taper_x must exceed the lingual shear, or
            // the mesial outline slants out towards the lingual (pear-shaped table).
            outline: outline(2.35, 2.1, 0.34, 0.07, 0.22),
            z_hoc: [0.62, 0.58, 0.22, 0.50],
            kappa: [0.62, 0.56, 0.74, 0.74],
            cej_lingual: -0.25,
            pole: [0.0, -0.05],
            shoulder: [2.5, 1.7],
            depressions: vec![dep(1.75, 0.10, 0.22), dep(4.75, 0.09, 0.15)],
            field: posterior(
                0.55,
                vec![
                    cusp("mesiobuccal", 0.56, 0.44, 0.90, 2.5, 1.75, 0.55),
                    cusp("distobuccal", -0.07, 0.48, 0.85, 2.3, 1.7, 0.55),
                    cusp("distal", -0.65, 0.29, 0.78, 2.0, 1.5, 0.60),
                    cusp("mesiolingual", 0.49, -0.55, 1.00, 2.8, 1.85, 0.50),
                    cusp("distolingual", -0.36, -0.55, 0.93, 2.4, 1.7, 0.55),
                ],
                vec![
                    ridge([0.56, 0.44, 0.82], [0.49, -0.55, 0.89], 0.28, 0.55),
                    ridge([-0.65, 0.29, 0.68], [-0.36, -0.55, 0.87], 0.26, 0.50),
                ],
                vec![
                    groove(0.50, 0.03, 0.0, 0.0, 0.45, 0.42),
                    groove(0.0, 0.0, -0.48, 0.04, 0.45, 0.42),
                    groove(0.0, 0.05, -0.10, 0.66, 0.40, 0.40),
                    groove(0.0, -0.05, 0.05, -0.68, 0.38, 0.38),
                ],
                vec![
                    blob([0.36, 0.02], -0.20, 0.6, 0.5),
                    blob([0.0, 0.0], -0.22, 0.6, 0.55),
                    blob([-0.32, 0.05], -0.18, 0.5, 0.5),
                ],
            ),
        },
        (false, 7) => ToothSpec {
            outline: outline(2.35, 2.1, 0.33, 0.06, 0.20),
            z_hoc: [0.62, 0.58, 0.22, 0.50],
            kappa: [0.60, 0.56, 0.74, 0.74],
            cej_lingual: -0.25,
            pole: [0.0, 0.0],
            shoulder: [2.5, 1.7],
            depressions: vec![dep(1.571, 0.10, 0.24), dep(4.712, 0.09, 0.15)],
            field: posterior(
                0.56,
                vec![
                    cusp("mesiobuccal", 0.42, 0.45, 0.90, 2.4, 1.7, 0.55),
                    cusp("distobuccal", -0.42, 0.45, 0.84, 2.2, 1.6, 0.55),
                    cusp("mesiolingual", 0.44, -0.50, 1.00, 2.6, 1.75, 0.50),
                    cusp("distolingual", -0.44, -0.50, 0.92, 2.3, 1.6, 0.55),
                ],
                vec![
                    ridge([0.42, 0.45, 0.86], [0.44, -0.50, 0.93], 0.30, 0.55),
                    ridge([-0.42, 0.45, 0.80], [-0.44, -0.50, 0.86], 0.26, 0.50),
                ],
                vec![
                    groove(0.50, 0.0, -0.50, 0.0, 0.45, 0.45),
                    groove(0.0, 0.04, 0.0, 0.65, 0.42, 0.40),
                    groove(0.0, -0.04, 0.0, -0.65, 0.40, 0.40),
                ],
                vec![blob([0.0, 0.0], -0.22, 0.7, 0.55)],
            ),
        },
        (false, 8) => ToothSpec {
            // Third molar: rounder and less regular than the second (documented simplification).
            outline: outline(2.15, 2.0, 0.33, 0.07, 0.18),
            z_hoc: [0.60, 0.56, 0.22, 0.48],
            kappa: [0.58, 0.54, 0.74, 0.74],
            cej_lingual: -0.25,
            pole: [0.0, -0.02],
            shoulder: [2.5, 1.7],
            depressions: vec![dep(1.571, 0.10, 0.20)],
            field: posterior(
                0.55,
                vec![
                    cusp("mesiobuccal", 0.40, 0.42, 0.92, 2.2, 1.6, 0.60),
                    cusp("distobuccal", -0.38, 0.42, 0.84, 2.0, 1.5, 0.60),
                    cusp("mesiolingual", 0.42, -0.48, 1.00, 2.4, 1.65, 0.55),
                    cusp("distolingual", -0.42, -0.46, 0.88, 2.1, 1.5, 0.55),
                ],
                vec![ridge([0.40, 0.42, 0.86], [0.42, -0.48, 0.92], 0.26, 0.55)],
                vec![
                    groove(0.40, 0.0, -0.40, 0.0, 0.40, 0.45),
                    groove(0.0, 0.03, 0.0, 0.60, 0.38, 0.40),
                ],
                vec![blob([0.0, 0.0], -0.18, 0.6, 0.55)],
            ),
        },
        (_, p) => unreachable!("positions run 1..=8, got {p}"),
    }
}

/// The spec of `fdi` with the anatomic variants `p` selects: the two-cusp lower second
/// premolar (one lingual cusp, an H / U central groove with mesial and distal pits).
pub(crate) fn tooth_spec_for(fdi: Fdi, p: &CrownParams) -> ToothSpec {
    let mut spec = tooth_spec(fdi);
    let lower = fdi.arch() == dentcraft_case::Arch::Lower;
    if lower && fdi.position() == 5 && !p.lower_second_premolar_three_cusps {
        spec.depressions.clear();
        spec.pole = [0.02, -0.02];
        spec.field = posterior(
            0.52,
            vec![
                cusp("buccal", 0.04, 0.42, 1.00, 2.2, 1.5, 0.55),
                cusp("lingual", 0.02, -0.42, 0.86, 2.0, 1.45, 0.50),
            ],
            vec![
                ridge([0.44, 0.16, 0.86], [0.38, -0.14, 0.78], 0.22, 0.50),
                ridge([-0.44, 0.14, 0.80], [-0.42, -0.14, 0.74], 0.18, 0.50),
            ],
            // The U form: the central groove bows lingually between the two pits.
            vec![
                groove(0.50, 0.02, 0.0, -0.06, 0.42, 0.40),
                groove(0.0, -0.06, -0.48, 0.02, 0.42, 0.40),
            ],
            vec![
                blob([0.32, 0.02], -0.12, 0.55, 0.5),
                blob([-0.32, 0.02], -0.12, 0.55, 0.5),
            ],
        );
    }
    if p.has_feature_adjustments() {
        adjust_features(fdi, p, &mut spec);
    }
    spec
}

/// Per-feature corrections ([`FeatureAdjust`]) applied to the designed cusps and marginal ridges
/// of a posterior table: heights in crown-height fractions (the relief factors then scale them
/// like the rest of the relief), shifts in half-width fractions of the spread-corrected frame (so
/// a shift is millimetres on the finished table), sharpness on the cone slope / ridge crest
/// width. Anterior teeth take only the contact bulges.
fn adjust_features(fdi: Fdi, p: &CrownParams, spec: &mut ToothSpec) {
    let dims = scaled_dims(fdi, p);
    let (half_md, half_bl) = (dims.md / 2.0, dims.bl / 2.0);
    let dz = |a: &FeatureAdjust| a.height / dims.height;
    let dx = |a: &FeatureAdjust| a.mesial / half_md;
    let dy = |a: &FeatureAdjust| a.buccal / (OCCLUSAL_SPREAD * half_bl);
    // Anterior teeth: no designed cusp list, and their lingual ridges blend into the incisal crest.
    let Field::Posterior(f) = &mut spec.field else {
        return;
    };
    for (c, a) in f.cusps.iter_mut().zip(&p.cusps) {
        if a.is_default() {
            continue;
        }
        c.z_frac += dz(a);
        c.fx += dx(a);
        c.fy += dy(a);
        c.slope *= a.sharpness;
    }
    let ridges = &mut f.ridges;
    for (side, i) in marginal_ridge_indices(ridges).into_iter().enumerate() {
        let (Some(i), a) = (i, &p.marginal_ridges[side]) else {
            continue;
        };
        if a.is_default() {
            continue;
        }
        let r = &mut ridges[i];
        r.za += dz(a);
        r.zb += dz(a);
        r.a[0] += dx(a);
        r.b[0] += dx(a);
        r.a[1] += dy(a);
        r.b[1] += dy(a);
        r.sigma /= a.sharpness;
    }
}

/// How much the per-feature corrections raise the occlusal surface of one crown, point by point:
/// the corrected minus the uncorrected occlusal field, in the template frame. A caller that squeezes
/// the relief into a small space (lower the table, keep the walls) can squeeze the uncorrected
/// relief and add the lift back whole, so a raised cusp stands as far above the rest as it was
/// raised. Approximate where the occlusal field blends into the walls (the rim, a few tenths of a
/// millimetre).
pub struct FeatureLift {
    corrected: Field,
    plain: Field,
    ctx: FieldCtx,
    mirrored: bool,
    scale: f64,
}

impl FeatureLift {
    /// `None` when `params` (sanitised) carry no height or position correction of a cusp or a
    /// marginal ridge (contact bulges do not lift the table).
    pub fn new(fdi: Fdi, params: &CrownParams) -> Option<Self> {
        let p = params.sanitised();
        let plain_p = p.without_feature_adjustments();
        let lifts = |a: &FeatureAdjust| {
            a.height != 0.0 || a.mesial != 0.0 || a.buccal != 0.0 || a.sharpness != 1.0
        };
        if !p.cusps.iter().chain(&p.marginal_ridges).any(lifts) {
            return None;
        }
        let corrected = tooth_spec_for(fdi, &p);
        let plain = tooth_spec_for(fdi, &plain_p);
        let dims = scaled_dims(fdi, &p);
        let ctx = FieldCtx {
            wear: p.wear,
            cusp_factor: p.cusp_height,
            groove: p.groove_depth,
            sharp: p.sharpness,
            mamelons: false,
            rim: corrected.kappa,
            ..FieldCtx::reference(
                dims.md / 2.0,
                dims.bl / 2.0,
                dims.height,
                (
                    corrected.pole[0] * dims.md / 2.0,
                    corrected.pole[1] * dims.bl / 2.0,
                ),
            )
        };
        // the template's vertical calibration (see `build_crown`)
        let raw = build_once(
            fdi,
            &CrownParams {
                groove_depth: 1.0,
                sharpness: 1.0,
                carabelli: false,
                mamelons: false,
                ..plain_p
            },
            0.0,
            1.0,
        );
        let raw_top = raw
            .positions
            .iter()
            .map(|q| q.z)
            .fold(f64::NEG_INFINITY, f64::max);
        let scale = if raw_top > 1e-6 {
            dims.height / raw_top
        } else {
            1.0
        };
        Some(Self {
            corrected: corrected.field,
            plain: plain.field,
            ctx,
            mirrored: matches!(fdi.quadrant(), 2 | 4),
            scale,
        })
    }

    /// Lift (mm, template frame) at the plan point `(x, y)` of the finished template (mirrored
    /// for quadrants 2 and 4 like the template itself).
    pub fn at(&self, x: f64, y: f64) -> f64 {
        let x = if self.mirrored { -x } else { x };
        self.scale * (self.corrected.height(x, y, &self.ctx) - self.plain.height(x, y, &self.ctx))
    }
}

/// Bulges the mesial (`contact_bulge[0]`) and distal proximal wall outward (radially from the crown
/// axis; a negative value flattens it mesiodistally) around the contact landmarks: a Gaussian of 0.4 of the smaller of the mesiodistal width
/// and the height (wide enough that a thin incisor wall does not fold), fading to
/// nothing over 1.5 mm above the highest cervical vertex of that side (the cervical line stays)
/// and towards the middle of the crown. At most 6 % of the mesiodistal width.
fn bulge_contacts(
    positions: &mut [DVec3],
    cervical: &[u32],
    landmarks: &CrownLandmarks,
    bulge: [f64; 2],
    dims: &ScaledDims,
) {
    let sigma = 0.4 * dims.md.min(dims.height);
    let mut locked = vec![false; positions.len()];
    for &v in cervical {
        locked[v as usize] = true;
    }
    // A small tooth takes a proportionally small bulge (a lower incisor folds its thin proximal
    // wall past about 6 % of its width).
    let limit = (0.06 * dims.md).min(crate::MAX_CONTACT_BULGE);
    for (side, &b) in bulge.iter().enumerate() {
        if b == 0.0 {
            continue;
        }
        let b = b.clamp(-limit, limit);
        let sign = if side == 0 { 1.0 } else { -1.0 };
        let contact = if side == 0 {
            landmarks.mesial_contact
        } else {
            landmarks.distal_contact
        };
        let c = positions[contact as usize];
        let floor = cervical
            .iter()
            .map(|&v| positions[v as usize])
            .filter(|q| q.x * sign > 0.0)
            .map(|q| q.z)
            .fold(f64::NEG_INFINITY, f64::max);
        for (i, q) in positions.iter_mut().enumerate() {
            if locked[i] || q.x * sign <= 0.0 {
                continue;
            }
            // fades in from the middle of the crown (no step at x = 0) and out at the cervix
            let smooth = |t: f64| {
                let t = t.clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let fade = smooth((q.z - floor) / 1.5) * smooth(q.x * sign / (0.25 * dims.md));
            let w = (-(*q - c).length_squared() / (sigma * sigma)).exp() * fade;
            // A bulge goes out radially (in plan, from the crown axis): a star-shaped crown stays
            // star-shaped, which a mesiodistal shear breaks on the thin edges of incisors. A
            // flattening goes straight back mesiodistally: radially inward it would pinch the
            // labial and lingual faces of a thin incisal edge into each other.
            let r = glam::DVec2::new(q.x, q.y);
            match r.try_normalize() {
                Some(dir) if b > 0.0 => {
                    q.x += b * w * dir.x;
                    q.y += b * w * dir.y;
                }
                _ => q.x += sign * b * w,
            }
        }
    }
}

/// The cusp of Carabelli on the lingual surface of the mesiolingual cusp of an upper first
/// molar, about a third of the way from the height of contour to the occlusal rim.
fn carabelli() -> TubercleSpec {
    TubercleSpec {
        theta: TAU - 1.0,
        lambda: 0.30,
        sigma_theta: 0.16,
        sigma_lambda: 0.14,
        height: 1.3,
    }
}

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------

struct ScaledDims {
    md: f64,
    bl: f64,
    height: f64,
    cervix_md: f64,
    cervix_bl: f64,
}

fn scaled_dims(fdi: Fdi, p: &CrownParams) -> ScaledDims {
    let dim = dimensions(fdi);
    ScaledDims {
        md: dim.mesiodistal * p.mesiodistal,
        bl: dim.buccolingual * p.buccolingual,
        height: dim.crown_length * p.height,
        cervix_md: dim.mesiodistal_cervix * p.mesiodistal,
        cervix_bl: dim.buccolingual_cervix * p.buccolingual,
    }
}

/// Build the raw right-frame surface of `fdi` at the given wear and cusp factor.
fn build_once(fdi: Fdi, p: &CrownParams, wear: f64, cusp_factor: f64) -> BuiltSurface {
    let dim = dimensions(fdi);
    let spec = tooth_spec_for(fdi, p);
    let upper_first_molar = fdi.arch() == dentcraft_case::Arch::Upper && fdi.position() == 6;
    let tubercles = if p.carabelli && upper_first_molar {
        vec![carabelli()]
    } else {
        Vec::new()
    };
    let dims = scaled_dims(fdi, p);
    let tuning = SurfaceTuning {
        outline: spec.outline,
        z_hoc: spec.z_hoc,
        kappa: spec.kappa,
        cej: [
            dim.cej_mesial * p.height,
            dim.cej_distal * p.height,
            0.0,
            spec.cej_lingual * p.height,
        ],
        cej_power: 3.0,
        pole: spec.pole,
        shoulder: spec.shoulder,
        depressions: spec.depressions.clone(),
        tubercles,
    };
    let request = SurfaceRequest {
        columns: COLUMNS,
        rows: ROW_BUDGET,
        wall_weight: WALL_WEIGHT,
        md: dims.md,
        bl: dims.bl,
        height: dims.height,
        cervix_md: dims.cervix_md,
        cervix_bl: dims.cervix_bl,
        tuning: &tuning,
        field: &spec.field,
        wear,
        cusp_factor,
        groove: p.groove_depth,
        sharp: p.sharpness,
        mamelons: p.mamelons,
        labial_convexity: p.labial_convexity,
        labial_ridges: p.labial_ridges,
    };
    build_surface(&request)
}

/// Build the crown template for `fdi` (any quadrant) with sanitised `params`.
pub(crate) fn build_crown(fdi: Fdi, params: &CrownParams) -> CrownTemplate {
    let p = params.sanitised();
    let dims = scaled_dims(fdi, &p);
    let spec = tooth_spec_for(fdi, &p);

    // Calibration: the reference build (wear 0, cusp factor 1, the default relief and no
    // tubercle) must measure exactly the textbook crown length, so its sampling shortfall fixes
    // a vertical scale that is applied to every build of this tooth, worn or not.
    // Per-feature corrections stay out of the reference too: raising the highest cusp must raise
    // the crown, not be calibrated away.
    let reference_params = CrownParams {
        groove_depth: 1.0,
        sharpness: 1.0,
        carabelli: false,
        mamelons: false,
        ..p.without_feature_adjustments()
    };
    let reference = build_once(fdi, &reference_params, 0.0, 1.0);
    let z_ref = reference
        .positions
        .iter()
        .map(|q| q.z)
        .fold(f64::NEG_INFINITY, f64::max);
    let scale = if z_ref > 1e-6 {
        dims.height / z_ref
    } else {
        1.0
    };

    let built = if p == reference_params && p.wear == 0.0 && p.cusp_height == 1.0 {
        reference
    } else {
        build_once(fdi, &p, p.wear, p.cusp_height)
    };
    debug_assert_eq!(
        built.positions.len(),
        built.columns * built.rows + 1,
        "pole fan layout"
    );
    debug_assert!(built.shoulder_start < built.table_start && built.table_start < built.rows);
    debug_assert_eq!(built.pole as usize, built.positions.len() - 1);
    let tubercle_tips = built.tubercle_tips.clone();
    let mut positions = built.positions;
    for q in &mut positions {
        q.z *= scale;
    }
    let mut triangles = built.triangles.clone();
    let mut cervical = built.cervical.clone();

    // Ensure every generated crown is radially single-valued about build_crown's
    // cervical pole (e.g. steep distal-lingual rim on lower first premolars or
    // extreme cusp_height parameters). Untouched when already valid.
    let mut mesh = dentcraft_mesh::TriMesh::new(positions, triangles);
    let pole = crate::user_library::radial_pole(&mesh, &cervical);
    if !crate::user_library::radially_failing(&mesh, pole, 0.0).is_empty() {
        let _ = crate::user_library::repair_radial(&mut mesh, &cervical);
    }
    positions = mesh.positions;
    triangles = mesh.triangles;

    let field_ctx = FieldCtx {
        wear: p.wear,
        cusp_factor: p.cusp_height,
        ..FieldCtx::reference(
            dims.md / 2.0,
            dims.bl / 2.0,
            dims.height,
            (spec.pole[0] * dims.md / 2.0, spec.pole[1] * dims.bl / 2.0),
        )
    };
    relax_creases(&mut positions, &triangles, &cervical);
    let mut landmarks = find_landmarks(&positions, &spec.field, &field_ctx, fdi.is_anterior());
    for &v in &tubercle_tips {
        landmarks.cusps.push(CuspLandmark {
            name: "carabelli".into(),
            vertex: v,
        });
    }
    if !landmarks.cusps.is_empty() {
        settle_cusp_summits(&mut positions, &triangles, &mut landmarks, &dims);
        // Flooding can leave a steep step where a plateau meets the rim: round it again
        // (smoothing towards the neighbours' mean never raises a new summit).
        relax_creases(&mut positions, &triangles, &cervical);
    }
    if p.contact_bulge.iter().any(|&b| b != 0.0) {
        bulge_contacts(
            &mut positions,
            &cervical,
            &landmarks,
            p.contact_bulge,
            &dims,
        );
    }

    // Quadrants 2 and 4: in the mouth +X = facial x occlusal points distally, so the
    // generated tooth (+X mesial) is mirrored to keep the real tooth's handedness.
    if matches!(fdi.quadrant(), 2 | 4) {
        for q in &mut positions {
            q.x = -q.x;
        }
        for t in &mut triangles {
            t.swap(1, 2);
        }
        cervical.reverse();
    }

    CrownTemplate {
        mesh: dentcraft_mesh::TriMesh::new(positions, triangles),
        cervical,
        landmarks,
    }
}

/// Lingual CEJ curvature of `fdi` at the textbook height (mm, usually negative).
pub(crate) fn cej_lingual(fdi: Fdi) -> f64 {
    tooth_spec(fdi).cej_lingual
}

/// Landmarks of a crown of type `fdi` with the +X-mesial frame and sanitised `p`, found on
/// `positions` the way the parametric crown finds its own (designed cusp tips of the textbook
/// tooth, extremes along the frame axes).
pub(crate) fn landmarks_for(fdi: Fdi, positions: &[DVec3], p: &CrownParams) -> CrownLandmarks {
    let spec = tooth_spec_for(fdi, p);
    let dims = scaled_dims(fdi, p);
    let ctx = FieldCtx::reference(
        dims.md / 2.0,
        dims.bl / 2.0,
        dims.height,
        (spec.pole[0] * dims.md / 2.0, spec.pole[1] * dims.bl / 2.0),
    );
    find_landmarks(positions, &spec.field, &ctx, fdi.is_anterior())
}

/// Landmarks of a crown whose surface is a library's own anatomy: like [`landmarks_for`], but
/// every cusp tip is one of the crown's own occlusal peaks (a vertex in the upper half of the
/// crown that nothing within a fifth of the crown's smaller width, in plan, rises above), the
/// one nearest the designed tip of that name. A designed cusp with no peak within half the
/// crown's smaller width keeps the highest vertex near the designed tip.
pub(crate) fn landmarks_from_surface(
    fdi: Fdi,
    positions: &[DVec3],
    p: &CrownParams,
) -> CrownLandmarks {
    let mut landmarks = landmarks_for(fdi, positions, p);
    if landmarks.cusps.is_empty() {
        return landmarks;
    }
    let dims = scaled_dims(fdi, p);
    let radius = 0.2 * dims.md.min(dims.bl);
    let top = positions.iter().map(|q| q.z).fold(f64::MIN, f64::max);
    let peaks = occlusal_peaks(positions, radius, 0.5 * top);
    let mut used = vec![false; peaks.len()];
    let reach = 0.5 * dims.md.min(dims.bl);
    for cusp in &mut landmarks.cusps {
        // The designed tip: the fallback landmark already sits near it.
        let tip = positions[cusp.vertex as usize];
        let near = |v: u32| {
            let q = positions[v as usize];
            ((q.x - tip.x).powi(2) + (q.y - tip.y).powi(2)).sqrt()
        };
        if let Some(k) = (0..peaks.len())
            .filter(|&k| !used[k] && near(peaks[k]) < reach)
            .min_by(|&a, &b| near(peaks[a]).total_cmp(&near(peaks[b])))
        {
            used[k] = true;
            cusp.vertex = peaks[k];
        }
    }
    landmarks
}

/// Vertex neighbourhoods of a triangle list.
fn vertex_neighbours(n: usize, triangles: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let mut neighbours = vec![Vec::new(); n];
    for t in triangles {
        for e in 0..3 {
            let (a, b) = (t[e], t[(e + 1) % 3]);
            neighbours[a as usize].push(b);
            neighbours[b as usize].push(a);
        }
    }
    for list in &mut neighbours {
        list.sort_unstable();
        list.dedup();
    }
    neighbours
}

/// Summits of the vertex graph at or above `floor`, as (vertex, topographic prominence), the
/// highest first: a descending union-find sweep, a summit dying where its region first joins
/// a higher one. The highest summit's prominence is infinite.
pub(crate) fn summits(positions: &[DVec3], neighbours: &[Vec<u32>], floor: f64) -> Vec<(u32, f64)> {
    let n = positions.len();
    let z = |v: usize| positions[v].z;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| z(b).total_cmp(&z(a)).then(a.cmp(&b)));
    let mut parent: Vec<usize> = (0..n).collect();
    let peak: Vec<usize> = (0..n).collect();
    let mut done = vec![false; n];
    let mut prominence = vec![f64::INFINITY; n];
    let mut born = vec![false; n];
    fn find(parent: &mut [usize], mut v: usize) -> usize {
        while parent[v] != v {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        v
    }
    for &v in &order {
        done[v] = true;
        born[v] = neighbours[v].iter().all(|&w| !done[w as usize]);
        for &w in &neighbours[v] {
            let w = w as usize;
            if !done[w] {
                continue;
            }
            let (rv, rw) = (find(&mut parent, v), find(&mut parent, w));
            if rv == rw {
                continue;
            }
            let (hi, lo) = if (z(peak[rv]), std::cmp::Reverse(peak[rv]))
                >= (z(peak[rw]), std::cmp::Reverse(peak[rw]))
            {
                (rv, rw)
            } else {
                (rw, rv)
            };
            let p = peak[lo];
            prominence[p] = prominence[p].min(z(p) - z(v));
            parent[lo] = hi;
        }
    }
    let mut out: Vec<(u32, f64)> = (0..n)
        .filter(|&v| born[v] && z(v) >= floor)
        .map(|v| (v as u32, prominence[v]))
        .collect();
    out.sort_by(|a, b| z(b.0 as usize).total_cmp(&z(a.0 as usize)));
    out
}

/// Rounds creases sharper than the mesh can carry, and keeps the crown radially star-shaped
/// about its cervical centre (crown design certifies a seated template by that radial
/// Jacobian): where two triangles sharing an edge turn their normals more than ~100 degrees
/// apart (a fissure or pit narrower than the sampling), or a face turns towards the cervical
/// centre (a fissure wall steeper than its view from the root), the vertices around it move
/// part of the way to their neighbours' mean height, until none is left. Only `Z` changes
/// and the cervical loop stays put, so the table remains a graph over XY and every wall
/// column keeps its ray.
fn relax_creases(positions: &mut [DVec3], triangles: &[[u32; 3]], cervical: &[u32]) {
    let centre = cervical
        .iter()
        .map(|&v| positions[v as usize])
        .sum::<DVec3>()
        / cervical.len() as f64;
    let origin = centre - DVec3::Z * 0.01;
    let neighbours = vertex_neighbours(positions.len(), triangles);
    let mut fixed = vec![false; positions.len()];
    for &v in cervical {
        fixed[v as usize] = true;
    }
    let mut edge_tris: std::collections::HashMap<(u32, u32), Vec<usize>> = Default::default();
    for (k, t) in triangles.iter().enumerate() {
        for e in 0..3 {
            let (a, b) = (t[e], t[(e + 1) % 3]);
            edge_tris.entry((a.min(b), a.max(b))).or_default().push(k);
        }
    }
    for _ in 0..200 {
        let normal = |k: usize| {
            let [a, b, c] = triangles[k].map(|v| positions[v as usize]);
            (b - a).cross(c - a).normalize_or_zero()
        };
        let mut sharp: Vec<u32> = Vec::new();
        // A slope too steep for the radial view is a plane, which the neighbours' mean leaves
        // as it is: such faces are flattened towards their own mean height instead, which
        // spreads the drop over a wider band until every face clears the margin.
        let mut flat = vec![(0.0f64, 0u32); positions.len()];
        for (&(a, b), tris) in &edge_tris {
            if tris.len() == 2 && normal(tris[0]).dot(normal(tris[1])) < -0.15 {
                sharp.extend([a, b]);
                for k in tris {
                    sharp.extend(triangles[*k]);
                    for &v in &triangles[*k] {
                        sharp.extend(&neighbours[v as usize]);
                    }
                }
            }
        }
        for t in triangles {
            let [a, b, c] = t.map(|v| positions[v as usize]);
            let cross = (b - a).cross(c - a);
            let out = ((a + b + c) / 3.0 - origin).normalize_or_zero();
            // A margin over the bare sign: the design seats, scales and thickens the crown.
            if cross.dot(out) <= 0.1 * cross.length() {
                let mean = (a.z + b.z + c.z) / 3.0;
                for &v in t {
                    let f = &mut flat[v as usize];
                    f.0 += mean;
                    f.1 += 1;
                }
            }
        }
        if sharp.is_empty() && flat.iter().all(|f| f.1 == 0) {
            return;
        }
        for (v, &(sum, n)) in flat.iter().enumerate() {
            if n > 0 && !fixed[v] {
                let q = &mut positions[v];
                q.z += 0.5 * (sum / f64::from(n) - q.z);
            }
        }
        sharp.sort_unstable();
        sharp.dedup();
        let target: Vec<f64> = sharp
            .iter()
            .map(|&v| {
                let list = &neighbours[v as usize];
                list.iter().map(|&w| positions[w as usize].z).sum::<f64>() / list.len() as f64
            })
            .collect();
        for (&v, t) in sharp.iter().zip(target) {
            if !fixed[v as usize] {
                let q = &mut positions[v as usize];
                q.z += 0.6 * (t - q.z);
            }
        }
    }
}

/// Makes the designed cusps the only summits of the occlusal surface: each cusp landmark
/// moves to the most prominent summit near its designed tip, and every other summit above the
/// height of contour (bumps where ridges cross the rim, mostly a few hundredths of a
/// millimetre) is flooded down to the saddle that joins it to higher ground — a grayscale
/// reconstruction from the cusp tips and everything below half the crown height. Vertices only
/// move down along `Z`: the table stays a graph over XY and the walls keep their rays.
fn settle_cusp_summits(
    positions: &mut [DVec3],
    triangles: &[[u32; 3]],
    landmarks: &mut CrownLandmarks,
    dims: &ScaledDims,
) {
    let neighbours = vertex_neighbours(positions.len(), triangles);
    let top = positions.iter().map(|q| q.z).fold(f64::MIN, f64::max);
    let floor = 0.5 * top;
    let found = summits(positions, &neighbours, floor);
    let reach = 0.45 * dims.md.min(dims.bl);
    let tips: Vec<DVec3> = landmarks
        .cusps
        .iter()
        .map(|c| positions[c.vertex as usize])
        .collect();
    let plan = |v: u32, tip: DVec3| {
        let q = positions[v as usize];
        (q.x - tip.x).hypot(q.y - tip.y)
    };
    let mut used = vec![false; found.len()];
    for (i, cusp) in landmarks.cusps.iter_mut().enumerate() {
        // Among the unused summits within reach that lie in this cusp's own territory (nearer
        // its designed tip than any other cusp's), the most prominent, nearer ones preferred
        // when the prominences are alike.
        let score = |k: usize| found[k].1.min(0.5) - 0.05 * plan(found[k].0, tips[i]);
        let best = (0..found.len())
            .filter(|&k| {
                let d = plan(found[k].0, tips[i]);
                !used[k]
                    && found[k].1 > 0.02
                    && d < reach
                    && tips.iter().all(|&t| d <= plan(found[k].0, t) + 1e-9)
            })
            .max_by(|&a, &b| score(a).total_cmp(&score(b)));
        if let Some(k) = best {
            used[k] = true;
            cusp.vertex = found[k].0;
        }
    }

    #[derive(PartialEq)]
    struct Level(f64, u32);
    impl Eq for Level {}
    impl PartialOrd for Level {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Level {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&other.0).then(other.1.cmp(&self.1))
        }
    }
    let n = positions.len();
    let mut level = vec![f64::NEG_INFINITY; n];
    let mut heap = std::collections::BinaryHeap::new();
    let seeds = landmarks.cusps.iter().map(|c| c.vertex as usize);
    for v in (0..n).filter(|&v| positions[v].z < floor).chain(seeds) {
        level[v] = positions[v].z;
        heap.push(Level(level[v], v as u32));
    }
    while let Some(Level(l, v)) = heap.pop() {
        if l < level[v as usize] {
            continue;
        }
        for &w in &neighbours[v as usize] {
            let w = w as usize;
            let candidate = l.min(positions[w].z);
            if candidate > level[w] {
                level[w] = candidate;
                heap.push(Level(candidate, w as u32));
            }
        }
    }
    for (q, l) in positions.iter_mut().zip(level) {
        if l.is_finite() && l < q.z {
            q.z = l;
        }
    }
}

/// Vertices at or above `floor` with no higher vertex within `radius` in plan.
fn occlusal_peaks(positions: &[DVec3], radius: f64, floor: f64) -> Vec<u32> {
    let cell = |q: &DVec3| ((q.x / radius).floor() as i64, (q.y / radius).floor() as i64);
    let mut grid: std::collections::HashMap<(i64, i64), Vec<u32>> = Default::default();
    for (i, q) in positions.iter().enumerate() {
        if q.z >= floor {
            grid.entry(cell(q)).or_default().push(i as u32);
        }
    }
    let higher = |a: u32, b: u32| {
        let (pa, pb) = (positions[a as usize], positions[b as usize]);
        pa.z > pb.z || (pa.z == pb.z && a < b)
    };
    let mut peaks = Vec::new();
    for (i, q) in positions.iter().enumerate() {
        if q.z < floor {
            continue;
        }
        let (cx, cy) = cell(q);
        let beaten = (-1..=1).any(|dx| {
            (-1..=1).any(|dy| {
                grid.get(&(cx + dx, cy + dy)).is_some_and(|list| {
                    list.iter().any(|&j| {
                        let o = positions[j as usize];
                        j != i as u32
                            && (o.x - q.x).powi(2) + (o.y - q.y).powi(2) < radius * radius
                            && higher(j, i as u32)
                    })
                })
            })
        });
        if !beaten {
            peaks.push(i as u32);
        }
    }
    peaks
}

// ---------------------------------------------------------------------------
// Landmarks
// ---------------------------------------------------------------------------

fn arg_extreme(positions: &[DVec3], score: impl Fn(&DVec3) -> f64) -> u32 {
    let mut best = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (i, q) in positions.iter().enumerate() {
        let s = score(q);
        if s > best_score {
            best_score = s;
            best = i;
        }
    }
    best as u32
}

/// Highest vertex near each designed cusp tip; nearest vertex as a fallback.
fn cusp_landmark(positions: &[DVec3], tx: f64, ty: f64, name: &str) -> CuspLandmark {
    let mut best = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (i, q) in positions.iter().enumerate() {
        let d2 = (q.x - tx) * (q.x - tx) + (q.y - ty) * (q.y - ty);
        let score = if d2 < 1.69 { 1e6 + q.z } else { -d2 };
        if score > best_score {
            best_score = score;
            best = i;
        }
    }
    CuspLandmark {
        name: name.into(),
        vertex: best as u32,
    }
}

/// The top of the surface over the plan point `(x, y)`: the highest vertex within 0.6 mm in plan
/// (the nearest one when none is that close). Unlike a cusp tip, a ridge crest has higher ground
/// around it (the cusps it joins), so the search stays tight.
fn crest_vertex(positions: &[DVec3], x: f64, y: f64) -> u32 {
    let d2 = |q: &DVec3| (q.x - x) * (q.x - x) + (q.y - y) * (q.y - y);
    let near = (0..positions.len())
        .filter(|&i| d2(&positions[i]) < 0.36)
        .max_by(|&a, &b| positions[a].z.total_cmp(&positions[b].z));
    near.unwrap_or_else(|| {
        (0..positions.len())
            .min_by(|&a, &b| d2(&positions[a]).total_cmp(&d2(&positions[b])))
            .unwrap_or(0)
    }) as u32
}

fn find_landmarks(
    positions: &[DVec3],
    field: &Field,
    ctx: &FieldCtx,
    anterior: bool,
) -> CrownLandmarks {
    let cusps = field
        .cusp_tips(ctx)
        .iter()
        .map(|(name, tx, ty)| cusp_landmark(positions, *tx, *ty, name))
        .collect();

    let mesial_contact = arg_extreme(positions, |q| q.x);
    let distal_contact = arg_extreme(positions, |q| -q.x);
    let facial_contour = arg_extreme(positions, |q| q.y);
    let lingual_contour = arg_extreme(positions, |q| -q.y);

    let (central_fossa, incisal_mesial, incisal_distal) = if anterior {
        (
            None,
            Some(arg_extreme(positions, |q| q.x + q.z)),
            Some(arg_extreme(positions, |q| -q.x + q.z)),
        )
    } else {
        let (px, py) = ctx.pole;
        (
            Some(arg_extreme(positions, |q| {
                let d2 = (q.x - px) * (q.x - px) + (q.y - py) * (q.y - py);
                if d2 < 3.24 { -1e6 + q.z } else { -d2 }
            })),
            None,
            None,
        )
    };

    let marginal_ridges = field
        .marginal_ridge_mids(ctx)
        .map(|m| m.map(|(x, y)| crest_vertex(positions, x, y)));

    CrownLandmarks {
        cusps,
        marginal_ridges,
        mesial_contact,
        distal_contact,
        facial_contour,
        lingual_contour,
        central_fossa,
        incisal_mesial,
        incisal_distal,
    }
}

// ---------------------------------------------------------------------------
// Internal surface-quality tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dimensions::dimensions;

    fn raw(fdi_code: u8) -> BuiltSurface {
        build_once(
            Fdi::new(fdi_code).unwrap(),
            &CrownParams::default(),
            0.0,
            1.0,
        )
    }

    fn row_vertex(s: &BuiltSurface, column: usize, row: usize) -> DVec3 {
        s.positions[(column % s.columns) * s.rows + row]
    }

    fn triangle_min_row(s: &BuiltSurface, t: [u32; 3]) -> usize {
        t.iter().map(|v| (*v as usize) % s.rows).min().unwrap()
    }

    #[test]
    fn table_and_fan_are_positive_over_xy() {
        for code in [11u8, 13, 16, 36, 45, 46] {
            let s = raw(code);
            let mut checked = 0;
            for t in &s.triangles {
                let rows: Vec<usize> = t.iter().map(|v| (*v as usize) % s.rows).collect();
                let on_table = rows.iter().all(|r| *r >= s.table_start) || t.contains(&s.pole);
                if !on_table {
                    continue;
                }
                let [a, b, c] = t.map(|v| s.positions[v as usize]);
                let cross = (b - a).cross(c - a);
                assert!(
                    cross.z > 1e-12,
                    "code {code}: table triangle {t:?} folded (cross.z = {})",
                    cross.z
                );
                checked += 1;
            }
            assert!(
                checked > 2000,
                "code {code}: checked {checked} table triangles"
            );
        }
    }

    #[test]
    fn wall_normals_face_outward() {
        for code in [11u8, 16, 46] {
            let s = raw(code);
            for t in &s.triangles {
                if t.contains(&s.pole) || triangle_min_row(&s, *t) >= s.shoulder_start {
                    continue;
                }
                let [a, b, c] = t.map(|v| s.positions[v as usize]);
                let centre = (a + b + c) / 3.0;
                let n = (b - a).cross(c - a);
                let radial = DVec3::new(centre.x, centre.y, 0.0);
                // Above the CEJ rise the radial direction is reliable; use its xy part.
                assert!(
                    n.dot(radial) > 0.0,
                    "code {code}: wall triangle {t:?} faces inward (n = {n:?})"
                );
            }
        }
    }

    #[test]
    fn rim_ring_is_star_shaped_around_the_pole() {
        for code in [11u8, 13, 16, 36, 46] {
            let s = raw(code);
            let pole = s.positions[s.pole as usize];
            let mut prev = None;
            for i in 0..s.columns {
                let p = row_vertex(&s, i, s.table_start);
                let ang = (p.y - pole.y).atan2(p.x - pole.x);
                if let Some(p0) = prev {
                    let d = crate::shape::wrap_angle(ang - p0);
                    assert!(
                        d > 0.0 && d < 1.0,
                        "code {code}: rim ring folds at column {i} (delta {d})"
                    );
                }
                prev = Some(ang);
            }
        }
    }

    #[test]
    fn grid_size_is_in_the_documented_range() {
        // The row budget splits by mean arc length, so the exact count varies a little with
        // tooth type (posterior walls are short, incisor shoulders are long).
        for code in [11u8, 13, 16, 36, 46] {
            let s = raw(code);
            assert!((44..=60).contains(&s.rows), "code {code}: {} rows", s.rows);
            let tris = s.triangles.len();
            assert!(
                (13_500..=19_000).contains(&tris),
                "code {code}: {tris} triangles"
            );
            assert_eq!(s.positions.len(), s.columns * s.rows + 1);
        }
    }

    /// Wheeler's: the mesiolingual cusp is the largest of every upper molar, and the
    /// mesial and distal marginal ridges join the buccal and lingual cusps along the
    /// table border, standing above the fossa but below the cusps.
    #[test]
    fn upper_molars_carry_marginal_ridges_and_a_high_mesiolingual_cusp() {
        for code in [16u8, 17, 18] {
            let fdi = Fdi::new(code).unwrap();
            let height = dimensions(fdi).crown_length;
            let t = build_crown(fdi, &CrownParams::default());
            let z = |name: &str| {
                t.landmarks
                    .cusps
                    .iter()
                    .find(|c| c.name == name)
                    .map(|c| t.mesh.positions[c.vertex as usize].z)
                    .unwrap()
            };
            assert!(z("mesiolingual") > z("mesiobuccal"), "{code}: ML below MB");
            assert!(z("mesiolingual") > z("distolingual"), "{code}: ML below DL");
            for c in &t.landmarks.cusps {
                let zz = t.mesh.positions[c.vertex as usize].z;
                assert!(zz > 0.75 * height, "{code}: cusp {} at {zz:.2}", c.name);
            }
            // The rim ring at the mesial and distal midlines carries the marginal ridges.
            let s = raw(code);
            let scale = height
                / s.positions
                    .iter()
                    .map(|q| q.z)
                    .fold(f64::NEG_INFINITY, f64::max);
            let rim = |col: usize| row_vertex(&s, col, s.table_start).z * scale;
            for (name, zz) in [
                ("mesial", rim(3 * s.columns / 4)),
                ("distal", rim(s.columns / 4)),
            ] {
                assert!(
                    (0.66..=0.90).contains(&(zz / height)),
                    "{code}: {name} marginal ridge at {:.2} of the crown height",
                    zz / height
                );
                assert!(
                    zz < z("mesiolingual") - 0.4,
                    "{code}: {name} marginal ridge {zz:.2} too high"
                );
            }
        }
    }

    /// A lower molar crown converges lingually: the mesial corner of the lingual third
    /// sits clearly inside the buccal third (a lingual corner that overhangs the buccal
    /// contour reads as a pear-shaped table).
    #[test]
    fn lower_molar_outlines_converge_lingually() {
        for code in [36u8, 37, 38, 46] {
            let fdi = Fdi::new(code).unwrap();
            let mesial_sign = if matches!(fdi.quadrant(), 1 | 3) {
                1.0
            } else {
                -1.0
            };
            let t = build_crown(fdi, &CrownParams::default());
            let half_bl = t.mesh.bounds().unwrap().max.y;
            let corner = |side: f64| {
                t.mesh
                    .positions
                    .iter()
                    .filter(|p| p.y * side > 0.5 * half_bl)
                    .map(|p| p.x * mesial_sign)
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            let ratio = corner(-1.0) / corner(1.0);
            assert!(
                (0.85..=0.96).contains(&ratio),
                "{code}: lingual mesial corner at {ratio:.3} of the buccal contour"
            );
        }
    }

    /// The mandibular first premolar is dominated by its buccal cusp; the small lingual
    /// cusp tip stands near two thirds of the buccal height (Wheeler's).
    #[test]
    fn the_lingual_cusp_of_a_lower_first_premolar_is_small() {
        for code in [34u8, 44] {
            let t = build_crown(Fdi::new(code).unwrap(), &CrownParams::default());
            let z = |name: &str| {
                t.landmarks
                    .cusps
                    .iter()
                    .find(|c| c.name == name)
                    .map(|c| t.mesh.positions[c.vertex as usize].z)
                    .unwrap()
            };
            let ratio = z("lingual") / z("buccal");
            assert!(
                (0.60..=0.85).contains(&ratio),
                "{code}: lingual cusp at {ratio:.2} of the buccal cusp"
            );
            assert!(
                z("buccal") - z("lingual") > 1.5,
                "{code}: lingual cusp less than 1.5 mm below the buccal cusp"
            );
        }
    }

    /// A central incisor's mesial incisal angle is sharp (a right angle, the corner stays
    /// high) while the distal angle is rounded (the crest drops earlier).
    #[test]
    fn the_mesial_incisal_angle_of_a_central_incisor_is_sharper_than_the_distal() {
        for code in [11u8, 21] {
            let fdi = Fdi::new(code).unwrap();
            let mesial_sign = if matches!(fdi.quadrant(), 1 | 3) {
                1.0
            } else {
                -1.0
            };
            let t = build_crown(fdi, &CrownParams::default());
            let b = t.mesh.bounds().unwrap();
            let half_md = b.max.x.max(-b.min.x);
            let corner = |side: f64| {
                t.mesh
                    .positions
                    .iter()
                    .filter(|p| p.x * side > 0.7 * half_md && p.z > 0.66 * b.max.z)
                    .map(|p| p.z)
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            assert!(
                corner(mesial_sign) > corner(-mesial_sign) + 0.1,
                "{code}: distal incisal corner as high as the mesial one"
            );
        }
    }

    #[test]
    fn cervical_row_starts_at_the_mid_facial_cej() {
        // Column 0 sits exactly at the facial midline, where the CEJ datum is z = 0; the
        // mesial column (theta = 0) is three quarters around.
        let s = raw(11);
        assert!(row_vertex(&s, 0, 0).z.abs() < 1e-12);
        let d = dimensions(Fdi::new(46).unwrap());
        let s46 = raw(46);
        let mesial_rise = row_vertex(&s46, 3 * s46.columns / 4, 0).z;
        assert!(
            mesial_rise > 0.5 && mesial_rise < d.cej_mesial + 0.3,
            "mesial CEJ rise {mesial_rise} vs table {}",
            d.cej_mesial
        );
    }
}
