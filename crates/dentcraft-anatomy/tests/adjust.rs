//! Per-feature anatomy adjustments (cusps, marginal ridges, contact bulges): the default
//! adjustments leave every template bit for bit as before they existed.

use dentcraft_anatomy::{CrownParams, FeatureAdjust, crown};
use dentcraft_case::Fdi;

fn all_teeth() -> Vec<Fdi> {
    (1..=4u8)
        .flat_map(|q| (1..=8u8).map(move |n| Fdi::new(q * 10 + n).unwrap()))
        .collect()
}

/// FNV-1a over the bits of every position, the triangles and the cervical loop.
fn checksum(params: &CrownParams) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    for fdi in all_teeth() {
        let t = crown(fdi, params);
        for p in &t.mesh.positions {
            eat(p.x.to_bits());
            eat(p.y.to_bits());
            eat(p.z.to_bits());
        }
        for tri in &t.mesh.triangles {
            eat(u64::from(tri[0]) | u64::from(tri[1]) << 21 | u64::from(tri[2]) << 42);
        }
        for &v in &t.cervical {
            eat(u64::from(v));
        }
        for c in &t.landmarks.cusps {
            eat(u64::from(c.vertex));
        }
    }
    h
}

#[test]
fn default_templates_are_unchanged_bit_for_bit() {
    let variants = [
        CrownParams::default(),
        CrownParams {
            wear: 0.5,
            cusp_height: 1.4,
            ..CrownParams::default()
        },
        CrownParams {
            carabelli: true,
            mamelons: true,
            sharpness: 1.6,
            groove_depth: 0.4,
            ..CrownParams::default()
        },
    ];
    let sums: Vec<u64> = variants.iter().map(checksum).collect();
    println!("checksums {sums:x?}");
    assert_eq!(sums, GOLDEN);
}

/// Measured on 5b47975, before per-feature adjustments existed.
const GOLDEN: [u64; 3] = [
    0xf3ed_7a57_ed1e_2590,
    0xd6e2_e0cd_08fe_8c34,
    0x7572_b3f8_65cd_e1c2,
];

fn fdi(code: u8) -> Fdi {
    Fdi::new(code).unwrap()
}

fn tip_z(t: &dentcraft_anatomy::CrownTemplate, i: usize) -> f64 {
    t.mesh.positions[t.landmarks.cusps[i].vertex as usize].z
}

#[test]
fn raising_one_cusp_raises_its_tip_and_leaves_the_others() {
    for code in [16, 36, 24, 45, 26] {
        let base = crown(fdi(code), &CrownParams::default());
        for i in 0..base.landmarks.cusps.len() {
            let mut p = CrownParams::default();
            p.cusps[i].height = 0.6;
            let t = crown(fdi(code), &p);
            let up = tip_z(&t, i) - tip_z(&base, i);
            assert!(
                (0.4..=0.8).contains(&up),
                "{code} cusp {i} ({}) rose {up:.3} mm for 0.6 mm",
                base.landmarks.cusps[i].name
            );
            for j in 0..base.landmarks.cusps.len() {
                if j != i {
                    let other = (tip_z(&t, j) - tip_z(&base, j)).abs();
                    assert!(
                        other < 0.2,
                        "{code}: raising cusp {i} moved cusp {j} by {other:.3}"
                    );
                }
            }
            // the global cusp factor still scales the corrected cusp
            let low = crown(
                fdi(code),
                &CrownParams {
                    cusp_height: 0.5,
                    ..p
                },
            );
            let low_base = crown(
                fdi(code),
                &CrownParams {
                    cusp_height: 0.5,
                    ..CrownParams::default()
                },
            );
            let up_low = tip_z(&low, i) - tip_z(&low_base, i);
            assert!(
                up_low < up,
                "{code} cusp {i}: global factor 0.5 gave {up_low:.3} vs {up:.3}"
            );
        }
    }
}

#[test]
fn shifting_a_cusp_moves_its_tip_in_plan() {
    // 46: +X mesial in quadrant 4 is mirrored, the shift follows the tooth's own mesial
    for code in [16, 46] {
        let base = crown(fdi(code), &CrownParams::default());
        let mut p = CrownParams::default();
        p.cusps[0].mesial = 0.6;
        let t = crown(fdi(code), &p);
        let a = base.mesh.positions[base.landmarks.cusps[0].vertex as usize];
        let b = t.mesh.positions[t.landmarks.cusps[0].vertex as usize];
        let mesial = base.mesh.positions[base.landmarks.mesial_contact as usize]
            .x
            .signum();
        let moved = (b.x - a.x) * mesial;
        assert!(
            moved > 0.25,
            "{code}: tip moved {moved:.3} mm mesially for 0.6"
        );
    }
}

#[test]
fn marginal_ridges_are_found_and_raised() {
    for code in [16, 36, 14, 45, 26, 47] {
        let base = crown(fdi(code), &CrownParams::default());
        for side in 0..2 {
            let Some(v) = base.landmarks.marginal_ridges[side] else {
                panic!("{code}: no marginal ridge {side}");
            };
            let mut p = CrownParams::default();
            p.marginal_ridges[side] = FeatureAdjust {
                height: 0.5,
                ..FeatureAdjust::default()
            };
            let t = crown(fdi(code), &p);
            let w = t.landmarks.marginal_ridges[side].unwrap();
            let up = t.mesh.positions[w as usize].z - base.mesh.positions[v as usize].z;
            assert!(
                (0.25..=0.7).contains(&up),
                "{code} ridge {side} rose {up:.3} mm for 0.5"
            );
        }
    }
    // anterior lingual ridges blend into the incisal crest: no handles
    assert_eq!(
        crown(fdi(11), &CrownParams::default())
            .landmarks
            .marginal_ridges,
        [None, None]
    );
}

#[test]
fn contact_bulge_widens_the_proximal_wall() {
    for code in [16, 26, 36, 11] {
        let base = crown(fdi(code), &CrownParams::default());
        let mesial = base.mesh.positions[base.landmarks.mesial_contact as usize]
            .x
            .signum();
        let reach = |t: &dentcraft_anatomy::CrownTemplate, s: f64| {
            t.mesh
                .positions
                .iter()
                .map(|q| q.x * s)
                .fold(f64::MIN, f64::max)
        };
        for (side, s) in [(0usize, mesial), (1, -mesial)] {
            let mut p = CrownParams::default();
            p.contact_bulge[side] = 0.4;
            let t = crown(fdi(code), &p);
            let grew = reach(&t, s) - reach(&base, s);
            assert!(
                (0.2..=0.45).contains(&grew),
                "{code} side {side}: wall grew {grew:.3} mm for 0.4"
            );
            let other = reach(&t, -s) - reach(&base, -s);
            assert!(
                other.abs() < 1e-9,
                "{code}: the other wall moved {other:.3}"
            );
            assert_eq!(t.cervical, base.cervical);
            for &v in &t.cervical {
                assert_eq!(
                    t.mesh.positions[v as usize],
                    base.mesh.positions[v as usize]
                );
            }
        }
    }
}

#[test]
fn adjustments_are_sanitised() {
    let mut p = CrownParams::default();
    p.cusps[0] = FeatureAdjust {
        height: 9.0,
        mesial: f64::NAN,
        buccal: -9.0,
        sharpness: 0.0,
    };
    p.contact_bulge = [5.0, f64::INFINITY];
    let s = p.sanitised();
    assert_eq!(
        s.cusps[0],
        FeatureAdjust {
            height: 2.0,
            mesial: 0.0,
            buccal: -1.5,
            sharpness: 0.5
        }
    );
    assert_eq!(s.contact_bulge, [0.8, 0.0]);
    assert!(!CrownParams::default().has_feature_adjustments());
}

#[test]
fn feature_lift_measures_the_raise() {
    use dentcraft_anatomy::FeatureLift;
    assert!(FeatureLift::new(fdi(36), &CrownParams::default()).is_none());
    for code in [36, 16, 26, 45] {
        let base = crown(fdi(code), &CrownParams::default());
        let mut p = CrownParams::default();
        p.cusps[0].height = 0.6;
        let t = crown(fdi(code), &p);
        let lift = FeatureLift::new(fdi(code), &p).unwrap();
        let tip = t.mesh.positions[t.landmarks.cusps[0].vertex as usize];
        let real = tip.z - tip_z(&base, 0);
        let l = lift.at(tip.x, tip.y);
        assert!(
            (l - real).abs() < 0.15,
            "{code}: lift {l:.3} vs rise {real:.3}"
        );
        // far from the cusp (its opposite corner of the table) nothing is lifted
        let far = t.mesh.positions[t.landmarks.cusps.last().unwrap().vertex as usize];
        assert!(
            lift.at(far.x, far.y).abs() < 0.05,
            "{code}: lift at another cusp"
        );
    }
}
