//! Distance of proposed margins from finish lines known by construction.

use super::*;
use crate::synthetic::{FinishLine, ToothParams, prepared_tooth};
use crate::testutil::Lcg;

/// One finish line to measure: the die, the click, and the true line.
struct Case {
    name: String,
    mesh: TriMesh,
    seed: DVec3,
    truth: Vec<DVec3>,
}

/// An oval, scalloped die swept from a (radius offset, height) profile. The
/// root meets the finish line at the profile's origin; `bevel_deg` is how far the
/// surface turns there (90 a flat shoulder, 45 a bevel, 25 nearly a feather edge),
/// `round` the radius of the arc replacing the sharp corner (the truth is then the
/// middle of the arc). `below` and `above` are the row spacings either side.
fn die(bevel_deg: f64, round: f64, below: f64, above: f64, noise: f64) -> Case {
    const N: usize = 220;
    let flare = 3.0_f64.to_radians();
    let turn = bevel_deg.to_radians();
    // Unit directions along the profile, going up: root, then finish line.
    let root = glam::DVec2::new(-flare.sin(), flare.cos());
    let finish = glam::DVec2::from_angle(turn).rotate(root);
    let mut profile: Vec<glam::DVec2> = Vec::new();
    let cut = round * (turn / 2.0).tan();
    let mut s = -5.0;
    while s < -cut - 0.4 * below {
        profile.push(root * s);
        s += below;
    }
    let mut middle = profile.len();
    if round > 0.0 {
        let steps = ((round * turn / 0.04).ceil() as usize).max(1) * 2;
        // Centre of the arc: `round` inward of both lines.
        let start = root * -cut;
        let centre = start + root.perp() * round;
        for i in 0..=steps {
            let a = turn * i as f64 / steps as f64;
            profile.push(centre + glam::DVec2::from_angle(a).rotate(start - centre));
        }
        middle += steps / 2;
    } else {
        profile.push(glam::DVec2::ZERO);
    }
    // The finish line runs 1 mm inwards to a rounded concave corner, then an
    // axial wall goes 4 mm up to a rounded occlusal edge.
    let row = |from: glam::DVec2, to: glam::DVec2, spacing: f64, out: &mut Vec<glam::DVec2>| {
        let n = (from.distance(to) / spacing).round().max(1.0) as usize;
        out.extend((1..=n).map(|i| from.lerp(to, i as f64 / n as f64)));
    };
    let wall = glam::DVec2::new(-0.1, 1.0).normalize();
    let corner = finish * (1.0 / -finish.x);
    let start = profile[profile.len() - 1];
    let mut raw = Vec::new();
    row(start, corner, above, &mut raw);
    let top = corner + wall * 4.0;
    row(corner, top, 0.1, &mut raw);
    row(top, top + glam::DVec2::new(-1.0, 0.0), 0.1, &mut raw);
    // Round both corners (not the finish line, over 0.35 mm away).
    for _ in 0..12 {
        let old = raw.clone();
        for i in 1..raw.len() - 1 {
            if [corner, top].iter().any(|c| c.distance(old[i]) < 0.5) {
                raw[i] = (old[i - 1] + old[i] * 2.0 + old[i + 1]) / 4.0;
            }
        }
    }
    profile.extend(raw);
    let point = |p: glam::DVec2, k: usize| {
        let a = TAU * k as f64 / N as f64;
        let radius = 4.6 + 0.5 * (2.0 * a).cos() + p.x;
        DVec3::new(
            radius * a.cos(),
            radius * a.sin(),
            p.y + 0.35 * (2.0 * a).cos(),
        )
    };
    let mut mesh = TriMesh::default();
    for &p in &profile {
        mesh.positions.extend((0..N).map(|k| point(p, k)));
    }
    let v = |row: usize, k: usize| (row * N + k % N) as u32;
    for row in 0..profile.len() - 1 {
        for k in 0..N {
            // Alternating diagonals: no direction is favoured.
            if (row + k) % 2 == 0 {
                mesh.triangles
                    .push([v(row, k), v(row, k + 1), v(row + 1, k + 1)]);
                mesh.triangles
                    .push([v(row, k), v(row + 1, k + 1), v(row + 1, k)]);
            } else {
                mesh.triangles
                    .push([v(row, k), v(row, k + 1), v(row + 1, k)]);
                mesh.triangles
                    .push([v(row, k + 1), v(row + 1, k + 1), v(row + 1, k)]);
            }
        }
    }
    // The occlusal table: rings to the centre.
    let last = profile[profile.len() - 1];
    let edge = mesh.positions.len() - N;
    let (mut previous, rings) = (edge, 16);
    for r in 1..rings {
        let start = mesh.positions.len();
        for k in 0..N {
            let p = point(last, k);
            let t = 1.0 - r as f64 / rings as f64;
            mesh.positions
                .push(DVec3::new(p.x * t, p.y * t, p.z * t + (1.0 - t) * last.y));
        }
        for k in 0..N {
            let (a, b) = (previous + k, previous + (k + 1) % N);
            let (c, d) = (start + k, start + (k + 1) % N);
            mesh.triangles.push([a as u32, b as u32, d as u32]);
            mesh.triangles.push([a as u32, d as u32, c as u32]);
        }
        previous = start;
    }
    let top = mesh.positions.len() as u32;
    mesh.positions.push(DVec3::Z * last.y);
    for k in 0..N {
        mesh.triangles
            .push([(previous + k) as u32, (previous + (k + 1) % N) as u32, top]);
    }
    let truth = (0..N).map(|k| point(profile[middle], k)).collect();
    if noise > 0.0 {
        let mut rng = Lcg::new(0xacc);
        for p in &mut mesh.positions {
            *p += rng.unit_vec3() * (noise * rng.unit());
        }
    }
    Case {
        name: format!("turn {bevel_deg:.0} round {round} rows {below}/{above} noise {noise}"),
        mesh,
        seed: DVec3::Z * last.y,
        truth,
    }
}

fn tooth(finish: FinishLine, smooth_passes: u32, noise_mm: f64) -> Case {
    let name = format!("tooth {finish:?} smooth {smooth_passes} noise {noise_mm}");
    let die = prepared_tooth(&ToothParams {
        finish,
        smooth_passes,
        noise_mm,
        ..Default::default()
    })
    .unwrap();
    Case {
        name,
        mesh: die.mesh,
        seed: DVec3::Z * 12.0,
        truth: die.margin,
    }
}

/// Mean and worst distance from `curve` to the closed polyline `truth`, and the
/// mean signed height off it.
fn off(curve: &[DVec3], truth: &[DVec3]) -> (f64, f64, f64) {
    let (mut sum, mut worst, mut height) = (0.0, 0.0_f64, 0.0);
    for &p in curve {
        let (d, dz) = (0..truth.len())
            .map(|i| {
                let (a, b) = (truth[i], truth[(i + 1) % truth.len()]);
                let ab = b - a;
                let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
                let q = a + ab * t;
                (p.distance(q), p.z - q.z)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        sum += d;
        worst = worst.max(d);
        height += dz;
    }
    let n = curve.len() as f64;
    (sum / n, worst, height / n)
}

/// Sharp and rounded edges, from a flat shoulder to nearly a feather edge, on
/// even and uneven rows of triangles, with and without noise (gentle edges with
/// noise have looser bounds and a test of their own).
fn cases() -> Vec<Case> {
    let mut cases = vec![
        tooth(FinishLine::Shoulder, 0, 0.0),
        tooth(FinishLine::Chamfer, 0, 0.0),
        tooth(FinishLine::Shoulder, 3, 0.0),
        tooth(FinishLine::Shoulder, 0, 0.015),
        tooth(FinishLine::Chamfer, 3, 0.015),
    ];
    for (turn, round) in [
        (90.0, 0.0),
        (45.0, 0.0),
        (25.0, 0.0),
        (90.0, 0.3),
        (45.0, 0.5),
        (25.0, 0.8),
    ] {
        for (below, above) in [(0.1, 0.1), (0.08, 0.16), (0.16, 0.08), (0.2, 0.2)] {
            cases.push(die(turn, round, below, above, 0.0));
        }
        if turn > 25.0 {
            cases.push(die(turn, round, 0.1, 0.1, 0.01));
        }
    }
    cases
}

/// Without `crest::settle` the loop ran one row of triangles beside the edge:
/// 0.05-0.22 mm off on average, up to 0.36 mm at worst.
#[test]
fn proposed_margin_lies_on_the_edge_of_the_finish_line() {
    let mut failed = Vec::new();
    for case in cases() {
        let tracer = MarginTracer::new(Arc::new(case.mesh)).unwrap();
        let margin = tracer.propose(case.seed, DVec3::Z).unwrap();
        let (mean, worst, height) = off(&margin.points, &case.truth);
        let barrier = margin.region_boundary(&tracer.mesh).unwrap();
        let (barrier_mean, barrier_worst, _) = off(&barrier, &case.truth);
        let line = format!(
            "{:45} mean {mean:.3} worst {worst:.3} height {height:+.3}; barrier {barrier_mean:.3} {barrier_worst:.3}",
            case.name
        );
        eprintln!("{line}");
        if mean > 0.025 || worst > 0.04 || barrier_worst > 0.05 {
            failed.push(line);
        }
    }
    assert!(failed.is_empty(), "off the edge:\n{}", failed.join("\n"));
}

/// A surface without an edge gives nothing to settle on.
#[test]
fn settle_leaves_a_smooth_wall_alone() {
    let mesh = TriMesh::uv_sphere(4.0, 96, 48);
    let bvh = Bvh::build(&mesh);
    let ring: Vec<DVec3> = (0..250)
        .map(|i| {
            DVec3::new(0.0, 0.0, 1.0)
                + DVec3::from((glam::DVec2::from_angle(TAU * i as f64 / 250.0) * 3.87, 0.0))
        })
        .collect();
    assert!(crest::settle(&mesh, &bvh, &ring).is_none());
}

/// Noise on the plain root used to win over a gentle finish line: the ring took
/// ripples 3 mm below it for the apical ridge, or no ring joined at all.
#[test]
fn proposed_margin_stays_on_a_noisy_gentle_finish_line() {
    let mut failed = Vec::new();
    for (turn, round, below, above, noise) in [
        (25.0, 0.0, 0.1, 0.1, 0.01),
        (25.0, 0.0, 0.1, 0.1, 0.02),
        (25.0, 0.0, 0.16, 0.08, 0.02),
        (25.0, 0.8, 0.1, 0.1, 0.01),
        (25.0, 0.8, 0.08, 0.16, 0.02),
        (45.0, 0.0, 0.2, 0.2, 0.02),
        (45.0, 0.5, 0.16, 0.08, 0.0),
        (90.0, 0.3, 0.1, 0.1, 0.02),
    ] {
        let case = die(turn, round, below, above, noise);
        let tracer = MarginTracer::new(Arc::new(case.mesh)).unwrap();
        match tracer.propose(case.seed, DVec3::Z) {
            Ok(margin) => {
                let (mean, worst, _) = off(&margin.points, &case.truth);
                if mean > 0.03 || worst > 0.12 {
                    failed.push(format!("{}: mean {mean:.3} worst {worst:.3}", case.name));
                }
            }
            Err(error) => failed.push(format!("{}: {error}", case.name)),
        }
    }
    assert!(failed.is_empty(), "off the edge:\n{}", failed.join("\n"));
}

/// Clicks a hand would make: `count` around the true line, up to `slip` mm off it.
fn clicks(case: &Case, count: usize, slip: f64) -> Vec<DVec3> {
    let mut rng = Lcg::new(0xc11c);
    (0..count)
        .map(|k| case.truth[k * case.truth.len() / count] + rng.unit_vec3() * (slip * rng.unit()))
        .collect()
}

#[test]
fn clicked_margin_settles_on_the_edge() {
    for (turn, round, below, above, noise, count) in [
        (90.0, 0.0, 0.2, 0.2, 0.0, 8),
        (45.0, 0.0, 0.1, 0.1, 0.02, 24),
        (90.0, 0.3, 0.1, 0.1, 0.0, 14),
        // The strongest ridges led these legs off the edge, or across each other.
        (25.0, 0.0, 0.2, 0.2, 0.02, 8),
        (45.0, 0.5, 0.16, 0.08, 0.01, 24),
        (25.0, 0.8, 0.16, 0.08, 0.02, 24),
    ] {
        let c = die(turn, round, below, above, noise);
        let points = clicks(&c, count, 0.25);
        let margin = MarginTracer::new(Arc::new(c.mesh))
            .unwrap()
            .trace(&points)
            .unwrap_or_else(|e| panic!("{}: {e}", c.name));
        let (mean, worst, _) = off(&margin.points, &c.truth);
        assert!(
            mean < 0.03 && worst < 0.1,
            "{}, {count} clicks: {mean:.3} mean, {worst:.3} worst",
            c.name
        );
    }
}

/// Clicks alternating above and below the edge: their legs share the way to it.
#[test]
fn clicks_on_both_sides_of_the_edge_settle_on_it() {
    let mut failed = Vec::new();
    for (turn, round) in [(90.0, 0.0), (90.0, 0.3), (45.0, 0.5), (25.0, 0.8)] {
        for (noise, count) in [(0.0, 12), (0.02, 12), (0.01, 24), (0.02, 24)] {
            let c = die(turn, round, 0.16, 0.08, noise);
            let points: Vec<_> = (0..count)
                .map(|k| {
                    let side = if k % 2 == 0 { 0.2 } else { -0.2 };
                    c.truth[k * c.truth.len() / count] + DVec3::Z * side
                })
                .collect();
            match MarginTracer::new(Arc::new(c.mesh)).unwrap().trace(&points) {
                Ok(m) => {
                    let (mean, worst, _) = off(&m.points, &c.truth);
                    if mean >= 0.04 || worst >= 0.12 {
                        failed.push(format!("{} {count}: {mean:.3}/{worst:.3}", c.name));
                    }
                }
                Err(e) => failed.push(format!("{} {count}: {e}", c.name)),
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Error of hand-placed margins on the same combinations.
#[test]
#[ignore = "prints a table, asserts nothing"]
fn survey_clicks() {
    for (turn, round) in [
        (90.0, 0.0),
        (45.0, 0.0),
        (25.0, 0.0),
        (90.0, 0.3),
        (45.0, 0.5),
        (25.0, 0.8),
    ] {
        for (below, above) in [(0.1, 0.1), (0.16, 0.08), (0.2, 0.2)] {
            for noise in [0.0, 0.01, 0.02] {
                let c = die(turn, round, below, above, noise);
                let points: Vec<_> = [8, 14, 24].iter().map(|&n| clicks(&c, n, 0.25)).collect();
                let tracer = MarginTracer::new(Arc::new(c.mesh)).unwrap();
                let mut line = format!("{:46}", c.name);
                for p in points {
                    line += &match tracer.trace(&p) {
                        Ok(m) => {
                            let (mean, worst, _) = off(&m.points, &c.truth);
                            format!(
                                " {}{mean:.3}/{worst:.3}",
                                if worst > 0.12 { "!" } else { " " }
                            )
                        }
                        Err(e) => format!(" REFUSED {e:?}"),
                    };
                }
                eprintln!("{line}");
            }
        }
    }
}

/// Error and time on all 72 combinations, for work on the search itself.
#[test]
#[ignore = "prints a table, asserts nothing"]
fn survey() {
    let mut l = Vec::new();
    for (turn, round) in [
        (90.0, 0.0),
        (45.0, 0.0),
        (25.0, 0.0),
        (90.0, 0.3),
        (45.0, 0.5),
        (25.0, 0.8),
    ] {
        for (below, above) in [(0.1, 0.1), (0.08, 0.16), (0.16, 0.08), (0.2, 0.2)] {
            for noise in [0.0, 0.01, 0.02] {
                l.push((turn, round, below, above, noise));
            }
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..6 {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(t, r, b, a, n)) = l.get(i) else {
                        return;
                    };
                    let c = die(t, r, b, a, n);
                    let t0 = std::time::Instant::now();
                    let tracer = MarginTracer::new(Arc::new(c.mesh)).unwrap();
                    let line = match tracer.propose(c.seed, DVec3::Z) {
                        Ok(m) => {
                            let (mean, worst, h) = off(&m.points, &c.truth);
                            format!(
                                "{} {:44} {mean:.3} {worst:.3} {h:+.2} {:?}",
                                if worst > 0.1 { "BAD" } else { "ok " },
                                c.name,
                                t0.elapsed()
                            )
                        }
                        Err(e) => format!("BAD {:44} {e}", c.name),
                    };
                    out.lock().unwrap().push((i, line));
                }
            });
        }
    });
    let mut out = out.into_inner().unwrap();
    out.sort();
    for (_, l) in out {
        eprintln!("{l}");
    }
}
