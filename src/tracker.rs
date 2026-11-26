//! Phase-singularity tracking on a regular grid.
//!
//! 1. Level sets: marching squares turns `field = 0` into short line
//!    segments, at most two per grid cell.
//! 2. Singularities: where a segment of `phi = 0` crosses a segment of
//!    `psi = 0` in the same cell.
//!
//! Fields are row-major (`index = y * nx + x`). Points are in grid
//! coordinates: sample (x, y) sits at (x as f32, y as f32).
 
pub type Point = [f32; 2];
pub type Segment = [Point; 2];
 
/// Corners of a cell, going round it: (0,0) -> (1,0) -> (1,1) -> (0,1).
/// Edge k joins corner k to corner k + 1.
const CORNERS: [(usize, usize); 4] = [(0, 0), (1, 0), (1, 1), (0, 1)];
 
/// The piece of `field = 0` inside cell (i, j), whose lower corner is
/// sample (i, j). Returns up to two segments and how many are used.
pub fn cell_segments(field: &[f32], nx: usize, i: usize, j: usize) -> ([Segment; 2], usize) {
    let v = CORNERS.map(|(dx, dy)| field[(j + dy) * nx + (i + dx)]);
    let positive = v.map(|f| f >= 0.0); // tie rule: exactly zero counts as positive
 
    // where the zero line crosses each edge, found by linear interpolation
    let mut crossing: [Option<Point>; 4] = [None; 4];
    for k in 0..4 {
        let (a, b) = (k, (k + 1) % 4);
        if positive[a] != positive[b] {
            let t = v[a] / (v[a] - v[b]);
            let (ax, ay) = CORNERS[a];
            let (bx, by) = CORNERS[b];
            crossing[k] = Some([
                i as f32 + ax as f32 + t * (bx as f32 - ax as f32),
                j as f32 + ay as f32 + t * (by as f32 - ay as f32),
            ]);
        }
    }
 
    // signs change an even number of times going round: 0, 2 or 4 crossings
    let none = [[0.0; 2]; 2];
    match crossing {
        [None, None, None, None] => ([none, none], 0),
        [Some(p0), Some(p1), Some(p2), Some(p3)] => {
            // saddle: opposite corners share a sign. The centre value decides
            // whether corners 0 and 2 are joined through the middle.
            let centre = v.iter().sum::<f32>() / 4.0;
            if (centre >= 0.0) == positive[0] {
                ([[p0, p1], [p2, p3]], 2) // cut off corners 1 and 3
            } else {
                ([[p3, p0], [p1, p2]], 2) // cut off corners 0 and 2
            }
        }
        _ => {
            let mut points = crossing.into_iter().flatten();
            let (p, q) = (points.next().unwrap(), points.next().unwrap());
            ([[p, q], none], 1)
        }
    }
}
 
/// The whole zero level set of `field`, as a list of segments (for plotting).
pub fn zero_level_set(field: &[f32], nx: usize, ny: usize) -> Vec<Segment> {
    let mut segments = Vec::new();
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let (s, n) = cell_segments(field, nx, i, j);
            segments.extend_from_slice(&s[..n]);
        }
    }
    segments
}
 
/// Positions where `phi = 0` and `psi = 0` cross.
pub fn find_singularities(phi: &[f32], psi: &[f32], nx: usize, ny: usize) -> Vec<Point> {
    assert_eq!(phi.len(), nx * ny);
    assert_eq!(psi.len(), nx * ny);
    let mut tips = Vec::new();
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let (a, na) = cell_segments(phi, nx, i, j);
            if na == 0 {
                continue; // most cells stop here
            }
            let (b, nb) = cell_segments(psi, nx, i, j);
            for s in &a[..na] {
                for r in &b[..nb] {
                    if let Some(p) = intersect(*s, *r) {
                        tips.push(p);
                    }
                }
            }
        }
    }
    tips
}
 
/// Crossing point of two segments, if any. Solves s0 + t*ds = r0 + u*dr.
/// Ranges are half-open, [0, 1), so a crossing exactly at an end point
/// is not normally counted twice.
fn intersect(s: Segment, r: Segment) -> Option<Point> {
    let ds = sub(s[1], s[0]);
    let dr = sub(r[1], r[0]);
    let denom = cross(ds, dr);
    if denom == 0.0 {
        return None; // parallel
    }
    let w = sub(r[0], s[0]);
    let t = cross(w, dr) / denom;
    let u = cross(w, ds) / denom;
    let inside = (0.0..1.0).contains(&t) && (0.0..1.0).contains(&u);
    inside.then(|| [s[0][0] + t * ds[0], s[0][1] + t * ds[1]])
}
 
// ---------------------------------------------------------------------------
// Linking tips over time
// ---------------------------------------------------------------------------
 
/// One detected tip at one time.
#[derive(Copy, Clone, Debug)]
pub struct TipRecord {
    pub t: f32,
    pub id: u32,
    pub x: f32,
    pub y: f32,
}
 
/// Gives each singularity a lasting id by matching it to the nearest tip of
/// the previous frame. A tip with no match within `max_jump` is a birth (new
/// id); an old id with no match has died.
pub struct Linker {
    max_jump: f32,
    next_id: u32,
    previous: Vec<(u32, Point)>,
}
 
impl Linker {
    pub fn new(max_jump: f32) -> Self {
        Self { max_jump, next_id: 0, previous: Vec::new() }
    }
 
    /// Ids for `tips`, in the same order.
    pub fn link(&mut self, tips: &[Point]) -> Vec<u32> {
        // every (new, old) pair close enough to be the same tip, closest first
        let mut pairs = Vec::new();
        for (n, &p) in tips.iter().enumerate() {
            for (o, &(_, q)) in self.previous.iter().enumerate() {
                let d = distance(p, q);
                if d <= self.max_jump {
                    pairs.push((d, n, o));
                }
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
 
        // greedy matching: each new and each old tip used at most once
        let mut ids = vec![None; tips.len()];
        let mut taken = vec![false; self.previous.len()];
        for (_, n, o) in pairs {
            if ids[n].is_none() && !taken[o] {
                ids[n] = Some(self.previous[o].0);
                taken[o] = true;
            }
        }
        let ids: Vec<u32> = ids
            .into_iter()
            .map(|id| {
                id.unwrap_or_else(|| {
                    self.next_id += 1;
                    self.next_id - 1
                })
            })
            .collect();
 
        self.previous = ids.iter().copied().zip(tips.iter().copied()).collect();
        ids
    }
 
    pub fn reset(&mut self) {
        self.next_id = 0;
        self.previous.clear();
    }
}
 
/// Write records as CSV with a header: t,id,x,y
pub fn write_csv(path: &str, records: &[TipRecord]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(file, "t,id,x,y")?;
    for r in records {
        writeln!(file, "{},{},{},{}", r.t, r.id, r.x, r.y)?;
    }
    file.flush()
}
 
fn distance(a: Point, b: Point) -> f32 {
    let d = sub(a, b);
    (d[0] * d[0] + d[1] * d[1]).sqrt()
}
 
fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}
 
fn cross(a: Point, b: Point) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}
 
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_analytic_case() {
        let n = 512;
        let (kappa, eps) = (300.0_f32, 2.0 / (1.0 + 5.0_f32.sqrt()));
        let coord = |k: usize| -0.5 + k as f32 / (n - 1) as f32;
        let mut phi = vec![0.0; n * n];
        let mut psi = vec![0.0; n * n];
        for y in 0..n {
            for x in 0..n {
                let (px, py) = (coord(x), coord(y));
                phi[y * n + x] = (kappa * (px * px + py * py)).sin();
                psi[y * n + x] = (px - eps * py).tanh();
            }
        }
        let tips = find_singularities(&phi, &psi, n, n);
        assert_eq!(tips.len(), 64);
        for [gx, gy] in tips {
            let (px, py) = (-0.5 + gx / (n - 1) as f32, -0.5 + gy / (n - 1) as f32);
            assert!((px - eps * py).abs() < 1e-4, "tip off the psi = 0 line");
        }
    }
 
    #[test]
    fn linker_keeps_ids_and_detects_births() {
        let mut linker = Linker::new(5.0);
        assert_eq!(linker.link(&[[10.0, 10.0], [50.0, 50.0]]), vec![0, 1]);
        // both move a little, listed in the other order: ids follow the tips
        assert_eq!(linker.link(&[[52.0, 50.0], [11.0, 10.0]]), vec![1, 0]);
        // tip 0 dies, a new one is born far away
        assert_eq!(linker.link(&[[53.0, 50.0], [200.0, 200.0]]), vec![1, 2]);
    }
 
    #[test]
    fn single_crossing_in_one_cell() {
        // phi = x - 0.25, psi = y - 0.5 on a 2x2 grid: one tip at (0.25, 0.5)
        let phi = [-0.25, 0.75, -0.25, 0.75];
        let psi = [-0.5, -0.5, 0.5, 0.5];
        let tips = find_singularities(&phi, &psi, 2, 2);
        assert_eq!(tips.len(), 1);
        assert!((tips[0][0] - 0.25).abs() < 1e-6 && (tips[0][1] - 0.5).abs() < 1e-6);
    }
}
 