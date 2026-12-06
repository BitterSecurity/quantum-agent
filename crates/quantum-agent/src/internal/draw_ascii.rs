//! `Graph.draw_ascii()` (`langchain_core.runnables.graph_ascii`): a Sugiyama layout (the parts of
//! `grandalf` 0.8 it uses: connected components, Tarjan feedback edges, ranking with
//! `optimize=True`, dummy vertices, barycenter ordering, Brandes–Köpf coordinates,
//! `route_with_lines`) drawn on an ASCII canvas.
//!
//! One deliberate choice: grandalf builds a component's edge set with a Python `set()` of edge
//! objects, so the order dummy vertices enter their layers (and the order edges are painted)
//! follows object addresses — upstream's own output changes between runs for about one graph in
//! six. This implementation uses the graph's edge order, matching the reference when that set
//! keeps insertion order.

use std::collections::HashMap;

use crate::base::{Fail, fail};

const HEIGHT: i64 = 3;

#[derive(Clone)]
struct Edge {
    v: (usize, usize),
    cond: bool,
    feedback: bool,
}

#[derive(Clone)]
struct Node {
    /// Real vertex label (`" name "`); empty for dummies.
    data: Vec<char>,
    dummy: bool,
    /// Dummy vertices: the edge whose control points they are.
    ctrl: Option<usize>,
    w: i64,
    h: i64,
    rank: Option<usize>,
    pos: usize,
    bar: f64,
    nvs: Option<[Vec<usize>; 2]>,
    root: usize,
    align: usize,
    sink: usize,
    shift: f64,
    xx: Option<f64>,
    x: [f64; 4],
    xy: (f64, f64),
}

struct Sug {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    /// Adjacency (edge ids) per real vertex, in attach order.
    adj: Vec<Vec<usize>>,
    /// The component's edges (`g.sE`).
    se: Vec<usize>,
    /// The component's vertices (`g.sV`).
    sv: Vec<usize>,
    alt_e: Vec<usize>,
    dag: bool,
    layers: Vec<Vec<usize>>,
    layer_x: Vec<f64>,
    ctrls: HashMap<usize, HashMap<usize, usize>>,
    dirh: i64,
    dirv: i64,
    xspace: f64,
    yspace: f64,
    dw: i64,
    dh: i64,
    conflicts: Vec<(usize, usize)>,
}

fn d_idx(d: i64) -> usize {
    if d < 0 { 0 } else { 1 }
}

impl Sug {
    fn e_in(&self, v: usize) -> impl Iterator<Item = usize> + '_ {
        self.adj[v].iter().copied().filter(move |e| self.edges[*e].v.1 == v)
    }

    fn e_out(&self, v: usize) -> impl Iterator<Item = usize> + '_ {
        self.adj[v].iter().copied().filter(move |e| self.edges[*e].v.0 == v)
    }

    /// `Vertex.N(f_io)` / `DummyVertex.N(dir)`.
    fn n(&self, v: usize, d: i64) -> Vec<usize> {
        let node = &self.nodes[v];
        if node.dummy {
            let ctrl = &self.ctrls[&node.ctrl.expect("dummy ctrl")];
            let r = node.rank.expect("rank") as i64 + d;
            return if r < 0 { Vec::new() } else { ctrl.get(&(r as usize)).map(|x| vec![*x]).unwrap_or_default() };
        }
        let mut out = Vec::new();
        if d <= 0 {
            out.extend(self.e_in(v).map(|e| self.edges[e].v.0));
        }
        if d >= 0 {
            out.extend(self.e_out(v).map(|e| self.edges[e].v.1));
        }
        out
    }

    fn inner_up(&self, v: usize) -> bool {
        self.n(v, -1).iter().any(|x| self.nodes[*x].dummy)
    }

    fn edge_inverter(&mut self) {
        for &e in &self.alt_e {
            let (x, y) = self.edges[e].v;
            self.edges[e].v = (y, x);
        }
        self.dag = !self.dag;
    }

    fn set_dirv(&mut self, d: i64) {
        self.dirv = d;
    }

    // ---- Tarjan (`get_scs_with_feedback`)
    fn scs_feedback(&mut self, roots: &[usize]) {
        struct T {
            ind: Vec<usize>,
            low: Vec<usize>,
            mark: Vec<bool>,
            stack: Vec<usize>,
            ncur: usize,
        }
        fn visit(s: &mut Sug, t: &mut T, v: usize) {
            t.ind[v] = t.ncur;
            t.low[v] = t.ncur;
            t.ncur += 1;
            t.stack.push(v);
            t.mark[v] = true;
            let outs: Vec<usize> = s.e_out(v).collect();
            for e in outs {
                let w = s.edges[e].v.1;
                if t.ind[w] == 0 {
                    visit(s, t, w);
                    t.low[v] = t.low[v].min(t.low[w]);
                } else if t.mark[w] {
                    s.edges[e].feedback = true;
                }
                if t.stack.contains(&w) {
                    t.low[v] = t.low[v].min(t.ind[w]);
                }
            }
            if t.low[v] == t.ind[v] {
                loop {
                    let x = t.stack.pop().expect("stack");
                    if x == v {
                        break;
                    }
                }
            }
            t.mark[v] = false;
        }
        let n = self.nodes.len();
        let mut t = T { ind: vec![0; n], low: vec![0; n], mark: vec![false; n], stack: Vec::new(), ncur: 1 };
        for &v in roots {
            if t.ind[v] == 0 {
                visit(self, &mut t, v);
            }
        }
        for v in self.sv.clone() {
            if t.ind[v] == 0 {
                visit(self, &mut t, v);
            }
        }
    }

    // ---- ranking
    fn setrank(&mut self, v: usize) -> Result<(), Fail> {
        let r = self.n(v, -1).iter().map(|x| self.nodes[*x].rank.map_or(-1, |r| r as i64)).max().unwrap_or(-1).max(-1) + 1;
        let r = r as usize;
        self.nodes[v].rank = Some(r);
        if r < self.layers.len() {
            self.layers[r].push(v);
        } else if r == self.layers.len() {
            self.layers.push(vec![v]);
        } else {
            return Err(fail("AssertionError", ""));
        }
        Ok(())
    }

    fn rank_init(&mut self, mut unranked: Vec<usize>) -> Result<(), Fail> {
        let mut scan: std::collections::HashSet<usize> = std::collections::HashSet::new();
        while !unranked.is_empty() {
            let mut l: Vec<usize> = Vec::new();
            for &v in &unranked {
                self.setrank(v)?;
                for e in self.e_out(v).collect::<Vec<_>>() {
                    scan.insert(e);
                }
                for x in self.n(v, 1) {
                    if self.e_in(x).all(|e| scan.contains(&e)) && !l.contains(&x) {
                        l.push(x);
                    }
                }
            }
            unranked = l;
        }
        Ok(())
    }

    fn rank_optimize(&mut self) {
        for li in (0..self.layers.len()).rev() {
            let mut i = 0;
            while i < self.layers[li].len() {
                let v = self.layers[li][i];
                let gr = self.nodes[v].rank.expect("rank");
                for x in self.n(v, -1) {
                    if self.n(x, 1).iter().all(|y| self.nodes[*y].rank.is_some_and(|r| r >= gr)) {
                        let xr = self.nodes[x].rank.expect("rank");
                        if let Some(p) = self.layers[xr].iter().position(|y| *y == x) {
                            self.layers[xr].remove(p);
                        }
                        self.nodes[x].rank = Some(gr - 1);
                        self.layers[gr - 1].push(x);
                    }
                }
                i += 1;
            }
        }
    }

    fn setdummies(&mut self, e: usize) {
        let (mut v0, mut v1) = self.edges[e].v;
        let (mut r0, mut r1) = (self.nodes[v0].rank.expect("rank"), self.nodes[v1].rank.expect("rank"));
        if r0 > r1 {
            std::mem::swap(&mut v0, &mut v1);
            std::mem::swap(&mut r0, &mut r1);
        }
        if r1 - r0 > 1 {
            let mut ctrl = HashMap::new();
            ctrl.insert(r0, v0);
            ctrl.insert(r1, v1);
            for r in r0 + 1..r1 {
                let id = self.nodes.len();
                self.nodes.push(Node {
                    data: Vec::new(),
                    dummy: true,
                    ctrl: Some(e),
                    w: self.dw,
                    h: self.dh,
                    rank: Some(r),
                    ..blank()
                });
                ctrl.insert(r, id);
                self.layers[r].push(id);
            }
            self.ctrls.insert(e, ctrl);
        }
    }

    // ---- layers
    fn prevlayer(&self, li: usize) -> Option<usize> {
        if self.dirv == 1 { (li + 1 < self.layers.len()).then_some(li + 1) } else { li.checked_sub(1) }
    }

    fn nextlayer(&self, li: usize) -> Option<usize> {
        if self.dirv == -1 { (li + 1 < self.layers.len()).then_some(li + 1) } else { li.checked_sub(1) }
    }

    fn truthy(&self, l: Option<usize>) -> bool {
        l.is_some_and(|l| !self.layers[l].is_empty())
    }

    fn neighbors(&mut self, v: usize) -> Result<Vec<usize>, Fail> {
        let d = self.dirv;
        if let Some(n) = &self.nodes[v].nvs {
            return Ok(n[d_idx(d)].clone());
        }
        let mut nvs = [self.n(v, -1), self.n(v, 1)];
        if !self.nodes[v].dummy {
            let rank = self.nodes[v].rank.expect("rank") as i64;
            for dd in [-1i64, 1] {
                let tr = rank + dd;
                let ns = self.n(v, dd);
                for (i, x) in ns.iter().enumerate() {
                    if self.nodes[*x].rank.map(|r| r as i64) == Some(tr) {
                        continue;
                    }
                    // `e_with`: the first edge of v that touches x
                    let e = self.adj[v].iter().copied().find(|e| self.edges[*e].v.0 == *x || self.edges[*e].v.1 == *x).ok_or_else(|| fail("KeyError", "None"))?;
                    let dum = self.ctrls.get(&e).and_then(|c| if tr < 0 { None } else { c.get(&(tr as usize)) }).ok_or_else(|| fail("KeyError", "ctrl"))?;
                    nvs[d_idx(dd)][i] = *dum;
                }
            }
        }
        let out = nvs[d_idx(d)].clone();
        self.nodes[v].nvs = Some(nvs);
        Ok(out)
    }

    fn cc(&mut self, li: usize) -> Result<i64, Fail> {
        let mut p = Vec::new();
        for v in self.layers[li].clone() {
            let mut ps: Vec<usize> = self.neighbors(v)?.iter().map(|x| self.nodes[*x].pos).collect();
            ps.sort();
            p.extend(ps);
        }
        let mut s: Vec<usize> = Vec::new();
        let mut count = 0i64;
        for (i, x) in p.into_iter().enumerate() {
            let j = s.partition_point(|y| *y <= x);
            if j < i {
                count += (i - j) as i64;
            }
            s.insert(j, x);
        }
        Ok(count)
    }

    fn meanvalue(&mut self, li: usize, v: usize) -> Result<f64, Fail> {
        if !self.truthy(self.prevlayer(li)) {
            return Ok(self.nodes[v].bar);
        }
        let bars: Vec<f64> = self.neighbors(v)?.iter().map(|x| self.nodes[*x].bar).collect();
        Ok(if bars.is_empty() { self.nodes[v].bar } else { bars.iter().fold(0.0, |a, b| a + b) / bars.len() as f64 })
    }

    fn reduce_crossings(&mut self, li: usize) -> Result<i64, Fail> {
        let n = self.layers[li].len();
        let mut x = 0i64;
        for i in 0..n.saturating_sub(1) {
            let j = i + 1;
            let vi = self.layers[li][i];
            let vj = self.layers[li][j];
            let ni: Vec<f64> = self.neighbors(vi)?.iter().map(|v| self.nodes[*v].bar).collect();
            let (mut xij, mut xji) = (0i64, 0i64);
            for nj in self.neighbors(vj)?.iter().map(|v| self.nodes[*v].bar).collect::<Vec<_>>() {
                let c = ni.iter().filter(|nx| **nx > nj).count() as i64;
                xij += c;
                xji += ni.len() as i64 - c;
            }
            if xji < xij {
                self.layers[li][i] = vj;
                self.layers[li][j] = vi;
                x += xji;
            } else {
                x += xij;
            }
        }
        Ok(x)
    }

    fn order(&mut self, li: usize) -> Result<i64, Fail> {
        self.edge_inverter();
        let mut c = self.cc(li)?;
        if c > 0 {
            for v in self.layers[li].clone() {
                let b = self.meanvalue(li, v)?;
                self.nodes[v].bar = b;
            }
            let mut l = std::mem::take(&mut self.layers[li]);
            l.sort_by(|a, b| self.nodes[*a].bar.partial_cmp(&self.nodes[*b].bar).unwrap_or(std::cmp::Ordering::Equal));
            self.layers[li] = l;
            c = self.reduce_crossings(li)?;
            let lx = self.layer_x[li];
            for (i, v) in self.layers[li].clone().into_iter().enumerate() {
                self.nodes[v].pos = i;
                self.nodes[v].bar = i as f64 * lx;
            }
        }
        self.edge_inverter();
        Ok(c)
    }

    fn ordering_step(&mut self, oneway: bool) -> Result<(), Fail> {
        self.set_dirv(-1);
        let mut crossings = 0;
        let mut last = None;
        for li in 0..self.layers.len() {
            crossings += self.order(li)?;
            last = Some(li);
        }
        if oneway || crossings == 0 {
            return Ok(());
        }
        self.set_dirv(1);
        let mut l = last;
        while let Some(li) = l {
            if self.layers[li].is_empty() {
                break;
            }
            self.order(li)?;
            l = self.nextlayer(li);
        }
        Ok(())
    }

    // ---- coordinates (Brandes & Köpf)
    fn medianindex(&mut self, v: usize) -> Result<Vec<usize>, Fail> {
        let n = self.neighbors(v)?;
        let mut pos: Vec<usize> = n.iter().map(|x| self.nodes[*x].pos).collect();
        let lp = pos.len();
        if lp == 0 {
            return Ok(Vec::new());
        }
        pos.sort();
        if self.dirh == -1 {
            pos.reverse();
        }
        let (i, j) = ((lp - 1) / 2, (lp - 1) % 2);
        Ok(if j == 0 { vec![pos[i]] } else { vec![pos[i], pos[i + j]] })
    }

    fn detect_alignment_conflicts(&mut self) -> Result<(), Fail> {
        let (h, v) = (self.dirh, self.dirv);
        self.dirh = 1;
        self.dirv = -1;
        self.conflicts.clear();
        for li in 0..self.layers.len() {
            let layer = self.layers[li].clone();
            let last = layer.len() as i64 - 1;
            let prev = self.prevlayer(li);
            if !self.truthy(prev) {
                continue;
            }
            let prev = prev.expect("prev");
            let mut k0 = 0i64;
            let k1_init = self.layers[prev].len() as i64 - 1;
            let mut l = 0usize;
            for (l1, &vv) in layer.iter().enumerate() {
                if !self.nodes[vv].dummy {
                    continue;
                }
                let inner = self.inner_up(vv);
                if l1 as i64 == last || inner {
                    let mut k1 = k1_init;
                    if inner {
                        let up = self.n(vv, -1);
                        k1 = self.nodes[*up.last().expect("up")].pos as i64;
                    }
                    for &vl in &layer[l..=l1] {
                        for vk in self.neighbors(vl)? {
                            let k = self.nodes[vk].pos as i64;
                            if k < k0 || k > k1 {
                                self.conflicts.push((vk, vl));
                            }
                        }
                    }
                    l = l1 + 1;
                    k0 = k1;
                }
            }
        }
        self.dirh = h;
        self.dirv = v;
        Ok(())
    }

    fn layer_order_iter(&self, rev: bool) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.layers.len()).collect();
        if rev {
            v.reverse();
        }
        v
    }

    fn vertical_alignment(&mut self) -> Result<(), Fail> {
        let (dirh, dirv) = (self.dirh, self.dirv);
        for li in self.layer_order_iter(dirv == 1) {
            let Some(prev) = self.prevlayer(li).filter(|p| !self.layers[*p].is_empty()) else { continue };
            let mut r: Option<usize> = None;
            let mut layer = self.layers[li].clone();
            if dirh == -1 {
                layer.reverse();
            }
            for vk in layer {
                for m in self.medianindex(vk)? {
                    let um = self.layers[prev][m];
                    if self.nodes[vk].align == vk {
                        let vpair = if dirv == 1 { (vk, um) } else { (um, vk) };
                        if !self.conflicts.contains(&vpair) && r.is_none_or(|r| dirh * (r as i64) < dirh * m as i64) {
                            self.nodes[um].align = vk;
                            self.nodes[vk].root = self.nodes[um].root;
                            self.nodes[vk].align = self.nodes[vk].root;
                            r = Some(m);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn place_block(&mut self, v: usize) {
        if self.nodes[v].xx.is_some() {
            return;
        }
        self.nodes[v].xx = Some(0.0);
        let mut w = v;
        loop {
            let j = self.nodes[w].pos as i64 - self.dirh;
            let r = self.nodes[w].rank.expect("rank");
            if 0 <= j && (j as usize) < self.layers[r].len() {
                let wprec = self.layers[r][j as usize];
                let delta = self.xspace + (self.nodes[wprec].w + self.nodes[w].w) as f64 / 2.0;
                let u = self.nodes[wprec].root;
                self.place_block(u);
                if self.nodes[v].sink == v {
                    self.nodes[v].sink = self.nodes[u].sink;
                }
                let ux = self.nodes[u].xx.expect("placed");
                if self.nodes[v].sink != self.nodes[u].sink {
                    let s = self.nodes[u].sink;
                    let newshift = self.nodes[v].xx.expect("placed") - (ux + delta);
                    self.nodes[s].shift = self.nodes[s].shift.min(newshift);
                } else {
                    let vx = self.nodes[v].xx.expect("placed");
                    self.nodes[v].xx = Some(vx.max(ux + delta));
                }
            }
            w = self.nodes[w].align;
            if w == v {
                break;
            }
        }
    }

    fn dirvh(&self) -> usize {
        ((self.dirv + 1) + (1 - self.dirh) / 2) as usize
    }

    fn horizontal_compact(&mut self) {
        let (dirh, dirv) = (self.dirh, self.dirv);
        let order = self.layer_order_iter(dirv == 1);
        for &li in &order {
            let mut layer = self.layers[li].clone();
            if dirh == -1 {
                layer.reverse();
            }
            for v in layer {
                if self.nodes[v].root == v {
                    self.place_block(v);
                }
            }
        }
        if dirh == -1 {
            for &li in &order {
                for v in self.layers[li].clone() {
                    if let Some(x) = self.nodes[v].xx
                        && x != 0.0
                    {
                        self.nodes[v].xx = Some(-x);
                    }
                }
            }
        }
        let k = self.dirvh();
        for &li in &order {
            let mut layer = self.layers[li].clone();
            if dirh == -1 {
                layer.reverse();
            }
            for v in layer {
                let root = self.nodes[v].root;
                let mut x = self.nodes[root].xx.unwrap_or(0.0);
                let s = self.nodes[self.nodes[root].sink].shift;
                if s < f64::INFINITY {
                    x += dirh as f64 * s;
                }
                self.nodes[v].x[k] = x;
            }
        }
        for li in 0..self.layers.len() {
            for v in self.layers[li].clone() {
                let n = &mut self.nodes[v];
                n.root = v;
                n.align = v;
                n.sink = v;
                n.shift = f64::INFINITY;
                n.xx = None;
            }
        }
    }

    fn setxy(&mut self) -> Result<(), Fail> {
        self.edge_inverter();
        self.detect_alignment_conflicts()?;
        for li in 0..self.layers.len() {
            for v in self.layers[li].clone() {
                let n = &mut self.nodes[v];
                n.root = v;
                n.align = v;
                n.sink = v;
                n.shift = f64::INFINITY;
                n.xx = None;
                n.x = [0.0; 4];
            }
        }
        let (h, vv) = (self.dirh, self.dirv);
        for (dh, dv) in [(1, -1), (-1, -1), (1, 1), (-1, 1)] {
            self.dirh = dh;
            self.dirv = dv;
            self.vertical_alignment()?;
            self.horizontal_compact();
        }
        self.dirh = h;
        self.dirv = vv;
        let mut y = 0.0f64;
        for li in 0..self.layers.len() {
            let layer = self.layers[li].clone();
            if layer.is_empty() {
                return Err(fail("ValueError", "max() iterable argument is empty"));
            }
            let dy = layer.iter().map(|v| self.nodes[*v].h as f64 / 2.0).fold(f64::NEG_INFINITY, f64::max);
            for v in layer {
                let mut vx = self.nodes[v].x;
                vx.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let avgm = (vx[1] + vx[2]) / 2.0;
                self.nodes[v].xy = (avgm, y + dy);
            }
            y += 2.0 * dy + self.yspace;
        }
        self.edge_inverter();
        Ok(())
    }

    fn intersect_r(&self, v: usize, topt: (f64, f64)) -> Result<(f64, f64), Fail> {
        let n = &self.nodes[v];
        let (x2, y2) = (topt.0 - n.xy.0, topt.1 - n.xy.1);
        let bbx2 = n.w.div_euclid(2) as f64;
        let bbx1 = -bbx2;
        let bby2 = n.h.div_euclid(2) as f64;
        let bby1 = -bby2;
        for (p3, p4) in [((bbx1, bby1), (bbx2, bby1)), ((bbx2, bby1), (bbx2, bby2)), ((bbx1, bby2), (bbx2, bby2)), ((bbx1, bby2), (bbx1, bby1))] {
            if let Some((x, y)) = intersect2lines((x2, y2), p3, p4) {
                return Ok((x + n.xy.0, y + n.xy.1));
            }
        }
        Err(fail("ValueError", "no intersection found (point inside ?!)"))
    }

    fn draw_edges(&self) -> Result<Vec<Vec<(f64, f64)>>, Fail> {
        let mut out = Vec::new();
        for &e in &self.se {
            let (a, b) = self.edges[e].v;
            let mut l: Vec<(f64, f64)> = Vec::new();
            if let Some(d) = self.ctrls.get(&e) {
                let (r0, r1) = (self.nodes[a].rank.expect("rank"), self.nodes[b].rank.expect("rank"));
                if r0 < r1 {
                    l.extend((r0 + 1..r1).map(|r| self.nodes[d[&r]].xy));
                } else {
                    l.extend((r1 + 1..r0).rev().map(|r| self.nodes[d[&r]].xy));
                }
            }
            l.insert(0, self.nodes[a].xy);
            l.push(self.nodes[b].xy);
            let tail = self.intersect_r(a, l[1])?;
            let head = self.intersect_r(b, l[l.len() - 2])?;
            l[0] = tail;
            let n = l.len();
            l[n - 1] = head;
            out.push(l);
        }
        Ok(out)
    }
}

fn intersect2lines(p2: (f64, f64), p3: (f64, f64), p4: (f64, f64)) -> Option<(f64, f64)> {
    let (x1, y1) = (0.0, 0.0);
    let (x2, y2) = p2;
    let (x3, y3) = p3;
    let (x4, y4) = p4;
    let b = (x2 - x1, y2 - y1);
    let d = (x4 - x3, y4 - y3);
    let det = b.0 * d.1 - b.1 * d.0;
    if det == 0.0 {
        return None;
    }
    let c = (x3 - x1, y3 - y1);
    let t = (c.0 * b.1 - c.1 * b.0) / det;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }
    let t = (c.0 * d.1 - c.1 * d.0) / det;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }
    Some((x1 + t * b.0, y1 + t * b.1))
}

fn blank() -> Node {
    Node {
        data: Vec::new(),
        dummy: false,
        ctrl: None,
        w: 0,
        h: 0,
        rank: None,
        pos: 0,
        bar: 0.0,
        nvs: None,
        root: 0,
        align: 0,
        sink: 0,
        shift: f64::INFINITY,
        xx: None,
        x: [0.0; 4],
        xy: (0.0, 0.0),
    }
}

/// Python `round()` to an int (half to even).
fn pyround(x: f64) -> i64 {
    x.round_ties_even() as i64
}

struct Canvas {
    cols: i64,
    lines: i64,
    c: Vec<Vec<char>>,
}

impl Canvas {
    fn new(cols: i64, lines: i64) -> Result<Self, Fail> {
        if cols <= 1 || lines <= 1 {
            return Err(fail("ValueError", "Canvas dimensions should be > 1"));
        }
        Ok(Canvas { cols, lines, c: vec![vec![' '; cols as usize]; lines as usize] })
    }

    fn point(&mut self, x: i64, y: i64, ch: char) -> Result<(), Fail> {
        if x >= self.cols || x < 0 {
            return Err(fail("ValueError", "x should be >= 0 and < number of columns"));
        }
        if y >= self.lines || y < 0 {
            return Err(fail("ValueError", "y should be >= 0 and < number of lines"));
        }
        self.c[y as usize][x as usize] = ch;
        Ok(())
    }

    fn line(&mut self, mut x0: i64, mut y0: i64, mut x1: i64, mut y1: i64, ch: char) -> Result<(), Fail> {
        if x0 > x1 {
            std::mem::swap(&mut x0, &mut x1);
            std::mem::swap(&mut y0, &mut y1);
        }
        let (dx, dy) = (x1 - x0, y1 - y0);
        if dx == 0 && dy == 0 {
            self.point(x0, y0, ch)?;
        } else if dx.abs() >= dy.abs() {
            for x in x0..=x1 {
                let y = if dx == 0 { y0 } else { y0 + pyround(((x - x0) * dy) as f64 / dx as f64) };
                self.point(x, y, ch)?;
            }
        } else if y0 < y1 {
            for y in y0..=y1 {
                let x = if dy == 0 { x0 } else { x0 + pyround(((y - y0) * dx) as f64 / dy as f64) };
                self.point(x, y, ch)?;
            }
        } else {
            for y in y1..=y0 {
                let x = if dy == 0 { x0 } else { x1 + pyround(((y - y1) * dx) as f64 / dy as f64) };
                self.point(x, y, ch)?;
            }
        }
        Ok(())
    }

    fn text(&mut self, x: i64, y: i64, t: &[char]) -> Result<(), Fail> {
        for (i, c) in t.iter().enumerate() {
            self.point(x + i as i64, y, *c)?;
        }
        Ok(())
    }

    fn rect(&mut self, x0: i64, y0: i64, width: i64, height: i64) -> Result<(), Fail> {
        if width <= 1 || height <= 1 {
            return Err(fail("ValueError", "Box dimensions should be > 1"));
        }
        let (w, h) = (width - 1, height - 1);
        for x in x0..x0 + w {
            self.point(x, y0, '-')?;
            self.point(x, y0 + h, '-')?;
        }
        for y in y0..y0 + h {
            self.point(x0, y, '|')?;
            self.point(x0 + w, y, '|')?;
        }
        self.point(x0, y0, '+')?;
        self.point(x0 + w, y0, '+')?;
        self.point(x0, y0 + h, '+')?;
        self.point(x0 + w, y0 + h, '+')?;
        Ok(())
    }

    fn draw(&self) -> String {
        self.c.iter().map(|l| l.iter().collect::<String>()).collect::<Vec<_>>().join("\n")
    }
}

/// `draw_ascii(vertices, edges)`: vertices as `(id, label)`, edges as `(source, target,
/// conditional)` (conditional edges are dotted).
pub fn draw_ascii(vertices: &[(String, String)], edges: &[(String, String, bool)]) -> Result<String, Fail> {
    let nv = vertices.len();
    let index: HashMap<&str, usize> = vertices.iter().enumerate().map(|(i, (id, _))| (id.as_str(), i)).collect();
    let mut nodes: Vec<Node> = vertices
        .iter()
        .map(|(_, name)| {
            let data: Vec<char> = format!(" {name} ").chars().collect();
            let w = data.len() as i64 + 2;
            Node { data, w, h: HEIGHT, ..blank() }
        })
        .collect();
    for (i, n) in nodes.iter_mut().enumerate() {
        n.root = i;
        n.align = i;
        n.sink = i;
    }
    let mut es: Vec<Edge> = Vec::new();
    for (s, t, c) in edges {
        let (Some(&a), Some(&b)) = (index.get(s.as_str()), index.get(t.as_str())) else {
            return Err(fail("KeyError", format!("'{s}'")));
        };
        es.push(Edge { v: (a, b), cond: *c, feedback: false });
    }
    // `Graph(V, E)`: attach edges, merge components (the target's into the source's)
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut comp_of: Vec<usize> = (0..nv).collect();
    let mut comps: Vec<Vec<usize>> = (0..nv).map(|i| vec![i]).collect();
    let mut cv: Vec<usize> = (0..nv).collect();
    for (ei, e) in es.iter().enumerate() {
        let (x, y) = e.v;
        if !adj[x].contains(&ei) {
            adj[x].push(ei);
        }
        if !adj[y].contains(&ei) {
            adj[y].push(ei);
        }
        let (cx, cy) = (comp_of[x], comp_of[y]);
        if cx != cy {
            let moved = std::mem::take(&mut comps[cy]);
            for z in &moved {
                comp_of[*z] = cx;
            }
            comps[cx].extend(moved);
            cv.retain(|c| *c != cy);
        }
    }
    let Some(&c0) = cv.first() else {
        return Err(fail("IndexError", "list index out of range"));
    };
    let sv = comps[c0].clone();
    let minw = nodes.iter().map(|n| n.w).min().unwrap_or(0);
    let mut se: Vec<usize> = (0..es.len()).filter(|e| comp_of[es[*e].v.0] == c0).collect();
    if sv.len() == 1 {
        // a single-vertex component drops its (self-loop) edges
        se.clear();
        adj[sv[0]].clear();
    } else if se.iter().any(|e| es[*e].v.0 == es[*e].v.1) {
        // a self-loop's route starts inside its own box (`intersectR` raises)
        return Err(fail("ValueError", "no intersection found (point inside ?!)"));
    }
    // `median_wh` of the component's views
    let mut mw: Vec<i64> = sv.iter().map(|v| nodes[*v].w).collect();
    let mut mh: Vec<i64> = sv.iter().map(|v| nodes[*v].h).collect();
    mw.sort();
    mh.sort();
    let (dw, dh) = (mw[mw.len() / 2], mh[mh.len() / 2]);
    let mut sug = Sug {
        nodes: std::mem::take(&mut nodes),
        edges: es,
        adj,
        se,
        sv,
        alt_e: Vec::new(),
        dag: false,
        layers: Vec::new(),
        layer_x: Vec::new(),
        ctrls: HashMap::new(),
        dirh: 1,
        dirv: -1,
        xspace: minw as f64,
        yspace: HEIGHT as f64,
        dw,
        dh,
        conflicts: Vec::new(),
    };
    // init_all(roots, optimize=True)
    let roots: Vec<usize> = sug.sv.iter().copied().filter(|v| sug.e_in(*v).next().is_none()).collect();
    sug.scs_feedback(&roots);
    sug.alt_e = sug.se.iter().copied().filter(|e| sug.edges[*e].feedback).collect();
    sug.edge_inverter();
    let extra: Vec<usize> = sug.sv.iter().copied().filter(|v| sug.e_in(*v).next().is_none() && !roots.contains(v)).collect();
    sug.rank_init(roots.iter().copied().chain(extra).collect())?;
    sug.rank_optimize();
    sug.edge_inverter();
    for e in sug.se.clone() {
        sug.setdummies(e);
    }
    for li in 0..sug.layers.len() {
        let n = sug.layers[li].len();
        let x = if n > 1 { 1.0 / (n - 1) as f64 } else { 1.0 };
        sug.layer_x.push(x);
        for (i, v) in sug.layers[li].clone().into_iter().enumerate() {
            sug.nodes[v].pos = i;
            sug.nodes[v].bar = i as f64 * x;
        }
    }
    // draw(N=1.5)
    sug.ordering_step(false)?;
    sug.ordering_step(true)?;
    sug.setxy()?;
    let paths = sug.draw_edges()?;

    let (mut xs, mut ys): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    for &v in &sug.sv {
        let n = &sug.nodes[v];
        xs.push(n.xy.0 - n.w as f64 / 2.0);
        xs.push(n.xy.0 + n.w as f64 / 2.0);
        ys.push(n.xy.1);
        ys.push(n.xy.1 + n.h as f64);
    }
    for p in &paths {
        for (x, y) in p {
            xs.push(*x);
            ys.push(*y);
        }
    }
    let minx = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let miny = ys.iter().copied().fold(f64::INFINITY, f64::min);
    let maxx = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let maxy = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let cols = (maxx.ceil() - minx.floor()).ceil() as i64 + 1;
    let lines = pyround(maxy - miny);
    let mut canvas = Canvas::new(cols, lines)?;
    for (k, &e) in sug.se.iter().enumerate() {
        let pts = &paths[k];
        if pts.len() <= 1 {
            return Err(fail("ValueError", "Not enough points to draw an edge"));
        }
        for i in 1..pts.len() {
            let (s, t) = (pts[i - 1], pts[i]);
            let (sx, sy, ex, ey) = (pyround(s.0 - minx), pyround(s.1 - miny), pyround(t.0 - minx), pyround(t.1 - miny));
            if sx < 0 || sy < 0 || ex < 0 || ey < 0 {
                return Err(fail("ValueError", format!("Invalid edge coordinates: start_x={sx}, start_y={sy}, end_x={ex}, end_y={ey}")));
            }
            canvas.line(sx, sy, ex, ey, if sug.edges[e].cond { '.' } else { '*' })?;
        }
    }
    for &v in &sug.sv {
        let n = &sug.nodes[v];
        let x = n.xy.0 - n.w as f64 / 2.0;
        let y = n.xy.1;
        canvas.rect(pyround(x - minx), pyround(y - miny), n.w, n.h)?;
        canvas.text(pyround(x - minx) + 1, pyround(y - miny) + 1, &n.data)?;
    }
    Ok(canvas.draw())
}
