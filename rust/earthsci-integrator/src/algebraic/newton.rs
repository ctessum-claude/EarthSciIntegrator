//! The iteration of an attempt by another method than `relax`
//! (spec/methods.md §15.3–§15.5), as a run that stops at every evaluation it
//! needs ([`NewtonRun`]). It knows nothing of what evaluates: a solve made
//! alone answers each stop itself ([`super::attempt`]), and the solves of
//! several lanes have theirs answered in shared calls ([`NewtonJob`]).

use super::*;

/// What an attempt of Newton's method or of pseudo-time works in. An attempt
/// fills each again before it reads it; the names are those of its text.
#[derive(Default)]
pub(super) struct NewtonWork {
    /// The iterate, its scaled `G` and its residual; `next` holds the three
    /// of the step being made.
    z: Vec<f64>,
    g: Vec<f64>,
    rr: Vec<f64>,
    next: [Vec<f64>; 3],
    /// Each unknown's step group, and per group its pseudo-time step,
    /// whether it iterates and whether it forms a Jacobian next.
    grp: Vec<usize>,
    delta: Vec<f64>,
    on: Vec<bool>,
    fresh_b: Vec<bool>,
    limiter: StepLimit,
    /// The unscaled `G` at the iterate, and of an evaluation.
    graw: Vec<f64>,
    raw: Vec<f64>,
    /// Per block, the Jacobian a chord keeps.
    kept_blocks: Vec<EntryList>,
    /// The blocks an evaluation is needed at, and their cells.
    selected: Vec<bool>,
    cells: ScopeCells,
    /// Per block, the rows of the last Jacobian formed for the subcycle's
    /// chord, and whether one was.
    rows: Vec<EntryList>,
    formed: Vec<bool>,
    /// The linear system: the rows held, the right-hand side, the shifts,
    /// and its solutions without and with the deferred shift.
    fixed: Vec<bool>,
    b: Vec<f64>,
    sigma: Vec<f64>,
    fallback: Vec<f64>,
    s: Vec<f64>,
    shifted: Vec<f64>,
    linear: LinearWork,
    /// The line search: each group's length, the retained trial's iterate
    /// and its unscaled and scaled `G`, the merit at the iterate, a trial's
    /// iterate, `G`, residual and merit, and the groups decided, asked and
    /// taken from a trial.
    alpha: Vec<f64>,
    seen: [Vec<f64>; 3],
    phi: Vec<f64>,
    zt: Vec<f64>,
    gt: Vec<f64>,
    rt: Vec<f64>,
    pt: Vec<f64>,
    done: Vec<bool>,
    asked: Vec<bool>,
    taken: Vec<bool>,
    breaks: Vec<Vec<f64>>,
    /// Residual norms by group, now and before the step.
    norms: Vec<f64>,
    before: Vec<f64>,
}

impl Refilled for Box<NewtonWork> {}

/// The cells of evaluations at some blocks, as a scope holds them: one list
/// for each length met, filled again once no scope has it.
#[derive(Default)]
struct ScopeCells {
    flat: Vec<i32>,
    shared: Vec<Arc<[i32]>>,
}

impl ScopeCells {
    fn of(&mut self, cells: impl Iterator<Item = i32>) -> Arc<[i32]> {
        refill(&mut self.flat, cells);
        let flat = &self.flat[..];
        let at = self.shared.iter().position(|c| c.len() == flat.len());
        let at = at.unwrap_or_else(|| {
            self.shared.push(Arc::from(flat));
            self.shared.len() - 1
        });
        let kept = &mut self.shared[at];
        if kept[..] != *flat {
            match Arc::get_mut(kept) {
                Some(own) => own.copy_from_slice(flat),
                None => *kept = Arc::from(flat),
            }
        }
        Arc::clone(kept)
    }
}

/// What an attempt reads and never changes.
pub(super) struct NewtonSolve<'a> {
    pub(super) entries: Option<&'a SolveEntries>,
    pub(super) bl: &'a Blocks<'a>,
    pub(super) m: &'a SolveMethod,
    pub(super) l: &'a [f64],
    pub(super) h: &'a [f64],
    pub(super) d: &'a [f64],
    pub(super) omega: f64,
    /// It has frozen observeds.
    pub(super) frozen: bool,
    /// Every evaluation is of the whole domain.
    pub(super) whole: bool,
}

/// An evaluation a run stops at, at [`NewtonRun::point`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Evaluation {
    /// The unscaled `G`, into [`NewtonRun::residual`], at the blocks
    /// [`NewtonRun::selected`] gives.
    Residual,
    /// `G_z`, into [`NewtonRun::matrix`], likewise.
    Jacobian,
    /// The frozen observed of the relative-change test, into
    /// [`NewtonRun::observed`].
    Observed,
    /// The matrix of a `picard` iteration, into [`NewtonRun::matrix`] and
    /// [`NewtonRun::picard`].
    Picard,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum NewtonNext {
    Evaluate(Evaluation),
    /// Whether it converged, and its iterations. The iterate is
    /// [`NewtonRun::solution`].
    Done(bool, usize),
}

/// What a run does with the evaluation it stopped at.
#[derive(Clone, Copy, PartialEq)]
enum At {
    /// The first iterate's residual.
    Start,
    StartObserved,
    /// An iteration's matrix.
    Matrix,
    /// The residual after a step of pseudo-time.
    Stepped,
    /// A trial of the line search: the `j`th of its ladder, or of the
    /// step's breakpoints.
    Ladder(usize),
    Breakpoint(usize),
    /// The residual at the iterate the line search chose.
    Chosen,
    /// The observed at the new iterate.
    Observed,
}

/// The step lengths of a ladder: 1, 1/2, …, 2^-10.
const TRIALS: usize = 11;
const SMALLEST: f64 = 1.0 / (1u64 << (TRIALS - 1)) as f64;

/// The relaxed frozen observeds of a `picard` iteration
/// (`underrelax_frozen`, D139).
#[derive(Default)]
pub(super) struct PicardState {
    /// What the relaxation adds to the residual of this iteration.
    pub(super) shift: Option<Vec<f64>>,
    /// Ō_{k−1}.
    pub(super) relaxed: Option<Vec<Vec<f64>>>,
}

pub(super) struct NewtonRun {
    work: Lent<Box<NewtonWork>>,
    at: At,
    /// The evaluation it waits for is at some blocks alone.
    partial: bool,
    /// The iteration.
    k: usize,
    ng: usize,
    /// D256: under `step_scope` `block` each block converges on its own: it
    /// stops when its own residual norm meets the test, keeps its iterate,
    /// and takes no further Jacobian, linear solve or evaluation. `on` is
    /// the mask of the blocks still iterating, over every block; under
    /// `chord` each block decides on its own when to form a new Jacobian. A
    /// block's residual must read only its own block, including in branch
    /// conditions, so its iterates are those it takes solved alone.
    blockwise: bool,
    /// D220: under `newton.chord`, the Jacobian (scaled) the last formed is
    /// kept, and `fresh` says whether the next iteration forms a new one.
    chord: bool,
    kept: Option<FormedEntries>,
    fresh: bool,
    /// This iteration's matrix is formed anew.
    forms: bool,
    /// The Jacobians it forms are kept for the subcycle.
    keeps: bool,
    n: f64,
    ew: Option<(f64, f64)>,
    has_shifted: bool,
    /// The ladder's last evaluation, while later trials replace it.
    minimum_eval: Option<LastEval>,
    /// The observed of the relative-change test at the iterate.
    o: Vec<f64>,
    pub(super) matrix: FormedEntries,
    pub(super) observed: Vec<f64>,
    pub(super) picard: PicardState,
}

fn grouped_max(grp: &[usize], ng: usize, v: impl Iterator<Item = f64>, out: &mut Vec<f64>) {
    refill(out, (0..ng).map(|_| 0.0));
    for (i, x) in v.enumerate() {
        out[grp[i]] = out[grp[i]].max(x.abs());
    }
}

/// Half the sum of squares of each group.
fn merit(grp: &[usize], ng: usize, v: &[f64], out: &mut Vec<f64>) {
    refill(out, (0..ng).map(|_| 0.0));
    for (i, x) in v.iter().enumerate() {
        out[grp[i]] += x * x;
    }
    out.iter_mut().for_each(|x| *x *= 0.5);
}

impl<'a> NewtonSolve<'a> {
    /// A solve's first attempt, without under-relaxation.
    pub(super) fn of(
        entries: Option<&'a SolveEntries>,
        bl: &'a Blocks<'a>,
        m: &'a SolveMethod,
        (l, h, d): &'a BoxScale,
        frozen: bool,
        whole: bool,
    ) -> Self {
        NewtonSolve {
            entries,
            bl,
            m,
            l,
            h,
            d,
            omega: 1.0,
            frozen,
            whole,
        }
    }

    /// The residual of the convergence test, of the scaled `g`.
    fn unscaled<'b>(&'b self, z: &'b [f64], g: &'b [f64]) -> impl Iterator<Item = f64> + 'b {
        reformed(z, |i| g[i] / self.d[i], self.l, self.h)
    }

    fn at_bound(&self, i: usize, z: &[f64], g: &[f64]) -> bool {
        let trial = z[i] + g[i];
        trial <= self.l[i] || trial >= self.h[i]
    }

    /// A held row is the identity's: s_i = -R_i exactly (D225).
    fn prepare(&self, s: &mut [f64], (grp, on): (&[usize], &[bool]), held: &[bool], b: &[f64]) {
        for (i, x) in s.iter_mut().enumerate() {
            if on[grp[i]] {
                *x = if held[i] { b[i] } else { *x } * self.omega;
            }
        }
    }
}

impl NewtonRun {
    /// An attempt from `z0`, up to its first evaluation. What it takes from
    /// the subcycle around it (`held`) it takes here.
    pub(super) fn begin(
        of: &NewtonSolve<'_>,
        z0: &[f64],
        ev: &mut Evals,
        held: HeldChord<'_>,
    ) -> Result<(Self, NewtonNext), Error> {
        let (m, bl, entries) = (of.m, of.bl, of.entries);
        let chord = m.chord && m.kind == MethodKind::Newton;
        let ng = if m.per_block { bl.blocks.len() } else { 1 };
        let mut run = NewtonRun {
            work: Lent::of(entries.map(|e| &e.newton)),
            at: At::Start,
            partial: false,
            k: 0,
            ng,
            blockwise: m.converges_per_block() && ng > 1 && bl.independent,
            chord,
            kept: None,
            fresh: true,
            forms: false,
            keeps: chord && held.node().is_some(),
            n: 0.0,
            ew: None,
            has_shifted: false,
            minimum_eval: None,
            o: Vec::new(),
            matrix: FormedEntries::empty(entries),
            observed: Vec::new(),
            picard: PicardState::default(),
        };
        let blockwise = run.blockwise;
        let w = &mut **run.work;
        refill(&mut w.z, projected(z0, of.l, of.h));
        // The step's groups (D172): the linsolve's blocks under `step_scope`
        // `block`, else one group of every unknown.
        refill(
            &mut w.grp,
            bl.of.iter().map(|x| if m.per_block { x.0 } else { 0 }),
        );
        refill(&mut w.delta, (0..ng).map(|_| m.dt0));
        refill(&mut w.on, (0..ng).map(|_| true));
        refill(&mut w.fresh_b, (0..ng).map(|_| true));
        if run.keeps {
            refill(&mut w.formed, (0..ng).map(|_| false));
            if w.rows.len() < ng {
                w.rows.resize_with(ng, EntryList::new);
            }
        }
        if let Some(c) = m.step_limit.filter(|_| m.kind == MethodKind::Ptc) {
            w.limiter.start(c, &w.grp, ng, of.l, of.h);
        }
        if blockwise && chord {
            if w.kept_blocks.len() < ng {
                w.kept_blocks.resize_with(ng, EntryList::new);
            }
            w.kept_blocks.iter_mut().for_each(Vec::clear);
        }
        // D310: the Jacobians the subcycle holds, scaled by this solve's `d`.
        if let (true, HeldChord::Start(id)) = (chord, held) {
            let scaled = |&((r, c), v): &((usize, usize), f64)| ((r, c), v * of.d[r]);
            let (kept, fresh) = (&mut run.kept, &mut run.fresh);
            crate::kept_chord::held(id, ng, |b, rows| {
                let rows = rows.iter().map(scaled);
                if blockwise {
                    refill(&mut w.kept_blocks[b], rows);
                    w.fresh_b[b] = false;
                } else {
                    *kept = Some(FormedEntries::listed(entries, rows));
                    *fresh = false;
                }
            });
        }
        let next = match run.evaluate_residual(ev) {
            Some(next) => next,
            None => run.proceed(of, ev)?,
        };
        Ok((run, next))
    }

    /// The unknowns of the evaluation it stopped at.
    pub(super) fn point(&self) -> &[f64] {
        match self.at {
            At::Stepped => &self.work.next[0],
            At::Ladder(_) | At::Breakpoint(_) => &self.work.zt,
            _ => &self.work.z,
        }
    }

    /// The blocks the evaluation is needed at, when they are not all: its
    /// other elements are unspecified.
    pub(super) fn selected(&self) -> Option<&[bool]> {
        self.partial.then_some(&self.work.selected[..])
    }

    /// Where the evaluation's `G` goes, with the unknowns it is at.
    pub(super) fn residual(&mut self) -> (&[f64], &mut Vec<f64>) {
        let at = self.at;
        let w = &mut **self.work;
        let z = match at {
            At::Stepped => &w.next[0],
            At::Ladder(_) | At::Breakpoint(_) => &w.zt,
            _ => &w.z,
        };
        (z, &mut w.raw)
    }

    /// The iterate for the caller, in exchange for the memory it gave back.
    pub(super) fn solution(&mut self, ev: &mut Evals) -> Vec<f64> {
        std::mem::replace(&mut self.work.z, std::mem::take(&mut ev.z))
    }

    /// Hands the Jacobians it formed to the subcycle around it, as node `id`.
    pub(super) fn hand_on_formed(&self, held: HeldChord<'_>) {
        let Some(id) = held.node().filter(|_| self.keeps) else {
            return;
        };
        for b in (0..self.ng).filter(|&b| self.work.formed[b]) {
            crate::kept_chord::formed(id, self.ng, b, &self.work.rows[b]);
        }
    }

    /// Selects the blocks of the next evaluation. Where the blocks have cells
    /// the operator evaluates at, one that leaves some block out is at the
    /// cells of the others alone ([`crate::planned::CellScope`]). Every value
    /// at a listed cell is the whole evaluation's, bit for bit, so a backend
    /// that evaluates every block and keeps the selected ones gives the same
    /// iterates.
    fn select(&mut self, of: &NewtonSolve<'_>, mask: impl Fn(&NewtonWork, usize) -> bool) {
        let w = &mut **self.work;
        let mut selected = std::mem::take(&mut w.selected);
        refill(&mut selected, (0..self.ng).map(|b| mask(w, b)));
        self.partial = self.blockwise
            && of.bl.block_cells.is_some()
            && !of.whole
            && crate::lanes::node_stopped().is_none()
            && !crate::lanes::in_round()
            && selected.contains(&false);
        w.selected = selected;
    }

    /// The residual it needs next, or `None` where the last evaluation was
    /// there (D245) and has given it. One at some cells is not kept (§15.10).
    fn evaluate_residual(&mut self, ev: &mut Evals) -> Option<NewtonNext> {
        if !self.partial {
            let (z, raw) = self.residual();
            if let Some(g) = ev.at(z).and_then(|e| e.g()) {
                refill(raw, g.iter().copied());
                return None;
            }
        }
        Some(NewtonNext::Evaluate(Evaluation::Residual))
    }

    /// Goes on from the evaluation made to the next one or to its end.
    pub(super) fn go_on(
        &mut self,
        of: &NewtonSolve<'_>,
        ev: &mut Evals,
    ) -> Result<NewtonNext, Error> {
        let residual = !matches!(self.at, At::StartObserved | At::Matrix | At::Observed);
        if residual && !self.partial {
            let (z, raw) = self.residual();
            ev.keep(z, Some(raw), None);
        }
        self.proceed(of, ev)
    }

    /// [`go_on`](Self::go_on) where the evaluation was known already.
    pub(super) fn proceed(
        &mut self,
        of: &NewtonSolve<'_>,
        ev: &mut Evals,
    ) -> Result<NewtonNext, Error> {
        loop {
            let next = match self.at {
                At::Start => self.started(of, ev),
                At::StartObserved => {
                    self.o = std::mem::take(&mut self.observed);
                    self.iterate(of)
                }
                At::Matrix => self.solve(of, ev)?,
                At::Stepped => self.stepped(of, ev),
                At::Ladder(j) => self.tried(of, ev, j)?,
                At::Breakpoint(j) => self.tried_breakpoint(of, ev, j),
                At::Chosen => self.chosen(of, ev),
                At::Observed => {
                    let w = &**self.work;
                    let onew = std::mem::take(&mut self.observed);
                    let met = largest(of.unscaled(&w.z, &w.g)) <= of.m.tol
                        && ev.rel_met(of.entries, of.m, &onew, &self.o);
                    self.o = onew;
                    if met {
                        Some(NewtonNext::Done(true, self.k))
                    } else {
                        self.iterate(of)
                    }
                }
            };
            if let Some(next) = next {
                return Ok(next);
            }
        }
    }

    fn started(&mut self, of: &NewtonSolve<'_>, ev: &mut Evals) -> Option<NewtonNext> {
        let (m, ng) = (of.m, self.ng);
        let w = &mut **self.work;
        // The iteration works on the scaled residual D·G (§15.1, D125); the
        // convergence test on the unscaled one.
        refill(&mut w.g, w.raw.iter().zip(of.d).map(|(a, b)| a * b));
        refill(&mut w.rr, reformed(&w.z, |i| w.g[i], of.l, of.h));
        self.n = ninf(&w.rr);
        if !self.n.is_finite() {
            return Some(NewtonNext::Done(false, 0));
        }
        if m.rel_change.is_none() && largest(of.unscaled(&w.z, &w.g)) <= m.tol {
            return Some(NewtonNext::Done(true, 0));
        }
        // The unscaled G beside `g`, block by block (blockwise only).
        if self.blockwise {
            grouped_max(&w.grp, ng, of.unscaled(&w.z, &w.g), &mut w.norms);
            for (b, (o, &cb)) in w.on.iter_mut().zip(&w.norms).enumerate() {
                *o = cb > m.tol;
                if !*o && self.chord {
                    w.kept_blocks[b].clear();
                    w.fresh_b[b] = true;
                }
            }
            w.graw.clone_from(&w.raw);
        }
        if m.kind != MethodKind::Ptc {
            count(0);
        }
        if m.rel_change.is_some() {
            if of.frozen {
                ev.profile_frozen_eval(crate::profile::Counter::StartEvaluations, &w.z);
            }
            self.at = At::StartObserved;
            return Some(NewtonNext::Evaluate(Evaluation::Observed));
        }
        self.iterate(of)
    }

    /// Begins the next iteration: the matrix it needs, `None` where it has
    /// it, or the run's end.
    fn iterate(&mut self, of: &NewtonSolve<'_>) -> Option<NewtonNext> {
        let m = of.m;
        if self.k >= m.maxiter {
            return Some(NewtonNext::Done(false, m.maxiter));
        }
        self.k += 1;
        crate::profile::solve_count(crate::profile::Counter::Iterations, 1);
        if self.blockwise && crate::profile::enabled() {
            let iterating = self.work.on.iter().filter(|&&x| x).count();
            crate::profile::solve_count(crate::profile::Counter::BlocksIterated, iterating as u64);
        }
        self.at = At::Matrix;
        self.partial = false;
        if m.kind == MethodKind::Picard && of.frozen {
            self.forms = true;
            return Some(NewtonNext::Evaluate(Evaluation::Picard));
        }
        let chord = self.chord;
        if self.blockwise {
            // D256: the Jacobian at the blocks still iterating that form one
            // (under `chord`, those whose own test asks for it); every other
            // block keeps its entries, which no step reads once it has
            // converged.
            self.select(of, |w, b| w.on[b] && (!chord || w.fresh_b[b]));
            self.forms = self.work.selected.contains(&true);
        } else {
            self.forms = !chord || self.fresh;
        }
        if !self.forms {
            return None;
        }
        crate::profile::solve_count(crate::profile::Counter::Jacobians, 1);
        Some(NewtonNext::Evaluate(Evaluation::Jacobian))
    }

    /// Takes the matrix an evaluation gave: keeps what the chords keep of
    /// it, and scales it.
    fn take_matrix(&mut self, of: &NewtonSolve<'_>) {
        let (chord, d, ng) = (self.chord, of.d, self.ng);
        let w = &mut **self.work;
        if of.m.kind != MethodKind::Ptc {
            count(2);
        }
        let (grp, need) = (&w.grp, &w.selected);
        let a = &mut self.matrix;
        if self.blockwise {
            a.retain(|&((row, _), _)| need[grp[row]]);
        }
        // A run hands these on when it ends: the subcycle around it is not
        // the thread's while lanes iterate.
        if self.keeps {
            let forms = |b: usize| if self.blockwise { need[b] } else { b == 0 };
            for b in (0..ng).filter(|&b| forms(b)) {
                w.rows[b].clear();
                w.formed[b] = true;
            }
            for &(rc, v) in a.iter() {
                w.rows[if self.blockwise { grp[rc.0] } else { 0 }].push((rc, v));
            }
        }
        for ((row, _), v) in a.iter_mut() {
            *v *= d[*row];
        }
        if !chord {
            return;
        }
        if self.blockwise {
            for (b, entries) in w.kept_blocks.iter_mut().enumerate().take(ng) {
                if need[b] {
                    entries.clear();
                }
            }
            for &(rc, v) in a.iter() {
                w.kept_blocks[grp[rc.0]].push((rc, v));
            }
        } else {
            self.kept = Some(a.copy(of.entries));
        }
    }

    /// The step of an iteration, its matrix known: up to the residual at the
    /// first iterate it tries.
    fn solve(&mut self, of: &NewtonSolve<'_>, ev: &mut Evals) -> Result<Option<NewtonNext>, Error> {
        let (m, bl, l, h, d) = (of.m, of.bl, of.l, of.h, of.d);
        let (ng, blockwise) = (self.ng, self.blockwise);
        if m.kind != MethodKind::Ptc {
            count(1);
        }
        if self.forms {
            self.take_matrix(of);
        }
        let failed = Ok(Some(NewtonNext::Done(false, self.k)));
        let w = &mut **self.work;
        // An iteration on the kept Jacobian works on a copy: the steps'
        // solves may change it.
        if !self.forms && self.chord && !blockwise {
            self.matrix = (self.kept.as_ref())
                .expect("a formed Jacobian")
                .copy(of.entries);
        }
        let (z, g, rr, held) = (&w.z, &w.g, &w.rr, &mut w.fixed);
        let nz = z.len();
        // The residual the step solves: G, or G at the relaxed frozen
        // observeds (scaled as G is).
        let of_shift: (Vec<f64>, Vec<f64>);
        let (gk, rk) = match &self.picard.shift {
            None => (&g[..], &rr[..]),
            Some(sh) => {
                let gt: Vec<f64> = (0..nz).map(|i| g[i] + d[i] * sh[i]).collect();
                let rt = reform(z, &gt, l, h);
                of_shift = (gt, rt);
                (&of_shift.0[..], &of_shift.1[..])
            }
        };
        let mask = blockwise.then_some(&w.on[..]);
        if m.kind == MethodKind::Ptc {
            // (δ⁻¹I − G_z) s = G; a component held at a bound by an
            // outward rate does not move (§15.4).
            let outward = |i: usize| (z[i] <= l[i] && g[i] <= 0.0) || (z[i] >= h[i] && g[i] >= 0.0);
            refill(held, (0..nz).map(outward));
            let b = (0..nz).map(|i| if held[i] { 0.0 } else { g[i] });
            refill(&mut w.b, b);
            // D313: under `step_limit` a group with a finite box takes its σ
            // from the limit, not from δ.
            let limited = m.step_limit.is_some();
            let limit = match limited {
                true => w.limiter.sigma(g, held),
                false => &[],
            };
            let inverse = |q: usize| match limit.get(q) {
                Some(&v) if v > 0.0 => v,
                _ => 1.0 / w.delta[q],
            };
            let shifts = if m.per_block { &w.grp[..] } else { &[0] };
            refill(&mut w.sigma, shifts.iter().map(|&q| inverse(q)));
            let (sigma, b) = (&mut w.sigma, &w.b);
            let solved = match &m.gmres {
                Some(o) => {
                    let step = gmres(&self.matrix, sigma, held, b, o, o.rtol, b);
                    taken_into(&mut w.s, step)
                }
                None => linsolve_into(
                    &self.matrix[..],
                    sigma,
                    held,
                    b,
                    bl,
                    false,
                    &[],
                    limit,
                    mask,
                    &mut w.linear,
                    &mut w.s,
                )?,
            };
            // A step that is not finite (a NaN or infinite Jacobian entry)
            // fails the attempt (§15.7).
            if !solved || !w.s.iter().all(|x| x.is_finite()) {
                return failed;
            }
            // A held component takes s_i = 0 exactly (D225): the pivoted,
            // row-scaled LU leaves a roundoff step on its identity row.
            for (x, &hi) in w.s.iter_mut().zip(&*held) {
                if hi {
                    *x = 0.0;
                }
            }
            if limited {
                w.limiter.limit(&mut w.s, g, d, held);
            }
            let (grp, on, s) = (&w.grp, &w.on, &w.s);
            let trial = |i: usize| match on[grp[i]] {
                true => mid(l[i], z[i] + of.omega * s[i], h[i]),
                false => z[i],
            };
            refill(&mut w.next[0], (0..nz).map(trial));
            self.at = At::Stepped;
            // D256: the blocks still iterating; the others keep their
            // iterate and their values.
            self.select(of, |w, b| w.on[b]);
            return Ok(self.evaluate_residual(ev));
        }
        // The generalized Jacobian of R (§15.3).
        refill(held, (0..nz).map(|i| of.at_bound(i, z, gk)));
        refill(&mut w.b, rk.iter().map(|x| -x));
        // D235: (D + σ I) s = −R on the free rows, σ tied to the residual; 0
        // without `newton.shift`.
        let (sigma, fallback, b) = (&mut w.sigma, &mut w.fallback, &w.b);
        match m.shift {
            Some(c) => shift_sigma(c, rk, l, h, bl, m.gmres.is_none(), sigma, fallback),
            None => {
                refill(sigma, [0.0]);
                fallback.clear();
            }
        }
        let eta = if m.inexact {
            // Newton–Krylov with Eisenstat–Walker forcing (§15.3, D126).
            let nr = norm2(rk);
            let eta = forcing(nr, self.ew);
            self.ew = Some((nr, eta));
            Some(eta)
        } else {
            m.gmres.as_ref().map(|o| o.rtol)
        };
        let solved = if let Some(eta) = eta {
            let of_held = held_krylov_rhs(&mut self.matrix, held, b);
            let rhs = of_held.as_deref().unwrap_or(b);
            if !rhs.iter().all(|x| x.is_finite()) {
                return failed;
            }
            let a = &self.matrix;
            let step = match &m.gmres {
                Some(o) => gmres(a, sigma, held, rhs, o, eta, b),
                None => krylov_step(a, held, rhs, bl, m, eta * norm2(b))?,
            };
            taken_into(&mut w.s, step)
        } else {
            let a = match blockwise && self.chord {
                true => BlockJacobian::Chord(&w.kept_blocks[..ng]),
                false => BlockJacobian::Entries(&self.matrix),
            };
            linsolve_into(
                a,
                sigma,
                held,
                b,
                bl,
                m.block && m.shift.is_some(),
                fallback,
                &[],
                mask,
                &mut w.linear,
                &mut w.s,
            )?
        };
        if !solved || !w.s.iter().all(|x| x.is_finite()) {
            return failed;
        }
        of.prepare(&mut w.s, (&w.grp, &w.on), held, b);
        // Each group's step length (D172): the first of 1, 1/2, …, 2^-10
        // that decreases its own merit, else the first of the step's
        // breakpoints that does (D271), else 2^-10.
        refill(&mut w.alpha, (0..ng).map(|_| 1.0));
        // D256: per element, the retained trial's iterate and its unscaled
        // and scaled G.
        if blockwise {
            for (seen, none) in w.seen.iter_mut().zip([f64::NAN, 0.0, 0.0]) {
                refill(seen, (0..nz).map(|_| none));
            }
        }
        self.minimum_eval = None;
        self.has_shifted = false;
        if !m.backtracking {
            return Ok(self.choose(of, ev));
        }
        merit(&w.grp, ng, rr, &mut w.phi);
        // D256: a block that has converged takes no trial.
        refill(&mut w.done, w.on.iter().map(|&o| !o));
        self.climb(of, ev, 0)
    }

    /// The step of pseudo-time was evaluated: takes it.
    fn stepped(&mut self, of: &NewtonSolve<'_>, ev: &mut Evals) -> Option<NewtonNext> {
        let (m, d, ng) = (of.m, of.d, self.ng);
        let w = &mut **self.work;
        let (grp, on) = (&w.grp, &w.on);
        let [znew, gnew, rnew] = &mut w.next;
        if self.blockwise {
            gnew.clone_from(&w.g);
            for i in 0..znew.len() {
                if on[grp[i]] {
                    w.graw[i] = w.raw[i];
                    gnew[i] = w.raw[i] * d[i];
                }
            }
        } else {
            refill(gnew, w.raw.iter().zip(d).map(|(a, b)| a * b));
        }
        refill(rnew, reformed(znew, |i| gnew[i], of.l, of.h));
        if !ninf(rnew).is_finite() {
            return Some(NewtonNext::Done(false, self.k));
        }
        if m.step_limit.is_some() {
            w.limiter.turn(&w.z, znew, gnew, d);
        }
        // Each group's step grows with its own residual (D172).
        grouped_max(grp, ng, w.rr.iter().copied(), &mut w.before);
        grouped_max(grp, ng, rnew.iter().copied(), &mut w.norms);
        for k in (0..ng).filter(|&k| on[k]) {
            let (go, gn) = (w.before[k], w.norms[k]);
            // Keep the shift for a zero-residual block while other blocks
            // iterate.
            if m.per_block && m.growth.is_infinite() && gn == 0.0 {
                continue;
            }
            w.delta[k] *= if gn == 0.0 {
                m.growth
            } else {
                m.growth.min(go / gn)
            };
            // D234: the step never falls below `dt_min`, so a pseudo-time
            // flow keeps moving where the residual stalls on a plateau.
            w.delta[k] = w.delta[k].max(m.dt_min);
        }
        for (old, new) in [(&mut w.z, znew), (&mut w.g, gnew), (&mut w.rr, rnew)] {
            std::mem::swap(old, new);
        }
        self.tested(of, ev)
    }

    /// The ladder's trial `j`, or what comes after the ladder. The lengths
    /// from [`TRIALS`] on are those of the step with the deferred shift.
    fn climb(
        &mut self,
        of: &NewtonSolve<'_>,
        ev: &mut Evals,
        j: usize,
    ) -> Result<Option<NewtonNext>, Error> {
        if j == 2 * TRIALS || (j == TRIALS && !self.shift_step(of)?) {
            return Ok(self.climbed(of, ev));
        }
        let w = &mut **self.work;
        let step = if self.has_shifted { &w.shifted } else { &w.s };
        let aj = 2f64.powi(-((j % TRIALS) as i32));
        let (grp, on, z) = (&w.grp, &w.on, &w.z);
        let at = |i: usize| {
            let k = grp[i];
            let ai = if w.done[k] { w.alpha[k] } else { aj };
            match on[k] {
                true => mid(of.l[i], z[i] + ai * step[i], of.h[i]),
                false => z[i],
            }
        };
        refill(&mut w.zt, (0..z.len()).map(at));
        refill(&mut w.asked, w.done.iter().map(|&x| !x));
        self.at = At::Ladder(j);
        Ok(self.evaluate_trial(of, ev, j < TRIALS))
    }

    /// The step of the groups no trial decided, with the deferred shift, for
    /// a second ladder; whether there is one.
    fn shift_step(&mut self, of: &NewtonSolve<'_>) -> Result<bool, Error> {
        let (m, bl) = (of.m, of.bl);
        let w = &mut **self.work;
        let mut retry = false;
        for (k, &shift) in w.fallback.iter().enumerate() {
            let blk = &bl.blocks[k];
            let group = if m.per_block { k } else { 0 };
            if shift != 0.0 && w.sigma[blk[0]] == 0.0 && !w.done[group] {
                for &q in blk {
                    w.sigma[q] = shift;
                }
                retry = true;
            }
        }
        if !retry {
            return Ok(false);
        }
        let a = match self.blockwise && self.chord {
            true => BlockJacobian::Chord(&w.kept_blocks[..self.ng]),
            false => BlockJacobian::Entries(&self.matrix),
        };
        self.has_shifted = linsolve_into(
            a,
            &mut w.sigma,
            &w.fixed,
            &w.b,
            bl,
            m.block && m.shift.is_some(),
            &[],
            &[],
            self.blockwise.then_some(&w.on[..]),
            &mut w.linear,
            &mut w.shifted,
        )? && w.shifted.iter().all(|x| x.is_finite());
        if self.has_shifted {
            of.prepare(&mut w.shifted, (&w.grp, &w.on), &w.fixed, &w.b);
            for (i, x) in w.shifted.iter_mut().enumerate() {
                if w.done[w.grp[i]] {
                    *x = w.s[i];
                }
            }
        }
        Ok(self.has_shifted)
    }

    /// The residual at the trial `zt`, of the groups `asked`. `original` for
    /// one of the first ladder.
    fn evaluate_trial(
        &mut self,
        of: &NewtonSolve<'_>,
        ev: &mut Evals,
        original: bool,
    ) -> Option<NewtonNext> {
        // Only independent blocks can keep their residuals from different
        // trials. Keep the original ladder's residual until a later trial is
        // accepted: save the original minimum only when a later trial would
        // replace it in the whole-domain cache.
        if !self.blockwise
            && !original
            && self.minimum_eval.is_none()
            && ev.at(&self.work.zt).is_none()
        {
            self.minimum_eval = ev.last.take();
        }
        self.select(of, |w, b| w.asked[b]);
        self.evaluate_residual(ev)
    }

    /// The trial's residual is known: the groups whose merit it decreases
    /// take its length.
    fn judge(
        &mut self,
        of: &NewtonSolve<'_>,
        original: bool,
        length: impl Fn(&[Vec<f64>], usize) -> f64,
    ) {
        let d = of.d;
        let w = &mut **self.work;
        let [seen_z, seen_raw, seen_g] = &mut w.seen;
        let (grp, zt, raw, gt) = (&w.grp, &w.zt, &w.raw, &mut w.gt);
        let mut remember = |i: usize, scaled: f64| {
            seen_z[i] = zt[i];
            seen_raw[i] = raw[i];
            seen_g[i] = scaled;
        };
        if self.blockwise {
            gt.clone_from(&w.g);
            for i in 0..zt.len() {
                if w.asked[grp[i]] {
                    gt[i] = raw[i] * d[i];
                    if original {
                        remember(i, gt[i]);
                    }
                }
            }
        } else {
            refill(gt, raw.iter().zip(d).map(|(a, b)| a * b));
        }
        refill(&mut w.rt, reformed(zt, |i| gt[i], of.l, of.h));
        merit(grp, self.ng, &w.rt, &mut w.pt);
        for k in (0..self.ng).filter(|&k| w.asked[k]) {
            let a = length(&w.breaks, k);
            if w.pt[k] <= (1.0 - 1e-4 * a) * w.phi[k] {
                w.alpha[k] = a;
                w.done[k] = true;
                if self.blockwise && !original {
                    for &i in &of.bl.blocks[k] {
                        remember(i, gt[i]);
                    }
                }
            }
        }
    }

    fn tried(
        &mut self,
        of: &NewtonSolve<'_>,
        ev: &mut Evals,
        j: usize,
    ) -> Result<Option<NewtonNext>, Error> {
        let aj = 2f64.powi(-((j % TRIALS) as i32));
        self.judge(of, j < TRIALS, |_, _| aj);
        if self.work.done.iter().all(|&x| x) {
            return Ok(self.climbed(of, ev));
        }
        self.climb(of, ev, j + 1)
    }

    /// The ladder is over.
    fn climbed(&mut self, of: &NewtonSolve<'_>, ev: &mut Evals) -> Option<NewtonNext> {
        let (l, h) = (of.l, of.h);
        let w = &mut **self.work;
        let nz = w.z.len();
        if self.has_shifted {
            for i in 0..nz {
                if w.done[w.grp[i]] {
                    w.s[i] = w.shifted[i];
                }
            }
        }
        if !w.done.contains(&false) {
            return self.choose(of, ev);
        }
        // D271: a group the ladder left undecided tries the breakpoints of
        // its projected path Π(z + α s): the lengths α in (2^-10, 1) at which
        // a free unknown reaches its bound along s, nearest first, at most
        // TRIALS of them, each by the ladder's test. The path's merit has a
        // kink at each and can fall there although its slope at 0 is flat (a
        // valley whose root is on a face). A group the ladder decided takes
        // no trial, so its iterates are unchanged.
        if w.breaks.len() < self.ng {
            w.breaks.resize_with(self.ng, Vec::new);
        }
        w.breaks.iter_mut().for_each(Vec::clear);
        for i in 0..nz {
            let s = w.s[i];
            if w.done[w.grp[i]] || w.fixed[i] || s == 0.0 {
                continue;
            }
            let to = if s > 0.0 { h[i] } else { l[i] };
            let t = (to - w.z[i]) / s;
            if t > SMALLEST && t < 1.0 {
                keep_breakpoint(&mut w.breaks[w.grp[i]], t, TRIALS);
            }
        }
        self.break_at(of, ev, 0)
    }

    /// The trial at each undecided group's breakpoint `j`, or the lengths
    /// chosen without it.
    fn break_at(&mut self, of: &NewtonSolve<'_>, ev: &mut Evals, j: usize) -> Option<NewtonNext> {
        let w = &mut **self.work;
        let (done, breaks) = (&w.done, &w.breaks);
        refill(
            &mut w.asked,
            (0..self.ng).map(|k| !done[k] && j < breaks[k].len()),
        );
        if j == TRIALS || !w.asked.contains(&true) {
            for (alpha, &done) in w.alpha.iter_mut().zip(&w.done) {
                if !done {
                    *alpha = SMALLEST;
                }
            }
            return self.choose(of, ev);
        }
        let (grp, on, z) = (&w.grp, &w.on, &w.z);
        let at = |i: usize| {
            let k = grp[i];
            let ai = if done[k] {
                w.alpha[k]
            } else if w.asked[k] {
                breaks[k][j]
            } else {
                0.0
            };
            match on[k] {
                true => mid(of.l[i], z[i] + ai * w.s[i], of.h[i]),
                false => z[i],
            }
        };
        refill(&mut w.zt, (0..z.len()).map(at));
        self.at = At::Breakpoint(j);
        self.evaluate_trial(of, ev, false)
    }

    fn tried_breakpoint(
        &mut self,
        of: &NewtonSolve<'_>,
        ev: &mut Evals,
        j: usize,
    ) -> Option<NewtonNext> {
        self.judge(of, false, |breaks, k| breaks[k][j]);
        self.break_at(of, ev, j + 1)
    }

    /// Takes the step with the lengths `alpha`: up to its residual.
    fn choose(&mut self, of: &NewtonSolve<'_>, ev: &mut Evals) -> Option<NewtonNext> {
        let w = &mut **self.work;
        let (grp, on, z) = (&w.grp, &w.on, &w.z);
        let at = |i: usize| match on[grp[i]] {
            true => mid(of.l[i], z[i] + w.alpha[grp[i]] * w.s[i], of.h[i]),
            false => z[i],
        };
        refill(&mut w.next[0], (0..z.len()).map(at));
        std::mem::swap(&mut w.z, &mut w.next[0]);
        if let Some(mut saved) = self.minimum_eval.take() {
            if same_bits(&saved.z, &w.z) && ev.at(&w.z).is_none() {
                ev.forget();
                ev.last = Some(saved);
            } else {
                saved.vals = None;
                ev.former = Some(saved);
            }
        }
        self.at = At::Chosen;
        if !self.blockwise {
            // D245: at the last trial's iterate, that trial's G.
            self.partial = false;
            return self.evaluate_residual(ev);
        }
        // D256: reuse each block's retained G when the trial was at the new
        // iterate (D245). Evaluate the others together.
        let (z, seen) = (&w.z, &w.seen[0]);
        let at_trial = |b: usize| {
            let same = |&i: &usize| seen[i].to_bits() == z[i].to_bits();
            w.on[b] && of.bl.blocks[b].iter().all(same)
        };
        refill(&mut w.taken, (0..self.ng).map(at_trial));
        let left = |b: usize| w.on[b] && !w.taken[b];
        refill(&mut w.asked, (0..self.ng).map(left));
        if !w.asked.contains(&true) {
            return None;
        }
        self.select(of, |w, b| w.asked[b]);
        self.evaluate_residual(ev)
    }

    /// The residual at the iterate the line search chose is known.
    fn chosen(&mut self, of: &NewtonSolve<'_>, ev: &mut Evals) -> Option<NewtonNext> {
        let (d, ng) = (of.d, self.ng);
        let w = &mut **self.work;
        let grp = &w.grp;
        if self.blockwise {
            grouped_max(grp, ng, w.rr.iter().copied(), &mut w.before);
            for i in 0..w.z.len() {
                let b = grp[i];
                if w.taken[b] {
                    w.graw[i] = w.seen[1][i];
                    w.g[i] = w.seen[2][i];
                } else if w.asked[b] {
                    w.graw[i] = w.raw[i];
                    w.g[i] = w.raw[i] * d[i];
                }
            }
        } else {
            refill(&mut w.g, w.raw.iter().zip(d).map(|(a, b)| a * b));
        }
        refill(&mut w.rr, reformed(&w.z, |i| w.g[i], of.l, of.h));
        let n_prev = std::mem::replace(&mut self.n, ninf(&w.rr));
        if !self.n.is_finite() {
            return Some(NewtonNext::Done(false, self.k));
        }
        // Changing the held rows changes the free-row submatrix, which can
        // be singular with the cached Jacobian.
        let moved = |i: usize| w.fixed[i] != of.at_bound(i, &w.z, &w.g);
        if self.blockwise {
            // D256: each block's own step length, contraction and held rows.
            grouped_max(grp, ng, w.rr.iter().copied(), &mut w.norms);
            refill(&mut w.taken, (0..ng).map(|_| false));
            for i in (0..w.z.len()).filter(|&i| moved(i)) {
                w.taken[grp[i]] = true;
            }
            for b in 0..ng {
                let slow = w.norms[b] > CHORD_RATE * w.before[b];
                w.fresh_b[b] = self.chord && w.on[b] && (w.alpha[b] != 1.0 || slow || w.taken[b]);
            }
        } else {
            let contracted = self.n <= CHORD_RATE * n_prev;
            self.fresh = self.chord
                && (w.alpha.iter().any(|&x| x != 1.0) || !contracted || (0..w.z.len()).any(moved));
        }
        self.tested(of, ev)
    }

    /// The iterate is new and its residual known: the convergence test, then
    /// the next iteration.
    fn tested(&mut self, of: &NewtonSolve<'_>, ev: &mut Evals) -> Option<NewtonNext> {
        let m = of.m;
        let w = &mut **self.work;
        if self.blockwise {
            // D256: each block's own test; the attempt converges when every
            // block has.
            let residual = of.unscaled(&w.z, &w.g);
            grouped_max(&w.grp, self.ng, residual, &mut w.norms);
            for (b, (o, &cb)) in w.on.iter_mut().zip(&w.norms).enumerate() {
                if *o && cb <= m.tol {
                    *o = false;
                    if self.chord {
                        w.kept_blocks[b].clear();
                    }
                }
            }
            if w.on.iter().all(|&x| !x) {
                // §15.10: G at the solution is each block's last evaluation.
                ev.keep(&w.z, Some(&w.graw), None);
                return Some(NewtonNext::Done(true, self.k));
            }
        } else if m.rel_change.is_some() {
            self.at = At::Observed;
            return Some(NewtonNext::Evaluate(Evaluation::Observed));
        } else if largest(of.unscaled(&w.z, &w.g)) <= m.tol {
            return Some(NewtonNext::Done(true, self.k));
        }
        self.iterate(of)
    }

    /// Takes the attempt of the solve `r` from `next` to its end, each
    /// evaluation made for it alone.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_to_end<T: Scalar>(
        &mut self,
        r: &SolveResidual<'_, T>,
        of: &NewtonSolve<'_>,
        fz: Option<&dyn FrozenEval>,
        frelax: &[(usize, f64)],
        p: &[f64],
        ev: &mut Evals,
        held: HeldChord<'_>,
        next: &mut NewtonNext,
    ) -> AttemptEnd {
        let end = loop {
            let evaluation = match *next {
                NewtonNext::Evaluate(evaluation) => evaluation,
                NewtonNext::Done(ok, k) => break Ok((self.solution(ev), ok, k)),
            };
            let made = self.evaluate(r, of, fz, frelax, p, ev, evaluation);
            match made.and_then(|()| self.go_on(of, ev)) {
                Ok(then) => *next = then,
                Err(e) => break Err(e),
            }
        };
        self.hand_on_formed(held);
        end
    }

    /// The evaluation it stopped at, made for the solve `r` alone.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate<T: Scalar>(
        &mut self,
        r: &SolveResidual<'_, T>,
        of: &NewtonSolve<'_>,
        fz: Option<&dyn FrozenEval>,
        frelax: &[(usize, f64)],
        p: &[f64],
        ev: &mut Evals,
        evaluation: Evaluation,
    ) -> Result<(), Error> {
        let fail = |e: String| Error::Run(format!("solve: the frozen documents: {e}"));
        let _cells = self.partial.then(|| {
            let at = of.bl.block_cells.expect("blocks at cells");
            let w = &mut **self.work;
            let blocks = (0..self.ng).filter(|&b| w.selected[b]);
            let flat = w.cells.of(blocks.flat_map(|b| at.cells[b].iter().copied()));
            crate::planned::CellScope::enter(Arc::clone(&at.sets), flat)
        });
        match evaluation {
            Evaluation::Residual => {
                let (z, raw) = self.residual();
                r.g_into(z, p, raw);
            }
            Evaluation::Jacobian => {
                self.matrix = r.gz_with_entries(&self.work.z, p, of.entries);
            }
            Evaluation::Observed => {
                let observed = observed_of(r, of.m, fz, p, ev, &self.work.z);
                self.observed = observed.map_err(fail)?;
            }
            Evaluation::Picard => {
                let f = fz.expect("a picard solve's frozen observeds");
                let z = &self.work.z;
                let held = ev.held.clone();
                let a = picard_matrix(r, of, f, frelax, p, held.as_deref(), z, &mut self.picard);
                self.matrix = a.map_err(fail)?;
            }
        }
        Ok(())
    }
}

/// The frozen observed whose relative change the method tests, at `z`; empty
/// where it tests none. In a group, the group's elements.
fn observed_of<T: Scalar>(
    r: &SolveResidual<'_, T>,
    m: &SolveMethod,
    fz: Option<&dyn FrozenEval>,
    p: &[f64],
    ev: &mut Evals,
    z: &[f64],
) -> Result<Vec<f64>, String> {
    let (Some(f), Some(i)) = (fz, m.rel_change) else {
        return Ok(vec![]);
    };
    let mut values = ev.vals(r, f, z, p)?[i].clone();
    if ev.held.is_none() {
        if let Some(active) = f.convergence_elements(i) {
            // Keep the array indexing used by the l1_by norm.
            for (x, in_group) in values.iter_mut().zip(active) {
                if !in_group {
                    *x = 0.0;
                }
            }
        }
    }
    Ok(values)
}

/// The matrix of a `picard` iteration at `z`. With relaxed frozen observeds
/// (`underrelax_frozen`, D139), the step solves the frozen system at
/// Ō_k = ω O(z_k) + (1 − ω) Ō_{k−1} (Ō_1 = O(z_1)): its Jacobian at Ō_k, and
/// the residual at Ō_k, G + (J(Ō_k) − J(O)) z, which is exact when the
/// residual is affine in the unknowns with the frozen observeds held, as a
/// picard iteration presumes.
#[allow(clippy::too_many_arguments)]
fn picard_matrix<T: Scalar>(
    r: &SolveResidual<'_, T>,
    of: &NewtonSolve<'_>,
    f: &dyn FrozenEval,
    frelax: &[(usize, f64)],
    p: &[f64],
    held: Option<&HeldElements>,
    z: &[f64],
    state: &mut PicardState,
) -> Result<FormedEntries, String> {
    let count = |n| crate::profile::solve_count(crate::profile::Counter::Jacobians, n);
    let evaluate = |at: FrozenJacobian<'_>| {
        let mut a = FormedEntries::empty(of.entries);
        f.jacobian_into(at, p, r.t, &mut a.of)?;
        Ok::<_, String>(a)
    };
    let mut form = |values: &[Vec<f64>], jac: &JacobianAt| -> Result<FormedEntries, String> {
        if frelax.is_empty() {
            count(1);
            return jac(values);
        }
        let mut ob = values.to_vec();
        if let Some(prev) = &state.relaxed {
            for &(i, w) in frelax {
                for (e, (a, b)) in values[i].iter().zip(&prev[i]).enumerate() {
                    ob[i][e] = w * a + (1.0 - w) * b;
                }
            }
        }
        let jo = jac(values)?;
        let jb = jac(&ob)?;
        count(2);
        let mut sh = vec![0.0; z.len()];
        for &((row, col), v) in jb.iter() {
            sh[row] += v * z[col];
        }
        for &((row, col), v) in jo.iter() {
            sh[row] -= v * z[col];
        }
        *state = PicardState {
            shift: Some(sh),
            relaxed: Some(ob),
        };
        Ok(jb)
    };
    if let Some(held) = held.filter(|_| f.jacobian_at_cells()) {
        return r.read_state(z, |x| {
            let values = Values::filled(of.entries.map(|e| &e.values), |v| {
                let (vals, g) = (&mut v.observeds, &mut v.g);
                (f.values_held_into(held, x, None, p, r.t, vals, g)).map(drop)
            })?;
            form(&values, &|o| evaluate(FrozenJacobian::Held(x, held, o)))
        });
    }
    let x = r.state_f64(z);
    if frelax.is_empty() {
        count(1);
        return evaluate(FrozenJacobian::Full(&x, None));
    }
    form(&f.values(&x, p, r.t)?, &|o| {
        evaluate(FrozenJacobian::Full(&x, Some(o)))
    })
}

/// A solve's evaluations as lanes, per block
/// ([`SolveResidual::block_columns`]).
#[derive(Default)]
pub(super) struct BlockColumns {
    pub(super) blocks: Vec<Arc<crate::planned::SolveColumns>>,
    /// The residual's requests and its Jacobian's.
    pub(super) requests: [Vec<crate::lanes::Request>; 2],
}

impl Refilled for BlockColumns {
    fn let_go(&mut self) {
        self.blocks.clear();
        self.requests.iter_mut().for_each(Vec::clear);
    }
}

/// The first attempt of a lane's solve ([`NewtonRun`]), stopped at an
/// evaluation that it shares with other lanes'. It borrows only the schedule:
/// what it takes from the solve that began it is its own.
pub(crate) struct NewtonJob<'s> {
    run: NewtonRun,
    next: NewtonNext,
    evals: Lent<Evals>,
    bounds: Lent<BoxScale>,
    bl: Blocks<'s>,
    entries: &'s SolveEntries,
    m: &'s SolveMethod,
    frozen: bool,
    held: HeldChord<'s>,
    /// The solve node, whose counters its iterations add to.
    id: &'s str,
    columns: Lent<BlockColumns>,
    /// The attempt could not go on.
    error: Option<Error>,
    failed: bool,
    broken: Option<String>,
}

// A box would be an allocation in every solve.
#[allow(clippy::large_enum_variant)]
pub(super) enum NewtonBegun<'s> {
    Paused(NewtonJob<'s>),
    /// It ended, or its evaluations cannot be lanes and it ran to its end:
    /// what it was begun with, and how it ended.
    Ended(Lent<Evals>, Lent<BoxScale>, Blocks<'s>, AttemptEnd),
}

/// Whether the method's first attempt is one [`newton_lanes`] can take: every
/// evaluation is the residual's or its Jacobian's.
pub(crate) fn iterates_in_lanes(m: &SolveMethod) -> bool {
    matches!(m.kind, MethodKind::Newton | MethodKind::Ptc) && m.rel_change.is_none()
}

/// The blocks of a solve that [`newton_lanes`] takes, a lane each.
pub(crate) fn blocks_in_lanes(info: &AlgebraicInfo, m: &SolveMethod) -> usize {
    let blocks = info.blocks.as_ref().filter(|_| m.block);
    blocks.map_or(1, Vec::len)
}

impl<'s> NewtonJob<'s> {
    /// Begins the attempt: to its first evaluation where its evaluations can
    /// be lanes, else to its end. They can where each is at the solve's cell
    /// or at cells of its blocks, which then read nothing of each other.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn begin<T: Scalar>(
        r: &SolveResidual<'_, T>,
        entries: Option<&'s SolveEntries>,
        fz: Option<&dyn FrozenEval>,
        bl: Blocks<'s>,
        z0: &[f64],
        p: &[f64],
        m: &'s SolveMethod,
        bounds: Lent<BoxScale>,
        mut evals: Lent<Evals>,
        held: HeldChord<'s>,
        id: &'s str,
    ) -> NewtonBegun<'s> {
        crate::profile::solve_count(crate::profile::Counter::Attempts, 1);
        let alone = bl.blocks.len() == 1;
        let serves = alone || m.converges_per_block() && bl.independent && bl.block_cells.is_some();
        let of = NewtonSolve::of(entries, &bl, m, &bounds, fz.is_some(), r.team.is_some());
        let (mut run, mut next) = match NewtonRun::begin(&of, z0, &mut evals, held) {
            Ok(begun) => begun,
            Err(e) => return NewtonBegun::Ended(evals, bounds, bl, Err(e)),
        };
        let columns = match (entries.filter(|_| serves), next) {
            (Some(entries), NewtonNext::Evaluate(_)) => {
                let cells = bl.block_cells.filter(|_| !alone);
                let columns = r.block_columns(entries, run.point(), p, cells);
                columns.map(|c| (entries, c))
            }
            _ => None,
        };
        if let Some((entries, columns)) = columns {
            let frozen = fz.is_some();
            return NewtonBegun::Paused(NewtonJob {
                run,
                next,
                evals,
                bounds,
                bl,
                entries,
                m,
                frozen,
                held,
                id,
                columns,
                error: None,
                failed: false,
                broken: None,
            });
        }
        let end = run.run_to_end(r, &of, fz, &[], p, &mut evals, held, &mut next);
        NewtonBegun::Ended(evals, bounds, bl, end)
    }

    pub(crate) fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    /// Its evaluations, bounds and end, in its lane's scopes again; `None`
    /// when an evaluation failed.
    pub(super) fn made(mut self) -> Option<(Lent<Evals>, Lent<BoxScale>, AttemptEnd)> {
        if self.failed {
            return None;
        }
        self.run.hand_on_formed(self.held);
        let end = match (self.error.take(), self.next) {
            (Some(e), _) => Err(e),
            (None, NewtonNext::Done(ok, k)) => Ok((self.run.solution(&mut self.evals), ok, k)),
            _ => return None,
        };
        Some((self.evals, self.bounds, end))
    }
}

impl LaneRun for NewtonJob<'_> {
    const DOCUMENTS: usize = 2;
    const WHAT: &'static str = "an iteration of a solve";

    fn requests(&mut self, doc: usize) -> Option<LaneRequests> {
        Some(LaneRequests {
            lanes: Arc::clone(&self.columns.blocks[0].docs[doc].lanes),
            requests: std::mem::take(&mut self.columns.requests[doc]),
        })
    }

    fn returned(&mut self, doc: usize, requests: Vec<crate::lanes::Request>) {
        self.columns.requests[doc] = requests;
    }

    fn waits_for(&self) -> Option<usize> {
        if self.failed || self.error.is_some() {
            return None;
        }
        match self.next {
            NewtonNext::Evaluate(Evaluation::Residual) => Some(0),
            NewtonNext::Evaluate(Evaluation::Jacobian) => Some(1),
            _ => None,
        }
    }

    fn post(&mut self, requests: &mut [crate::lanes::Request], cell: &mut dyn FnMut(usize)) {
        let doc = self.waits_for().expect("a run that waits");
        let (z, raw) = self.run.residual();
        if doc == 0 {
            refill(raw, z.iter().map(|_| 0.0));
        }
        for (b, columns) in self.columns.blocks.iter().enumerate() {
            // An evaluation at some cells is at the blocks still iterating.
            if self.run.selected().is_some_and(|on| !on[b]) {
                continue;
            }
            for &(at, i) in &columns.docs[doc].unknowns {
                requests[b].set(at, self.run.point()[i]);
            }
            cell(b);
        }
        if doc == 1 {
            self.run.matrix.of.terms.clear();
        }
    }

    fn take(&mut self, b: usize, (du, stride, lane): crate::lanes::LaneColumn<'_>) {
        let value = |o: usize| du[o * stride + lane];
        let columns = &self.columns.blocks[b];
        // As the residual operator accumulates its rows and `add_entries` the
        // Jacobian's.
        if self.next == NewtonNext::Evaluate(Evaluation::Residual) {
            let (_, raw) = self.run.residual();
            for &(i, o) in &columns.rows {
                raw[i] += value(o);
            }
        } else {
            let terms = columns.entries.iter().map(|&(o, r, c)| ((r, c), value(o)));
            self.run.matrix.of.terms.extend(terms);
        }
    }

    fn go_on(&mut self) {
        if self.next == NewtonNext::Evaluate(Evaluation::Jacobian) {
            self.run.matrix.of.sum();
        }
        let _profiled = crate::profile::solve(self.id);
        let (entries, frozen) = (Some(self.entries), self.frozen);
        let of = NewtonSolve::of(entries, &self.bl, self.m, &self.bounds, frozen, false);
        match self.run.go_on(&of, &mut self.evals) {
            Ok(next) => self.next = next,
            Err(e) => self.error = Some(e),
        }
    }

    fn fail(&mut self, shared: Option<String>) {
        self.failed = true;
        self.broken = shared.or(self.broken.take());
    }
}

/// Takes the first attempts of several lanes' solves to their ends, in shared
/// calls ([`run_lanes`]): each iterates by itself, by the code of a solve made
/// alone. `batch`: the blocks of all the lanes of the batch ([`run_lanes`]).
pub(crate) fn newton_lanes(runs: &mut [&mut NewtonJob<'_>], batch: Option<usize>) {
    NEWTON_LANES.fetch_add(runs.len(), std::sync::atomic::Ordering::Relaxed);
    run_lanes(runs, batch);
}

/// The solves whose first attempts were taken together with others, over the
/// process: how the tests see that they share calls.
pub static NEWTON_LANES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
