//! The direct driver of a grouped subcycle under `tolerance`
//! (spec/partitioning.md §3.5): every group runs its own trials
//! ([`TrialLane`]), at its own time, size and phase, and all of them go
//! through one cycle of positions together.
//!
//! A lane is one run of a group's child over one interval: a trial's whole
//! substep or one of its halves, a quarter, or a half of a location iterate.
//! Whatever its run is, a lane passes the same positions in the same order,
//! the nodes after the leading ones, the leading nodes at the run's end,
//! the switching values and the limits, and then begins its next run at the
//! next cycle. A lane that needs nothing at a position is masked there. At
//! a position the documents of all lanes are evaluated in shared calls
//! ([`PlannedFrozen::evaluate_wide`]), a leaf runs stage by stage for all
//! lanes ([`earthsci_integrator_solvers::ros_lanes`]), and any other node is
//! each lane's own.
//!
//! The groups may be of several columns of a chunk, which start, run and end
//! apart like the groups of one. The lanes of a column work in one model
//! state, each on its group's elements (spec/methods.md §18.5). A lane keeps its trials' scopes, persistent
//! state, parameters and records, and the groups are merged in group order
//! (D208), column by column, so the result is the one of the groups run one after another,
//! bit for bit. A call holds the lanes at the position and a group that is
//! done gives its place to the next (`compact`), or it has the batch's
//! width whichever lanes are there: the second is the meaning, the first
//! leaves work out.

use super::*;
use crate::leaf::lanes::{HostLanes, LaneLeaf, LaneNext};
use crate::planned::wide::{WidePoint, WideResults, WideScope};
use crate::planned::{CellScope, PlannedFrozen, PlannedMap};
use crate::trials::Phase;
use lockstep::LaneDone;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use trials::{At, TrialLane};

/// What a lane's trials keep on the thread, while another lane runs.
#[derive(Default)]
struct Parked {
    holds: Option<crate::forcing::TrialHolds>,
    jacobians: Option<Box<dyn std::any::Any>>,
    chords: Option<crate::kept_chord::Invocation>,
}

impl Parked {
    fn swap(&mut self) {
        crate::forcing::swap_trial_holds(&mut self.holds);
        crate::leaf::swap_trial_jacobians(&mut self.jacobians);
        crate::kept_chord::swap(&mut self.chords);
    }
}

/// A lane's code runs while this lives: its trials' scopes are the
/// thread's, and evaluations are at its cells.
struct Active<'h> {
    parked: &'h RefCell<Parked>,
    _cells: CellScope,
}

impl<'h> Active<'h> {
    fn enter(parked: &'h RefCell<Parked>, sets: &Arc<[String]>, gr: &GroupRun) -> Self {
        parked.borrow_mut().swap();
        Active {
            parked,
            _cells: CellScope::enter(sets.clone(), gr.cells.clone()),
        }
    }
}

impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.parked.borrow_mut().swap();
    }
}

/// The lane of a place: a group of a column in its trials.
struct Lane<'t, 'p: 't, T: Scalar> {
    c: usize,
    g: usize,
    trials: TrialLane<'t, 'p, T>,
    ex: Exec<'p, 'p, T>,
    /// A run is open, and whether its error leaves the trial's start.
    open: bool,
    begun: bool,
    /// Runs of its nodes, the lane's share of the batch's cost (D216).
    runs: u64,
}

impl<'t, 'p: 't, T: Scalar> Lane<'t, 'p, T> {
    /// Takes the lane through what needs no evaluation shared with others,
    /// to the next position it waits at; `true` when its trials are over.
    fn advance(&mut self, u: &mut [T]) -> Result<bool, Error> {
        let (ex, trials) = (&mut self.ex, &mut self.trials);
        loop {
            if self.open {
                match trials.at {
                    At::Close => {
                        ex.trial_close(trials, u)?;
                        self.open = false;
                    }
                    At::Pair => {
                        ex.trial_step(trials, u)?;
                        continue;
                    }
                    _ => return Ok(false),
                }
            }
            if trials.d.phase == Phase::Done {
                return Ok(true);
            }
            self.begun = trials.d.phase != Phase::Start;
            self.open = true;
            ex.trial_open(trials, u)?;
        }
    }
}

impl<T: Scalar> Exec<'_, '_, T> {
    /// Whether a grouped subcycle's groups can run as lanes of trials: under
    /// `tolerance`, every group's child a sequence, with no increments, of
    /// maps, solves and leaves of fixed steps
    /// ([`LeafSpec::trial_lane_refusal`]) after its leading maps and solves;
    /// no values handed between nodes; and the run neither records an
    /// adjoint nor samples.
    pub(super) fn lockstep_trials(
        &self,
        groups: &[GroupRun],
        after: usize,
        tolerance: Option<&GroupTolerance>,
    ) -> bool {
        tolerance.is_some()
            && self.adj.is_none()
            && self.sample.is_none()
            && self.replay.is_none()
            && self.sched.handed.runs.is_empty()
            && groups.iter().all(|gr| {
                let SNode::Sequence {
                    children,
                    increments: None,
                    ..
                } = &gr.child
                else {
                    return false;
                };
                gr.writes.is_some()
                    && children.iter().enumerate().all(|(i, c)| match c {
                        SNode::Map { .. } | SNode::Solve { .. } => true,
                        SNode::Leaf { idx, .. } => {
                            i >= after && self.sched.leaves[*idx].trial_lane_refusal().is_none()
                        }
                        _ => false,
                    })
            })
    }
}

/// What the lanes of a column share: a [`lockstep::BatchColumn`], whose model
/// state each writes in turn.
struct Column<'m, T: Scalar> {
    seed: &'m ExecSeed<'m, T>,
    u0: &'m [T],
    model: RefCell<&'m mut [T]>,
    first_failed: &'m AtomicUsize,
}

/// The places of a batch and what their lanes share.
struct Places<'t, 'p: 't, 'm, T: Scalar> {
    sched: &'m Schedule<T>,
    columns: &'m [Column<'m, T>],
    groups: &'t [GroupRun],
    sets: &'t Arc<[String]>,
    spec: Option<&'t LimitSpec>,
    compact: bool,
    lanes: Vec<Option<Lane<'t, 'p, T>>>,
    parked: Vec<RefCell<Parked>>,
    done: Vec<LaneDone<T>>,
}

impl<'t, 'p: 't, 'm, T: Scalar> Places<'t, 'p, 'm, T> {
    fn lane(&self, place: usize) -> &Lane<'t, 'p, T> {
        self.lanes[place].as_ref().expect("a lane at the position")
    }

    fn running(&self) -> bool {
        self.lanes.iter().any(|l| l.is_some())
    }

    /// The places whose lanes stand at `at`.
    fn at(&self, at: At) -> Vec<usize> {
        let here = |p: &usize| self.lanes[*p].as_ref().is_some_and(|l| l.trials.at == at);
        (0..self.lanes.len()).filter(here).collect()
    }

    /// Runs `f` for the lane of `place`, within its scopes, on the results
    /// `from` of its point `k`.
    fn visit<R>(
        &mut self,
        place: usize,
        (from, k): (&Rc<Vec<WideResults>>, usize),
        f: impl FnOnce(&mut Lane<'t, 'p, T>, &mut [T]) -> Result<R, Error>,
    ) -> (Result<R, Error>, Option<Error>) {
        let columns = self.columns;
        let lane = self.lanes[place].as_mut().expect("a lane at the position");
        let _active = Active::enter(&self.parked[place], self.sets, &self.groups[lane.g]);
        let r = {
            let _wide = WideScope::enter(from, k);
            f(lane, &mut columns[lane.c].model.borrow_mut())
        };
        let fault = lockstep::shared_fault(from, k, r.is_ok());
        (r, fault)
    }

    /// The lane of `place` goes to its next position. A lane that ends, or
    /// whose run `r` was an error, leaves its place.
    fn go_on(&mut self, place: usize, r: Result<(), Error>) {
        let on = r.and_then(|()| {
            let (r, _) = self.visit(place, (&Rc::default(), 0), Lane::advance);
            r
        });
        match on {
            Ok(false) => {}
            Ok(true) => self.ended(place, Ok(())),
            Err(e) => self.ended(place, Err(e)),
        }
    }

    /// The group of `place` is done, with `r`: its result. Its elements of
    /// the model state are the invocation's start's again.
    fn ended(&mut self, place: usize, r: Result<(), Error>) {
        let lane = self.lanes[place].take().expect("a lane that ends");
        let _active = Active::enter(&self.parked[place], self.sets, &self.groups[lane.g]);
        let Lane {
            c,
            g,
            trials,
            ex,
            begun,
            runs,
            ..
        } = lane;
        let column = &self.columns[c];
        let m: &mut [T] = &mut column.model.borrow_mut();
        if r.is_err() {
            column.first_failed.fetch_min(g, Ordering::Relaxed);
            if begun {
                // A trial's error leaves the trial's start.
                trials.to_start(m);
            }
        }
        let n = r.map(|()| trials.progress.substeps);
        // Its scopes end while they are the thread's.
        drop(trials);
        let persist = (ex.persist.iter_mut())
            .map(|p| std::mem::replace(p, LeafPersist::new(None)))
            .collect();
        let writes = self.groups[g].writes.as_deref();
        let values = (writes.expect("checked by the caller").iter())
            .map(|&j| std::mem::replace(&mut m[j], column.u0[j]))
            .collect();
        self.done
            .push((c, g, ex.group_done(n, values, persist), runs.max(1)));
    }

    /// The documents that the lanes `places` evaluate at `at`, a position
    /// other than a leaf's, evaluated for all of them.
    fn evaluate(&self, at: At, places: &[usize]) -> Rc<Vec<WideResults>> {
        let first = &self.lane(places[0]).trials;
        let mut maps = false;
        let docs: Vec<&PlannedFrozen> = match at {
            At::Rest(i) | At::Lead(i) => match &first.set.nodes().0[i] {
                SNode::Map { idx, .. } => {
                    maps = true;
                    let map = &self.sched.maps[*idx];
                    (map.binds.is_empty() && map.only.is_some())
                        .then(|| PlannedMap::of(map.op.as_ref())?.wide())
                        .flatten()
                        .into_iter()
                        .collect()
                }
                // A solve's first evaluation: its frozen documents at the
                // state it starts from.
                SNode::Solve { idx, .. } => {
                    let solve = &self.sched.solves[*idx];
                    (solve.info.frozen.as_ref())
                        .filter(|_| !solve.warm_initial)
                        .and_then(|f| PlannedFrozen::of(f.0.as_ref()))
                        .into_iter()
                        .collect()
                }
                SNode::Leaf { .. } => unreachable!("a leaf's position"),
                _ => Vec::new(),
            },
            At::Regime => first.regime_doc().into_iter().collect(),
            At::Limits => (self.spec.iter().flat_map(|s| &s.entries))
                .filter_map(|e| match e {
                    LimitEntry::Observed(_, f) => PlannedFrozen::of(f.as_ref()),
                    LimitEntry::Max(_) => None,
                })
                .collect(),
            At::Pair | At::Close => Vec::new(),
        };
        if docs.is_empty() {
            return Rc::default();
        }
        let store = crate::handed::Store::default();
        let models: Vec<_> = self.columns.iter().map(|c| c.model.borrow()).collect();
        let points: Vec<WidePoint<'_, T>> = (places.iter())
            .map(|&p| {
                let lane = self.lane(p);
                let t = lane.trials.time();
                let cell = match at {
                    At::Regime => lane.trials.regime_cells(),
                    _ => None,
                };
                WidePoint {
                    column: lane.c,
                    group: lane.g,
                    u: &models[lane.c][..],
                    cell: cell.unwrap_or(&self.groups[lane.g].cells),
                    p: &lane.ex.p,
                    t: if maps { t.max(lane.ex.min_map_time) } else { t },
                    store: &store,
                    invariants: None,
                    own: &[],
                    step: None,
                }
            })
            .collect();
        let batch = (!self.compact).then_some(self.lanes.len());
        let eval = |d: &PlannedFrozen| d.wide().evaluate(self.sets, &points, batch, None);
        Rc::new(docs.into_iter().filter_map(eval).collect())
    }

    /// The position `at` for the lanes that stand there.
    fn position(&mut self, at: At) {
        let places = self.at(at);
        let Some(&first) = places.first() else {
            return;
        };
        crate::profile::round(places.len());
        let leaf = match at {
            At::Rest(i) => match &self.lane(first).trials.set.nodes().0[i] {
                SNode::Leaf { .. } => Some(i),
                _ => None,
            },
            _ => None,
        };
        let from = match leaf {
            Some(_) => Rc::default(),
            None => self.evaluate(at, &places),
        };
        let mut ran = leaf.map(|i| self.leaf(i, &places).into_iter());
        let mut begun = match leaf {
            Some(_) => None,
            None => self.begin_solves(at, &places, &from),
        };
        for (k, &place) in places.iter().enumerate() {
            let ran = ran.as_mut().map(|r| r.next().expect("one per lane"));
            let begun = begun.as_mut().map(|b| b[k].take().expect("one per lane"));
            let none = Rc::default();
            let from = if begun.is_some() { &none } else { &from };
            let (r, fault) = self.visit(place, (from, k), |lane, u| {
                lane.runs += 1;
                let r = match (ran, begun) {
                    (Some(r), _) => r,
                    (_, Some((entry, fault))) => match (entry, fault) {
                        (_, Some(e)) => return Err(e),
                        (Ok(entry), _) => lane.ex.end_solve(&mut lane.trials, u, entry),
                        (Err(e), _) => Err(e),
                    },
                    (None, None) => lane.ex.trial_node(&mut lane.trials, u),
                };
                lane.ex.trial_moved(&mut lane.trials, u, r)
            });
            self.go_on(place, fault.map_or(r, Err));
        }
    }

    /// Where the lanes `places` stand at a solve whose iterations can share
    /// calls: begins each lane's, on its results of `from`, and takes their
    /// first attempts to the end together. Per lane, what the node's entry
    /// left, and the fault of a shared call.
    #[allow(clippy::type_complexity)]
    fn begin_solves(
        &mut self,
        at: At,
        places: &[usize],
        from: &Rc<Vec<WideResults>>,
    ) -> Option<Vec<Option<(Result<ChildEntry, Error>, Option<Error>)>>> {
        let (At::Rest(i) | At::Lead(i)) = at else {
            return None;
        };
        let set = &self.lane(places[0]).trials.set;
        let SNode::Solve { idx, .. } = &set.nodes().0[i] else {
            return None;
        };
        let solve = &self.sched.solves[*idx];
        let method = &solve.method;
        if set.whole || !crate::algebraic::iterates_in_lanes(method) {
            return None;
        }
        let begun = (places.iter().enumerate())
            .map(|(k, &place)| {
                Some(self.visit(place, (from, k), |lane, u| {
                    lane.ex.begin_solve(&mut lane.trials, u)
                }))
            })
            .collect();
        let blocks = crate::algebraic::blocks_in_lanes(&solve.info, method);
        let batch = (!self.compact).then_some(self.lanes.len() * blocks);
        let mut runs: Vec<_> = (self.lanes.iter_mut().flatten())
            .filter_map(|l| l.ex.started.as_mut()?.newton())
            .collect();
        crate::algebraic::newton_lanes(&mut runs, batch);
        Some(begun)
    }

    /// The leaf at child `i` for the lanes `places`, each over its own
    /// interval, in lock step.
    fn leaf(&mut self, i: usize, places: &[usize]) -> Vec<Result<(), Error>> {
        struct Of {
            idx: usize,
            path: String,
            t: f64,
            to: f64,
        }
        let (sched, columns) = (self.sched, self.columns);
        let gs: Vec<usize> = places.iter().map(|&p| self.lane(p).g).collect();
        let (parked, sets, groups) = (&self.parked, self.sets, self.groups);
        let scope = |n: usize| Active::enter(&parked[places[n]], sets, &groups[gs[n]]);
        let mut results: Vec<Option<Result<(), Error>>> = places.iter().map(|_| None).collect();
        let mut runs: Vec<Option<LaneLeaf<'_, T>>> = Vec::with_capacity(places.len());
        let mut of: Vec<Of> = Vec::with_capacity(places.len());
        for (n, &place) in places.iter().enumerate() {
            let lane = self.lanes[place].as_mut().expect("a lane at the position");
            let SNode::Leaf { idx, .. } = lane.trials.set.nodes().0[i] else {
                unreachable!("the groups' children are alike");
            };
            let leaf = &sched.leaves[idx];
            let Column { seed, model, .. } = &columns[lane.c];
            let (t, to) = lane.trials.d.span();
            let ex = &mut lane.ex;
            let path = ex.path(&leaf.id);
            crate::profile::invoked(&leaf.id);
            let _a = scope(n);
            let x0: Vec<T> = {
                let m = model.borrow();
                leaf.dofs.iter().map(|&j| m[j]).collect()
            };
            let run = LaneLeaf::begin(
                leaf,
                &x0,
                model,
                ex.persist[idx - ex.persist_start].clone(),
                ex.p.of_run(seed.p),
                t,
                to,
                ex.macro_dt,
                ex.macro_index,
                ex.tight_newton,
            );
            of.push(Of { idx, path, t, to });
            runs.push(match run {
                Ok(run) => Some(run),
                Err(e) => {
                    results[n] = Some(Err(e));
                    None
                }
            });
        }
        let LeafMethod::Ros(method, _) = &sched.leaves[of[0].idx].method else {
            unreachable!("checked by lockstep_trials")
        };
        loop {
            let mut attempting = Vec::with_capacity(places.len());
            for (n, run) in runs.iter_mut().enumerate() {
                let Some(run) = run else { continue };
                let _a = scope(n);
                if let LaneNext::Attempt = run.next() {
                    run.share();
                    attempting.push(n);
                }
            }
            if attempting.is_empty() {
                break;
            }
            let mut trying = attempting.clone();
            while !trying.is_empty() {
                let host = &mut HostLanes {
                    lanes: &mut runs,
                    scope: &scope,
                    direct: true,
                    batch: (!self.compact).then_some(self.lanes.len()),
                };
                earthsci_integrator_solvers::ros_lanes::attempt(method, host, &trying);
                trying.retain(|&n| runs[n].as_mut().expect("attempting").again());
            }
            for &n in &attempting {
                runs[n].as_mut().expect("attempting").decide();
            }
        }
        for (n, (run, of)) in runs.into_iter().zip(of).enumerate() {
            let Some(run) = run else { continue };
            let leaf = &sched.leaves[of.idx];
            let lane = self.lanes[places[n]].as_mut().expect("at the leaf");
            let (model, ex) = (&columns[lane.c].model, &mut lane.ex);
            let mut x = vec![T::from_f64(0.0); leaf.dofs.len()];
            let (out, persist) = run.end(&mut x);
            let slot = of.idx - ex.persist_start;
            ex.persist[slot] = persist;
            put_own(&mut model.borrow_mut(), &leaf.dofs, &x);
            results[n] = Some(ex.leaf_record(of.idx, of.path, of.t, of.to - of.t, &out, None));
        }
        (results.into_iter())
            .map(|r| r.expect("every lane ran the leaf"))
            .collect()
    }
}

/// Runs the groups `batch` of a grouped subcycle under `tol` over
/// `[t0, t1]` on the calling thread, each a column of `columns` and a group,
/// at most `places` at a time, each from its column's state and persistent
/// state. Returns each group's run as D208's threads leave it, with its runs
/// of nodes. A group after its column's first failed one (`first_failed`)
/// stops at its next trial or never starts.
#[allow(clippy::too_many_arguments)]
pub(super) fn trial_batch<T: Scalar>(
    columns: &mut [lockstep::BatchColumn<'_, T>],
    groups: &[GroupRun],
    batch: &[(usize, usize)],
    places: usize,
    sets: &Arc<[String]>,
    spec: Option<&LimitSpec>,
    after: usize,
    tol: &GroupTolerance,
    compact: bool,
    t0: f64,
    t1: f64,
) -> Vec<LaneDone<T>> {
    let Some(sched) = columns.first().map(|c| c.seed.sched) else {
        return Vec::new();
    };
    let mut persists: Vec<(usize, Vec<LeafPersist>)> = (batch.iter())
        .map(|&(c, g)| lockstep::node_persist(columns[c].persist, &groups[g].leaves))
        .collect();
    let columns: Vec<_> = (columns.iter_mut())
        .map(|c| Column {
            seed: c.seed,
            u0: c.u0,
            model: RefCell::new(&mut *c.model),
            first_failed: c.first_failed,
        })
        .collect();
    let mut waiting = persists.iter_mut().zip(batch);
    let places = places.min(batch.len());
    let len = batch.first().map_or(0, |&(_, g)| match &groups[g].child {
        SNode::Sequence { children, .. } => children.len(),
        _ => 1,
    });
    let cycle: Vec<At> = (after..len)
        .map(At::Rest)
        .chain((0..after).map(At::Lead))
        .chain([At::Regime, At::Limits])
        .collect();
    let mut run = Places {
        sched,
        columns: &columns,
        groups,
        sets,
        spec,
        compact,
        lanes: (0..places).map(|_| None).collect(),
        parked: (0..places).map(|_| RefCell::default()).collect(),
        done: Vec::with_capacity(batch.len()),
    };
    loop {
        // An empty place takes the next group.
        for place in 0..places {
            while run.lanes[place].is_none() {
                let Some(((start, persist), &(c, g))) = waiting.next() else {
                    break;
                };
                let of = &columns[c];
                if of.first_failed.load(Ordering::Relaxed) < g {
                    continue;
                }
                let mut ex = of.seed.exec(persist, Some((of.first_failed, g)));
                ex.persist_start = *start;
                let gr = &groups[g];
                let trials = {
                    let _active = Active::enter(&run.parked[place], sets, gr);
                    TrialLane::new(&ex, gr, after, spec, g, tol, of.u0.len(), t0, t1, true)
                };
                run.lanes[place] = Some(Lane {
                    c,
                    g,
                    trials,
                    ex,
                    open: false,
                    begun: false,
                    runs: 0,
                });
                run.go_on(place, Ok(()));
            }
        }
        if !run.running() {
            break;
        }
        for &at in &cycle {
            run.position(at);
        }
    }
    debug_assert!(
        (columns.iter()).all(|c| (c.model.borrow().iter().zip(c.u0))
            .all(|(a, b)| a.to_bits_u64() == b.to_bits_u64())),
        "a group wrote outside its written DOFs"
    );
    run.done
}
