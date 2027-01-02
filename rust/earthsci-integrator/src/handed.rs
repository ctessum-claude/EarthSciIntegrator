//! Handed-on observeds at run time (spec/plan.md §6.14, D262).
//!
//! A plan's `handed` lists spans of a sequence: the span's handed document
//! is evaluated at the entry state of child `from`, and until child `to`
//! has run every evaluation of a reader document sets the reader's handed
//! states to its values. The values of the spans open on a thread are in
//! that thread's [`Store`]; a lane of a lock-step batch of nodes (D252),
//! which shares its thread with the other lanes, keeps its own store and
//! swaps it in for each of its runs ([`StoreScope`]).
//!
//! A span may cross maps that write what its observeds read (`again`). Such
//! a map closes the span when it changed any value it wrote, and the entry
//! of the next child evaluates the document for a span that is not open. So
//! the values stay where the map left everything as it was: an evaluation
//! would give the same bits.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use serde_json::Value;

/// The handed documents' kind in a plan's `derived`.
pub(crate) const HANDED_KIND: &str = "handed";

/// One `handed` entry of a plan.
#[derive(Debug, Clone)]
pub(crate) struct HandedSpec {
    pub(crate) node: String,
    pub(crate) from: usize,
    pub(crate) to: usize,
    /// The maps the span crosses: the children after which the handed
    /// document is evaluated again.
    pub(crate) again: Vec<usize>,
    pub(crate) document: String,
    pub(crate) observeds: Vec<String>,
    /// Per reader document: each handed state it declares, with the
    /// position in `observeds` of the value it takes.
    pub(crate) readers: BTreeMap<String, Vec<(String, usize)>>,
}

/// The plan's `handed` entries, in order; a span's key is its position.
pub(crate) fn parse(plan: &Value) -> Result<Vec<HandedSpec>, String> {
    let Some(list) = plan.get("handed") else {
        return Ok(Vec::new());
    };
    let list = list.as_array().ok_or("plan.json: handed is not a list")?;
    let mut out = Vec::new();
    for (k, e) in list.iter().enumerate() {
        let what = |m: &str| format!("plan.json: handed entry {}: {m}", k + 1);
        let s = |key: &str| {
            e[key]
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| what(&format!("no {key}")))
        };
        let n = |key: &str| {
            e[key]
                .as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| what(&format!("no {key}")))
        };
        let observeds: Vec<String> = e["observeds"]
            .as_array()
            .ok_or_else(|| what("no observeds"))?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| what("an observed is not a name"))
            })
            .collect::<Result<_, _>>()?;
        let mut readers = BTreeMap::new();
        for (path, names) in e["readers"].as_object().ok_or_else(|| what("no readers"))? {
            let mut v = Vec::new();
            for (q, o) in names
                .as_object()
                .ok_or_else(|| what("a reader is not an object"))?
            {
                let o = o.as_str().unwrap_or_default();
                let i = observeds.iter().position(|x| x == o).ok_or_else(|| {
                    what(&format!(
                        "{path} reads {q} as {o}, which is not one of its observeds"
                    ))
                })?;
                v.push((q.clone(), i));
            }
            readers.insert(path.clone(), v);
        }
        let (from, to) = (n("from")?, n("to")?);
        if to < from {
            return Err(what("to is before from"));
        }
        let mut again = Vec::new();
        for m in e
            .get("again")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let m = m.as_u64().map(|m| m as usize);
            let m = m.filter(|&m| from <= m && m < to && again.last().is_none_or(|&l| l < m));
            again.push(m.ok_or_else(|| {
                what("again does not list children from the first to before the last, in order")
            })?);
        }
        out.push(HandedSpec {
            node: s("node")?,
            from,
            to,
            again,
            document: s("document")?,
            observeds,
            readers,
        });
    }
    Ok(out)
}

/// A span of a plan's `handed` at run time: its entry, with its handed
/// document's evaluator.
#[derive(Clone)]
pub struct HandedRun {
    pub(crate) spec: HandedSpec,
    /// Each handed observed's number of elements.
    pub(crate) lens: Vec<usize>,
    pub(crate) eval: Arc<crate::planned::PlannedFrozen>,
    /// Its readers' programs: in a cell scope the handed document is
    /// evaluated at the cells only when each has a cell program over the
    /// scope's sets, and over the whole domain otherwise, so that a reader
    /// evaluated over the whole domain (one reading another cell) finds
    /// its values there; at the scope's cells the two are the same bits
    /// (spec/methods.md §18.5).
    pub(crate) readers: Arc<ReaderCells>,
}

/// The programs of a span's readers, with whether all have a cell program
/// over a scope's sets, by the sets.
#[derive(Default)]
pub(crate) struct ReaderCells {
    pub(crate) progs: Vec<Arc<earthsci_integrator_planner::numeric::Program>>,
    by_sets: std::sync::Mutex<Vec<(Vec<String>, bool)>>,
}

impl ReaderCells {
    pub(crate) fn new(progs: Vec<Arc<earthsci_integrator_planner::numeric::Program>>) -> Self {
        ReaderCells {
            progs,
            by_sets: Default::default(),
        }
    }

    /// Whether every reader has a cell program over `sets`.
    pub(crate) fn at_cells(&self, sets: &[String]) -> bool {
        let mut by = self.by_sets.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, b)) = by.iter().find(|(s, _)| s[..] == sets[..]) {
            return *b;
        }
        let b = self.progs.iter().all(|p| p.cell_program(sets, 1).is_ok());
        by.push((sets.to_vec(), b));
        b
    }
}

impl std::fmt::Debug for HandedRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HandedRun")
            .field("spec", &self.spec)
            .finish()
    }
}

/// The elements of a handed document's observeds at a group's cells, found
/// once per group: where the group's values of them lie.
#[derive(Debug, Default)]
pub(crate) struct GroupElements {
    /// Per observed, `(element, its place among the values)`.
    pub(crate) of: Vec<Vec<(usize, usize)>>,
    /// Per place, the element of the document's result.
    pub(crate) slots: Vec<usize>,
    /// The lane programs that evaluated the document at the group, and per
    /// place its place among a lane's results; `None` where a lane does not
    /// give them all.
    pub(crate) lane:
        std::sync::OnceLock<(std::sync::Weak<crate::lanes::CellLanes>, Option<Vec<usize>>)>,
}

/// Either each observed's whole field, or the values of a group's elements.
#[derive(Debug)]
pub(crate) enum Buffers {
    Whole(Vec<Vec<f64>>),
    Cells(Arc<GroupElements>, Vec<f64>),
}

impl Default for Buffers {
    fn default() -> Self {
        Self::Whole(Vec::new())
    }
}

/// A span's values and whether they were evaluated at a group's cells.
#[derive(Debug, Default)]
pub(crate) struct Values {
    pub(crate) vals: Buffers,
    pub(crate) at_cells: bool,
}

/// The open spans' values on a thread (or of a lane), by key, and the
/// spans evaluated before their entry (at a subcycle's limits) with the
/// number of children run then.
#[derive(Debug, Default, Clone)]
pub(crate) struct Store {
    spans: HashMap<usize, Arc<Values>>,
    pre: HashMap<usize, u64>,
    /// The number of children run on this store: a span evaluated before
    /// its entry is taken at the entry only when none ran between.
    runs: u64,
}

impl Store {
    /// The values of span `key`, when it is open.
    pub(crate) fn values(&self, key: usize) -> Option<Arc<Values>> {
        self.spans.get(&key).cloned()
    }

    /// Whether [`take_pre`] would take span `key`'s values.
    pub(crate) fn has_pre(&self, key: usize) -> bool {
        self.pre.get(&key) == Some(&self.runs) && self.spans.contains_key(&key)
    }

    /// Whether the entry of a child evaluates the document of `o`.
    pub(crate) fn due(&self, o: Opening) -> bool {
        match o {
            Opening::First(key) => !self.has_pre(key),
            Opening::Again(key) => !self.spans.contains_key(&key),
        }
    }
}

/// A span whose values the children from some child on read.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Opening {
    /// It opens there.
    First(usize),
    /// It crosses the map before that child, or opens there when the children
    /// before it did not run (a subcycle's rest without its leading ones).
    Again(usize),
}

impl Opening {
    pub(crate) fn key(self) -> usize {
        match self {
            Opening::First(key) | Opening::Again(key) => key,
        }
    }
}

thread_local! {
    static STORE: RefCell<Store> = RefCell::new(Store::default());
    // Closed spans' values, whose buffers their next openings fill again.
    // They belong to the thread: the lanes of a batch, which hold the open
    // spans, are made anew for each batch. A span has as many as the lanes
    // that had it open at once. Rollback snapshots only hold live span values.
    static SPARE: RefCell<HashMap<usize, Vec<Arc<Values>>>> = RefCell::new(HashMap::new());
}

/// The values of span `key`, when it is open.
pub(crate) fn get(key: usize) -> Option<Arc<Values>> {
    STORE.with(|s| s.borrow().spans.get(&key).cloned())
}

/// Values of span `key` that nothing holds any more, to be filled again.
fn take_spare(key: usize) -> Arc<Values> {
    let spare = SPARE.with(|s| s.borrow_mut().get_mut(&key).and_then(Vec::pop));
    spare.unwrap_or_default()
}

/// Keeps `v` for an opening of span `key` when nothing else holds it.
fn keep_spare(key: usize, v: Option<Arc<Values>>) {
    if let Some(mut v) = v {
        if Arc::get_mut(&mut v).is_some() {
            SPARE.with(|s| s.borrow_mut().entry(key).or_default().push(v));
        }
    }
}

/// Opens span `key` with `v`; `pre` when it is evaluated before its entry.
pub(crate) fn open(key: usize, v: impl Into<Arc<Values>>, pre: bool) {
    let v = v.into();
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        let runs = s.runs;
        let old = s.spans.insert(key, v);
        keep_spare(key, old);
        if pre {
            s.pre.insert(key, runs);
        } else {
            s.pre.remove(&key);
        }
    });
}

/// Whether span `key` was evaluated before its entry with no child run
/// since: the entry then takes those values.
pub(crate) fn take_pre(key: usize) -> bool {
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        let runs = s.runs;
        s.pre.remove(&key) == Some(runs) && s.spans.contains_key(&key)
    })
}

/// Closes span `key`.
pub(crate) fn close(key: usize) {
    STORE.with(|s| {
        let mut s = s.borrow_mut();
        let old = s.spans.remove(&key);
        keep_spare(key, old);
        s.pre.remove(&key);
    });
}

/// Counts a child run.
pub(crate) fn ran() {
    STORE.with(|s| s.borrow_mut().runs += 1);
}

/// While alive, the thread's store is `store`'s; it is put back into
/// `store` on drop.
pub(crate) struct StoreScope<'a> {
    store: &'a mut Store,
}

impl<'a> StoreScope<'a> {
    pub(crate) fn enter(store: &'a mut Store) -> Self {
        STORE.with(|s| std::mem::swap(&mut *s.borrow_mut(), store));
        StoreScope { store }
    }
}

impl Drop for StoreScope<'_> {
    fn drop(&mut self) {
        STORE.with(|s| std::mem::swap(&mut *s.borrow_mut(), self.store));
    }
}

/// Where a per-evaluation state's values come from: an open span of
/// handed-on observeds (spec/plan.md §6.14), by key, or the invariant
/// observeds of the solve invocation the thread is in (§6.13, D269), by
/// the invariant document's id, at the solve's state in its scalar type or
/// (`true`) in `f64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Source {
    Span(usize),
    Invariant(usize, bool),
}

/// A reader document's per-evaluation states: per state, where its values
/// come from, the position of its value among the source's observeds, and
/// its program offset and length.
#[derive(Debug, Clone, Default)]
pub(crate) struct Binding {
    pub(crate) slots: Vec<(Source, usize, usize, usize)>,
}

impl Binding {
    /// The values to set, `(offset, values)`, with the sources' values kept
    /// alive in `keep`; an error when a span is not open or the thread is
    /// in no invocation of the solve, or when the values were evaluated at
    /// a group's cells and the reader is not (`at_cells`).
    pub(crate) fn values(&self, at_cells: bool, keep: &mut Vec<Arc<Values>>) -> Result<(), String> {
        for &(source, _, _, _) in &self.slots {
            let v = match source {
                Source::Span(key) => get(key).ok_or_else(|| {
                    "its handed-on values were not evaluated at the entry of their span (spec/plan.md §6.14)"
                        .to_string()
                })?,
                Source::Invariant(id, f64_state) => crate::planned::invariant_values(id, f64_state)
                    .ok_or_else(|| {
                        "it reads invariant observeds outside an invocation of their solve (spec/plan.md §6.13)"
                            .to_string()
                    })?,
            };
            if v.at_cells && !at_cells {
                return Err(match source {
                    Source::Span(_) => "its handed-on values were evaluated at a group's cells, and it is evaluated over the whole domain (spec/plan.md §6.14)",
                    Source::Invariant(..) => "its invariant observeds were evaluated at a group's cells, and it is evaluated over the whole domain (spec/plan.md §6.13)",
                }
                .to_string());
            }
            keep.push(v);
        }
        Ok(())
    }

    /// `extra` with the full fields from `keep` appended. The cell values
    /// are placed directly in the cell scratch by [`Binding::fill_cells`].
    pub(crate) fn extra<'a>(
        &self,
        extra: &[(usize, &'a [f64])],
        keep: &'a [Arc<Values>],
    ) -> Vec<(usize, &'a [f64])> {
        let mut out = extra.to_vec();
        for (&(_, idx, off, _), v) in self.slots.iter().zip(keep) {
            if let Buffers::Whole(vals) = &v.vals {
                out.push((off, &vals[idx][..]));
            }
        }
        out
    }

    /// Fills the already gathered cell values into the reader's scratch.
    /// The integrator's composed gather of a cell program's inputs (the
    /// staging path's coming change) takes these pairs in place of
    /// `numeric::Program::fill_extra_at_cells`.
    pub(crate) fn fill_cells(
        &self,
        keep: &[Arc<Values>],
        scratch: &mut earthsci_integrator_planner::numeric::CellScratch,
    ) {
        for (&(_, idx, off, _), v) in self.slots.iter().zip(keep) {
            if let Buffers::Cells(at, vals) = &v.vals {
                for &(i, k) in &at.of[idx] {
                    scratch.set_extra_element(off + i, vals[k]);
                }
            }
        }
    }

    /// Whether it reads handed-on values of some span.
    pub(crate) fn reads_spans(&self) -> bool {
        self.slots.iter().any(|s| matches!(s.0, Source::Span(_)))
    }
}

/// The spans of a built schedule, by the ids of the children that open,
/// close and hold them.
#[derive(Default)]
pub(crate) struct HandedSchedule {
    pub(crate) runs: Vec<HandedRun>,
    /// The spans opened at the entry of a child, by its id.
    enter: HashMap<String, Vec<usize>>,
    /// The spans that cross the map before a child, by the child's id.
    again: HashMap<String, Vec<usize>>,
    /// The spans that cross a map, by its id.
    crossing: HashMap<String, Vec<usize>>,
    /// The spans closed after a child, by its id.
    pub(crate) leave: HashMap<String, Vec<usize>>,
    /// The spans a child lies in, by its id: closed when it fails.
    pub(crate) member: HashMap<String, Vec<usize>>,
}

impl HandedSchedule {
    /// The spans `runs` on the sequences of the schedule `root` (found by
    /// `children_of`, which gives by a sequence's id each child's id and
    /// whether it is a map).
    pub(crate) fn build(
        runs: &[HandedRun],
        children_of: impl Fn(&str) -> Option<Vec<(String, bool)>>,
    ) -> Result<Self, String> {
        let mut out = HandedSchedule {
            runs: runs.to_vec(),
            ..Default::default()
        };
        for (key, r) in runs.iter().enumerate() {
            let s = &r.spec;
            let ids = children_of(&s.node).ok_or_else(|| {
                format!(
                    "plan.json: handed names the sequence {}, which the schedule does not have",
                    s.node
                )
            })?;
            if s.to >= ids.len() {
                return Err(format!(
                    "plan.json: handed's span of {} ends at child {}, and it has {} children",
                    s.node,
                    s.to,
                    ids.len()
                ));
            }
            let id = |i: usize| ids[i].0.clone();
            out.enter.entry(id(s.from)).or_default().push(key);
            out.leave.entry(id(s.to)).or_default().push(key);
            for &m in &s.again {
                if !ids[m].1 {
                    return Err(format!(
                        "plan.json: handed's span of {} crosses child {m}, which is not a map",
                        s.node
                    ));
                }
                out.crossing.entry(id(m)).or_default().push(key);
                out.again.entry(id(m + 1)).or_default().push(key);
            }
            for (id, _) in &ids[s.from..=s.to] {
                out.member.entry(id.clone()).or_default().push(key);
            }
        }
        Ok(out)
    }

    /// The spans whose values the child `id` and those after it read from its
    /// entry on.
    pub(crate) fn openings<'a>(&'a self, id: &str) -> impl Iterator<Item = Opening> + use<'a> {
        let first = self.enter.get(id).into_iter().flatten();
        let again = self.again.get(id).into_iter().flatten();
        (first.map(|&k| Opening::First(k))).chain(again.map(|&k| Opening::Again(k)))
    }

    /// Before the child `id` runs, or (`limits`) before the limits evaluated
    /// at its entry: evaluates the documents of its spans that are due there,
    /// at the state read through `x`.
    pub(crate) fn enter(
        &self,
        id: &str,
        x: &dyn Fn(usize) -> f64,
        p: &[f64],
        t: f64,
        limits: bool,
    ) -> Result<(), String> {
        for o in self.openings(id) {
            let held = match o {
                Opening::First(key) => !limits && take_pre(key),
                Opening::Again(key) => get(key).is_some(),
            };
            if !held {
                self.open_at(o.key(), x, p, t, limits)?;
            } else if cfg!(debug_assertions) && matches!(o, Opening::Again(_)) {
                crate::debug_checks::run(|| self.check_held(o.key(), x, p, t))?;
            }
        }
        Ok(())
    }

    /// The map `id` changed a value it wrote: what the spans that cross it
    /// hold is not valid any more.
    pub(crate) fn map_changed(&self, id: &str) {
        for &key in self.crossing.get(id).into_iter().flatten() {
            close(key);
        }
    }

    /// Checks that the values span `key` holds are those its handed document
    /// gives now.
    fn check_held(
        &self,
        key: usize,
        x: &dyn Fn(usize) -> f64,
        p: &[f64],
        t: f64,
    ) -> Result<(), String> {
        let held = get(key).expect("the span is open");
        let now = self.evaluate(key, Arc::default(), x, p, t)?;
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let same = held.at_cells == now.at_cells
            && match (&held.vals, &now.vals) {
                // Readers in a group take the group's elements alone.
                (Buffers::Whole(a), Buffers::Whole(b)) => {
                    crate::planned::cell_scope_sets().is_some()
                        || a.iter().zip(b).all(|(a, b)| bits(a) == bits(b))
                }
                (Buffers::Cells(_, a), Buffers::Cells(_, b)) => bits(a) == bits(b),
                _ => false,
            };
        assert!(
            same,
            "{}: values kept across a map differ from those of an evaluation after it",
            self.runs[key].spec.document
        );
        Ok(())
    }

    /// Evaluates span `key`'s handed document at the state read through
    /// `x` and opens it.
    fn open_at(
        &self,
        key: usize,
        x: &dyn Fn(usize) -> f64,
        p: &[f64],
        t: f64,
        pre: bool,
    ) -> Result<(), String> {
        open(key, self.evaluate(key, take_spare(key), x, p, t)?, pre);
        Ok(())
    }

    /// The values of span `key` at the state read through `x`, in `v`, which
    /// nothing else holds.
    fn evaluate(
        &self,
        key: usize,
        mut v: Arc<Values>,
        x: &dyn Fn(usize) -> f64,
        p: &[f64],
        t: f64,
    ) -> Result<Arc<Values>, String> {
        let r = &self.runs[key];
        let whole =
            crate::planned::cell_scope_sets().is_some_and(|sets| !r.readers.at_cells(&sets));
        let _scope = whole.then(|| crate::planned::CellScope::enter(Arc::from([]), Arc::from([])));
        let to = Arc::get_mut(&mut v).expect("nothing else holds a spare");
        to.at_cells = r
            .eval
            .handed_values_into(x, p, t, &mut to.vals)
            .map_err(|e| format!("the handed document {}: {e}", r.spec.document))?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// When the entry of the child after a crossed map (or its limits)
    /// evaluates the document (spec/plan.md §6.14, "At run time").
    #[test]
    fn a_crossing_span_is_due_unless_it_still_holds_its_values() {
        let (first, again) = (Opening::First(7), Opening::Again(7));
        let due = |o| STORE.with(|s| s.borrow().due(o));
        // 1: the leading children's entry.
        assert!(due(first));
        open(7, Values::default(), false);
        ran();
        // 2: the rest after them, when the map left its states as they were
        // and when it did not.
        assert!(!due(again));
        close(7);
        assert!(due(again));
        open(7, Values::default(), true);
        assert!(!due(again));
        // 3: the rest once more, after the span's last child closed it.
        ran();
        close(7);
        assert!(due(again));
    }
}
