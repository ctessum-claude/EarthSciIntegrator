//! A step of a run asks the allocator for nothing once the run has started
//! (EarthSciML/EarthSciIntegrator#547): what a step works in is kept from the
//! steps before. That is the rule this file is for. [`STILL_MADE`] is how many
//! calls a step still makes. Whoever removes some lowers it, until it is zero.
//!
//! What is held is the number of calls alone. It does not depend on how the
//! compiler names or inlines functions. When a step makes too many, the test
//! takes the steps again and prints the functions that made the calls, by
//! their backtraces: a help to find them, which varies with the build.
//!
//! The calls are counted by this program's allocator, on the thread that runs
//! the test, so this file holds one test.

use earthsci_integrator::debug_checks;
use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::lifted::{load_lifted_plan_files, LiftedSpec, StepCells};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::alloc::{GlobalAlloc, Layout, System};
use std::backtrace::Backtrace;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::Path;

/// The most calls of a step after the first, each with one column at a time and
/// with all of them together: with substeps of a given size, with substeps
/// found by trials, and where a transport reads values of the columns.
const STILL_MADE: [[usize; 2]; 3] = [[20678, 20674], [94124, 94120], [504, 446]];

struct Counting;

thread_local! {
    /// Whether the calls of this thread are counted.
    static COUNTED: Cell<bool> = const { Cell::new(false) };
    /// The calls of the step being taken.
    static CALLS: Cell<usize> = const { Cell::new(0) };
    /// Those calls by the function that made them, where they are asked for.
    static CALLERS: RefCell<Option<BTreeMap<String, usize>>> = const { RefCell::new(None) };
}

fn count() {
    // The evaluations by which a debug build checks others are no part of a step.
    if debug_checks::running() || !COUNTED.try_with(|c| c.replace(false)).unwrap_or(false) {
        return;
    }
    CALLS.with(|c| c.set(c.get() + 1));
    CALLERS.with(|c| {
        if let Some(callers) = &mut *c.borrow_mut() {
            let caller = caller(&Backtrace::force_capture().to_string());
            *callers.entry(caller).or_default() += 1;
        }
    });
    COUNTED.with(|c| c.set(true));
}

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count();
        System.realloc(at, layout, size)
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        System.dealloc(at, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The innermost function of these crates or of EarthSciAST in `trace`, as
/// its path without closures and type parameters.
fn caller(trace: &str) -> String {
    let mut frames = trace.lines().filter_map(|l| {
        let (n, name) = l.trim_start().split_once(": ")?;
        n.parse::<usize>().ok()?;
        ["earthsci_integrator", "earthsci_ast"]
            .iter()
            .any(|c| name.trim_start_matches('<').starts_with(c))
            .then(|| plain(name))
    });
    frames.next().unwrap_or("none of ours".into())
}

/// `<a::B<C> as d::E>::f::{{closure}}` as `a::B::f`.
fn plain(name: &str) -> String {
    let (mut out, mut depth) = (String::new(), 0);
    let name = match name.strip_prefix('<') {
        Some(rest) => {
            // The type of an `impl`, then what follows its closing bracket.
            let mut open = 1;
            let end = rest.char_indices().find(|&(i, c)| {
                open += match c {
                    '<' => 1,
                    '>' if !rest[..i].ends_with('-') => -1,
                    _ => 0,
                };
                open == 0
            });
            let end = end.map_or(rest.len(), |(i, _)| i);
            let ty = rest[..end].split(" as ").next().unwrap_or_default();
            format!("{ty}{}", rest.get(end + 1..).unwrap_or_default())
        }
        None => name.to_string(),
    };
    for c in name.chars() {
        match c {
            '<' => depth += 1,
            '>' => depth -= 1,
            c if depth == 0 => out.push(c),
            _ => {}
        }
    }
    // A closure is `{{closure}}` or `{closure#0}`, by the compiler's version.
    let parts = out
        .split("::")
        .filter(|p| !p.is_empty() && !p.starts_with('{'));
    parts.collect::<Vec<_>>().join("::")
}

/// The column: a salt that relaxes to its equilibrium with a bounded solid in
/// each of its levels; an unknown found by Newton's method, and one whose
/// `PARTS` elements in a level all end at their bound; and three quantities
/// that read the same `HANDED` values, which the plan hands on from the first
/// to the second.
fn column() -> Value {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/box_relax/model.esm");
    let mut m: Value = serde_json::from_slice(&std::fs::read(fixture).unwrap()).unwrap();
    let ix = |x: &str| json!({"op": "index", "args": [x, "i"]});
    let cell = |e: Value| {
        json!({"op": "faq", "output_idx": ["i"], "args": [],
               "ranges": {"i": {"from": "cell"}}, "expr": e})
    };
    m["index_sets"]["cell"]["size"] = json!(LEVELS);
    m["index_sets"]["part"] = json!({"kind": "interval", "size": PARTS});
    let salt = &mut m["models"]["Salt"];
    for v in salt["variables"].as_object_mut().unwrap().values_mut() {
        if let Some(Value::Array(a)) = v.get_mut("default") {
            *a = a.iter().cycle().take(LEVELS).cloned().collect();
        }
    }
    salt["variables"]["supply"] = json!({"type": "parameter", "default": 0.1});
    for (x, start) in [("X", 1.0), ("Y", 2.0), ("C", 0.0)] {
        salt["variables"][x] = json!({"type": "unknown", "shape": ["cell"], "default": start});
    }
    let shared: Vec<String> = (0..HANDED).map(|n| format!("q{n}")).collect();
    for q in &shared {
        salt["variables"][q] = json!({"type": "unknown", "shape": ["cell"]});
    }
    let equations = salt["equations"].as_array_mut().unwrap();
    for (n, q) in shared.iter().enumerate() {
        // Each another value, and their sum is K (1 + C).
        let share = (2 * n + 1) as f64 / (HANDED * HANDED) as f64;
        equations.push(json!({"lhs": q, "rhs": cell(json!({"op": "*", "args": [
            share, ix("K"), {"op": "+", "args": [1.0, ix("C")]}]}))}));
    }
    let q = json!({"op": "+", "args": shared.iter().map(|q| ix(q)).collect::<Vec<_>>()});
    let rates = [
        ("X", json!({"op": "*", "args": [-0.5, q, ix("X")]})),
        ("Y", json!({"op": "*", "args": [-0.25, q, ix("Y")]})),
        ("C", json!({"op": "*", "args": ["supply", q]})),
    ];
    for (x, rate) in rates {
        equations.push(
            json!({"lhs": cell(json!({"op": "D", "args": [ix(x)], "wrt": "t"})), "rhs": cell(rate)}),
        );
    }
    // 0 = Z^3 - K, from the same guess at every substep.
    salt["variables"]["Z"] = json!({"type": "unknown", "shape": ["cell"], "default": 1.0});
    let cube = json!({"op": "*", "args": [ix("Z"), ix("Z"), ix("Z")]});
    let root = json!({"op": "-", "args": [cube, ix("K")]});
    let equations = salt["equations"].as_array_mut().unwrap();
    equations.push(json!({"lhs": cell(root), "rhs": 0.0}));
    // 0 = B + K, whose root is below the bound: every element ends at it.
    salt["variables"]["B"] =
        json!({"type": "unknown", "shape": ["cell", "part"], "default": 1.0, "lb": 0.0});
    let b = json!({"op": "index", "args": ["B", "i", "k"]});
    salt["equations"]
        .as_array_mut()
        .unwrap()
        .push(json!({"rhs": 0.0, "lhs": {
            "op": "faq", "output_idx": ["i", "k"], "args": [],
            "ranges": {"i": {"from": "cell"}, "k": {"from": "part"}},
            "expr": {"op": "+", "args": [b, ix("K")]}
        }}));
    m
}

/// Enough that the levels' substeps are taken together, as in a real column.
const LEVELS: usize = 8;
/// The elements of a level that end at their bound.
const PARTS: usize = 40;
/// The values that the quantities of a level share.
const HANDED: usize = 16;
const COLUMNS: usize = 2;
const STEPS: usize = 3;

/// The column lifted over `x`. Every level takes its own substeps: of a fixed
/// size (`limits` alone), or of sizes found by trials against a `tolerance`.
fn run_config(tolerance: bool) -> Value {
    let leaf = |op: &str| json!({"leaf": op, "alg": "ForwardEuler", "dt": "step", "control": {"dt_scope": "global"}});
    let mut groups = json!({
        "id": "levels",
        "subcycle": {"sequence": [
            leaf("dx"), leaf("dy"),
            {"solve": "salt", "unknowns": ["Salt.E"], "warm_start": "initial", "method": {
                "relax": {
                    "capacity": {"Salt.E": "Salt.L"}, "measure": {"Salt.E": "Salt.phi"},
                    "snap": {"Salt.E": "Salt.small"}, "stop": {"Salt.E": "Salt.full"}
                },
                "converged": {"residual": 0.01}, "maxiter": 80
            }},
            leaf("dc"),
            {"solve": "root", "unknowns": ["Salt.Z"], "warm_start": "initial", "method": {
                "newton": {}, "converged": {"residual": 1e-4}, "maxiter": 50
            }},
            {"solve": "bound", "unknowns": ["Salt.B"], "warm_start": "initial", "method": {
                "newton": {}, "converged": {"residual": 1e-4}, "maxiter": 50
            }}
        ]},
        "group": ["cell"],
        "limits": [{"max": if tolerance { 1.0 } else { 0.5 }}]
    });
    if tolerance {
        groups["tolerance"] = json!({"reltol": 0.5, "abstol": 0.1});
    }
    json!({
        "esm_integrator": "0.2.0", "model": "host.esm", "lifts": "recorded",
        "time": {"start": 0, "duration": STEPS},
        "operators": {
            "salt": {"select": {"variables": ["Salt.E"]}},
            "bound": {"select": {"variables": ["Salt.B"]}},
            "root": {"select": {"variables": ["Salt.Z"]}},
            "dx": {"select": {"variables": ["Salt.X"]}},
            "dy": {"select": {"variables": ["Salt.Y"]}},
            "dc": {"select": {"variables": ["Salt.C"]}}
        },
        "step": {"dt": 1},
        "schedule": groups
    })
}

/// The columns beside a transport that reads them: two substeps of `Air.T`,
/// each of which evaluates `Phys.K` of the transport's own state in every
/// column, then a step of each column. Two calls take the columns.
const READ_COLUMNS: usize = 20;

/// The column that the transport reads, and the transport beside it.
fn read_by_a_host() -> (Value, Value) {
    let over = |sets: &[&str], expr: Value| {
        let of = |s: &&str| (s.to_string(), json!({"from": s}));
        let index = |s: &&str| json!(s);
        let ranges: serde_json::Map<_, _> = sets.iter().map(of).collect();
        json!({"op": "faq", "output_idx": sets.iter().map(index).collect::<Vec<_>>(),
               "args": [], "ranges": ranges, "expr": expr})
    };
    let own = |v: &str| json!({"op": "index", "args": [v, "cell"]});
    let whole = |v: &str| json!({"op": "index", "args": [v, "x", "cell"]});
    let d = |v: Value| json!({"op": "D", "args": [v], "wrt": "t"});
    let k = json!({"op": "+", "args": [own("a"), {"op": "*", "args": [0.1, own("T")]}]});
    let decay = json!({"op": "*", "args": [-1.0, "rate", own("a")]});
    let column = json!({
        "esm": "2.6.0", "metadata": {"name": "Column"},
        "index_sets": {"cell": {"kind": "interval", "size": LEVELS}},
        "models": {"Phys": {
            "variables": {
                "T": {"type": "parameter", "shape": ["cell"], "default": 1.0},
                "rate": {"type": "parameter", "default": 0.1},
                "a": {"type": "unknown", "shape": ["cell"], "default": 1.0},
                "K": {"type": "unknown", "shape": ["cell"]}
            },
            "equations": [
                {"lhs": "K", "rhs": over(&["cell"], k)},
                {"lhs": over(&["cell"], d(own("a"))), "rhs": over(&["cell"], decay)}
            ]
        }}
    });
    let grid = ["x", "cell"];
    let drag = json!({"op": "*", "args": [-0.1, whole("K")]});
    let host = json!({
        "esm": "2.6.0", "metadata": {"name": "Host"},
        "index_sets": {
            "cell": {"kind": "interval", "size": LEVELS},
            "x": {"kind": "interval", "size": READ_COLUMNS}
        },
        "models": {
            "Phys": {"ref": "./column.esm", "model": "Phys", "lift_over": ["x"]},
            "Air": {
                "variables": {
                    "T": {"type": "unknown", "shape": grid, "default": 2.0},
                    "K": {"type": "parameter", "shape": grid, "default": 0.0}
                },
                "equations": [{"lhs": over(&grid, d(whole("T"))), "rhs": over(&grid, drag)}]
            }
        },
        "coupling": [
            {"type": "variable_map", "from": "Air.T", "to": "Phys.T", "transform": "param_to_var"},
            {"type": "variable_map", "from": "Phys.K", "to": "Air.K", "transform": "param_to_var"}
        ]
    });
    (column, host)
}

fn read_run_config() -> Value {
    let leaf = |op: &str, dt: f64| json!({"leaf": op, "alg": "ForwardEuler", "dt": dt, "control": {"dt_scope": "global"}});
    json!({
        "esm_integrator": "0.2.0", "model": "host.esm", "lifts": "recorded",
        "time": {"start": 0, "duration": STEPS},
        "operators": {
            "transport": {"select": {"variables": ["Air.T"]}},
            "decay": {"select": {"variables": ["Phys.a"]}}
        },
        "step": {"dt": 1},
        "schedule": {"sequence": [leaf("transport", 0.5), leaf("decay", 1.0)]}
    })
}

/// Count one step between the first input callbacks of steps two and three.
/// When `named`, also report the functions that made the calls.
fn calls(
    spec: &mut LiftedSpec<f64>,
    given: &str,
    chunk: usize,
    named: bool,
) -> (usize, BTreeMap<String, usize>) {
    spec.set_chunk(chunk);
    let inputs = spec.step_inputs(&[given.to_string()]).unwrap();
    let mut measured = None;
    let mut next_step = 0;
    let run = spec.run_with(
        &inputs,
        // Asked for the values of a chunk just before the chunk's step.
        |at: &StepCells, rows| {
            if at.cells.start == 0 {
                assert_eq!(at.step, next_step);
                next_step += 1;
                if at.step == 1 {
                    CALLS.with(|c| c.set(0));
                    CALLERS.with(|c| c.replace(named.then(BTreeMap::new)));
                    COUNTED.with(|c| c.set(true));
                } else if at.step == 2 {
                    COUNTED.with(|c| c.set(false));
                    let callers = CALLERS.with(|c| c.take()).unwrap_or_default();
                    measured = Some((CALLS.with(Cell::get), callers));
                }
            }
            rows.fill(0.1);
            Ok(())
        },
        |_, _, _| Ok(()),
    );
    run.unwrap();
    measured.expect("missing complete step after warmup")
}

// An optimized build may leave out calls, so it has other numbers.
#[cfg_attr(not(debug_assertions), ignore = "needs an unoptimized build")]
#[test]
fn a_step_makes_no_more_allocator_calls_than_it_may() {
    let mut wrong = String::new();
    let salt = json!({
        "esm": "2.6.0", "metadata": {"name": "Host"},
        "index_sets": {
            "cell": {"kind": "interval", "size": LEVELS},
            "part": {"kind": "interval", "size": PARTS},
            "x": {"kind": "interval", "size": COLUMNS}
        },
        "models": {"Salt": {"ref": "./column.esm", "model": "Salt", "lift_over": ["x"]}}
    });
    let (read, reader) = read_by_a_host();
    let cases = [
        (
            "limits",
            "substeps of a given size",
            column(),
            &salt,
            run_config(false),
        ),
        (
            "tolerance",
            "substeps found by trials",
            column(),
            &salt,
            run_config(true),
        ),
        (
            "read",
            "a transport that reads the columns",
            read,
            &reader,
            read_run_config(),
        ),
    ];
    for ((name, case, column, host, run), made) in cases.into_iter().zip(STILL_MADE) {
        let (given, columns) = match name {
            "read" => ("Phys.rate", READ_COLUMNS),
            _ => ("Salt.supply", COLUMNS),
        };
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("step_allocations")
            .join(name);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, v) in [
            ("column.esm", &column),
            ("host.esm", host),
            ("run.json", &run),
        ] {
            std::fs::write(dir.join(name), serde_json::to_vec(v).unwrap()).unwrap();
        }
        let files = plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
            .files()
            .unwrap();
        let loaded = load_lifted_plan_files::<f64>(&files, &DataOptions::default()).unwrap();
        let mut spec = LiftedSpec::new(loaded, Some(&[STEPS as f64])).unwrap();
        for (chunk, may) in [1, columns].into_iter().zip(made) {
            let (made, _) = calls(&mut spec, given, chunk, false);
            let what = format!(
                "{case}, {chunk} columns at a time: {made} calls in a step, and it may make {may}"
            );
            println!("{what}");
            if made > may {
                let (_, callers) = calls(&mut spec, given, chunk, true);
                let mut callers: Vec<_> = callers.into_iter().collect();
                callers.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
                wrong += &format!("{what}. They are made by, as this build names them:\n");
                for (f, n) in callers {
                    wrong += &format!("{n:7} {f}\n");
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong}");
}
