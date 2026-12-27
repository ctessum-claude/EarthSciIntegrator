//! The direct driver of groups under `tolerance`
//! (spec/partitioning.md §3.5): on the toy of
//! spec/toy-problems.md §1.22 with seven cells of different rates, each of
//! which crosses its switch at its own time, every number of places, with
//! masked lanes and without, gives the run of each group alone, bit for
//! bit: its outputs, its tape and its counts of right-hand sides and of
//! Jacobians formed and reused. In one
//! case the leaf reads the length of its own step, so the lanes of its calls
//! differ in a parameter; in another each group's solve has several blocks,
//! which converge each on its own. The groups of several columns of a lifted
//! run, whose rates are unlike, are lanes of one batch in the same way.

use earthsci_integrator::algebraic::NEWTON_LANES;
use earthsci_integrator::lanes::{
    GROUP_CALL_OBSERVER, LANES_DIFFERED, OWN_PARAMETER_LANES, ROUND_LANES_SERVED, TEST_REFUSE_CELL,
};
use earthsci_integrator::leaf::jacobian_reuse_stats;
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::{direct_served, NodeRounds, RunSpec};
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::Ordering;

const CELLS: usize = 7;
/// The blocks of a solve in the case of several.
const BINS: usize = 3;

/// The counts the tests compare are the process's: one test at a time.
static COUNTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

thread_local! {
    /// The widths of the calling thread's shared calls.
    static WIDTHS: std::cell::RefCell<std::collections::BTreeSet<usize>> =
        const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
}

fn record(width: usize, _: usize, _: usize) {
    WIDTHS.with_borrow_mut(|w| w.insert(width));
}

fn config(chord: Value, reuse: Value, lead: bool, bound: bool, blocks: bool) -> Value {
    let mut leaf = json!({"id": "leaf", "leaf": "dyn", "alg": "ROS2", "dt": "step",
        "linsolve": "dense_lu", "control": {"dt_scope": "global"}});
    if bound {
        leaf["bind_dt"] = json!({"Box.h": "node"});
    }
    let mut solve = json!({"id": "solve", "solve": "alg", "unknowns": ["Box.z"], "method": {
        "newton": {"chord": chord}, "converged": {"residual": 1e-12}, "maxiter": 20}});
    if blocks {
        solve["method"]["step_scope"] = json!("block");
        solve["method"]["linsolve"] = json!({"block_lu": {}});
    }
    let sequence = if lead { [solve, leaf] } else { [leaf, solve] };
    let mut node = json!({
        "id": "sub", "group": ["cell"], "subcycle": {"sequence": sequence},
        "limits": [{"max": 2.5}], "resolution": "none",
        "tolerance": {"reltol": 1e-3, "abstol": 1e-5, "locate": ["Box.poor"],
                      "hold": ["Box.poor"], "reuse_jacobian": reuse}
    });
    if lead {
        node["after"] = json!("solve");
    }
    json!({
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {
            "dyn": {"select": {"variables": ["Box.x", "Box.s"], "locality": "pointwise"}},
            "alg": {"select": {"variables": ["Box.z"]}}
        },
        "axes": {"horizontal": ["cell"]},
        "time": {"start": 0, "end": 10},
        "step": {"dt": 5},
        "schedule": {"sequence": [node]}
    })
}

/// An equation over the bins too, and with `parts` over their two parts.
fn over_bins(e: &mut Value, parts: bool) {
    match e {
        Value::Array(v) => v.iter_mut().for_each(|e| over_bins(e, parts)),
        Value::Object(o) => {
            if o.get("op") == Some(&json!("index")) {
                let more: &[&str] = match o["args"][0].as_str() {
                    Some("k" | "w") => &[],
                    Some("z") => &["j", "m"],
                    _ => &["j"],
                };
                let args = o["args"].as_array_mut().unwrap();
                args.extend(more.iter().map(|a| json!(a)));
                return;
            }
            o.values_mut().for_each(|e| over_bins(e, parts));
            if o.contains_key("output_idx") {
                o["output_idx"] = json!(["i", "j"]);
                o["ranges"]["j"] = json!({"from": "bin"});
                if parts {
                    o["output_idx"] = json!(["i", "j", "m"]);
                    o["ranges"]["m"] = json!({"from": "part"});
                }
            }
        }
        _ => {}
    }
}

/// The toy with [`CELLS`] cells, the same with a rate that depends on the
/// length of the leaf's step, and with [`BINS`] blocks in each solve.
fn models() -> [Value; 3] {
    let toy =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance/toys/kept_chord.esm");
    let mut model: Value = serde_json::from_slice(&std::fs::read(toy).unwrap()).unwrap();
    model["index_sets"]["cell"]["size"] = json!(CELLS);
    let k: Vec<f64> = (0..CELLS).map(|i| 0.05 + 0.06 * i as f64).collect();
    model["models"]["Box"]["variables"]["k"]["default"] = json!(k);
    // The leaf reads the regime, which its trials hold: x' = -k x (1 + poor).
    let factors = &mut model["models"]["Box"]["equations"][2]["rhs"]["expr"]["args"];
    let poor = json!({"op": "index", "args": ["poor", "i"]});
    let factor = json!({"op": "+", "args": [1, poor]});
    factors.as_array_mut().unwrap().push(factor);
    // A cubic residual, c z + z^3 = 1, whose solves take different numbers of
    // iterations.
    let sum = &mut model["models"]["Box"]["equations"][4]["lhs"]["expr"]["args"][0];
    let z = json!({"op": "index", "args": ["z", "i"]});
    *sum = json!({"op": "+", "args": [sum.take(), {"op": "^", "args": [z, 3]}]});
    // The same with a rate that depends on the length of the leaf's step.
    let mut stepped = model.clone();
    stepped["models"]["Box"]["variables"]["h"] =
        json!({"type": "parameter", "units": "s", "default": 1.0});
    let factors = &mut stepped["models"]["Box"]["equations"][2]["rhs"]["expr"]["args"];
    let scaled = json!({"op": "*", "args": [0.01, "h"]});
    let factor = json!({"op": "+", "args": [1, scaled]});
    factors.as_array_mut().unwrap().push(factor);
    // The same over bins too, with two unknowns in each, c_ij w_jm z_ijm +
    // z_ijm^3 = 1: a block per bin.
    let mut binned = model.clone();
    binned["index_sets"]["bin"] = json!({"kind": "interval", "size": BINS});
    binned["index_sets"]["part"] = json!({"kind": "interval", "size": 2});
    let m = &mut binned["models"]["Box"];
    let solve = &mut m["equations"][4]["lhs"]["expr"]["args"][0]["args"][0];
    let weight = json!({"op": "index", "args": ["w", "j", "m"]});
    solve["args"].as_array_mut().unwrap().push(weight);
    for (k, e) in m["equations"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        over_bins(e, k > 2);
    }
    for v in ["x", "poor", "c"] {
        m["variables"][v]["shape"] = json!(["cell", "bin"]);
    }
    for v in ["s", "z"] {
        m["variables"][v]["shape"] = json!(["cell", "bin", "part"]);
    }
    let w = json!([[1.0, 2.0], [0.7, 1.0], [30.0, 3.0]]);
    m["variables"]["w"] = json!({"type": "parameter", "shape": ["bin", "part"], "default": w});
    [model, stepped, binned]
}

#[test]
fn every_number_of_places_gives_each_group_alone() {
    let _counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let counted = || [&OWN_PARAMETER_LANES, &LANES_DIFFERED].map(|n| n.load(Ordering::Relaxed));
    let start = counted();
    let [model, stepped, binned] = models();
    let cases = [
        ("own", json!(true), json!(false), false, false, false),
        ("start", json!(true), json!(true), false, false, false),
        (
            "trial",
            json!("subcycle"),
            json!("trial"),
            false,
            false,
            false,
        ),
        (
            "lead",
            json!("subcycle"),
            json!("trial"),
            true,
            false,
            false,
        ),
        (
            "step",
            json!("subcycle"),
            json!("trial"),
            false,
            true,
            false,
        ),
        (
            "blocks",
            json!("subcycle"),
            json!("trial"),
            false,
            false,
            true,
        ),
        (
            "blocks_own",
            json!(true),
            json!("trial"),
            false,
            false,
            true,
        ),
    ];
    for (name, chord, reuse, lead, bound, blocks) in cases {
        let model = match (bound, blocks) {
            (true, _) => &stepped,
            (_, true) => &binned,
            _ => &model,
        };
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("trial_lanes")
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.esm"), serde_json::to_vec(model).unwrap()).unwrap();
        let rc = serde_json::to_vec(&config(chord, reuse, lead, bound, blocks)).unwrap();
        std::fs::write(dir.join("run.json"), rc).unwrap();
        let out = dir.join("plan");
        plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
            .and_then(|p| p.write(&out))
            .unwrap_or_else(|e| panic!("{name}: plan: {e}"));
        let lp = load_plan::<f64>(&out).unwrap_or_else(|e| panic!("{name}: load: {e}"));
        let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None)
            .unwrap_or_else(|e| panic!("{name}: run spec: {e}"));
        spec.set_min_lockstep_lanes(2);
        let run = |rounds: NodeRounds, places: usize, threads: usize| {
            spec.set_node_rounds(rounds);
            spec.set_lanes(places);
            spec.set_threads(threads);
            let from = jacobian_reuse_stats();
            let r = spec
                .forward_with_history(&spec.u0(), &spec.problem.p)
                .unwrap_or_else(|e| panic!("{name}, {places} places: {e}"));
            let bits: Vec<Vec<u64>> = r
                .outputs
                .iter()
                .map(|(t, u)| std::iter::once(t).chain(u).map(|x| x.to_bits()).collect())
                .collect();
            let to = jacobian_reuse_stats();
            let jacobians = (to.0 - from.0, to.1 - from.1);
            (
                bits,
                format!("{:?}", r.tape.records),
                r.rhs_calls,
                jacobians,
            )
        };
        let served = || [direct_served(), ROUND_LANES_SERVED.load(Ordering::Relaxed)];
        let alone = run(NodeRounds::Off, 1, 1);
        for (places, threads) in [(3, 1), (CELLS, 1), (2, 2)] {
            for rounds in [NodeRounds::Direct, NodeRounds::DirectMasked] {
                let before = served();
                let solves = NEWTON_LANES.load(Ordering::Relaxed);
                GROUP_CALL_OBSERVER.set(Some(record));
                let lanes = run(rounds, places, threads);
                GROUP_CALL_OBSERVER.set(None);
                let widths = WIDTHS.take();
                let what = format!("{name}, {rounds:?}, {places} places, {threads} threads");
                assert_eq!(lanes.0, alone.0, "{what}: outputs");
                assert_eq!(lanes.1, alone.1, "{what}: tape");
                assert_eq!(lanes.2, alone.2, "{what}: right-hand sides");
                assert_eq!(lanes.3, alone.3, "{what}: Jacobians formed and reused");
                let solves = NEWTON_LANES.load(Ordering::Relaxed) - solves;
                assert!(solves > 0, "{what}: no solve iterated with others");
                // A masked call is as wide as its batch, of `places` groups or
                // the rest of them (times the blocks of their solves), when lanes have ended, stand elsewhere or
                // have converged.
                if threads == 1 && rounds == NodeRounds::DirectMasked {
                    let batches = (0..CELLS).step_by(places);
                    let batches = batches.map(|g| places.min(CELLS - g));
                    let batches = if blocks {
                        batches.flat_map(|n| [n, BINS * n]).collect()
                    } else {
                        batches.collect()
                    };
                    assert_eq!(widths, batches, "{what}: widths of the calls");
                } else if threads == 1 {
                    assert!(widths.len() > 1, "{what}: {widths:?}");
                }
                let after = served();
                assert!(
                    // The first count is the calling thread's.
                    (threads > 1 || after[0] > before[0]) && after[1] > before[1],
                    "{what}: nothing was served to a batch: {before:?} {after:?}"
                );
            }
        }
        // A call that fails where none of its lanes fails alone ends the run.
        if bound {
            let now = counted();
            assert!(now[0] > start[0] + 2, "{name}");
            // They hold their lengths, in which alone they differ.
            assert_eq!(now[1], start[1], "{name}");
            spec.set_node_rounds(NodeRounds::Direct);
            spec.set_lanes(CELLS);
            spec.set_threads(1);
            TEST_REFUSE_CELL.store(3, Ordering::Relaxed);
            let failed = spec.forward_with_history(&spec.u0(), &spec.problem.p);
            TEST_REFUSE_CELL.store(0, Ordering::Relaxed);
            let e = failed.expect_err("a refused call").to_string();
            assert!(e.contains("succeeded alone"), "{name}: {e}");
        }
    }
}

/// The bits of a lifted run's outputs, its counts of accepted and rejected
/// steps and of right-hand sides, and of Jacobians formed and reused.
type Lifted = (Vec<Vec<u64>>, [u64; 3], (u64, u64));

#[test]
fn groups_of_several_columns_share_calls() {
    let _counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    use earthsci_integrator::lifted::{load_lifted_plan_files_with_array_inputs, LiftedSpec};
    const X: usize = 4;
    let [model, stepped, binned] = models();
    let rates: Vec<Vec<f64>> = (0..X)
        .map(|x| {
            (0..CELLS)
                .map(|i| (0.05 + 0.06 * i as f64) * 1.4f64.powi(x as i32))
                .collect()
        })
        .collect();
    for (name, model, lead, bound, blocks) in [
        ("columns_trial", &model, false, false, false),
        ("columns_lead", &model, true, false, false),
        ("columns_step", &stepped, false, true, false),
        ("columns_blocks", &binned, false, false, true),
    ] {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("trial_lanes")
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut column = model.clone();
        column.as_object_mut().unwrap().remove("solver");
        let mut sets = column["index_sets"].clone();
        sets["x"] = json!({"kind": "interval", "size": X});
        let host = json!({
            "esm": "2.6.0", "metadata": {"name": "Host"}, "index_sets": sets,
            "models": {
                "Box": {"ref": "./column.esm", "model": "Box", "lift_over": ["x"]},
                "Surface": {"variables": {"k": {"type": "parameter", "shape": ["x", "cell"],
                    "default": rates}}, "equations": []}
            },
            "coupling": [{"type": "variable_map", "transform": "param_to_var",
                "from": "Surface.k", "to": "Box.k"}]
        });
        let mut rc = config(json!("subcycle"), json!("trial"), lead, bound, blocks);
        rc["esm_integrator"] = json!("0.2.0");
        rc["model"] = json!("host.esm");
        rc["lifts"] = json!("recorded");
        for (file, v) in [
            ("column.esm", &column),
            ("host.esm", &host),
            ("run.json", &rc),
        ] {
            std::fs::write(dir.join(file), serde_json::to_vec(v).unwrap()).unwrap();
        }
        let files = plan(&dir.join("run.json"), &Options::default(), &AstDiffBands)
            .and_then(|p| p.files())
            .unwrap_or_else(|e| panic!("{name}: plan: {e}"));
        let arrays = ["Box.k".to_string()];
        let loaded =
            load_lifted_plan_files_with_array_inputs::<f64>(&files, &Default::default(), &arrays)
                .unwrap_or_else(|e| panic!("{name}: load: {e}"));
        let mut spec = LiftedSpec::new(loaded, None).unwrap();
        spec.spec.set_min_lockstep_lanes(2);
        let run = |spec: &LiftedSpec<f64>, rounds: NodeRounds, places: usize| -> Lifted {
            spec.spec.set_node_rounds(rounds);
            spec.spec.set_lanes(places);
            let from = jacobian_reuse_stats();
            let r = spec
                .forward()
                .unwrap_or_else(|e| panic!("{name}, {places} places: {e}"));
            let to = jacobian_reuse_stats();
            let bits = (r.outputs.iter())
                .map(|(_, u)| u.iter().map(|x| x.to_bits()).collect())
                .collect();
            let jacobians = (to.0 - from.0, to.1 - from.1);
            (bits, [r.accepted, r.rejected, r.rhs_calls], jacobians)
        };
        let alone = run(&spec, NodeRounds::Off, 1);
        let last = &alone.0.last().unwrap();
        let per = last.len() / X;
        for x in 1..X {
            assert_ne!(last[..per], last[x * per..][..per], "{name}: alike columns");
        }
        for chunk in [1, 3, X] {
            spec.set_chunk(chunk);
            for (rounds, places) in [
                (NodeRounds::Direct, 3),
                (NodeRounds::Direct, CELLS),
                (NodeRounds::DirectMasked, CELLS),
            ] {
                GROUP_CALL_OBSERVER.set(Some(record));
                let lanes = run(&spec, rounds, places);
                GROUP_CALL_OBSERVER.set(None);
                let widths = WIDTHS.take();
                let what = format!("{name}, {rounds:?}, {chunk} columns, {places} places");
                assert_eq!(lanes, alone, "{what}");
                // A column has a lane per group, and in a solve one per block.
                let blocks = if blocks { BINS } else { 1 };
                let widest = widths.last().copied().unwrap_or(0);
                assert_eq!(widest, chunk * places * blocks, "{what}: {widths:?}");
                if rounds == NodeRounds::DirectMasked {
                    let batches = [chunk, X % chunk].into_iter().filter(|&n| n > 0);
                    let batches = batches.flat_map(|n| [n * CELLS, n * CELLS * blocks]);
                    assert_eq!(widths, batches.collect(), "{what}: widths of the calls");
                }
            }
        }
        // One group of one column that cannot go on ends the run with the
        // error it has alone, whichever lanes it shares calls with.
        let mut k = rates[2].clone();
        k[4] = 1e300;
        spec.set(2, json!({"Box.k": k}).as_object().unwrap())
            .unwrap();
        let error = |spec: &LiftedSpec<f64>, rounds: NodeRounds| {
            spec.spec.set_node_rounds(rounds);
            spec.spec.set_lanes(CELLS);
            spec.forward().map(|_| ()).expect_err(name).to_string()
        };
        let alone = error(&spec, NodeRounds::Off);
        for chunk in [1, 3, X] {
            spec.set_chunk(chunk);
            for rounds in [NodeRounds::Direct, NodeRounds::DirectMasked] {
                assert_eq!(error(&spec, rounds), alone, "{name}, {chunk} columns");
            }
        }
    }
}
