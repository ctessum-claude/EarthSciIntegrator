//! Spans of handed-on observeds that cross a map (spec/plan.md §6.14, "Maps
//! a span crosses" and "Values that stay"), on the plan fixture
//! handed_across_maps: the plan whose span crosses the map and the plan
//! without the pass give the same bits, whatever the map changes, and the
//! handed document is evaluated again only where it changed something.

use earthsci_integrator::planned::load_plan;
use earthsci_integrator::profile;
use earthsci_integrator::schedule::{NodeRounds, RunSpec};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn golden(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/plans/fixtures/handed_across_maps")
        .join(format!("{case}.golden"))
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// What a run starts from in place of the plan's defaults.
#[derive(Clone, Copy)]
struct Start {
    a: [f64; 3],
    least: f64,
    dose: f64,
}

/// A run's output bits, its groups' substeps, and the evaluations of its handed
/// document, a shared call counted for each group it served.
fn run(dir: &Path, start: Start, rounds: NodeRounds) -> (Vec<u64>, u64, u64) {
    let lp = load_plan::<f64>(dir).unwrap_or_else(|e| panic!("load: {e}"));
    let spec = RunSpec::<f64>::with_problem(lp.problem, &lp.run_config, lp.tspan, None).unwrap();
    spec.set_node_rounds(rounds);
    let (mut u, mut p) = (spec.u0().to_vec(), spec.problem.p.to_vec());
    for (&j, a) in lp.state_dofs["Box.a"].iter().zip(start.a) {
        u[j] = a;
    }
    for (name, value) in [("Box.least", start.least), ("Box.dose", start.dose)] {
        let names = &spec.problem.param_names;
        p[names.iter().position(|n| n == name).unwrap()] = value;
    }
    profile::reset();
    profile::set_enabled(true);
    let out = spec.forward(&u, &p).unwrap();
    profile::set_enabled(false);
    let report = profile::report();
    let evaluations = |of: &str| -> u64 {
        (report["documents"].as_array().unwrap().iter())
            .filter(|d| d["document"].as_str().unwrap().contains(of))
            .map(|d| d["served"].as_u64().unwrap())
            .sum()
    };
    let bits = out.outputs.iter().flat_map(|(_, u)| u);
    // The map runs once in every substep of a group.
    let bits = bits.map(|x| x.to_bits()).collect();
    (bits, evaluations("seed.map"), evaluations("handed"))
}

#[test]
fn the_plan_evaluates_the_document_again_after_the_map() {
    let plan = read(&golden("crossed").join("plan.json"));
    let [span] = plan["handed"].as_array().unwrap().as_slice() else {
        panic!("one span: {}", plan["handed"]);
    };
    assert_eq!(span["from"], 0);
    assert_eq!(span["again"], json!([0]));
    assert_eq!(span["observeds"], json!(["Box.rate", "Box.square"]));
    let readers = span["readers"].as_object().unwrap();
    assert_eq!(
        readers["derived/seed.map.esm"],
        json!({"Box.square": "Box.square"})
    );
    for reader in ["decay.rhs", "note.map", "share.limit"] {
        assert_eq!(
            readers[&format!("derived/{reader}.esm")],
            json!({"Box.rate": "Box.rate"})
        );
    }
}

/// One evaluation per substep at its start, and one more for each substep and
/// group whose state the map changed.
#[test]
fn the_values_stay_where_the_map_changed_nothing() {
    let default = Start {
        a: [0.05, 1.0, 2.0],
        least: 0.01,
        dose: 0.5,
    };
    for (what, start, changed) in [
        (
            "nothing",
            Start {
                least: 0.0,
                ..default
            },
            Some(0),
        ),
        ("one group", default, None),
        (
            "every group",
            Start {
                least: 1e3,
                dose: 1e-3,
                ..default
            },
            Some(u64::MAX),
        ),
        // -0.0 + 0.0 is 0.0, once: the map finds 0.0 from then on.
        (
            "the sign of a zero",
            Start {
                a: [-0.0, 1.0, 2.0],
                dose: 0.0,
                ..default
            },
            Some(1),
        ),
    ] {
        let mut by_cells = None;
        for rounds in [NodeRounds::Off, NodeRounds::Direct] {
            let (bits, substeps, evaluations) = run(&golden("crossed"), start, rounds);
            let (apart, steps_apart, none) = run(&golden("apart"), start, rounds);
            assert!(bits == apart, "{what}: the results differ");
            assert!(substeps > 10, "{what}");
            assert_eq!((substeps, none), (steps_apart, 0), "{what}");
            let again = evaluations - substeps;
            match changed {
                Some(n) => assert_eq!(again, n.min(substeps), "{what}"),
                None => assert!(
                    0 < again && again < substeps,
                    "{what}: {again} of {substeps}"
                ),
            }
            let by = by_cells.get_or_insert((bits.clone(), evaluations));
            assert_eq!(*by, (bits, evaluations), "{what}");
        }
    }
}

#[test]
fn a_position_that_is_no_crossed_map_is_refused() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("handed_across_maps");
    for (again, error) in [
        (json!([2]), "again does not list children"),
        (json!([1, 0]), "again does not list children"),
        (json!(["0"]), "again does not list children"),
    ] {
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("derived")).unwrap();
        for e in std::fs::read_dir(golden("crossed").join("derived")).unwrap() {
            let e = e.unwrap();
            std::fs::copy(e.path(), dir.join("derived").join(e.file_name())).unwrap();
        }
        let mut plan = read(&golden("crossed").join("plan.json"));
        plan["handed"][0]["again"] = again.clone();
        std::fs::write(dir.join("plan.json"), serde_json::to_vec(&plan).unwrap()).unwrap();
        let Err(e) = load_plan::<f64>(&dir) else {
            panic!("{again}: the plan loaded");
        };
        assert!(e.to_string().contains(error), "{again}: {e}");
    }
}
