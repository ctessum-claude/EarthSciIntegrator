//! M4 stage A: gradients with respect to parameters through planned
//! operators (spec/plan.md §6.6, spec/operator-interface.md §8.3). Each M2
//! case below is planned with its M1 case's `adjoint` (the functional's
//! variable qualified by the model), run, and checked: the gradient equals
//! the hand-written M1 gradient, central differences of the frozen-tape map
//! agree (spec/adjoint.md §7.2), and the tape replays bitwise (§7.4).

use earthsci_integrator::config::RunConfig;
use earthsci_integrator::conformance::{check_fd, check_replay, Outcome};
use earthsci_integrator::planned::load_plan;
use earthsci_integrator::schedule::RunSpec;
use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn cases(path: &str) -> Vec<Value> {
    let v: Value =
        serde_json::from_str(&std::fs::read_to_string(repo().join(path)).unwrap()).unwrap();
    v["cases"].as_array().unwrap().clone()
}

fn pass(o: Outcome, what: &str) {
    match o {
        Outcome::Pass(m) => println!("{what}: {m}"),
        other => panic!("{what}: {other:?}"),
    }
}

fn close(a: f64, b: f64, rtol: f64) -> bool {
    (a - b).abs() <= rtol * a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
}

/// The M2 case `id` with its M1 case's adjoint: planned, loaded and run
/// forward; then its gradient checks.
fn planned_gradient(id: &str, rtol: f64) {
    let m2 = cases("tests/conformance/m2/cases.json");
    let m1 = cases("tests/conformance/m1/cases.json");
    let c2 = m2.iter().find(|c| c["id"] == id).unwrap();
    let c1 = m1.iter().find(|c| c["id"] == id[3..]).unwrap();
    let model = c2["layout"][0].as_str().unwrap().split('.').next().unwrap();
    let mut adj = c1["run_config"]["adjoint"].clone();
    for k in ["sum", "mean"] {
        if let Some(v) = adj["functional"].get(k).and_then(Value::as_str) {
            adj["functional"][k] = Value::from(format!("{model}.{v}"));
        }
    }
    let mut rc = c2["run_config"].clone();
    rc["adjoint"] = adj.clone();
    // The model path is relative to the cases file (spec/toy-problems.md §4.2).
    let base = Path::new(env!("CARGO_TARGET_TMPDIR")).join("adjoint_m4");
    let cfgdir = base.join("m2");
    std::fs::create_dir_all(&cfgdir).unwrap();
    let toys = base.join("toys");
    if !toys.exists() {
        std::fs::create_dir_all(&toys).unwrap();
        for e in std::fs::read_dir(repo().join("tests/conformance/toys")).unwrap() {
            let e = e.unwrap();
            if e.file_type().unwrap().is_file() {
                std::fs::copy(e.path(), toys.join(e.file_name())).unwrap();
            }
        }
    }
    let rcpath = cfgdir.join(format!("{id}.json"));
    std::fs::write(&rcpath, serde_json::to_string(&rc).unwrap()).unwrap();
    let dir = base.join(id);
    let _ = std::fs::remove_dir_all(&dir);
    let opts = Options {
        time: Some(serde_json::json!({"start": c2["tspan"][0], "end": c2["tspan"][1]})),
    };
    plan(&rcpath, &opts, &AstDiffBands)
        .and_then(|p| p.write(&dir))
        .unwrap_or_else(|e| panic!("{id}: plan: {e}"));
    assert!(dir.join("derived").read_dir().unwrap().any(|e| e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .ends_with(".vjp.esm")));
    let lp = load_plan::<f64>(&dir).unwrap_or_else(|e| panic!("{id}: load: {e}"));
    let pj: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    let rcrun = RunConfig::from_value(&serde_json::json!({
        "esm_integrator": "0.1.0", "model": "model.esm",
        "schedule": pj["schedule"], "step": pj["step"], "adjoint": adj,
    }))
    .unwrap();
    let spec = RunSpec::<f64>::with_problem(lp.problem, &rcrun, lp.tspan, None)
        .unwrap_or_else(|e| panic!("{id}: run spec: {e}"));
    let (u0, p) = (spec.u0(), spec.problem.p.clone());
    let run = spec.forward(&u0, &p).unwrap_or_else(|e| panic!("{id}: forward: {e}"));
    let g = spec.gradient(&run, &p).unwrap();
    // The hand-written M1 case.
    let rc1 = RunConfig::from_value(&c1["run_config"]).unwrap();
    let t1 = c1["tspan"].as_array().unwrap();
    let spec1 = RunSpec::<f64>::new(&rc1, (t1[0].as_f64().unwrap(), t1[1].as_f64().unwrap()), None)
        .unwrap();
    let (u01, p1) = (spec1.u0(), spec1.problem.p.clone());
    let run1 = spec1.forward(&u01, &p1).unwrap();
    let g1 = spec1.gradient(&run1, &p1).unwrap();
    for (k, n) in spec.problem.param_names.iter().enumerate() {
        let short = n.split_once('.').map_or(n.as_str(), |x| x.1);
        let k1 = spec1
            .problem
            .param_names
            .iter()
            .position(|x| x == short)
            .unwrap_or_else(|| panic!("{id}: M1 has no parameter {short}"));
        assert!(
            close(g.p[k], g1.p[k1], rtol),
            "{id}: dJ/d{n} = {} planned, {} hand-written",
            g.p[k],
            g1.p[k1]
        );
    }
    for (a, b) in g.u0.iter().zip(&g1.u0) {
        assert!(close(*a, *b, rtol), "{id}: u0 gradient {:?} vs {:?}", g.u0, g1.u0);
    }
    pass(check_fd(&spec, &run, &g, 1e-6, &[1e-3, 1e-4, 1e-5]), &format!("{id} fd"));
    pass(check_replay(&spec, &run, &u0, &p), &format!("{id} replay"));
}

#[test]
fn planned_parameter_gradients() {
    for (id, rtol) in [
        ("m2.forced_decay.Tsit5.gradient", 1e-12),
        ("m2.forced_decay.Kvaerno3.gradient", 1e-10),
        ("m2.forced_decay.Theta.gradient", 1e-12),
        ("m2.forced_decay.IMEXEuler.gradient", 1e-12),
        ("m2.van_der_pol.stiff.TRBDF2.adaptive", 1e-6),
        ("m2.van_der_pol.stiff.Kvaerno4.adaptive", 1e-6),
    ] {
        planned_gradient(id, rtol);
    }
}
