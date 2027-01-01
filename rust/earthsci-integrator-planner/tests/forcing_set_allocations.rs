//! A forcing set is made with one list of buffers: its allocator calls do
//! not grow with the number of slots it fills.
#![cfg(not(target_arch = "wasm32"))]

use earthsci_ast::{rhs_program, Compiler, DataProvider, ProblemOptions};
use earthsci_integrator_planner::numeric::{
    esm_problem_unset_initial, Dofs, FixedProvider, Forcing, Program,
};
use serde_json::{json, Map};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

struct Counting;

thread_local! {
    static CALLS: Cell<u64> = const { Cell::new(0) };
}

fn count() {
    CALLS.with(|c| c.set(c.get() + 1));
}

// SAFETY: every call is the system allocator's, which is given what it was.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count();
        System.realloc(ptr, layout, size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// A program that reads `n` data-fed fields and one array parameter `w`.
fn program(n: usize) -> Program {
    let field = |k: usize| format!("s{k}");
    let mut variables = Map::from_iter([
        (
            "x".to_string(),
            json!({"type": "unknown", "shape": ["cell"], "default": 0.0}),
        ),
        (
            "w".to_string(),
            json!({"type": "parameter", "shape": ["cell"], "default": [1.0, 2.0]}),
        ),
    ]);
    for k in 0..n {
        let update = json!({"kind": "data", "source": "Field",
                            "from": {"file_variable": field(k)}});
        variables.insert(
            field(k),
            json!({"type": "parameter", "shape": ["cell"], "default": 0.5, "update": update}),
        );
    }
    let read: Vec<String> = (0..n).map(field).chain(["w".to_string()]).collect();
    let doc = json!({
        "esm": "2.6.0", "metadata": {"name": "forcing-set-allocations"},
        "index_sets": {"cell": {"kind": "interval", "size": 2}},
        "data_sources": {"Field": {
            "kind": "static", "source": {"url_template": "field.nc"},
            "metadata": {"esio_format": "netcdf"}
        }},
        "models": {"M": {
            "variables": variables,
            "equations": [{"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                           "rhs": {"op": "+", "args": read}}]
        }}
    });
    let options = || {
        let provider = |k: usize| -> Result<(String, Box<dyn DataProvider>), String> {
            let values = FixedProvider::new(&[2], vec![0.5, 0.5])?;
            Ok((format!("M.{}", field(k)), Box::new(values)))
        };
        Ok(ProblemOptions {
            compiler: Some(Compiler::Native),
            runtime_array_parameters: true.into(),
            providers: (0..n).map(provider).collect::<Result<_, String>>()?,
            ..Default::default()
        })
    };
    let problem = esm_problem_unset_initial((&doc).into(), (0.0, 1.0), options, 0.0).unwrap();
    let dofs = Dofs::from_shapes([("M.x".into(), vec![2])]);
    Program::from_program(rhs_program(&problem).unwrap(), &dofs).unwrap()
}

/// The allocator calls of one set for a new forcing, once the program has
/// made more sets than it keeps.
fn calls(n: usize) -> u64 {
    let prog = program(n);
    let values: Arc<[f64]> = [3.0, 4.0].into();
    let forcing = || {
        let fields = (0..n).map(|k| (format!("M.s{k}"), Arc::clone(&values)));
        Forcing::new(BTreeMap::from_iter(fields))
    };
    let mut last = 0;
    for _ in 0..12 {
        let f = forcing();
        let before = CALLS.get();
        let set = prog.forcing_set(&f).unwrap();
        last = CALLS.get() - before;
        assert_eq!(set.slots().len(), n + 1);
        for (k, slot) in set.slots().iter().enumerate() {
            let want = if slot.name == "M.w" {
                [1.0, 2.0]
            } else {
                [3.0, 4.0]
            };
            assert_eq!(set.buffer(k), want, "{}", slot.name);
        }
    }
    last
}

#[test]
fn a_forcing_set_takes_as_many_allocator_calls_for_any_number_of_slots() {
    assert_eq!(calls(2), calls(16));
}
