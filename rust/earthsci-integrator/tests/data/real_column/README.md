# A real column, for `step_allocations`

One column of a WRF-Chem run over the contiguous United States, 40 levels, with
gas chemistry, aerosol, mixing and emissions in rule mode, in three steps of
600 s. The test counts the allocator calls of its second step. The files are
JSON compressed with zstd:

- `case.json.zst`: the ESM documents and the run config (`run`), by their paths.
- `plan.json.zst`: the files of the plan made from them, by their paths.
- `column.json.zst`: the values the column starts from (`values`), and which of
  them are arrays that each step is given (`arrays`).

## When the plan format changes

The plan is an input of the test, not a statement about the planner: a planner
that writes another plan for these documents does not make it stale. When the
runtime can no longer load or run it, make it again, in `rust/`:

    cargo test --release -p earthsci-integrator --test step_allocations -- --ignored --exact plan_the_real_column

Then run the test, unoptimized, and set `REAL_COLUMN_STILL_MADE` to
the calls it prints:

    cargo test -p earthsci-integrator --test step_allocations -- --ignored --exact a_real_column_makes_no_more_allocator_calls_than_it_may --nocapture

## Where the documents are from

EqWeFiC (MIT license) at commit 3d918a746a36a0e138e9393a0715a463c7b11f32:

1. `validation/wrfchem-column/build_case.sh wrf-chem` makes the case. It takes
   the documents' default values from the output of a WRF-Chem run, so this step
   cannot be repeated from EqWeFiC alone. That is why the documents are here.
2. `examples/conus-chem/column_case.py <case> mx_w_r15.run.json <out> --levels 40 --chem-s 600`
   gives the column its levels and its step.
3. `examples/conus-chem/lift_case.py <case> mx_w_r15.run.json 1 1` lifts it over
   one column.

Then the end of the run was set to 1800 s. The rules and grids under `esd/` are
those of EarthSciDiscretizations (MIT license) at commit
c0d7fa4c371f91448ff0a04f743e2f96cbc12e2e, and the references to them were made
relative.
