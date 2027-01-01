# Where the runtime's memory comes from

Measuring tools for EarthSciML/EarthSciIntegrator#547 (Linux, x86-64, glibc). Nothing here is built or run by the crate.

- `marks.patch`: for a measuring copy of the sources at 54a734e7 only. It marks where a call, a pass, a node and
  a column end, and gives the example `run_plan` an allocator that can take memory from one region of large blocks:
  `L12_BLOCKS=load` (what loading builds), `run` (what the runs allocate), `all`, `rs` and `rb` (the runs' pieces up to and above 1 kB).
- `trace.c`: a library to preload that records every allocation of some columns by call stack and by how long it lives.
- `sites.py`, `table.py`: name the callers and print the table.
- `lasting.py`: names the owners of the pieces that outlive a request, from a trace of two requests with
  `TRACE_LASTING=1 TRACE_START=1 TRACE_MOST=1024 TRACE_FROM=0 TRACE_TO=6` (pieces up to 1 kB made before the seventh column).
- `blocks.py`: compares the allocator's settings with many processes on one node.
- `thp.c`: which ways of asking for memory land in huge pages.

```
patch -p1 < marks.patch                      # in the measuring copy
CARGO_PROFILE_RELEASE_DEBUG=line-tables-only cargo build --release -p earthsci-integrator --example run_plan
gcc -O2 -shared -fPIC -o trace.so trace.c -ldl
TRACE_OUT=run/trace.txt TRACE_FROM=100 TRACE_TO=120 LD_PRELOAD=$PWD/trace.so run/run_plan ... --serve <plan> < request
python3 sites.py run && python3 table.py run 40 functions
```

`TRACE_FROM` and `TRACE_TO` choose columns in the order they are taken, at one column per call and one thread.
`TRACE_START=1` with both at 0 records from a request's arrival to its first column instead. `run` holds `run_plan` itself, for the line numbers.
