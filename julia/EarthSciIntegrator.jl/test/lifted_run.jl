# Runs of a recorded lift (spec/plan.md §7.8): every cell has the bits of the
# plan run for it alone, with one worker or several. The plan is the cell's own
# plan, as the Julia planner writes it, with the entry `lifts` added: a plan of
# a lift has the same documents (§7.8).

using EarthSciIntegrator
using Test
import JSON
using SHA: sha256
@isdefined(REPO) || include("paths.jl")

const LU = EarthSciIntegrator
const _LU_X, _LU_Y, _LU_N = 3, 2, 6

# The plan of the column of tests/wasm/lifted_steps alone, its `q` starting at
# the array parameter `profile`.
function _lu_cell(dir; schedule, duration = 1)
    mkpath(dir)
    column = JSON.parsefile(joinpath(REPO, "tests", "wasm", "lifted_steps", "column.esm"))
    delete!(column["models"]["Column"]["variables"], "start")
    column["models"]["Column"]["equations"][end]["rhs"] = "profile"
    write(joinpath(dir, "column.esm"), JSON.json(column))
    config = JSON.parsefile(joinpath(REPO, "tests", "wasm", "lifted_steps", "run.json"))
    delete!(config, "lifts")
    config["esm_integrator"] = string(LU.SPEC_VERSION)
    config["model"] = "column.esm"
    config["time"]["duration"] = duration
    config["schedule"] = Dict("sequence" => schedule)
    write(joinpath(dir, "run.json"), JSON.json(config))
    LU.write_plan(LU.plan(joinpath(dir, "run.json")), joinpath(dir, "plan"))
    return joinpath(dir, "plan")
end

# That plan as one of a lift over x and y, whose other components supply the
# parameters `inputs` (name => a shaped parameter's default, and whether it is
# one value per cell).
function _lu_lifted(cell, dir; inputs = Dict())
    cp(cell, dir)
    plan = JSON.parsefile(joinpath(dir, "plan.json"))
    entry = Dict{String, Any}(
        "axes" => [Dict("index_set" => "x", "size" => _LU_X), Dict("index_set" => "y", "size" => _LU_Y)],
        "components" => ["Column"]
    )
    if !isempty(inputs)
        names = sort!(collect(keys(inputs)))
        frozen, source, equations = Dict(), Dict(), []
        for (i, n) in enumerate(names)
            shape, value = inputs[n]
            own = isempty(shape) ? Dict() : Dict("shape" => shape)
            frozen["frozen_$i"] = merge(Dict("type" => "unknown", "default" => 0.0), own)
            source["p$i"] = merge(Dict("type" => "parameter", "default" => value), own)
            push!(equations, Dict("lhs" => Dict("op" => "D", "args" => ["FrozenEval.frozen_$i"], "wrt" => "t"), "rhs" => "Surface.p$i"))
        end
        sets = Dict(n => Dict("kind" => "interval", "size" => k) for (n, k) in ("x" => _LU_X, "y" => _LU_Y, "lev" => 3))
        document = Dict(
            "esm" => "2.6.0", "metadata" => Dict("name" => "inputs"), "index_sets" => sets, "models" => Dict(
                "FrozenEval" => Dict("variables" => frozen, "equations" => equations),
                "Surface" => Dict("variables" => source, "equations" => [])
            )
        )
        rel = "derived/lift.1.inputs.esm"
        write(joinpath(dir, rel), JSON.json(document))
        plan["derived"][rel] = Dict("kind" => "lift_inputs", "sha256" => bytes2hex(sha256(read(joinpath(dir, rel)))))
        entry["inputs"] = Dict(
            "document" => rel, "evaluated" => "start", "parameters" => Dict(
                n => Dict("per_cell" => "x" in first(inputs[n]), "value" => "FrozenEval.frozen_$i") for (i, n) in enumerate(names)
            )
        )
    end
    plan["esm_integrator"] = string(LU.LIFTS_VERSION)
    plan["lifts"] = [entry]
    write(joinpath(dir, "plan.json"), JSON.json(plan))
    return dir
end

const _LU_SOLVE = Dict(
    "solve" => "balance", "unknowns" => ["Column.w"],
    "method" => Dict("newton" => Dict(), "converged" => Dict("residual" => 1.0e-12), "maxiter" => 50)
)
_lu_chem(control) = merge(Dict("leaf" => "chem", "alg" => "Rodas4"), control)
const _LU_ADAPTIVE = Dict("control" => Dict("dt0" => 0.01, "abstol" => 1.0e-8, "reltol" => 1.0e-8))
const _LU_MIXING = Dict("leaf" => "mixing", "alg" => "SSPRK33", "dt" => 0.05)

_lu_bits(x) = reinterpret(UInt64, collect(Float64, x))
_lu_profile(c, k = 0) = [0.1 + 0.02c + 0.01i + 0.005k for i in 1:3]
_lu_values(c) = Dict{String, Any}(
    "Column.flux" => 0.05c, "Column.profile" => _lu_profile(c), "Column.mix" => 0.1 + 0.02c, "Column.T" => [1.0, 0.5c, 2.0]
)

# The outputs `(t, states by cell)` of a request.
function _lu_run(S, request)
    extents_of(n) = LU.cell_place(S.cell, n).extents
    out = Tuple{Float64, Matrix{Float64}}[]
    r = LU.cell_request(JSON.parse(JSON.json(request)), S.lift, extents_of, length(S.cell.run.bounds) - 1)
    counts = LU.serve_cells!((t, u) -> push!(out, (t, copy(u))), S, r)
    return out, counts
end

@testset "a lifted run is each cell's run alone: $label" for (label, chem) in (
        "an adaptive leaf" => _lu_chem(_LU_ADAPTIVE),
        "grouped levels" => Dict("subcycle" => _lu_chem(_LU_ADAPTIVE), "limits" => [Dict("max" => 0.1)], "resolution" => "none", "group" => ["lev"]),
    )
    mktempdir() do dir
        cell = _lu_cell(joinpath(dir, "cell"); schedule = [_LU_SOLVE, chem, _LU_MIXING])
        lifted = _lu_lifted(cell, joinpath(dir, "lifted"))
        alone, counted = [], [0, 0, 0]
        for c in 1:_LU_N
            run = LU.serve_run!(LU.PlanServer(cell), _lu_values(c))
            push!(alone, run.outputs)
            counted .+= (run.accepted, run.rejected, run.nf)
        end
        # Cells differ in the steps they take, or the test shows nothing.
        @test length(unique(x -> last(x)[2], alone)) == _LU_N
        for workers in (1, 4)
            S = LU.LiftedServer(lifted; workers)
            # Twice: a run starts afresh, whatever the one before left.
            for _ in 1:2
                out, counts = _lu_run(S, Dict("cells" => _lu_values.(1:_LU_N)))
                @test first.(out) == first.(alone[1])
                @test all(_lu_bits(u[:, c]) == _lu_bits(alone[c][i][2]) for (i, (_, u)) in enumerate(out), c in 1:_LU_N)
                @test collect(counts) == counted
            end
            # The plan's own values, which the run before does not change.
            out, _ = _lu_run(S, Dict("cells" => [Dict() for _ in 1:_LU_N]))
            plain = LU.serve_run!(LU.PlanServer(cell), Dict()).outputs[end][2]
            @test all(_lu_bits(out[end][2][:, c]) == _lu_bits(plain) for c in 1:_LU_N)
        end
    end
end

# The plan `one` of a single macro step, as plans that start at each of `times`.
function _lu_starting(one, dir, times)
    return map(enumerate(times)) do (k, t)
        at = joinpath(dir, "one-$k")
        cp(one, at)
        plan = JSON.parsefile(joinpath(at, "plan.json"))
        length = plan["time"]["end"] - plan["time"]["start"]
        plan["time"]["start"], plan["time"]["end"] = t, t + length
        write(joinpath(at, "plan.json"), JSON.json(plan))
        return at
    end
end

# The last state of a chain of runs of one step each, the `k`-th by
# `servers[k]` with the values `given(k - 1)` over `values`, from the state `u`.
function _lu_chain(servers, u, values, given)
    for (k, s) in enumerate(servers)
        state = Dict{String, Any}(n => u[dofs] for (n, dofs) in s.dofs)
        u = copy(LU.serve_run!(s, merge(values, state, given(k - 1))).u)
    end
    return u
end

# With fixed steps nothing but the state passes from one macro step to the
# next, so a run is a chain of runs of one step each that start at the run's own
# times. Started at time 0, a chain may differ in the last bits: the last step
# of a leaf has the size `min(h, t_stop - t)` (spec/methods.md §10), whose
# rounding depends on `t`. With steps that are powers of two it does not. Both
# hold for the cell's plan run alone as for the lift.
@testset "a cell takes the values of each step, leaf steps of $dt" for dt in (0.05, 0.0625)
    mktempdir() do dir
        schedule = [_LU_SOLVE, _lu_chem(Dict("dt" => dt)), merge(_LU_MIXING, Dict("dt" => dt))]
        cell = _lu_cell(joinpath(dir, "cell"); schedule)
        one = _lu_cell(joinpath(dir, "one"); schedule, duration = 0.25)
        lifted = _lu_lifted(cell, joinpath(dir, "lifted"))
        alone = LU.PlanServer(cell)
        moved = LU.PlanServer.(_lu_starting(one, dir, 0.25 .* (0:3)))
        from_zero = fill(LU.PlanServer(one), 4)

        runs = map(c -> deepcopy(LU.serve_run!(alone, _lu_values(c))), 1:_LU_N)
        chained(servers, c) = _lu_chain(servers, runs[c].u0, _lu_values(c), _ -> Dict{String, Any}())
        @test all(_lu_bits(chained(moved, c)) == _lu_bits(runs[c].u) for c in 1:_LU_N)
        @test all(_lu_bits(chained(from_zero, c)) == _lu_bits(runs[c].u) for c in 1:_LU_N) == (dt == 0.0625)

        given(k, c) = Dict{String, Any}("Column.flux" => 0.05c + 0.3k, "Column.profile" => _lu_profile(c, k))
        want = [_lu_chain(moved, runs[c].u0, _lu_values(c), k -> given(k, c)) for c in 1:_LU_N]
        steps = [[given(k, c) for c in 1:_LU_N] for k in 0:3]
        S = LU.LiftedServer(lifted; workers = 2, array_parameters = ["Column.profile"])
        request = Dict("cells" => _lu_values.(1:_LU_N), "steps" => steps)
        out, _ = _lu_run(S, request)
        @test all(_lu_bits(out[end][2][:, c]) == _lu_bits(want[c]) for c in 1:_LU_N)
        # A cell given its own values again at each step is the run without them.
        again = [[filter(x -> first(x) in ("Column.flux", "Column.profile"), _lu_values(c)) for c in 1:_LU_N] for _ in 0:3]
        for r in (Dict("cells" => _lu_values.(1:_LU_N)), Dict("cells" => _lu_values.(1:_LU_N), "steps" => again))
            still, _ = _lu_run(S, r)
            @test all(_lu_bits(still[end][2][:, c]) == _lu_bits(runs[c].u) for c in 1:_LU_N)
        end

        # The same through the served form, in both files.
        whole, lines = joinpath(dir, "whole.json"), joinpath(dir, "lines.json")
        input = IOBuffer(
            join(
                JSON.json.(
                    [
                        merge(request, Dict("json" => whole)), merge(request, Dict("cells_json" => lines)),
                        Dict("cells" => []), Dict("cells" => [Dict("Column.none" => 1) for _ in 1:_LU_N]),
                        merge(request, Dict("steps" => [[Dict("Column.T" => [1, 2, 3]) for _ in 1:_LU_N] for _ in 0:3])),
                    ]
                ), "\n"
            )
        )
        output = IOBuffer()
        LU.serve_plan(lifted; input, output, diagnostics = IOBuffer(), workers = 2, array_parameters = ["Column.profile"])
        replies = JSON.parse.(split(String(take!(output)), '\n'; keepempty = false))
        @test [r["ok"] for r in replies] == [true, true, false, false, false]
        @test occursin("values for 0 cells, and the lift has 6", replies[3]["error"])
        @test occursin("cell x = 1, y = 1: Column.none", replies[4]["error"])
        @test occursin("Column.T: a state", replies[5]["error"])
        field = JSON.parsefile(whole)
        cells = JSON.parse.(eachline(lines))
        @test field["t"] == first.(out)
        @test [x["cell"] for x in cells[1:_LU_N]] == [[x, y] for y in 1:_LU_Y for x in 1:_LU_X]
        for (name, dofs) in S.cell.dofs, (i, (t, u)) in enumerate(out)
            # The lift axes first, then the variable's own.
            @test field["states"][name][i] == vec(permutedims(u[dofs, :]))
            for c in 1:_LU_N
                line = cells[(i - 1) * _LU_N + c]
                @test (line["t"], line["states"][name]) == (t, u[dofs, c])
            end
        end
    end
end

@testset "other components supply a cell's parameters" begin
    mktempdir() do dir
        cell = _lu_cell(joinpath(dir, "cell"); schedule = [_LU_SOLVE, _lu_chem(_LU_ADAPTIVE), _LU_MIXING])
        flux = [[0.01, 3.43], [0.07, 24.01], [0.49, 168.07]]
        half = [[_lu_profile(x + 3y) for y in 1:_LU_Y] for x in 1:_LU_X]
        mix = 0.3
        lifted = _lu_lifted(
            cell, joinpath(dir, "lifted"); inputs = Dict(
                "Column.flux" => (["x", "y"], flux), "Column.profile" => (["x", "y", "lev"], half), "Column.mix" => (String[], mix)
            )
        )
        for array_parameters in (nothing, String[])
            S = LU.LiftedServer(lifted; workers = 2, array_parameters)
            out, _ = _lu_run(S, Dict("cells" => [c == 5 ? Dict("Column.flux" => 1.5) : Dict() for c in 1:_LU_N]))
            for c in 1:_LU_N
                x, y = LU.cell_indices(S.lift, c)
                values = Dict("Column.flux" => c == 5 ? 1.5 : flux[x][y], "Column.profile" => half[x][y], "Column.mix" => mix)
                @test _lu_bits(out[end][2][:, c]) == _lu_bits(LU.serve_run!(LU.PlanServer(cell), values).u)
            end
        end
        path = joinpath(lifted, "derived", "lift.1.inputs.esm")
        write(path, read(path, String) * "\n")
        @test_throws "stale" LU.LiftedServer(lifted)
    end
end

@testset "what a lifted run refuses" begin
    mktempdir() do dir
        cell = _lu_cell(joinpath(dir, "cell"); schedule = [_LU_SOLVE, _lu_chem(_LU_ADAPTIVE), _LU_MIXING])
        lifted = _lu_lifted(cell, joinpath(dir, "lifted"))
        @test_throws "one cell of a recorded lift" build_plan_run(lifted)
        @test_throws "one cell of a recorded lift" LU.PlanServer(lifted)
        @test_throws "no recorded lift" LU.LiftedServer(cell)
        @test_throws "workers = 2" serve_plan(cell; input = IOBuffer(), workers = 2)
        @test_throws "at least one" LU.LiftedServer(lifted; workers = 0)
        # A failure names the first cell that fails, however many work.
        for workers in (1, 4)
            S = LU.LiftedServer(lifted; workers)
            cells = [Dict("Column.T" => c in (3, 5) ? [1.0e200, 1, 1] : [1, 1, 1]) for c in 1:_LU_N]
            @test_throws "cell x = 3, y = 1: " _lu_run(S, Dict("cells" => cells))
        end
        S = LU.LiftedServer(lifted; array_parameters = String[])
        steps = [[Dict("Column.profile" => [1, 2, 3]) for _ in 1:_LU_N] for _ in 0:3]
        @test_throws "the plan was loaded to set" _lu_run(S, Dict("cells" => [Dict() for _ in 1:_LU_N], "steps" => steps))
    end
end
