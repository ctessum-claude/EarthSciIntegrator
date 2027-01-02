# The entry `lifts` of a plan and the requests of a served lifted plan
# (spec/plan.md §7.8), in the forms of the Rust runtime's `run_plan --serve`.

using EarthSciIntegrator
using Test
import JSON

const LR = EarthSciIntegrator

_lr_plan(entry = (); more...) = Dict{String, Any}(
    "lifts" => Any[
        merge(
            Dict{String, Any}(
                "axes" => [Dict("index_set" => "x", "size" => 3), Dict("index_set" => "y", "size" => 2)],
                "components" => ["Column"]
            ), Dict{String, Any}(entry)
        ),
    ], (String(k) => v for (k, v) in more)...
)

@testset "the entry of a recorded lift" begin
    lift = LR.lift_entry(_lr_plan())
    @test lift.axes == ["x" => 3, "y" => 2]
    @test (lift.components, lift.document, lift.inputs) == (["Column"], nothing, [])
    @test LR.cell_count(lift) == 6
    @test [LR.cell_indices(lift, c) for c in (1, 3, 4, 6)] == [[1, 1], [3, 1], [1, 2], [3, 2]]

    inputs(when) = Dict(
        "document" => "derived/lift.1.inputs.esm", "evaluated" => when, "parameters" => Dict(
            "Column.profile" => Dict("per_cell" => false, "value" => "FrozenEval.frozen_2"),
            "Column.flux" => Dict("per_cell" => true, "value" => "FrozenEval.frozen_1")
        )
    )
    lift = LR.lift_entry(_lr_plan(["inputs" => inputs("start")]))
    @test lift.document == "derived/lift.1.inputs.esm"
    @test [(x.name, x.per_cell, x.value) for x in lift.inputs] ==
        [("Column.flux", true, "FrozenEval.frozen_1"), ("Column.profile", false, "FrozenEval.frozen_2")]

    refused(E, text, plan) = @test_throws ["$E", text] LR.lift_entry(plan)
    for key in LR.HOST_LIFT_KEYS
        refused(LR.UnsupportedError, "that are not lifted", _lr_plan([key => Dict()]))
    end
    refused(LR.ConfigError, "the entry `cells`", _lr_plan(["cells" => 6]))
    refused(LR.ConfigError, "evaluated at `piece`", _lr_plan(["inputs" => inputs("piece")]))
    refused(LR.ConfigError, "no axes", _lr_plan(["axes" => []]))
    refused(LR.ConfigError, "the size 0", _lr_plan(["axes" => [Dict("index_set" => "x", "size" => 0)]]))
    refused(LR.ConfigError, "`index_set` and `size`", _lr_plan(["axes" => [Dict("index_set" => "x")]]))
    refused(LR.ConfigError, "one entry", Dict("lifts" => []))
    refused(LR.UnsupportedError, "step.limits", _lr_plan(; step = Dict("dt" => 1, "limits" => [Dict()])))
    refused(LR.UnsupportedError, "restart", _lr_plan(; restart = Dict()))
    refused(LR.UnsupportedError, "adjoint", _lr_plan(; adjoint = Dict()))
    refused(LR.UnsupportedError, "adjoint", _lr_plan(; output = Dict("adjoint" => Dict())))
    refused(LR.UnsupportedError, "xla_step", _lr_plan(; backend = "xla_step"))
    refused(LR.UnsupportedError, "Zarr", _lr_plan(; output = Dict("streams" => [])))
    @test LR.lift_entry(_lr_plan(; step = Dict("dt" => 1, "limits" => []), backend = "host")).axes == lift.axes
end

@testset "requests of a recorded lift" begin
    lift = LR.lift_entry(_lr_plan())
    shapes = Dict("Column.k" => Int[], "Column.q" => [2, 3])
    extents_of(n) = get(() -> throw(LR.ConfigError("$n is no parameter a step sets")), shapes, n)
    # A request as a line of text, read with a run of two steps.
    request(x) = LR.cell_request(JSON.parse(JSON.json(x)), lift, extents_of, 2)
    cells = [Dict("Column.k" => c) for c in 1:6]
    q(k, c) = [[100k + 10c + i + j / 10 for j in 1:3] for i in 1:2]
    steps = [[Dict("Column.q" => q(k, c), "Column.k" => c) for c in 1:6] for k in 0:1]

    r = request(Dict("cells" => cells, "steps" => steps, "cells_json" => "out.jsonl"))
    @test [x["Column.k"] for x in r.start] == 1:6
    @test (r.json, r.cells_json) == (nothing, "out.jsonl")
    @test (r.steps.names, r.steps.lens) == (["Column.k", "Column.q"], [1, 6])
    for k in 0:1, range in (1:6, 2:4, 5:5)
        out = LR.fill_cells!(zeros(7, length(range)), r.steps, k, range)
        # An array column-major: its first index fastest.
        @test out == reduce(hcat, [vcat(c, [q(k, c)[i][j] for j in 1:3 for i in 1:2]) for c in range])
    end
    r = request(Dict("cells" => cells, "json" => "out.json"))
    @test (r.json, r.cells_json, r.steps.names) == ("out.json", nothing, [])
    @test size(LR.fill_cells!(zeros(0, 6), r.steps, 0, 1:6)) == (0, 6)
    # Steps that give no parameter.
    @test isempty(request(Dict("cells" => cells, "steps" => [[Dict() for _ in 1:6] for _ in 1:2])).steps.names)

    refused(text, x) = @test_throws ["ConfigError", text] request(x)
    refused("not a JSON object", [1])
    refused("not both", Dict("cells" => cells, "json" => "a", "cells_json" => "b"))
    refused("json: not a file name", Dict("cells" => cells, "json" => 1))
    refused("cells take their values", Dict("values" => Dict("Column.k" => 1)))
    refused("values for 0 cells, and the lift has 6", Dict())
    refused("values for 5 cells, and the lift has 6", Dict("cells" => cells[1:5]))
    refused("cell 2: its values are not an object", Dict("cells" => [cells[1], 3, cells[3:6]...]))
    refused("inputs for 1 steps, and the run has 2", Dict("cells" => cells, "steps" => steps[1:1]))
    refused("not a list with one entry", Dict("cells" => cells, "steps" => Dict()))
    refused("step 1: 5 cells", Dict("cells" => cells, "steps" => [steps[1], steps[2][1:5]]))
    other(x) = Dict("cells" => cells, "steps" => [steps[1], [steps[2][1:3]..., x, steps[2][5:6]...]])
    refused("step 1, cell 4: its values are not an object", other(0))
    refused("step 1, cell 4: not the parameters of the first cell", other(Dict("Column.k" => 1)))
    refused("step 1, cell 4: not the parameters of the first cell", other(Dict("Column.k" => 1, "Column.r" => 1)))
    refused("Column.r is no parameter", Dict("cells" => cells, "steps" => [[Dict("Column.r" => 1) for _ in 1:6] for _ in 1:2]))
    bad = request(other(Dict("Column.k" => 1, "Column.q" => [[1, 2], [3, 4], [5, 6]])))
    @test LR.fill_cells!(zeros(7, 3), bad.steps, 1, 1:3)[1, :] == 1:3
    @test_throws "step 1, cell 4: Column.q: expected shape [2, 3], got [3, 2]" LR.fill_cells!(zeros(7, 1), bad.steps, 1, 4:4)

    # Files: the reader is tested in cell_file.jl; here the forms and refusals.
    files(more...) = Dict("files" => merge(Dict{String, Any}("record" => "step", "axes" => ["x", "y"]), Dict{String, Any}(more...)))
    r = request(files())
    @test (r.start, r.steps.names) == ([], [])
    refused("files or cells, not both", merge(files(), Dict("cells" => cells)))
    refused("files or steps, not both", merge(files(), Dict("steps" => steps)))
    refused("files: no record", files("record" => nothing))
    refused("files: axes is not a list of names", files("axes" => "x"))
    refused("files: start is not a list", files("start" => Dict()))
    refused("files: no path", files("start" => [Dict("names" => [])]))
    refused("files: no path", files("steps" => Dict("names" => [])))
    refused("no such file", files("start" => [Dict("path" => "none.nc", "names" => [])]))
    refused("files: not an object", Dict("files" => "none.nc"))
end

@testset "a cell's states as a line of JSON" begin
    lift = LR.lift_entry(_lr_plan())
    io = IOBuffer()
    LR.write_cell_json(io, lift, ["Column.a" => [2, 3], "Column.b" => [1]], 0.5, 5, [1.0, 2.0, NaN])
    line = String(take!(io))
    @test count('\n', line) == 1
    @test JSON.parse(line) == Dict("t" => 0.5, "cell" => [2, 2], "states" => Dict("Column.a" => [2.0, nothing], "Column.b" => [1.0]))
end
