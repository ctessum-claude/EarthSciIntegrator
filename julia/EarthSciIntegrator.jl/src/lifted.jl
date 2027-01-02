# A recorded lift (spec/plan.md §7.8): the plan's entry `lifts`, and what a
# request gives the cells of the lift. A cell is everything the lifted
# components hold at one index of the lift axes, a column say.

"""A parameter of the cell that the components which are not lifted supply."""
struct LiftInput
    name::String
    per_cell::Bool
    value::String                    # the state of the inputs document that holds it
end

"""The entry of a plan's `lifts`: the lift axes, the first one fastest, with their extents, and the inputs document."""
struct LiftEntry
    axes::Vector{Pair{String, Int}}
    components::Vector{String}
    document::Union{Nothing, String}
    inputs::Vector{LiftInput}
end

"""The number of cells of the lift."""
cell_count(lift::LiftEntry) = prod(last, lift.axes; init = 1)

"""The keys of an entry of `lifts` that only a plan with a host has."""
const HOST_LIFT_KEYS = ("host", "pieces", "outputs", "following", "shared_states", "started_states")

"""
    lift_entry(plan) -> LiftEntry

The one entry of `plan["lifts"]`. Refused: a key this runtime does not know,
and what it does not run yet, which is a host (components that are not lifted
and have a state) and the constructs of [`check_lifted_plan`](@ref).
"""
function lift_entry(plan::AbstractDict)
    bad(m) = throw(ConfigError("lifts: $m"))
    entries = plan["lifts"]
    (entries isa AbstractVector && length(entries) == 1 && only(entries) isa AbstractDict) || bad("not a list of one entry")
    entry = only(entries)
    known = ("axes", "components", "inputs", HOST_LIFT_KEYS...)
    unknown = sort!(String[k for k in keys(entry) if !(k in known)])
    isempty(unknown) || bad("the entry `$(first(unknown))`, which this runtime does not know")
    any(k -> haskey(entry, k), HOST_LIFT_KEYS) && throw(
        UnsupportedError(
            "the plan has components with a state that are not lifted (spec/plan.md §7.8, \"A host\"), which this runtime " *
                "does not run beside a recorded lift yet (EarthSciML/EarthSciIntegrator#377)"
        )
    )
    axes = Pair{String, Int}[]
    for a in get(entry, "axes", [])
        (a isa AbstractDict && Set(keys(a)) == Set(("index_set", "size"))) || bad("an axis is not `index_set` and `size`")
        n = a["size"]
        (n isa Integer && n > 0) || bad("the axis $(a["index_set"]) has the size $n")
        push!(axes, String(a["index_set"]) => Int(n))
    end
    isempty(axes) && bad("no axes")
    check_lifted_plan(plan)
    components = String[c for c in get(entry, "components", [])]
    inputs = get(entry, "inputs", nothing)
    inputs === nothing && return LiftEntry(axes, components, nothing, LiftInput[])
    when = get(inputs, "evaluated", nothing)
    when == "start" || bad("inputs are evaluated at `$when`, which this runtime does not know without a host")
    given = LiftInput[LiftInput(n, x["per_cell"], x["value"]) for (n, x) in inputs["parameters"]]
    return LiftEntry(axes, components, String(inputs["document"]), sort!(given; by = x -> x.name))
end

"""Refuses what a run of a lifted plan does not take (spec/plan.md §7.8)."""
function check_lifted_plan(plan::AbstractDict)
    step = get(plan, "step", nothing)
    limits = step isa AbstractDict ? get(step, "limits", nothing) : nothing
    for (what, present) in (
            "step.limits" => !(limits === nothing || isempty(limits)),
            "restart files" => get(plan, "restart", nothing) !== nothing,
            "an adjoint" => plan_adjoint(plan, get(plan, "adjoint", nothing)) !== nothing,
            "the xla_step backend" => get(plan, "backend", nothing) == "xla_step",
            "output to Zarr (the Rust runtime writes it)" => haskey(plan, "output"),
        )
        present && throw(UnsupportedError("$what in a run of a lifted plan (spec/plan.md §7.8)"))
    end
    return nothing
end

"""
    GivenSteps(steps, extents_of, ncells, nsteps)

The parameters a request's `steps` holds for each macro step: for each step a
list with one object of parameters for each cell, every object with the names
of the first. [`fill_cells!`](@ref) reads them, as it does a file's. It keeps
nothing between calls, so the workers of a run can share one.
"""
struct GivenSteps
    steps::Vector{Any}
    names::Vector{String}
    extents::Vector{Vector{Int}}
    lens::Vector{Int}
end
function GivenSteps(steps, extents_of, ncells::Integer, nsteps::Integer)
    steps isa AbstractVector || throw(ConfigError("steps: not a list with one entry for each macro step"))
    length(steps) == nsteps || throw(ConfigError("inputs for $(length(steps)) steps, and the run has $nsteps"))
    for (k, cells) in enumerate(steps)
        n = cells isa AbstractVector ? length(cells) : 0
        n == ncells || throw(ConfigError("step $(k - 1): $n cells, and the lift has $ncells"))
    end
    names = String[]
    for (k, cells) in enumerate(steps), (c, values) in enumerate(cells)
        bad(m) = throw(ConfigError("step $(k - 1), cell $c: $m"))
        values isa AbstractDict || bad("its values are not an object")
        k == c == 1 && (names = sort!(String[n for n in keys(values)]))
        (length(values) == length(names) && all(n -> haskey(values, n), names)) || bad("not the parameters of the first cell")
    end
    extents = Vector{Int}[extents_of(n) for n in names]
    return GivenSteps(steps, names, extents, Int[prod(e; init = 1) for e in extents])
end
"""The steps of a request that gives the cells nothing after the start."""
GivenSteps() = GivenSteps(Any[], String[], Vector{Int}[], Int[])

function fill_cells!(out::AbstractMatrix{Float64}, s::GivenSteps, step::Integer, cells::UnitRange{Int})
    width = sum(s.lens; init = 0)
    size(out) == (width, length(cells)) || throw(DimensionMismatch("$(size(out)) for $width values of $(length(cells)) cells"))
    width == 0 && return out
    for (i, c) in enumerate(cells)
        bad(m) = throw(ConfigError("step $step, cell $c: $m"))
        at = 0
        for (name, extents) in zip(s.names, s.extents)
            shape, x = try
                flatten_default(s.steps[step + 1][c][name])
            catch e
                e isa ConfigError || rethrow()
                bad("$name: $(e.msg)")
            end
            shape == extents || bad("$name: expected shape $extents, got $shape")
            copyto!(view(out, (at + 1):(at + length(x)), i), x)
            at += length(x)
        end
    end
    return out
end

"""
    CellRequest

What one line asks of a served lifted plan: the values the cells start from,
those they take at each macro step, and where the results go.
"""
struct CellRequest
    # One object of values for each cell, or the files that hold them.
    start::Union{Vector{Any}, Vector{CellStart}}
    steps::Union{GivenSteps, CellSteps}
    json::Union{Nothing, String}
    cells_json::Union{Nothing, String}
end

"""
    cell_request(req, lift, extents_of, nsteps) -> CellRequest

Read a request of a served lifted plan, in the forms of the Rust runtime's
`run_plan --serve`: `{"cells": [{name: value, ...}, ...], "steps": [...]}`,
the values every cell starts from, the first lift axis fastest, and such a
list for each of the `nsteps` macro steps; or, in place of both, `"files":
{"record": <dimension>, "axes": [<dimension of each lift axis>, ...], "start":
[{"path", "names", "first"}, ...], "steps": {"path", "names", "first"}}`.
Results go to the file `json`, the whole field, or to `cells_json`, a line per
cell and output time. `extents_of(name)` is the shape of a parameter that a
step may set; it refuses any other name.
"""
function cell_request(req, lift::LiftEntry, extents_of, nsteps::Integer)
    req isa AbstractDict || throw(ConfigError("request: not a JSON object"))
    given(key) = get(req, key, nothing) !== nothing
    function path(key)
        given(key) || return nothing
        req[key] isa AbstractString || throw(ConfigError("$key: not a file name"))
        return String(req[key])
    end
    json, cells_json = path("json"), path("cells_json")
    json === nothing || cells_json === nothing || throw(ConfigError("a request takes json or cells_json, not both"))
    given("values") && throw(ConfigError("values: the plan has a recorded lift, and its cells take their values from `cells` or `files`"))
    if given("files")
        for key in ("cells", "steps")
            given(key) && throw(ConfigError("a request takes files or $key, not both"))
        end
        return CellRequest(request_files(req["files"], lift, extents_of, nsteps)..., json, cells_json)
    end
    cells, n = get(req, "cells", nothing), cell_count(lift)
    found = cells isa AbstractVector ? length(cells) : 0
    found == n || throw(ConfigError("values for $found cells, and the lift has $n"))
    wrong = findfirst(x -> !(x isa AbstractDict), cells)
    wrong === nothing || throw(ConfigError("cell $wrong: its values are not an object"))
    steps = given("steps") ? GivenSteps(req["steps"], extents_of, n, nsteps) : GivenSteps()
    return CellRequest(Vector{Any}(cells), steps, json, cells_json)
end

function request_files(files, lift::LiftEntry, extents_of, nsteps::Integer)
    bad(m) = throw(ConfigError("files: $m"))
    files isa AbstractDict || bad("not an object")
    function names(x, key)
        list = get(x, key, nothing)
        (list isa AbstractVector && all(n -> n isa AbstractString, list)) || bad("$key is not a list of names")
        return String[n for n in list]
    end
    function first_record(part)
        x = get(part, "first", 0)
        (x isa Integer && !(x isa Bool) && x >= 0) || bad("invalid first record $x")
        return Int(x)
    end
    record = get(files, "record", nothing)
    record isa AbstractString || bad("no record")
    axes = names(files, "axes")
    function open_file(part)
        path = part isa AbstractDict ? get(part, "path", nothing) : nothing
        path isa AbstractString || bad("no path")
        return CellFile(path, record, axes, lift.axes)
    end
    parts = something(get(files, "start", nothing), [])
    parts isa AbstractVector || bad("start is not a list")
    start = CellStart[CellStart(open_file(x), names(x, "names"), first_record(x)) for x in parts]
    part = get(files, "steps", nothing)
    part === nothing && return start, GivenSteps()
    file, given = open_file(part), names(part, "names")
    lens = Int[prod(extents_of(n); init = 1) for n in given]
    return start, CellSteps(file, given, lens, first_record(part), nsteps)
end

"""The index of the cell `c` (from 1) on each lift axis, the first one fastest."""
cell_indices(lift::LiftEntry, c::Integer) = collect(Int, Tuple(CartesianIndices(Tuple(last.(lift.axes)))[c]))

"""
Write the state `u` of the cell `c` at the time `t` as one line of JSON, each
state of `variables` (`name => places in u`) column-major.
"""
function write_cell_json(io::IO, lift::LiftEntry, variables, t, c::Integer, u)
    fin(x) = isfinite(x) ? x : nothing
    states = OrderedDict{String, Any}(n => [fin(u[j]) for j in at] for (n, at) in variables)
    JSON.json(io, OrderedDict("t" => t, "cell" => cell_indices(lift, c), "states" => states))
    return println(io)
end
