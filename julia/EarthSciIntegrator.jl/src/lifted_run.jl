# The run of a recorded lift (spec/plan.md §7.8): one cell's plan, taken through
# each macro step for one cell after another by workers that each hold a run of
# their own. Between two steps a cell is its column of the field's matrices and
# what the schedule keeps between steps.

"""The value of a parameter or state as a list of its elements, column-major. `shape` is `nothing` where only their number is known."""
struct FlatValue
    shape::Union{Nothing, Vector{Int}}
    values::Vector{Float64}
end
flatten_default(x::FlatValue) = (x.shape, x.values)

"""`x` as a document writes a default: a number, or arrays nested with the first index outermost."""
document_default(x) = x
function document_default(x::FlatValue)
    isempty(x.shape) && return only(x.values)
    nested(a) = ndims(a) == 1 ? collect(a) : [nested(selectdim(a, 1, i)) for i in axes(a, 1)]
    return nested(reshape(x.values, x.shape...))
end

"""
    CellPlace

Where a parameter that a cell may have for itself lives in a worker: the
elements `p` of the parameter vector, or the stored array parameter `array`.
`baked` is the one value of a scalar that a document was built with (D229).
"""
struct CellPlace
    name::String
    p::UnitRange{Int}
    array::Union{Nothing, String}
    extents::Vector{Int}
    baked::Union{Nothing, Float64}
end
CellPlace(name, p, array, extents) = CellPlace(name, p, array, extents, nothing)

"""What the schedule keeps for a cell from one macro step to the next, apart from its state and parameters."""
struct CellMemory
    controllers::Dict{String, ControllerState}
    units::Dict{String, Any}
    frozen::Dict{String, Vector{Any}}
    groups::Dict{String, Any}
    every::Dict{String, Float64}
end
CellMemory(run::Run) = CellMemory(
    Dict{String, ControllerState}(id => copy(c) for (id, c) in run.controllers), scope_checkpoint(run),
    frozen_checkpoint(run), groups_checkpoint(run), copy(run.every_last)
)

"""Give `run` what its schedule kept at `m`, or with `nothing` what a run starts with."""
function restore_memory!(run::Run, m::Union{Nothing, CellMemory})
    restore_frozen!(run, m === nothing ? Dict() : m.frozen, split_frozen_operators(run))
    run.controllers = m === nothing ?
        Dict{String, ControllerState}(id => ControllerState(l.tab.controller) for (id, l) in run.leaves) :
        Dict{String, ControllerState}(id => copy(c) for (id, c) in m.controllers)
    restore_groups!(run, m === nothing ? Dict() : m.groups)
    for (id, l) in run.leaves
        l.scope === nothing && continue
        m === nothing ? reset!(l.scope) : restore!(l.scope, m.units[id])
    end
    run.every_last = m === nothing ? Dict{String, Float64}() : copy(m.every)
    return nothing
end

"""
    CellField

The cells of a run, a column of each matrix for a cell: the states `u`, the
parameter vectors `p` as the last macro step left them, the array parameters
`arrays` that differ between cells (`array_rows` gives each one's rows), the
values `start` that solves start from (spec/methods.md §7, `warm_start`
`"initial"`) at the states `start_dofs`, and the held inputs' values at the
start of the run (§5.4.1) of each operator that holds any.
"""
struct CellField
    u::Matrix{Float64}
    p::Matrix{Float64}
    arrays::Matrix{Float64}
    array_rows::Vector{Pair{String, UnitRange{Int}}}
    start::Matrix{Float64}
    start_dofs::Vector{Int}
    held::Vector{Any}
    memory::Vector{Union{Nothing, CellMemory}}
end

"""A worker of a lifted run: a run of the cell's plan of its own, and the macro step's given values of one cell."""
mutable struct CellWorker
    const run::Run
    const pp::PlanProblem
    const last_changeable::Vector{Int}
    given::Matrix{Float64}
end
CellWorker(run::Run, pp::PlanProblem) = CellWorker(run, pp, run_arrays(run).last_changeable, zeros(0, 1))

"""
    LiftedServer(dir; workers = 1, array_parameters = nothing, kwargs...) -> LiftedServer

Load the plan of a recorded lift in `dir` for [`serve_cells!`](@ref), with
`workers` cells at a time, each on a task of its own. The documents are built
once; further workers bind them again. `array_parameters` names the array
parameters that requests set ([`serve_plan`](@ref)); those the plan's inputs
document gives need no name. The other options are [`PlanServer`](@ref)'s.
"""
struct LiftedServer
    lift::LiftEntry
    cell::PlanServer
    workers::Vector{CellWorker}
    # The array parameters as the plan has them.
    defaults::Dict{String, Vector{Float64}}
    # What the components that are not lifted give each cell.
    inputs::Vector{Pair{LiftInput, FlatValue}}
end
function LiftedServer(dir::AbstractString; workers::Integer = 1, array_parameters = nothing, kwargs...)
    workers >= 1 || throw(ConfigError("workers = $workers: at least one"))
    plan = JSON.parsefile(joinpath(dir, "plan.json"))
    haskey(plan, "lifts") || throw(ConfigError("the plan has no recorded lift (spec/plan.md §7.8)"))
    check_plan_entries(plan; lifted = true)
    haskey(plan, "forcing") && throw(UnsupportedError("a lifted component fed by data (spec/plan.md §7.8)"))
    lift = lift_entry(plan)
    inputs = lift_inputs(dir, plan, lift, PassBuilds(get(kwargs, :passes, nothing)))
    if array_parameters !== nothing
        supplied = String[i.name for (i, x) in inputs if !isempty(x.shape)]
        array_parameters = union(String[String(n) for n in array_parameters], supplied)
    end
    cache = Dict{Any, Any}()
    cell = PlanServer(dir; array_parameters, cache, lifted = true, kwargs...)
    all_workers = [CellWorker(cell.run, cell.pp)]
    for _ in 2:workers
        named = cell.named === nothing ? true : cell.named
        push!(all_workers, CellWorker(build_plan_run(dir; array_parameters = named, cache, lifted = true, initial_fill = SERVE_UNSET, kwargs...)...))
    end
    defaults = Dict{String, Vector{Float64}}(n => a.values for (n, a) in cell.pp.arrays)
    return LiftedServer(lift, cell, all_workers, defaults, inputs)
end

"""
The values of the cell's parameters that the components which are not lifted
supply, from the plan's inputs document, evaluated once at the run's start.
"""
function lift_inputs(dir, plan, lift::LiftEntry, builds)
    rel = lift.document
    rel === nothing && return Pair{LiftInput, FlatValue}[]
    bad(m) = throw(ConfigError("$rel: $m"))
    path = joinpath(dir, rel)
    isfile(path) || bad("missing from the plan directory")
    entry = get(plan["derived"], rel, nothing)
    entry === nothing && bad("the plan lists no such derived document")
    bytes2hex(sha256(read(path))) == entry["sha256"] || bad("does not match the plan's hash (the plan is stale)")
    t0, tf = Float64(plan["time"]["start"]), Float64(plan["time"]["end"])
    flat = EarthSciAST.flatten(EarthSciAST.load_path(path))
    prob = build_problem(builds, flat, (t0, tf); fill = 0.0, compiler = :native, program_build = true, note = false)
    prog = EarthSciAST.rhs_program(prob)
    du = zeros(length(prob.u0))
    EarthSciAST.rhs!(
        du, prog, EarthSciAST.rhs_workspace(prog), zeros(length(du)), zeros(EarthSciAST.tile_layout(prog).n_aux),
        EarthSciAST.parameter_vector(prog), t0, EarthSciAST.default_forcing_set(prog)
    )
    # Through `Any`: nothing is compiled for the type of one document's program.
    slots = program_slots(Ref{Any}(prog)[])
    lead = last.(lift.axes)
    return map(lift.inputs) do input
        at = block_slots(slots, input.value)
        at === nothing && bad("it has no state $(input.value) for $(input.name)")
        shape = collect(Int, last(slots.blocks[input.value]))
        if input.per_cell
            first(shape, length(lead)) == lead ||
                bad("$(input.value) has the extents $shape, which do not start with the lift axes' $lead")
            shape = shape[(length(lead) + 1):end]
        end
        return input => FlatValue(shape, du[at])
    end
end

"""The part of the cell `c` of an input's values, whose lift axes come first."""
function cell_input(lift::LiftEntry, input::LiftInput, x::FlatValue, c::Integer)
    input.per_cell || return x
    return FlatValue(x.shape, x.values[c:cell_count(lift):end])
end

"""Where the parameter `name` of the cell lives; refused for a name that is none a request may set."""
function cell_place(s::PlanServer, name::AbstractString)
    haskey(s.dofs, name) && throw(ConfigError("$name: a state, which a macro step does not give"))
    if haskey(s.pindex, name)
        resolve_baked_defaults!(s.pp.baked_defaults, s.pp.pending_baked_defaults, s.run.tspan, name)
        i = s.pindex[name]
        return CellPlace(name, i:i, nothing, Int[], get(s.pp.baked_defaults, name, nothing))
    end
    extents = get(s.pp.array_extents, name, nothing)
    if extents === nothing || (s.named !== nothing && !(name in s.named))
        throw(ConfigError("$name is no scalar parameter of the cell, nor an array parameter the plan was loaded to set (`array_parameters`, D265)"))
    end
    haskey(s.pp.arrays, name) && return CellPlace(name, 1:0, name, extents)
    r = increment_range(s.pp.prob.pnames, name, prod(extents; init = 1))
    r === nothing && throw(ConfigError("$name is no array parameter a document reads"))
    return CellPlace(name, r, nothing, extents)
end

"""
The cells of a run at its start: `each(f)` calls `f(c, values)` with the values
of each cell, and `names` holds every name they give.
"""
function CellField(S::LiftedServer, names, each)
    s, n = S.cell, cell_count(S.lift)
    run = s.run
    arrays = sort!(String[x for x in names if haskey(s.pp.arrays, x)])
    array_rows, rows = Pair{String, UnitRange{Int}}[], 0
    for x in arrays
        k = length(s.pp.arrays[x].values)
        push!(array_rows, x => (rows + 1):(rows + k))
        rows += k
    end
    dofs = sort!(unique!(reduce(vcat, (collect(Int, i.dofs) for i in values(run.prob.algebraic)); init = Int[])))
    F = CellField(
        zeros(length(s.u0), n), zeros(length(s.p), n), zeros(rows, n), array_rows, zeros(length(dofs), n), dofs,
        Vector{Any}(nothing, n), Vector{Union{Nothing, CellMemory}}(nothing, n)
    )
    holders = values_of_held(s.pp.prob)
    each() do c, given
        v = read_values(s, given)
        u = initial_with_defaults(s, v.defaults, v.given, v.buffers)
        for (name, x) in v.given
            u[s.dofs[name]] = x
        end
        check_initial_state(run.prob, u)
        changed = false
        for (name, r) in array_rows
            x = haskey(v.stored, name) ? first(v.stored[name]) : S.defaults[name]
            F.arrays[r, c] = x
            changed |= set_array!(s.pp.arrays[name], x)
        end
        changed && forget_arrays!(s.pp)
        F.held[c] = Any[held_values(op.held, u, v.p, run.tspan[1]) for op in holders]
        F.u[:, c], F.p[:, c], F.start[:, c] = u, v.p, u[dofs]
    end
    return F
end

"""
    step_cell!(w, F, places, c, k, ta, tb)

Take the cell `c` of `F` through the macro step `k` (from 0), from `ta` to
`tb`, in the worker `w`, whose `given` holds the values the cell takes at this
step for the parameters at `places`. It is the macro step of a run of the cell
alone.
"""
function step_cell!(w::CellWorker, F::CellField, places::Vector{CellPlace}, c::Int, k::Int, ta::Float64, tb::Float64)
    run = w.run
    p, changed, at = F.p[:, c], false, 0
    for (name, r) in F.array_rows
        any(x -> x.array == name, places) || (changed |= set_array!(w.pp.arrays[name], view(F.arrays, r, c)))
    end
    for x in places
        n = prod(x.extents; init = 1)
        from = view(w.given, (at + 1):(at + n), 1)
        x.baked === nothing || from[1] === x.baked ||
            throw(ConfigError("$(x.name) is baked into a compiled plan document at $(x.baked) and cannot be changed to $(from[1])"))
        x.array === nothing ? copyto!(view(p, x.p), from) : (changed |= set_array!(w.pp.arrays[x.array], from))
        at += n
    end
    changed && forget_arrays!(w.pp)
    for (op, held) in zip(values_of_held(w.pp.prob), F.held[c])
        op.held.initial = held
    end
    run.p, run.pcur = p, nothing
    run.u0[F.start_dofs] = view(F.start, :, c)
    restore_memory!(run, F.memory[c])
    empty!(run.pending_outputs)
    run.tape = Tape()
    mode = ForwardMode(run.tape, run.controllers)
    # The array parameters are those of this cell and step only (D261).
    u = with_run_arrays(RunArrays(_next_param_id(), w.last_changeable)) do
        outer = enter_step_scope!(p)
        try
            advance_node!(run, ExecCtx(k, tb - ta, Dict{String, Int}(), mode), run.root, F.u[:, c], ta, tb)
        finally
            leave_step_scope!(outer)
        end
    end
    F.u[:, c] = u
    F.p[:, c] = _params(run, mode)
    F.memory[c] = CellMemory(run)
    return nothing
end

# The rows a file's reader keeps are one worker's.
worker_steps(s::CellSteps) = CellSteps(s)
worker_steps(s::GivenSteps) = s

"""
    serve_cells!(save, S::LiftedServer, req::CellRequest) -> NamedTuple

Run the plan for every cell of the lift from the values of `req`, and call
`save(t, u)` at the start and at each output time with the states of the whole
field, a column per cell, which the next step changes in place. Each cell gets
the result of the plan run for it alone, whatever the number of workers. A
failure is that of the first cell that fails at the first step where one does.
Returns the steps accepted and rejected and the right-hand sides evaluated, of
all cells.
"""
function serve_cells!(save, S::LiftedServer, req::CellRequest)
    n, run = cell_count(S.lift), S.cell.run
    for w in S.workers
        w.run.accepted = w.run.rejected = w.run.nf = 0
        # An earlier request's values are not kept.
        any([set_array!(a, S.defaults[x]) for (x, a) in w.pp.arrays]) && forget_arrays!(w.pp)
    end
    inputs(c) = Dict{String, Any}(i.name => cell_input(S.lift, i, x, c) for (i, x) in S.inputs)
    places = CellPlace[cell_place(S.cell, x) for x in req.steps.names]
    given = req.start isa Vector{CellStart} ? String[x for p in req.start for x in p.names] :
        String[String(x) for values in req.start for x in keys(values)]
    names = union(Set{String}(given), (i.name for (i, _) in S.inputs))
    F = CellField(
        S, names, function (f)
            one(c, values) = in_cell(() -> f(c, merge!(inputs(c), values)), S.lift, c)
            return if req.start isa Vector{CellStart} && !isempty(given)
                start_cells(req.start, n) do c, values
                    one(c, Dict{String, Any}(x => FlatValue(nothing, collect(v)) for (x, (_, v)) in values))
                end
            else
                empty_start = req.start isa Vector{CellStart}
                foreach(c -> one(c, empty_start ? Dict{String, Any}() : req.start[c]), 1:n)
            end
        end
    )
    save(run.tspan[1], F.u)
    sources = [k == 1 ? req.steps : worker_steps(req.steps) for k in eachindex(S.workers)]
    width = sum(req.steps.lens; init = 0)
    foreach(w -> (w.given = zeros(width, 1)), S.workers)
    reading = ReentrantLock()
    for k in 0:(length(run.bounds) - 2)
        ta, tb = run.bounds[k + 1], run.bounds[k + 2]
        next, failed = Threads.Atomic{Int}(1), Threads.Atomic{Int}(n + 1)
        errors = Vector{Any}(nothing, length(S.workers))
        function work(j)
            w = S.workers[j]
            while true
                c = Threads.atomic_add!(next, 1)
                # Cells are handed out in order, so every one before a
                # failure is still taken, and the first failure is reported.
                c <= n && c < failed[] || return
                try
                    in_cell(S.lift, c) do
                        width == 0 || lock(() -> fill_cells!(w.given, sources[j], k, c:c), reading)
                        step_cell!(w, F, places, c, k, ta, tb)
                    end
                catch e
                    Threads.atomic_min!(failed, c)
                    errors[j] = (c, e, catch_backtrace())
                    return
                end
            end
            return
        end
        if length(S.workers) == 1
            work(1)
        else
            @sync for j in eachindex(S.workers)
                Threads.@spawn work(j)
            end
        end
        found = filter(!isnothing, errors)
        isempty(found) || throw(argmin(first, found)[2])
        insorted(tb, run.output_times) && save(tb, F.u)
    end
    total(f) = sum(w -> getfield(w.run, f), S.workers)
    return (accepted = total(:accepted), rejected = total(:rejected), nf = total(:nf))
end

"""`f()`, an error of which names the cell `c`."""
function in_cell(f, lift::LiftEntry, c::Integer)
    return try
        f()
    catch e
        at = "cell " * join(("$x = $i" for ((x, _), i) in zip(lift.axes, cell_indices(lift, c))), ", ") * ": "
        e isa RunFailure && throw(RunFailure(e.retcode, at * e.msg, e.fixed_step))
        e isa ConfigError && throw(ConfigError(at * e.msg))
        rethrow()
    end
end

"""
Write `outputs` (`t => states`, a column per cell) as [`write_states_json`](@ref)
does, every state over the whole field: the lift axes first, then its own.
"""
function write_field_json(path::AbstractString, variables, outputs)
    fin(x) = isfinite(x) ? x : nothing
    states = OrderedDict{String, Any}(
        name => [[fin(u[j, c]) for j in at for c in axes(u, 2)] for (_, u) in outputs] for (name, at) in variables
    )
    open(path, "w") do io
        JSON.json(io, OrderedDict("t" => [t for (t, _) in outputs], "states" => states))
    end
    return nothing
end

"""Run one request, a line of JSON already parsed, and write the files it names."""
function serve_cells_json!(S::LiftedServer, req)
    run = S.cell.run
    extents_of(name) = cell_place(S.cell, name).extents
    r = cell_request(req, S.lift, extents_of, length(run.bounds) - 1)
    variables = sort!([name => dofs for (name, dofs) in run.prob.variables]; by = first)
    if r.cells_json !== nothing
        return open(r.cells_json, "w") do io
            serve_cells!(S, r) do t, u
                foreach(c -> write_cell_json(io, S.lift, variables, t, c, view(u, :, c)), axes(u, 2))
            end
        end
    end
    outputs = Pair{Float64, Matrix{Float64}}[]
    counts = serve_cells!((t, u) -> r.json === nothing || push!(outputs, t => copy(u)), S, r)
    r.json === nothing || write_field_json(r.json, variables, outputs)
    return counts
end
