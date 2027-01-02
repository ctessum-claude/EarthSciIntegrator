# The values of a lifted plan's cells read from NetCDF files (spec/plan.md
# §7.8, "Parameters given at each macro step"), through EarthSciIO's reader:
# parameters before each macro step, and what the cells start from.
#
# A variable has the name of the state or parameter it holds. In the file its
# dimensions are the record dimension, the lift axes with the first one last
# (fastest), and the variable's own, in the order it declares them; one that
# is the same for every cell leaves the lift axes out.

"""
    CellFile(path, record, axes, lift) -> CellFile

A file of values of a lift's cells. `record` names its record dimension, and
`axes` its dimension for each lift axis, in the order of `lift`, the lift's
`index set => extent`. A dimension with another extent than its axis is
refused.
"""
struct CellFile
    path::String
    record::String
    records::Int
    axes::Vector{Pair{String, Int}}
end
function CellFile(path::AbstractString, record::AbstractString, axes::AbstractVector, lift::AbstractVector{<:Pair})
    bad(m) = throw(ConfigError("$path: $m"))
    isfile(path) || bad("no such file")
    function extent(dim)
        n = EarthSciIO.dim_length(EarthSciIO.NetCDFReader(), path, dim)
        return n === nothing ? bad("no dimension $dim") : n
    end
    length(axes) == length(lift) || bad("$(length(axes)) dimensions for the $(length(lift)) lift axes")
    dims = map(axes, lift) do dim, (set, size)
        n = extent(dim)
        n == size || bad("the dimension $dim has $n elements, and the lift axis $set $size")
        return String(dim) => n
    end
    return CellFile(path, record, extent(record), dims)
end

"""The number of cells in a row of the last lift axis, the unit in which a file is read."""
row_cells(f::CellFile) = prod(last, f.axes[1:(end - 1)]; init = 1)

"""
One variable at one record: its values, a column per cell of the rows read or
one for every cell, and its own extents.
"""
struct CellSlab
    values::Matrix{Float64}          # the variable's elements, column-major, by cell
    own::Vector{Int}
end
"""The values of the `i`th cell of the rows read."""
cell_values(s::CellSlab, i::Integer) = view(s.values, :, size(s.values, 2) == 1 ? 1 : i)

"""
The variables `names` at `record` (from 0) for the cells of the rows `rows`
(from 1) of the last lift axis.
"""
function read_slabs(f::CellFile, names, record::Integer, rows::UnitRange{Int})
    bad(m) = throw(ConfigError("$(f.path): $m"))
    allunique(names) || bad("a variable is named twice")
    isempty(names) && return CellSlab[]
    window(dim) = Dict("dims" => Dict(dim => Dict("slice" => [first(rows) - 1, last(rows)])))
    at = Dict("dim" => f.record, "indices" => [Int(record)])
    lastaxis = first(f.axes[end])
    data = try
        EarthSciIO.read_native(EarthSciIO.NetCDFReader(), f.path; variables = collect(String, names), select = window(lastaxis), records = at)
    catch e
        e isa InterruptException && rethrow()
        bad(sprint(showerror, e))
    end
    return CellSlab[
        haskey(data, n) ? cell_slab(f, n, data[n], length(rows)) : bad("no variable $n") for n in names
    ]
end

function cell_slab(f::CellFile, name, field, rows::Int)
    bad(m) = throw(ConfigError("$(f.path): $name: $m"))
    eltype(field.data) <: AbstractFloat || bad("not of a floating-point type")
    any(isnan, field.data) && bad("holds a missing value (NaN)")
    dims, lift = field.dims, reverse(first.(f.axes))
    at = first(dims, 1) == [f.record] ? 1 : 0
    per_cell = dims[(at + 1):min(at + length(lift), end)] == lift
    nlift = per_cell ? length(lift) : 0
    own = (at + nlift + 1):length(dims)
    wrong = findfirst(d -> d == f.record || d in lift, dims[own])
    wrong === nothing ||
        bad("its dimensions are $dims; $(dims[own][wrong]) belongs in the order $(f.record), $(join(lift, ", ")), then its own")
    extents = Int[size(field.data, k) for k in own]
    # The reader's array has the file's first dimension fastest. Here the
    # variable's own come first, then the cells with the first lift axis
    # fastest, and the record's one element last.
    order = (own..., reverse((at + 1):(at + nlift))..., (1:at)...)
    values = isempty(order) ? vec(field.data) : vec(permutedims(field.data, order))
    cells = per_cell ? rows * row_cells(f) : 1
    return CellSlab(reshape(collect(Float64, values), prod(extents; init = 1), cells), extents)
end

"""Variables of a file at one record (from 0), from which the cells start."""
struct CellStart
    file::CellFile
    names::Vector{String}
    record::Int
    function CellStart(file, names, record)
        0 <= record < file.records || throw(ConfigError("$(file.path): record $record outside $(file.records) records"))
        return new(file, collect(String, names), record)
    end
end

"""
    start_cells(f, parts, ncells)

Call `f(c, values)` for each cell `c` in `1:ncells` with what `parts` give it
to start from, `name => (own extents, elements)`. The files are read a row of
the last lift axis at a time. A variable without a record dimension is the
same at every record; one that two parts give is refused.
"""
function start_cells(f, parts::AbstractVector{CellStart}, ncells::Integer)
    names = String[n for p in parts for n in p.names]
    twice = findfirst(i -> names[i] in view(names, 1:(i - 1)), eachindex(names))
    twice === nothing || throw(ConfigError("$(names[twice]): given by two files"))
    isempty(names) && return nothing
    row = row_cells(first(parts).file)
    for y in 1:(ncells ÷ row)
        slabs = reduce(vcat, [read_slabs(p.file, p.names, p.record, y:y) for p in parts])
        for x in 1:row
            f((y - 1) * row + x, Dict(n => (s.own, cell_values(s, x)) for (n, s) in zip(names, slabs)))
        end
    end
    return nothing
end

"""
    CellSteps(file, names, lens, first, steps)

The parameters `names`, of `lens` elements, that the cells of a run of `steps`
macro steps take from `file` at each of them; the first step takes the record
`first` (from 0). [`fill_cells!`](@ref) reads them. It keeps the rows it read
last, so each worker of a run has one of its own.
"""
mutable struct CellSteps
    const file::CellFile
    const names::Vector{String}
    const lens::Vector{Int}
    const first::Int
    step::Int                        # of the rows held; -1 when none are
    rows::UnitRange{Int}
    slabs::Vector{CellSlab}
    function CellSteps(file, names, lens, first, steps)
        0 <= first <= file.records - steps ||
            throw(ConfigError("$(file.path): $steps steps from record $first on, and it has $(file.records) records"))
        return new(file, collect(String, names), collect(Int, lens), first, -1, 1:0, CellSlab[])
    end
end
CellSteps(s::CellSteps) = CellSteps(s.file, s.names, s.lens, s.first, 0)

"""
    fill_cells!(out, s::CellSteps, step, cells)

Write the parameters of the cells `cells` (from 1) at the macro step `step`
(from 0) into `out`: a column per cell, one parameter after another as they
were named, an array column-major. Whole rows of the last lift axis are read,
and kept until others are asked for.
"""
function fill_cells!(out::AbstractMatrix{Float64}, s::CellSteps, step::Integer, cells::UnitRange{Int})
    size(out) == (sum(s.lens), length(cells)) || throw(DimensionMismatch("$(size(out)) for $(sum(s.lens)) values of $(length(cells)) cells"))
    row = row_cells(s.file)
    rows = fld1(first(cells), row):fld1(last(cells), row)
    if s.step != step || !(rows ⊆ s.rows)
        s.step = -1
        s.slabs = read_slabs(s.file, s.names, s.first + step, rows)
        for (name, slab, n) in zip(s.names, s.slabs, s.lens)
            m = size(slab.values, 1)
            m == n || throw(ConfigError("$(s.file.path): $name: $m values for $n elements"))
        end
        s.step, s.rows = step, rows
    end
    before = (first(s.rows) - 1) * row
    for (i, c) in enumerate(cells)
        at = 0
        for slab in s.slabs
            from = cell_values(slab, c - before)
            copyto!(view(out, (at + 1):(at + length(from)), i), from)
            at += length(from)
        end
    end
    return out
end
