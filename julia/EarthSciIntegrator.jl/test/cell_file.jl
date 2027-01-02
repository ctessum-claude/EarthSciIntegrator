# The values of a lifted plan's cells from a NetCDF file (spec/plan.md §7.8),
# as rust/earthsci-integrator/tests/lifted_runtime.rs tests them.

using EarthSciIntegrator
using Test

const CF = EarthSciIntegrator

"""
A NetCDF file (the classic format with 64-bit offsets) of `Float64` variables:
each with its name, its dimensions as places in `dims`, and its values, the
last dimension fastest.
"""
function _cf_netcdf(path, dims, vars)
    word(io, n) = write(io, hton(UInt32(n)))
    function name(io, s)
        word(io, sizeof(s))
        write(io, s)
        return foreach(_ -> write(io, 0x00), 1:mod(-sizeof(s), 4))
    end
    function header(begins)
        io = IOBuffer()
        write(io, "CDF\x02", UInt32(0))
        word(io, 10)
        word(io, length(dims))
        for (d, n) in dims
            name(io, d)
            word(io, n)
        end
        foreach(_ -> word(io, 0), 1:2)
        word(io, 11)
        word(io, length(vars))
        for ((v, on, x), at) in zip(vars, begins)
            name(io, v)
            word(io, length(on))
            foreach(d -> word(io, d - 1), on)
            foreach(_ -> word(io, 0), 1:2)
            word(io, 6)
            word(io, 8 * length(x))
            write(io, hton(UInt64(at)))
        end
        return take!(io)
    end
    at = length(header(zeros(Int, length(vars))))
    begins = Int[]
    for (_, on, x) in vars
        @assert length(x) == prod(d -> dims[d][2], on; init = 1)
        push!(begins, at)
        at += 8 * length(x)
    end
    open(path, "w") do io
        write(io, header(begins))
        foreach(v -> foreach(x -> write(io, hton(Float64(x))), v[3]), vars)
    end
    return path
end

@testset "a file supplies the cells of a lift" begin
    X, Y, L, M, RECORDS = 3, 2, 4, 2, 5
    # Each value says its record, cell, level and band, all from 0.
    val(k, c, l, m = 0) = 1000.0k + 100c + 10l + m
    each(f, r...) = vec([f(reverse(i)...) for i in Iterators.product(reverse(r)...)])
    dims = ["step" => RECORDS, "south_north" => Y, "west_east" => X, "lev" => L, "band" => M]
    K, C = 0:(RECORDS - 1), 0:(X * Y - 1)
    path = _cf_netcdf(
        joinpath(mktempdir(), "cells.nc"), dims, [
            ("Column.T", [1, 2, 3, 4], each(val, K, C, 0:(L - 1))),
            ("Column.q", [1, 2, 3, 4, 5], each(val, K, C, 0:(L - 1), 0:(M - 1))),
            ("Column.mix", [2, 3], Float64.(C)),
            ("Column.profile", [1, 4], each((k, l) -> val(k, 0, l), K, 0:(L - 1))),
            ("Column.flux", [1], Float64.(K)),
            ("Column.rate", [1, 3, 2], ones(RECORDS * X * Y)),
            ("Column.start", [1, 2, 3], fill(NaN, RECORDS * X * Y)),
        ]
    )
    axes, lift = ["west_east", "south_north"], ["x" => X, "y" => Y]
    file = CF.CellFile(path, "step", axes, lift)
    @test file.records == RECORDS

    # What the cells start from, each part from a record of its own.
    got = Dict{Int, Any}()
    parts = [CF.CellStart(file, ["Column.T", "Column.mix"], 2), CF.CellStart(file, ["Column.q"], 1)]
    CF.start_cells(parts, X * Y) do c, values
        got[c] = Dict(n => (own, collect(x)) for (n, (own, x)) in values)
    end
    @test sort(collect(keys(got))) == 1:(X * Y)
    for c in C
        v = got[c + 1]
        @test v["Column.T"] == ([L], [val(2, c, l) for l in 0:(L - 1)])
        @test v["Column.mix"] == (Int[], [c])
        # Column-major: the variable's first index fastest.
        @test v["Column.q"] == ([L, M], [val(1, c, l, m) for m in 0:(M - 1) for l in 0:(L - 1)])
    end

    # Its parameters at each step, for ranges that end inside a row of the
    # file and that span several.
    names, lens = ["Column.q", "Column.flux", "Column.profile"], [L * M, 1, L]
    row(k, c) = vcat([val(k, c, l, m) for m in 0:(M - 1) for l in 0:(L - 1)], k, [val(k, 0, l) for l in 0:(L - 1)])
    for n in (1, 2, 4, X * Y)
        steps = CF.CellSteps(file, names, lens, 1, 3)
        for step in 0:2, cells in Iterators.partition(1:(X * Y), n)
            out = zeros(sum(lens), length(cells))
            CF.fill_cells!(out, steps, step, cells)
            @test out == reduce(hcat, [row(1 + step, c - 1) for c in cells])
        end
        # Another worker's source holds rows of its own.
        other = CF.CellSteps(steps)
        out = CF.fill_cells!(zeros(sum(lens), 1), other, 0, 1:1)
        @test vec(out) == row(1, 0)
        @test (steps.step, other.step) == (2, 0)
    end

    refused(f, message) = @test_throws message f()
    refused(() -> CF.CellFile(path, "step", reverse(axes), lift), "has 2 elements")
    refused(() -> CF.CellFile(path, "step", axes[1:1], lift), "2 lift axes")
    refused(() -> CF.CellFile(path, "step", ["x", "y"], lift), "no dimension x")
    refused(() -> CF.CellFile(path, "time", axes, lift), "no dimension time")
    refused(() -> CF.CellFile(path * ".no", "step", axes, lift), "no such file")
    refused(() -> CF.CellSteps(file, names, lens, 3, 3), "it has 5 records")
    refused(() -> CF.CellSteps(file, names, lens, -1, 3), "it has 5 records")
    refused(() -> CF.CellStart(file, ["Column.T"], 5), "outside 5 records")
    refused(() -> CF.start_cells((c, v) -> nothing, [parts[1], parts[1]], X * Y), "given by two files")
    read(name, n = 1) = CF.fill_cells!(zeros(n, 1), CF.CellSteps(file, [name], [n], 0, 1), 0, 1:1)
    refused(() -> read("Column.rate"), "belongs in the order")
    refused(() -> read("Column.start"), "missing value")
    refused(() -> read("Column.T"), "4 values for 1 elements")
    refused(() -> read("Column.none"), "Column.none")
end
