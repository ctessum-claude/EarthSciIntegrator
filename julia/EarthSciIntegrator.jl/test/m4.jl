# M4 stage A: gradients with respect to parameters through planned operators
# (spec/plan.md §6.6, spec/operator-interface.md §8.3). Each M2 case below is
# planned with its M1 case's `adjoint` (the functional's variable qualified by
# the model), run, and checked: its gradient equals the hand-written M1 case's;
# the dot product against the frozen-tape tangent, which dual numbers give
# through the planned operators (spec/adjoint.md §2.3, §7.1); central
# differences of the frozen-tape map (§7.2); and bitwise replay (§7.4).

using EarthSciIntegrator: plan, write_plan, plan_problem, build_run, forward!, gradient

@isdefined(RESULTS_DIR) || include("conformance.jl")
@isdefined(M2_CASES_FILE) || (const M2_CASES_FILE = joinpath(REPO, "tests", "conformance", "m2", "cases.json"))

"""The M2 case `case` with the M1 case `c1`'s adjoint: its run config and adjoint."""
function m4_config(case, c1)
    rc = deepcopy(case["run_config"])
    adj = deepcopy(c1["run_config"]["adjoint"])
    model = first(split(case["layout"][1], "."))
    f = adj["functional"]
    k = haskey(f, "sum") ? "sum" : "mean"
    f[k] = "$model.$(f[k])"
    rc["adjoint"] = adj
    return rc, adj
end

@testset "M4: planned parameter gradients" begin
    m1 = Dict(c["id"] => c for c in JSON.parsefile(CASES_FILE)["cases"])
    m2 = Dict(c["id"] => c for c in JSON.parsefile(M2_CASES_FILE)["cases"])
    dir = mktempdir()
    mkpath(joinpath(dir, "m2"))
    cp(joinpath(REPO, "tests", "conformance", "toys"), joinpath(dir, "toys"))
    for (id, rtol) in (
            ("m2.forced_decay.Tsit5.gradient", 1.0e-12), ("m2.forced_decay.Kvaerno3.gradient", 1.0e-10),
            ("m2.forced_decay.Theta.gradient", 1.0e-12), ("m2.forced_decay.IMEXEuler.gradient", 1.0e-12),
            ("m2.van_der_pol.stiff.TRBDF2.adaptive", 1.0e-6), ("m2.van_der_pol.stiff.Kvaerno4.adaptive", 1.0e-6),
            # Rosenbrock leaves: the second-order products (hess_u, hess_p).
            ("m2.van_der_pol.stiff.Rosenbrock23.adaptive", 1.0e-10), ("m2.van_der_pol.stiff.Rodas4.adaptive", 1.0e-10),
            ("m2.robertson.Rodas4.adaptive", 1.0e-6), ("m2.advection_reaction.lie.gradient", 1.0e-6),
        )
        @testset "$id" begin
            case, c1 = m2[id], m1[id[4:end]]
            rc, adj = m4_config(case, c1)
            cfg = joinpath(dir, "m2", "$id.json")
            write(cfg, JSON.json(rc))
            pd = joinpath(dir, id)
            write_plan(plan(cfg; tspan = case["tspan"]), pd)
            ops = EarthSciIntegrator.schedule_operators(JSON.parsefile(joinpath(pd, "plan.json"))["schedule"])
            @test all(o -> isfile(joinpath(pd, "derived", "$o.vjp.esm")), ops)
            pp = plan_problem(pd)
            run = forward!(
                build_run(
                    Dict{String, Any}(
                        "esm_integrator" => pp.plan["esm_integrator"], "schedule" => pp.plan["schedule"],
                        "step" => pp.plan["step"], "adjoint" => adj
                    ); tspan = pp.prob.tspan, prob = pp.prob
                )
            )
            @test run.retcode == "Success"
            J, ū0, p̄ = gradient(run)
            r1 = forward!(build_case(c1))
            J1, ū1, p̄1 = gradient(r1)
            @test isapprox(J, J1; rtol)
            @test isapprox(ū0, ū1; rtol)
            for (k, n) in enumerate(run.prob.pnames)
                k1 = findfirst(==(split(n, "."; limit = 2)[2]), r1.prob.pnames)
                # A parameter the hand-written problem does not have
                # (advection_reaction's Transport.dx) has no counterpart;
                # transport conserves mass, so its gradient is roundoff.
                k1 === nothing && (@test abs(p̄[k]) < 1.0e-12; continue)
                @test isapprox(p̄[k], p̄1[k1]; rtol, atol = 1.0e-12 * maximum(abs, p̄1))
            end
            for chk in c1["checks"]
                chk["check"] in ("dot_product", "fd_gradient", "replay") || continue
                o = CHECKS[chk["check"]](c1, run, chk)
                @test last(OUTCOMES).passed
            end
        end
    end
end

# reseact_mini (spec/toy-problems.md §5.1): the planner fixture
# reseact_mini/adjoint_params over [79200, 84600] s, a data-fed TRBDF2
# chemistry leaf after an SSPRK43 transport leaf. The exact dot product
# (dual numbers through documents that read data), bitwise replay, and
# frozen-tape central differences with respect to u0 and the parameters
# whose frozen-tape map is smooth (see below).
@testset "M4: reseact_mini parameter gradient" begin
    fx = joinpath(PFIX, "reseact_mini")
    rc = JSON.parsefile(joinpath(fx, "adjoint_params.run.json"))
    rc["model"] = normpath(joinpath(fx, rc["model"]))
    dir = mktempdir()
    cfg = joinpath(dir, "adjoint_params.run.json")
    write(cfg, JSON.json(rc))
    pd = joinpath(dir, "plan")
    write_plan(plan(cfg; tspan = [79200.0, 84600.0]), pd)
    pp = plan_problem(pd)
    # Not `Mini.dtrec`: the record interval sets where the blend weight
    # frac(t/dtrec) returns to 0, and moving that point off the fixed forcing
    # epoch boundary puts a jump in the frozen-tape map. Not `Mini.omega`:
    # the adjoint of an implicit step is exact only up to the forward Newton
    # tolerance (spec/adjoint.md §7.2), and the photolysis phase ωt (t ≈ 8e4 s)
    # makes ω's gradient the most sensitive to it: its central differences
    # plateau at 5.1e-4 at the chemistry's reltol 1e-4 and at 4.9e-6 at 1e-8.
    adj = Dict{String, Any}(
        "functional" => rc["adjoint"]["functional"],
        "wrt" => ["u0", "params:Mini.dx", "params:Mini.e0", "params:Mini.j0", "params:Mini.k0", "params:Mini.kmix", "params:Mini.u", "params:Mini.vd"]
    )
    run = forward!(
        build_run(
            Dict{String, Any}(
                "esm_integrator" => pp.plan["esm_integrator"], "schedule" => pp.plan["schedule"],
                "step" => pp.plan["step"], "adjoint" => adj
            ); tspan = pp.prob.tspan, prob = pp.prob
        )
    )
    @test run.retcode == "Success"
    case = Dict{String, Any}("id" => "m4.reseact_mini.adjoint_params")
    for chk in (
            Dict{String, Any}("check" => "dot_product", "rtol" => 1.0e-12),
            Dict{String, Any}("check" => "replay"),
            Dict{String, Any}("check" => "fd_gradient", "rtol" => 1.0e-6, "epsilons" => [1.0e-4, 1.0e-5, 1.0e-6]),
        )
        CHECKS[chk["check"]](case, run, chk)
        @test last(OUTCOMES).passed
    end
end
