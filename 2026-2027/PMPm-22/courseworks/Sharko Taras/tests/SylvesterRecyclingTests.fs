module SylvesterRecyclingTests

open CourseWork2
open CourseWork2.Matrix
open CourseWork2.SylvesterRecycling

let private check value message = if not value then failwith message
let private options = { MaxBasis=12; Tolerance=1e-8; Shift=1.; GateThreshold=0.05 }
let run () =
    for family in ["smooth-spd";"smooth-nonnormal";"jump-nonnormal";"rhs-change"] do
        let sequence = SylvesterSequenceCases.create family 24 11 9
        for case in sequence do
            let p=case.Problem
            let c=multiply p.F (transpose p.G)
            check (frobeniusNorm(SylvesterProjectionSolver.residual p.A p.B c case.Reference)<1e-11) "Independent sequence reference"
        for policy in ["cold";"always-reuse";"residual-gated"] do
            let mutable previous = None
            for case in sequence do
                let result = solve policy case.Problem options previous
                let c=multiply case.Problem.F (transpose case.Problem.G)
                let actual = frobeniusNorm(SylvesterProjectionSolver.residual case.Problem.A case.Problem.B c result.State.X)/max 1. (frobeniusNorm c)
                check (abs(actual-result.RelativeResidual)<1e-12) "Recycling full residual"
                check (result.Converged=(actual<=options.Tolerance)) "False recycling convergence"
                if result.Converged then check (relativeError result.State.X case.Reference<1e-6) "Recycling reference error"
                for attempt in result.Attempts do
                    check (cols attempt.State.V<=options.MaxBasis && cols attempt.State.W<=options.MaxBasis) "Basis budget exceeded"
                    check (frobeniusNorm(subtract (multiply (multiply attempt.State.V attempt.State.Y) (transpose attempt.State.W)) attempt.State.X)<1e-11) "Recycling lifting"
                    for q in [attempt.State.V;attempt.State.W] do
                        check (frobeniusNorm(subtract (multiply (transpose q) q) (identity(cols q)))<1e-10) "Recycling orthogonality"
                previous |> Option.iter(fun (old,state)->
                    let transported=transport old case.Problem state
                    let direct=SylvesterProjectionSolver.residual case.Problem.A case.Problem.B c state.X
                    check (frobeniusNorm(subtract transported direct)<1e-12) "Transport identity")
                check (result.ElapsedMilliseconds>=0. && result.AllocatedBytes>=0L) "Invalid cost accounting"
                previous <- if result.Converged then Some(case.Problem,result.State) else None
            printfn "PASS recycling %s/%s: budget, independent reference, residual, transport, costs" family policy
    let case = (SylvesterSequenceCases.create "smooth-spd" 24 11 1).[0]
    let first = solve "cold" case.Problem options None
    check first.Converged "Initial seed convergence"
    let traced=SylvesterProjectionSolver.solveWithMethod "rational" 1. case.Problem.A case.Problem.B case.Problem.F case.Problem.G {MaxIterations=12;Tolerance=1e-8;DeflationTolerance=1e-12}
    check (relativeError first.State.X traced.Solution<1e-10) "No-history cold disagrees with traced solver"
    let rectangular={ A=diagonal [|1.;2.;3.|];B=scale 2. (identity 2);F=create 3 1 1.;G=create 2 1 1. }
    let rectangularResult=solve "cold" rectangular {options with MaxBasis=2;Tolerance=0.1} None
    check (cols rectangularResult.State.V=2 && cols rectangularResult.State.W=1) "Unequal reduced dimensions not supported"
    let unchanged = solve "always-reuse" case.Problem options (Some(case.Problem,first.State))
    check (unchanged.Converged && unchanged.Attempts.Length=1 && unchanged.Attempts.[0].ProjectedSolves=1 && unchanged.Attempts.[0].Factorizations=0) "Unchanged reuse must not factor"
    let limited = solve "always-reuse" case.Problem {options with MaxBasis=1} None
    check (not limited.Converged && limited.Reason="basis-limit") "Budget falsely converged"
    let seedCase=(SylvesterSequenceCases.create "smooth-spd" 24 11 1).[0]
    let stale=solve "cold" seedCase.Problem {options with MaxBasis=1} None
    let restart=solve "always-reuse" case.Problem {options with MaxBasis=1} (Some(seedCase.Problem,stale.State))
    check (restart.Attempts.Length=2 && not restart.Converged && restart.Decision="reuse-then-restart") "Failed attempts lost"
    let zero={case.Problem with F=create 24 1 0.}
    let zr=solve "residual-gated" zero options (Some(case.Problem,first.State))
    check (zr.Converged && zr.RelativeResidual=0.) "Zero RHS"
    let reject action =
        let mutable rejected=false
        try action() with :? System.ArgumentException -> rejected<-true
        check rejected "Invalid recycling request accepted"
    reject(fun()->solve "unknown" case.Problem options None |> ignore)
    reject(fun()->solve "cold" case.Problem {options with GateThreshold=nan} None |> ignore)
    reject(fun()->solve "always-reuse" case.Problem options (Some(case.Problem,{first.State with V=scale 2. first.State.V})) |> ignore)
    // Equal transported residual NORMS do not identify whether cached spaces suffice.
    let e=array2D [|[|1.|];[|0.|]|]
    let simple={A=identity 2;B=identity 2;F=e;G=e}
    let one={options with MaxBasis=1}
    let cache=solve "cold" simple one None
    let delta=0.01
    let scaled={simple with A=scale (1.+2.*delta) (identity 2)}
    let rotated={simple with A=array2D [|[|1.;2.*delta|];[|2.*delta;1.|]|]}
    let easy=solve "residual-gated" scaled one (Some(simple,cache.State))
    let hard=solve "residual-gated" rotated one (Some(simple,cache.State))
    check (abs(easy.TransportResidual.Value-delta)<1e-14 && abs(hard.TransportResidual.Value-delta)<1e-14) "Counterexample residuals differ"
    check (easy.Converged && easy.Decision="reuse" && not hard.Converged && hard.Decision="reuse-then-restart") "Equal-norm gate counterexample lost"
    let large={simple with A=scale 1.4 (identity 2)}
    let unnecessaryRestart=solve "residual-gated" large one (Some(simple,cache.State))
    let exactReuse=solve "always-reuse" large one (Some(simple,cache.State))
    check (unnecessaryRestart.Decision="gate-restart" && exactReuse.Converged && exactReuse.Attempts.[0].ProjectedSolves=1) "Large residual can still permit exact reuse"
    printfn "PASS recycling equal-norm SPD counterexample and unnecessary gate restart"
    printfn "PASS recycling unchanged-cache, zero, invalid, budget and restart checks"
