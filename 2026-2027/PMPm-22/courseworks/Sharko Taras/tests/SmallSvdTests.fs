module SmallSvdTests
open System
open CourseWork2
open CourseWork2.Matrix
open CourseWork2.SylvesterRecycling
let private check ok message=if not ok then failwith message
let run () =
    let rng=Random 212
    for n,m in [1,1;2,5;5,2;8,8;12,9] do
        let a=Array2D.init n m (fun _ _->rng.NextDouble()-0.5)
        for scaleValue in [1e-100;1.;1e100] do
            let result=SmallSvd.decompose(scale scaleValue a)
            check (result.RelativeReconstructionError<1e-11) "SVD reconstruction"
            check (Array.pairwise result.Values |> Array.forall(fun (x,y)->x>=y && y>=0.)) "SVD ordering"
    let rankOne=Array2D.init 5 3 (fun i j->float(i+1)*float(j+1))
    check ((SmallSvd.decompose rankOne).Values.Length=1) "Rank-one SVD"
    check ((SmallSvd.decompose(create 4 3 0.)).Values.Length=0) "Zero SVD"
    let diag=SmallSvd.decompose(diagonal [|3.;3.;1e-8;0.|])
    check (diag.Values.Length=3 && abs(diag.Values.[2]-1e-8)<1e-20) "Repeated/small singular values"
    let p={A=identity 4;B=identity 4;F=identity 4;G=identity 4}
    let state={V=identity 4;W=identity 4;Y=diagonal [|4.;2.;1.;0.5|];X=diagonal [|4.;2.;1.;0.5|];Residual=create 4 4 0.}
    let compressed,metadata=compress 2 p state
    check (metadata.Retained=2 && abs(metadata.DiscardedNorm-sqrt 1.25)<1e-12) "Truncation tail norm"
    check (relativeError compressed.X (diagonal [|4.;2.;0.;0.|])<1e-12) "Compressed lift"
    let actual=SylvesterProjectionSolver.residual p.A p.B (identity 4) compressed.X
    check (frobeniusNorm(subtract actual compressed.Residual)<1e-12) "Compressed residual not recomputed"
    // A small Frobenius truncation can discard the dominant residual contribution.
    let weightedP={A=diagonal [|1.;1000.|];B=diagonal [|1.;1000.|];F=identity 2;G=diagonal [|2.;20.|]}
    let weightedX=diagonal [|1.;0.01|]
    let weightedState={V=identity 2;W=identity 2;Y=weightedX;X=weightedX;Residual=create 2 2 0.}
    let weighted,info=compress 1 weightedP weightedState
    check (abs(info.DiscardedNorm-0.01)<1e-14 && abs(frobeniusNorm weighted.Residual-20.)<1e-10) "Operator-aware truncation counterexample"
    let alternative=diagonal [|0.;0.01|]
    check (abs(frobeniusNorm(SylvesterProjectionSolver.residual weightedP.A weightedP.B (diagonal [|2.;20.|]) alternative)-2.)<1e-12) "Residual-optimal direction differs from SVD direction"
    let options={MaxBasis=12;Tolerance=1e-8;Shift=1.;GateThreshold=0.05}
    for family in ["smooth-spd";"smooth-nonnormal";"jump-nonnormal";"rhs-change"] do
        let mutable previous=None
        for case in SylvesterSequenceCases.create family 24 11 5 do
            let r=solveWithCompression "complex-schur" 3 "always-reuse" case.Problem options previous
            let p=case.Problem
            let c=multiply p.F (transpose p.G)
            let rho=frobeniusNorm(SylvesterProjectionSolver.residual p.A p.B c r.State.X)/max 1. (frobeniusNorm c)
            check (r.Converged=(rho<=options.Tolerance)) "Compressed reuse false convergence"
            if r.Converged then check (relativeError r.State.X case.Reference<1e-6) "Compressed reference"
            r.Compression |> Option.iter(fun meta->check(meta.Retained<=3 && meta.DiscardedNorm>=0.) "Bad compression metadata")
            for a in r.Attempts do check (cols a.State.V<=12 && cols a.State.W<=12) "Compression budget"
            previous<-if r.Converged then Some(case.Problem,r.State) else None
    printfn "PASS small SVD: rectangular/scaled/rank-deficient, truncation identity and compressed recycling"
