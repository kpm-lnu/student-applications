module SmallSylvesterSchurTests

open System
open CourseWork2
open CourseWork2.Matrix

let private check condition message = if not condition then failwith message
let run () =
    let rng=Random 716
    let dense n diagonalShift = Array2D.init n n (fun i j->(rng.NextDouble()-0.5)+(if i=j then diagonalShift else 0.))
    let mutable count=0
    for n,m in [1,1;2,3;3,2;4,4;8,5;12,12] do
        for trial in 0..2 do
            let a=dense n 3.
            let b=dense m 4.
            let expected=Array2D.init n m (fun _ _->rng.NextDouble()-0.5)
            let c=add (multiply a expected) (multiply expected b)
            let result=SmallSylvesterSchur.solve a b c
            check (relativeError result.Solution expected<1e-9) "Schur known-solution error"
            check (result.BackwardResidual<1e-11 && result.ImaginaryRatio<1e-10) "Schur residual or imaginary part"
            for decomposition in [result.Left;result.Right] do
                check (decomposition.RelativeResidual<1e-11 && decomposition.Orthogonality<1e-11) "Schur factorization identities"
                let t=decomposition.Triangular
                for i in 0..t.GetLength(0)-1 do
                    for j in 0..i-1 do check (t.[i,j].Magnitude<1e-10) "Schur not triangular"
            let op=add (kronecker (identity m) a) (kronecker (transpose b) (identity n))
            let reference=unvectorize n m (LinearSolvers.solveDirect op (vectorize c))
            check (relativeError result.Solution reference<1e-9) "Schur versus independent Kronecker"
            count<-count+1
    let a=array2D [[2.;-5.;0.];[5.;2.;1.];[0.;0.;3.]]
    let b=array2D [[4.;3.];[-3.;4.]]
    let expected=array2D [[1.;2.];[3.;-1.];[0.5;0.2]]
    let c=add (multiply a expected) (multiply expected b)
    for factor in [1e-150;1.;1e150] do
        let r=SmallSylvesterSchur.solve (scale factor a) (scale factor b) (scale factor c)
        check (relativeError r.Solution expected<1e-10) "Scaled complex-pair case"
    let zero=SmallSylvesterSchur.solve a b (create 3 2 0.)
    check (frobeniusNorm zero.Solution=0. && zero.BackwardResidual=0.) "Zero RHS Schur"
    let cyclic=array2D [[2.;1.;0.];[0.;2.;1.];[1.;0.;2.]]
    let cycleC=add (multiply cyclic expected) (multiply expected b)
    check (relativeError (SmallSylvesterSchur.solve cyclic b cycleC).Solution expected<1e-10) "Cyclic QR stagnation"
    let jordan=Array2D.init 6 6 (fun i j->if i=j then 2. elif j=i+1 then 20. else 0.)
    let jx=Array2D.init 6 2 (fun i j->sin(float(i+j)))
    let jc=add (multiply jordan jx) (multiply jx b)
    check (relativeError (SmallSylvesterSchur.solve jordan b jc).Solution jx<1e-8) "Defective triangular case"
    let reject action =
        let mutable rejected=false
        try action() with :? ArgumentException -> rejected<-true
        check rejected "Invalid Schur input accepted"
    reject(fun()->SmallSylvesterSchur.solve (identity 2) (scale -1. (identity 2)) (identity 2) |> ignore)
    reject(fun()->SmallSylvesterSchur.solve (create 2 2 nan) b (identity 2) |> ignore)
    reject(fun()->SmallSylvesterSchur.solve a b (identity 2) |> ignore)
    let options:SylvesterRecycling.Options={MaxBasis=12;Tolerance=1e-8;Shift=1.;GateThreshold=0.05}
    for family in ["smooth-spd";"smooth-nonnormal";"jump-nonnormal";"rhs-change"] do
        let cases=SylvesterSequenceCases.create family 24 11 3
        let mutable previous=None
        for case in cases do
            let r=SylvesterRecycling.solveWithReducedSolver "complex-schur" "always-reuse" case.Problem options previous
            let old=SylvesterRecycling.solve "always-reuse" case.Problem options previous
            check (r.Converged=old.Converged && r.Decision=old.Decision) "Schur changed pilot decision/status"
            if r.Converged then check (relativeError r.State.X case.Reference<1e-6) "Schur recycling reference"
            previous<-if r.Converged then Some(case.Problem,r.State) else None
    printfn "PASS small Schur: %d dense rectangular cases, complex pairs, scaling, defective, zero/invalid, recycling integration" count
