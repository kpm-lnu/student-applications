module SylvesterProjectionTests

open CourseWork2
open CourseWork2.Matrix
open CourseWork2.SylvesterProjectionSolver

let private check yes message = if not yes then failwith message
let private small x = check (System.Double.IsFinite x && x < 1e-10) (sprintf "Unexpected error: %.3e" x)
let private options = { MaxIterations = 12; Tolerance = 1e-11; DeflationTolerance = 1e-12 }

let private verify a b f g expected =
    let c = multiply f (transpose g)
    let result = solve a b f g options
    check result.Converged result.StopReason
    small (relativeError result.Solution expected)
    for s in result.History do
        small s.LeftOrthogonality
        small s.RightOrthogonality
        small (frobeniusNorm s.GalerkinResidual)
        small (relativeError (multiply (multiply s.V s.Y) (transpose s.W)) s.Solution)
        small (frobeniusNorm (subtract s.ResidualMatrix (residual a b c s.Solution)))
        let permuted = Array2D.init (rows s.Operator) (cols s.Operator) (fun i j -> s.Operator.[s.Permutation.[i],j])
        small (relativeError (multiply s.Lower s.Upper) permuted)
    result

let run () =
    let mutable familyCount = 0
    for family in ["diagonal"; "spd-tridiagonal"; "nonnormal"] do
        for difficulty in ["mild"; "moderate"; "hard"] do
            for n in [2;5;10;15] do
                for rank in [1;2] do
                    let case = SylvesterCases.create family difficulty n rank
                    let c = multiply case.F (transpose case.G)
                    let direct = LinearSolvers.solveMatrixEquationDirect case.A case.B c
                    let referenceResidual = frobeniusNorm (residual case.A case.B c case.Reference) / max 1.0 (frobeniusNorm c)
                    check (referenceResidual < 1e-9) (sprintf "Reference residual %s %s n=%d: %g" family difficulty n referenceResidual)
                    check (relativeError case.Reference direct < 1e-9) "Independent reference disagrees with Kronecker control"
                    if case.Symmetric then
                        small (frobeniusNorm (subtract case.A (transpose case.A)))
                        check (Array.min case.EigenvaluesA > 0.0 && Array.min case.EigenvaluesB > 0.0) "SPD spectra"
                    else
                        check (SylvesterCases.nonnormality case.A > 0.0) "Nonnormal generator became normal"
                        check (Array.min case.EigenvaluesA = 1.0 && Array.max case.EigenvaluesB = 3.0) "Nonnormal spectra must stay fixed"
                    let result = solve case.A case.B case.F case.G { options with MaxIterations = 15 }
                    check (isFinite result.Solution && System.Double.IsFinite result.RelativeResidual) "Nonfinite control case"
                    let actual = frobeniusNorm (residual case.A case.B c result.Solution) / max 1.0 (frobeniusNorm c)
                    check (result.Converged = (actual <= options.Tolerance)) "Convergence status differs from true residual"
                    check (relativeError result.Solution case.Reference < 1e-8) "Projection disagrees with independent reference"
                    for step in result.History do
                        small step.LeftOrthogonality
                        small step.RightOrthogonality
                    let rational = solveWithMethod "rational" 1.0 case.A case.B case.F case.G { options with MaxIterations = 15 }
                    let rr = frobeniusNorm (residual case.A case.B c rational.Solution) / max 1.0 (frobeniusNorm c)
                    check (System.Double.IsFinite rr && rational.Converged = (rr <= options.Tolerance)) "Rational true residual/status"
                    check (relativeError rational.Solution case.Reference < 1e-8) "Rational reference error"
                    check (rational.BasisMultiplicationColumns = 0 && rational.ShiftFactorizations <= 2) "Rational work counters"
                    for step in rational.History do
                        small step.LeftOrthogonality
                        small step.RightOrthogonality
                        match step.LeftGeneration, rational.LeftShiftFactor with
                        | Some generation, Some factor ->
                            small (relativeError (multiply factor.Operator step.LeftCandidates) generation.Input)
                            small (relativeError (multiply factor.Lower generation.Forward) generation.PermutedInput)
                            small (relativeError (multiply factor.Upper step.LeftCandidates) generation.Forward)
                        | _ -> check (step.Iteration = 1) "Missing rational generation trace"
                    familyCount <- familyCount + 1
            printfn "PASS family=%s difficulty=%s: independent reference, structure, finite trace, true residual" family difficulty
    check (familyCount = 72) "Incomplete family grid"
    let oldA,oldB,_,_,oldExact = controlCase 5 2
    let compatibility = SylvesterCases.create "diagonal" "moderate" 5 2
    small (frobeniusNorm (subtract compatibility.A oldA))
    small (frobeniusNorm (subtract compatibility.B oldB))
    small (relativeError compatibility.Reference oldExact)
    for n in [2;5;10] do
        for rank in [1;2] do
            let a,b,f,g,exact = controlCase n rank
            let r = verify a b f g exact
            printfn "PASS Sylvester projection n=%d rank=%d steps=%d residual=%.3e error=%.3e" n rank r.History.Length r.RelativeResidual (relativeError r.Solution exact)
    // Rectangular, nonnormal coefficients catch using B rather than B^T in the right basis.
    let a = array2D [[2.;0.7;0.];[0.;3.;0.4];[0.;0.;4.]]
    let b = array2D [[1.;0.8];[0.;2.]]
    let f = array2D [[1.];[2.];[3.]]
    let g = array2D [[2.];[1.]]
    let c = multiply f (transpose g)
    let op = add (kronecker (identity 2) a) (kronecker (transpose b) (identity 3))
    let exact = unvectorize 3 2 (LinearSolvers.solveDirect op (vectorize c))
    verify a b f g exact |> ignore
    let rationalRectangular = solveWithMethod "rational" 0.1 a b f g options
    check rationalRectangular.Converged "Rational rectangular nonnormal convergence"
    small (relativeError rationalRectangular.Solution exact)
    // Dependent initial columns are deflated, not normalized as noise.
    let ff = Array2D.init 3 2 (fun i j -> float (j+1) * f.[i,0])
    let gg = Array2D.init 2 2 (fun i _ -> g.[i,0])
    let dependent = verify a b ff gg (scale 3.0 exact)
    check (cols dependent.History.[0].V = 1) "Dependent columns not deflated"
    let zero = solve a b (create 3 1 0.) g options
    check (zero.Converged && zero.History.Length = 0 && zero.RelativeResidual = 0.) "Zero RHS"
    let rationalZero = solveWithMethod "rational" 1.0 a b (create 3 1 0.) g options
    check (rationalZero.Converged && rationalZero.ShiftFactorizations = 0) "Rational zero should not factor"
    let rationalLimited = solveWithMethod "rational" 1.0 a b f g { options with MaxIterations = 1 }
    check (not rationalLimited.Converged && rationalLimited.ShiftFactorizations = 0) "Rational limit must not perform unused factorization"
    let singularShift = solveWithMethod "rational" 1.0 (diagonal [|-1.;2.|]) (scale 3.0 (identity 2)) (create 2 1 1.) (create 2 1 1.) options
    check (not singularShift.Converged && singularShift.StopReason = "singular-shifted-system") "Singular shift must stop explicitly"
    let limited = solve a b f g { options with MaxIterations = 1 }
    check (not limited.Converged && limited.StopReason = "iteration-limit") "False convergence at limit"
    let identityCase = solve (identity 3) (identity 2) f g options
    check (identityCase.Converged && identityCase.History.Length = 1) "Invariant subspace"
    let singular = solve (identity 3) (scale -1. (identity 2)) f g options
    check (not singular.Converged) "Singular projected system reported success"
    let zeroOperator = solve (create 3 3 0.) (create 2 2 0.) f g options
    check (zeroOperator.StopReason = "singular-projected-system") "Missing singular stop reason"
    let exhausted = solve a b f g { options with DeflationTolerance = 0.99 }
    check (not exhausted.Converged && exhausted.StopReason = "basis-exhausted") "False convergence after deflation"
    let invalid action =
        let mutable rejected = false
        try action () with :? System.ArgumentException -> rejected <- true
        check rejected "Invalid input accepted"
    invalid (fun () -> solve a b (create 2 1 1.) g options |> ignore)
    invalid (fun () -> solve a b f g { options with Tolerance = nan } |> ignore)
    invalid (fun () -> solve a b (create 3 1 infinity) g options |> ignore)
    invalid (fun () -> solveWithMethod "fake" 1.0 a b f g options |> ignore)
    invalid (fun () -> solveWithMethod "rational" nan a b f g options |> ignore)
    invalid (fun () -> solveWithMethod "rational" 0.0 a b f g options |> ignore)
    printfn "PASS Sylvester projection rectangular/nonnormal, deflation, zero, limit, invariant, singular, invalid inputs"
