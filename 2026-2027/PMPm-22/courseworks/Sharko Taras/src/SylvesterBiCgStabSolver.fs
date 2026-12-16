namespace CourseWork2

open System
open Matrix
open LinearSolvers

/// Matrix-free baseline for the real Sylvester equation P H + H Q = G.
module SylvesterBiCgStabSolver =
    type TerminationReason =
        | ReachedTolerance
        | IterationLimit
        | Breakdown of string

    type Options =
        { MaxIterations: int
          Tolerance: float
          BreakdownTolerance: float }

    type SylvesterResult =
        { Solution: T
          Converged: bool
          Iterations: int
          InitialRelativeResidual: float
          RelativeResidual: float
          OperatorApplications: int
          Termination: TerminationReason }

    let defaultOptions =
        { MaxIterations = 500
          Tolerance = 1e-10
          BreakdownTolerance = 1e-30 }

    let private dimensions (p: T) (q: T) (g: T) =
        if rows p <> cols p then invalidArg "p" "The left Sylvester coefficient must be square."
        if rows q <> cols q then invalidArg "q" "The right Sylvester coefficient must be square."
        let rowCount = rows p
        let columnCount = rows q
        if rows g <> rowCount || cols g <> columnCount then
            invalidArg "g" "The right-hand side must have shape rows(P) by rows(Q)."
        rowCount, columnCount

    /// Applies the Sylvester operator without constructing its Kronecker representation.
    let apply (p: T) (q: T) (h: T) =
        dimensions p q h |> ignore
        add (multiply p h) (multiply h q)

    let private residualScale pNorm qNorm gNorm (h: T) (residual: T) =
        let hNorm = frobeniusNorm h
        let denominator = max (pNorm * hNorm + hNorm * qNorm + gNorm) Double.Epsilon
        frobeniusNorm residual / denominator

    /// Scaled residual of the original, untransformed Sylvester equation.
    let relativeResidual (p: T) (q: T) (h: T) (g: T) =
        dimensions p q g |> ignore
        let residual = subtract (apply p q h) g
        residualScale (frobeniusNorm p) (frobeniusNorm q) (frobeniusNorm g) h residual

    /// Small-problem reference solver. It uses column-major vec(H) and LU on
    /// I_n ⊗ P + Q^T ⊗ I_m, so it is deliberately not used by the iterative path.
    let solveReferenceWithLu (p: T) (q: T) (g: T) =
        let rowCount, columnCount = dimensions p q g
        let operatorMatrix =
            add
                (kronecker (identity columnCount) p)
                (kronecker (transpose q) (identity rowCount))
        solveLu operatorMatrix (vectorize g)
        |> unvectorize rowCount columnCount

    let private validateOptions options =
        if options.MaxIterations <= 0 then invalidArg "options" "MaxIterations must be positive."
        if options.Tolerance <= 0.0 || not (Double.IsFinite options.Tolerance) then
            invalidArg "options" "Tolerance must be a positive finite number."
        if options.BreakdownTolerance <= 0.0 || not (Double.IsFinite options.BreakdownTolerance) then
            invalidArg "options" "BreakdownTolerance must be a positive finite number."

    /// Unpreconditioned BiCGSTAB in matrix form. All operator applications are
    /// P H + H Q, so the n^2-by-n^2 Kronecker matrix is never formed here.
    let solve (p: T) (q: T) (g: T) options (initialGuess: T) =
        let rowCount, columnCount = dimensions p q g
        validateOptions options
        if rows initialGuess <> rowCount || cols initialGuess <> columnCount then
            invalidArg "initialGuess" "Initial guess has the wrong matrix dimensions."
        if not (isFinite p && isFinite q && isFinite g && isFinite initialGuess) then
            invalidArg "p" "BiCGSTAB requires finite matrix entries."

        let pNorm = frobeniusNorm p
        let qNorm = frobeniusNorm q
        let gNorm = frobeniusNorm g
        let zero = create rowCount columnCount 0.0
        let mutable solution = copy initialGuess
        let mutable residual = subtract g (apply p q solution)
        let shadowResidual = copy residual
        let mutable searchDirection = copy zero
        let mutable operatorDirection = copy zero
        let mutable rhoPrevious = 1.0
        let mutable alpha = 1.0
        let mutable omega = 1.0
        let mutable iteration = 0
        let mutable matVecApplications = 1
        let mutable reason = IterationLimit
        let mutable relative = residualScale pNorm qNorm gNorm solution residual
        let initialRelative = relative
        let mutable continueIterating = relative > options.Tolerance

        if not continueIterating then reason <- ReachedTolerance

        while continueIterating && iteration < options.MaxIterations do
            let rho = frobeniusInner shadowResidual residual
            if not (Double.IsFinite rho) || abs rho <= options.BreakdownTolerance then
                reason <- Breakdown "rho is zero or non-finite."
                continueIterating <- false
            elif abs omega <= options.BreakdownTolerance then
                reason <- Breakdown "omega is zero or too small."
                continueIterating <- false
            else
                let beta = (rho / rhoPrevious) * (alpha / omega)
                searchDirection <- add residual (scale beta (subtract searchDirection (scale omega operatorDirection)))
                operatorDirection <- apply p q searchDirection
                matVecApplications <- matVecApplications + 1
                let denominator = frobeniusInner shadowResidual operatorDirection

                if not (Double.IsFinite denominator) || abs denominator <= options.BreakdownTolerance then
                    reason <- Breakdown "The alpha denominator is zero or non-finite."
                    continueIterating <- false
                else
                    alpha <- rho / denominator
                    let shortResidual = subtract residual (scale alpha operatorDirection)
                    let candidate = add solution (scale alpha searchDirection)
                    let shortRelative = residualScale pNorm qNorm gNorm candidate shortResidual
                    iteration <- iteration + 1

                    if not (Double.IsFinite shortRelative) then
                        reason <- Breakdown "The short residual is non-finite."
                        continueIterating <- false
                    elif shortRelative <= options.Tolerance then
                        solution <- candidate
                        residual <- shortResidual
                        relative <- shortRelative
                        reason <- ReachedTolerance
                        continueIterating <- false
                    else
                        let operatorShortResidual = apply p q shortResidual
                        matVecApplications <- matVecApplications + 1
                        let omegaDenominator = frobeniusInner operatorShortResidual operatorShortResidual

                        if not (Double.IsFinite omegaDenominator) || omegaDenominator <= options.BreakdownTolerance then
                            solution <- candidate
                            residual <- shortResidual
                            relative <- shortRelative
                            reason <- Breakdown "The omega denominator is zero or non-finite."
                            continueIterating <- false
                        else
                            omega <- frobeniusInner operatorShortResidual shortResidual / omegaDenominator
                            solution <- add candidate (scale omega shortResidual)
                            residual <- subtract shortResidual (scale omega operatorShortResidual)
                            relative <- residualScale pNorm qNorm gNorm solution residual
                            rhoPrevious <- rho

                            if not (Double.IsFinite omega) || not (Double.IsFinite relative) then
                                reason <- Breakdown "omega or the residual is non-finite."
                                continueIterating <- false
                            elif relative <= options.Tolerance then
                                reason <- ReachedTolerance
                                continueIterating <- false

        // A fresh residual guards against false convergence caused by recurrence drift.
        let verifiedResidual = subtract (apply p q solution) g
        matVecApplications <- matVecApplications + 1
        let verifiedRelative = residualScale pNorm qNorm gNorm solution verifiedResidual
        let converged = Double.IsFinite verifiedRelative && verifiedRelative <= options.Tolerance
        let verifiedReason =
            if converged then ReachedTolerance
            else
                match reason with
                | ReachedTolerance -> Breakdown "The recursively updated residual met the tolerance, but the final fresh residual did not."
                | other -> other

        { Solution = solution
          Converged = converged
          Iterations = iteration
          InitialRelativeResidual = initialRelative
          RelativeResidual = verifiedRelative
          OperatorApplications = matVecApplications
          Termination = verifiedReason }
