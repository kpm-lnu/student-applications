namespace CourseWork2

open System
open Matrix
open LinearSolvers

/// Dense candidate computation for AX^2 + BX + C = 0. A small residual is
/// deliberately called a candidate; the separate exact checker certifies it.
module GeneralQmeSolver =
    type Options =
        { MaxIterations: int
          ResidualTolerance: float
          RelativePivotTolerance: float
          MaxBacktracks: int
          Armijo: float
          Shrink: float }

    let defaultOptions =
        { MaxIterations = 40
          ResidualTolerance = 1e-13
          RelativePivotTolerance = 1e-14
          MaxBacktracks = 50
          Armijo = 1e-4
          Shrink = 0.5 }

    type Status =
        | ResidualToleranceReached
        | IterationLimit
        | SingularJacobian
        | LineSearchFailed
        | NonFiniteArithmetic

    type Iteration =
        { Index: int
          StepLength: float
          Backtracks: int
          ScaledResidual: float
          RelativeResidual: float }

    type Result =
        { Solution: T
          Status: Status
          RelativeResidual: float
          History: Iteration list }

    let private validate (problem: UqmeNewtonSolver.QuadraticProblem) (x: T) =
        let n = rows x
        if n = 0 || cols x <> n then invalidArg "x" "A nonempty square initial matrix is required."
        for matrix in [ problem.A; problem.B; problem.C ] do
            if rows matrix <> n || cols matrix <> n then
                invalidArg "problem" "A, B, C and X must have the same square dimensions."
            if not (isFinite matrix) then invalidArg "problem" "Coefficients must be finite."
        if not (isFinite x) then invalidArg "x" "The initial matrix must be finite."

    // Scaled sum of squares avoids overflow solely from the norm evaluation.
    let private norm (x: T) =
        let m = maxAbs x
        if m = 0.0 then 0.0
        else
            let mutable s = 0.0
            for i in 0 .. rows x - 1 do
                for j in 0 .. cols x - 1 do
                    let v = x.[i, j] / m
                    s <- s + v * v
            m * sqrt s

    let private normalized (problem: UqmeNewtonSolver.QuadraticProblem) =
        let s = max (maxAbs problem.A) (max (maxAbs problem.B) (maxAbs problem.C))
        if s = 0.0 then problem
        else
            { UqmeNewtonSolver.QuadraticProblem.A = map (fun v -> v / s) problem.A
              B = map (fun v -> v / s) problem.B
              C = map (fun v -> v / s) problem.C }

    let private relative (problem: UqmeNewtonSolver.QuadraticProblem) x residualNorm =
        let xNorm = norm x
        let denominator = norm problem.A * xNorm * xNorm + norm problem.B * xNorm + norm problem.C
        if not (Double.IsFinite denominator) then Double.NaN
        elif denominator = 0.0 then (if residualNorm = 0.0 then 0.0 else Double.PositiveInfinity)
        else residualNorm / denominator

    let solve (problem: UqmeNewtonSolver.QuadraticProblem) initial options =
        validate problem initial
        if options.MaxIterations < 0 || options.MaxBacktracks < 0
           || not (Double.IsFinite options.ResidualTolerance) || options.ResidualTolerance <= 0.0
           || not (Double.IsFinite options.RelativePivotTolerance) || options.RelativePivotTolerance <= 0.0
           || options.RelativePivotTolerance >= 1.0
           || not (Double.IsFinite options.Armijo) || options.Armijo <= 0.0 || options.Armijo >= 0.5
           || not (Double.IsFinite options.Shrink) || options.Shrink <= 0.0 || options.Shrink >= 1.0 then
            invalidArg "options" "Invalid general QME solver options."
        let current = normalized problem
        let mutable x = copy initial
        let mutable f = UqmeNewtonSolver.residual current x
        let mutable r = norm f
        let mutable rr = relative current x r
        let mutable history = []
        let mutable status = IterationLimit
        let mutable stopped = false
        let mutable k = 0
        while not stopped do
            if not (isFinite f) || not (Double.IsFinite r) || not (Double.IsFinite rr) then
                status <- NonFiniteArithmetic
                stopped <- true
            elif rr <= options.ResidualTolerance then
                status <- ResidualToleranceReached
                stopped <- true
            elif k >= options.MaxIterations then
                stopped <- true
            else
                let j = UqmeNewtonSolver.linearizedSystem current x
                let step =
                    if not (isFinite j) then None
                    else
                        try
                            let lu = luFactorize j (options.RelativePivotTolerance * maxAbs j)
                            Some (unvectorize (rows x) (cols x) (solveWithLu lu (vectorize (negate f))))
                        with :? ArgumentException -> None
                match step with
                | None ->
                    status <- if isFinite j then SingularJacobian else NonFiniteArithmetic
                    stopped <- true
                | Some h when not (isFinite h) ->
                    status <- NonFiniteArithmetic
                    stopped <- true
                | Some h ->
                    let jh = UqmeNewtonSolver.applyLinearized current x h
                    let slopeRatio = 2.0 * frobeniusInner (map (fun v -> v / r) f) (map (fun v -> v / r) jh)
                    if not (Double.IsFinite slopeRatio) || slopeRatio >= 0.0 then
                        status <- LineSearchFailed
                        stopped <- true
                    else
                        let mutable t = 1.0
                        let mutable accepted = None
                        let mutable backtracks = 0
                        while accepted.IsNone && backtracks <= options.MaxBacktracks do
                            let trial = add x (scale t h)
                            let trialF = UqmeNewtonSolver.residual current trial
                            let trialNorm = norm trialF
                            let meritRatio = 1.0 + options.Armijo * t * slopeRatio
                            if isFinite trial && isFinite trialF && Double.IsFinite trialNorm
                               && meritRatio > 0.0 && trialNorm < r
                               && trialNorm <= r * sqrt meritRatio then
                                accepted <- Some (trial, trialF, trialNorm)
                            else
                                t <- t * options.Shrink
                                backtracks <- backtracks + 1
                        match accepted with
                        | None ->
                            status <- LineSearchFailed
                            stopped <- true
                        | Some (trial, trialF, trialNorm) ->
                            x <- trial
                            f <- trialF
                            r <- trialNorm
                            rr <- relative current x r
                            k <- k + 1
                            history <-
                                { Index = k; StepLength = t; Backtracks = backtracks
                                  ScaledResidual = r; RelativeResidual = rr } :: history
        { Solution = x; Status = status; RelativeResidual = rr; History = List.rev history }

    /// Untrusted binary64 R, computed against the ORIGINAL coefficients.
    /// Its inverse defect is recomputed exactly by qme-general-certificate.mjs.
    let approximateInverse (problem: UqmeNewtonSolver.QuadraticProblem) x relativePivotTolerance =
        validate problem x
        if not (Double.IsFinite relativePivotTolerance) || relativePivotTolerance <= 0.0
           || relativePivotTolerance >= 1.0 then invalidArg "relativePivotTolerance" "Invalid pivot tolerance."
        let j = UqmeNewtonSolver.linearizedSystem problem x
        if not (isFinite j) then invalidArg "problem" "Jacobian arithmetic is not finite."
        let n = rows j
        let lu = luFactorize j (relativePivotTolerance * maxAbs j)
        let columns = Array.init n (fun col -> solveWithLu lu (Array.init n (fun row -> if row = col then 1.0 else 0.0)))
        let r = Array2D.init n n (fun row col -> columns.[col].[row])
        if not (isFinite r) then invalidArg "problem" "Inverse arithmetic is not finite."
        r
