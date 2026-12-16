namespace CourseWork2

open System
open Matrix
open LinearSolvers

/// Small dense educational implementation. Coefficients are ordered A_0,...,A_p.
/// Galerkin spaces are expanded by coefficient actions, not by a universal
/// convergence theorem. Full-size residuals are always evaluated before success.
module PolynomialProjectionSolver =
    type NewtonOptions =
        { MaxIterations: int
          Tolerance: float
          RelativePivotTolerance: float
          MaxBacktracks: int }

    let defaultNewtonOptions =
        { MaxIterations = 60; Tolerance = 1e-13
          RelativePivotTolerance = 1e-14; MaxBacktracks = 40 }

    type NewtonStatus =
        | NewtonConverged
        | NewtonIterationLimit
        | SingularDerivative
        | LineSearchFailed
        | NonFiniteArithmetic

    type NewtonIteration =
        { Index: int; StepLength: float; Backtracks: int
          ResidualNorm: float; RelativeResidual: float }

    type NewtonResult =
        { Solution: T; Status: NewtonStatus
          RelativeResidual: float; History: NewtonIteration list }

    type ProjectionOptions =
        { MaxDimension: int; Tolerance: float
          DependenceTolerance: float; Newton: NewtonOptions }

    let defaultProjectionOptions n =
        { MaxDimension = n; Tolerance = 1e-12
          DependenceTolerance = 1e-12; Newton = defaultNewtonOptions }

    type ProjectionStatus =
        | ProjectionConverged
        | DimensionLimit
        | BasisBreakdown
        | ReducedSolveFailed of NewtonStatus
        | ProjectionNonFinite

    type ProjectionIteration =
        { Dimension: int; FullResidualNorm: float; RelativeResidual: float
          ProjectedResidualNorm: float; ReducedStatus: NewtonStatus
          ReducedIterations: int; ReducedHistory: NewtonIteration list }

    type ProjectionResult =
        { Solution: T; Basis: T; ReducedSolution: T
          Status: ProjectionStatus; RelativeResidual: float
          History: ProjectionIteration list }

    let norm (x: T) =
        let m = maxAbs x
        if m = 0.0 then 0.0
        else
            let mutable s = 0.0
            for i in 0 .. rows x - 1 do
                for j in 0 .. cols x - 1 do
                    let a = x.[i,j] / m
                    s <- s + a * a
            m * sqrt s

    let private validate (coefficients: T[]) (x: T) =
        let n = rows x
        if n = 0 || cols x <> n then invalidArg "x" "A nonempty square matrix is required."
        if coefficients.Length < 2 then invalidArg "coefficients" "At least A0 and A1 are required."
        for a in coefficients do
            if rows a <> n || cols a <> n || not (isFinite a) then
                invalidArg "coefficients" "Finite square coefficients of the same size are required."
        if not (isFinite x) then invalidArg "x" "A finite matrix is required."

    /// Horner evaluation preserves left-coefficient order: A_j X^j.
    let residual (coefficients: T[]) (x: T) =
        let mutable result = copy coefficients.[coefficients.Length - 1]
        for j in coefficients.Length - 2 .. -1 .. 0 do
            result <- add (multiply result x) coefficients.[j]
        result

    let private powers (x: T) degree =
        let values = Array.zeroCreate<T> (degree + 1)
        values.[0] <- identity (rows x)
        for j in 1 .. degree do values.[j] <- multiply values.[j-1] x
        values

    let applyDerivative (coefficients: T[]) (x: T) (h: T) =
        let p = powers x (coefficients.Length - 1)
        let mutable result = create (rows x) (cols x) 0.0
        for j in 1 .. coefficients.Length - 1 do
            for i in 0 .. j - 1 do
                let term = multiply (multiply (multiply coefficients.[j] p.[i]) h) p.[j-1-i]
                result <- add result term
        result

    /// Column-major vec; vec(L H R) = (R^T tensor L) vec(H).
    let derivativeMatrix (coefficients: T[]) (x: T) =
        let n = rows x
        let p = powers x (coefficients.Length - 1)
        let mutable result = create (n*n) (n*n) 0.0
        for j in 1 .. coefficients.Length - 1 do
            for i in 0 .. j - 1 do
                result <- add result (kronecker (transpose p.[j-1-i]) (multiply coefficients.[j] p.[i]))
        result

    let relativeResidual (coefficients: T[]) (x: T) =
        let r = norm (residual coefficients x)
        let xn = norm x
        let mutable denominator = 0.0
        let mutable power = 1.0
        for a in coefficients do
            denominator <- denominator + norm a * power
            power <- power * xn
        if not (Double.IsFinite denominator) || not (Double.IsFinite r) then Double.NaN
        elif denominator = 0.0 then (if r = 0.0 then 0.0 else Double.PositiveInfinity)
        else r / denominator

    let solveNewton (coefficients: T[]) (initial: T) (options: NewtonOptions) =
        validate coefficients initial
        if options.MaxIterations < 0 || options.MaxBacktracks < 0
           || not (Double.IsFinite options.Tolerance) || options.Tolerance <= 0.0
           || not (Double.IsFinite options.RelativePivotTolerance)
           || options.RelativePivotTolerance <= 0.0 || options.RelativePivotTolerance >= 1.0 then
            invalidArg "options" "Invalid Newton options."
        let scaleFactor = coefficients |> Array.map maxAbs |> Array.max
        let normalized =
            if scaleFactor = 0.0 then coefficients
            else coefficients |> Array.map (map (fun v -> v / scaleFactor))
        let mutable x = copy initial
        let mutable f = residual normalized x
        let mutable r = norm f
        let mutable rr = relativeResidual normalized x
        let mutable k = 0
        let mutable status = NewtonIterationLimit
        let mutable stopped = false
        let mutable history =
            [ { Index = 0; StepLength = 0.0; Backtracks = 0
                ResidualNorm = norm (residual coefficients x); RelativeResidual = rr } ]
        while not stopped do
            if not (isFinite f) || not (Double.IsFinite r) || not (Double.IsFinite rr) then
                status <- NonFiniteArithmetic
                stopped <- true
            elif rr <= options.Tolerance then
                status <- NewtonConverged
                stopped <- true
            elif k >= options.MaxIterations then stopped <- true
            else
                let j = derivativeMatrix normalized x
                let correction =
                    if not (isFinite j) then None
                    else
                        try
                            let lu = luFactorize j (options.RelativePivotTolerance * maxAbs j)
                            Some (unvectorize (rows x) (cols x) (solveWithLu lu (vectorize (negate f))))
                        with :? ArgumentException -> None
                match correction with
                | None ->
                    status <- if isFinite j then SingularDerivative else NonFiniteArithmetic
                    stopped <- true
                | Some h when not (isFinite h) ->
                    status <- NonFiniteArithmetic
                    stopped <- true
                | Some h ->
                    let jh = applyDerivative normalized x h
                    let slope = 2.0 * frobeniusInner (scale (1.0/r) f) (scale (1.0/r) jh)
                    if not (Double.IsFinite slope) || slope >= 0.0 then
                        status <- LineSearchFailed
                        stopped <- true
                    else
                        let mutable t = 1.0
                        let mutable backtracks = 0
                        let mutable accepted = None
                        while accepted.IsNone && backtracks <= options.MaxBacktracks do
                            let trial = add x (scale t h)
                            let tf = residual normalized trial
                            let tr = norm tf
                            let merit = 1.0 + 1e-4 * t * slope
                            if isFinite trial && isFinite tf && Double.IsFinite tr
                               && merit > 0.0 && tr < r && tr <= r * sqrt merit then
                                accepted <- Some (trial, tf, tr)
                            else
                                t <- t * 0.5
                                backtracks <- backtracks + 1
                        match accepted with
                        | None -> status <- LineSearchFailed; stopped <- true
                        | Some (trial, tf, tr) ->
                            x <- trial
                            f <- tf
                            r <- tr
                            rr <- relativeResidual normalized x
                            k <- k + 1
                            history <-
                                { Index = k; StepLength = t; Backtracks = backtracks
                                  ResidualNorm = norm (residual coefficients x); RelativeResidual = rr } :: history
        { Solution = x; Status = status; RelativeResidual = relativeResidual coefficients x
          History = List.rev history }

    let compress (coefficients: T[]) (basis: T) =
        let vt = transpose basis
        coefficients |> Array.map (fun a -> multiply (multiply vt a) basis)

    let lift (basis: T) (y: T) = multiply (multiply basis y) (transpose basis)

    let private appendIndependent (basis: T) (candidate: float[]) dependenceTolerance =
        let n = rows basis
        let m = cols basis
        let initialNorm = vectorNorm candidate
        let w = Array.copy candidate
        for _pass in 1 .. 2 do
            for j in 0 .. m - 1 do
                let h = Array.init n (fun i -> basis.[i,j] * w.[i]) |> Array.sum
                for i in 0 .. n - 1 do w.[i] <- w.[i] - h * basis.[i,j]
        let wn = vectorNorm w
        if initialNorm = 0.0 || not (Double.IsFinite wn) || wn <= dependenceTolerance * initialNorm then None
        else
            // Deterministic sign makes the tridiagonal example use e1,e2,... .
            let first = w |> Array.tryFind (fun v -> abs v > dependenceTolerance * wn)
            let sign = match first with Some a when a < 0.0 -> -1.0 | _ -> 1.0
            Some (Array2D.init n (m+1) (fun i j -> if j < m then basis.[i,j] else sign*w.[i]/wn))

    let solveProjection (coefficients: T[]) (initialBasis: T) (options: ProjectionOptions) =
        let n = rows initialBasis
        validate coefficients (create n n 0.0)
        if cols initialBasis = 0 || cols initialBasis > n || not (isFinite initialBasis) then
            invalidArg "initialBasis" "A finite nonempty basis with at most n columns is required."
        if options.MaxDimension < cols initialBasis || options.MaxDimension > n
           || not (Double.IsFinite options.Tolerance) || options.Tolerance <= 0.0
           || not (Double.IsFinite options.DependenceTolerance)
           || options.DependenceTolerance <= 0.0 || options.DependenceTolerance >= 1.0 then
            invalidArg "options" "Invalid projection options."
        let mutable basis = create n 0 0.0
        for j in 0 .. cols initialBasis - 1 do
            let column = Array.init n (fun i -> initialBasis.[i,j])
            match appendIndependent basis column options.DependenceTolerance with
            | Some next -> basis <- next
            | None -> invalidArg "initialBasis" "The initial columns must be linearly independent."
        let mutable y = create (cols basis) (cols basis) 0.0
        let mutable x = lift basis y
        let mutable rr = Double.PositiveInfinity
        let mutable status = DimensionLimit
        let mutable stopped = false
        let mutable history = []
        while not stopped do
            let reduced = solveNewton (compress coefficients basis) y options.Newton
            y <- reduced.Solution
            x <- lift basis y
            let f = residual coefficients x
            rr <- relativeResidual coefficients x
            let projectedNorm = norm (multiply (multiply (transpose basis) f) basis)
            history <-
                { Dimension = cols basis; FullResidualNorm = norm f; RelativeResidual = rr
                  ProjectedResidualNorm = projectedNorm; ReducedStatus = reduced.Status
                  ReducedIterations = reduced.History.Length - 1
                  ReducedHistory = reduced.History } :: history
            if not (isFinite f) || not (Double.IsFinite rr) then
                status <- ProjectionNonFinite; stopped <- true
            elif rr <= options.Tolerance then
                status <- ProjectionConverged; stopped <- true
            elif reduced.Status <> NewtonConverged then
                status <- ReducedSolveFailed reduced.Status; stopped <- true
            elif cols basis >= options.MaxDimension then
                status <- DimensionLimit; stopped <- true
            else
                let mutable next = None
                // Generalized polynomial closure: seek the first independent A_j v_i.
                // On X^p+2X-S this is exactly a polynomial Krylov space of S.
                for a in coefficients do
                    if next.IsNone then
                        let av = multiply a basis
                        for j in 0 .. cols basis - 1 do
                            if next.IsNone then
                                next <- appendIndependent basis (Array.init n (fun i -> av.[i,j])) options.DependenceTolerance
                match next with
                | None -> status <- BasisBreakdown; stopped <- true
                | Some expanded ->
                    let oldDimension = rows y
                    basis <- expanded
                    y <- Array2D.init (cols basis) (cols basis) (fun i j ->
                        if i < oldDimension && j < oldDimension then y.[i,j] else 0.0)
        { Solution = x; Basis = basis; ReducedSolution = y; Status = status
          RelativeResidual = rr; History = List.rev history }
