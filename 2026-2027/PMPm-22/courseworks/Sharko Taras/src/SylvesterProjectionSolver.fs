namespace CourseWork2

open System
open Matrix

/// Dense educational two-sided polynomial or fixed-pole rational Krylov/Galerkin solver.
/// Stores full traces deliberately; this is not a large-scale sparse implementation.
module SylvesterProjectionSolver =
    type Options = { MaxIterations: int; Tolerance: float; DeflationTolerance: float }
    type ShiftFactor = { Operator: T; Lower: T; Upper: T; Permutation: int[] }
    type CandidateSolve = { Input: T; PermutedInput: T; Forward: T }
    type Orthogonalization =
        { Input: float[]; FirstPass: float[]; SecondPass: float[]
          Remainder: float[]; RemainderNorm: float; Accepted: bool }
    type Step =
        { Iteration: int; V: T; W: T; LeftCandidates: T; RightCandidates: T
          LeftGeneration: CandidateSolve option; RightGeneration: CandidateSolve option
          LeftOrthogonalization: Orthogonalization[]; RightOrthogonalization: Orthogonalization[]
          AV: T; BtW: T; ReducedA: T; ReducedB: T; ReducedC: T
          Operator: T; Lower: T; Upper: T; Permutation: int[]
          RightHandSide: float[]; PermutedRightHandSide: float[]; ForwardSolution: float[]
          Y: T; Solution: T; ResidualMatrix: T; GalerkinResidual: T
          RelativeResidual: float; LeftOrthogonality: float; RightOrthogonality: float }
    type Result =
        { Solution: T; Converged: bool; StopReason: string
          RelativeResidual: float; History: Step[]
          LeftShiftFactor: ShiftFactor option; RightShiftFactor: ShiftFactor option
          BasisMultiplicationColumns: int; ShiftSolveColumns: int; ShiftFactorizations: int }

    let residual a b c x = subtract (add (multiply a x) (multiply x b)) c

    /// Squared energy norm for a symmetric positive definite Sylvester operator.
    let energyErrorSquared a b exact x =
        let e = subtract exact x
        frobeniusInner e (add (multiply a e) (multiply e b))

    let private columns n (vectors: ResizeArray<float[]>) =
        Array2D.init n vectors.Count (fun i j -> vectors.[j].[i])

    let private extend tolerance (basis: ResizeArray<float[]>) (candidates: T) =
        let added = ResizeArray<float[]>()
        let events = ResizeArray<Orthogonalization>()
        for j in 0 .. cols candidates - 1 do
            let input = Array.init (rows candidates) (fun i -> candidates.[i,j])
            let u = Array.copy input
            let pass () =
                Array.init basis.Count (fun k ->
                    let q = basis.[k]
                    let h = Array.map2 (*) q u |> Array.sum
                    for i in 0 .. u.Length - 1 do u.[i] <- u.[i] - h * q.[i]
                    h)
            let first = pass ()
            let second = pass ()
            let norm = vectorNorm u
            let accepted = basis.Count < rows candidates && norm > tolerance * vectorNorm input
            events.Add { Input = input; FirstPass = first; SecondPass = second
                         Remainder = Array.copy u; RemainderNorm = norm; Accepted = accepted }
            if accepted then
                let q = u |> Array.map (fun value -> value / norm)
                basis.Add q
                added.Add q
        columns (rows candidates) added, events.ToArray()

    let solveWithMethod methodName shift a b f g options =
        if methodName <> "polynomial" && methodName <> "rational" then invalidArg "methodName" "Unknown projection method."
        if not (Double.IsFinite shift) || shift <= 0.0 then invalidArg "shift" "Use a positive finite shift; the rational pole is -shift."
        let n, m = rows a, rows b
        if n = 0 || m = 0 || cols a <> n || cols b <> m || rows f <> n || rows g <> m || cols f <> cols g || cols f = 0 then
            invalidArg "f" "Expected square A, B and compatible nonempty factors F, G."
        if [a;b;f;g] |> List.exists (isFinite >> not) then invalidArg "a" "All entries must be finite."
        if options.MaxIterations < 1 || not (Double.IsFinite options.Tolerance) || options.Tolerance <= 0.0
           || not (Double.IsFinite options.DeflationTolerance) || options.DeflationTolerance <= 0.0 || options.DeflationTolerance >= 1.0 then
            invalidArg "options" "Invalid iteration, convergence or deflation limit."
        let c = multiply f (transpose g)
        let denominator = max (frobeniusNorm c) 1.0
        let mutable x = create n m 0.0
        let mutable rho = frobeniusNorm c / denominator
        let mutable reason = if rho <= options.Tolerance then "converged" else "iteration-limit"
        let history = ResizeArray<Step>()
        let left, right = ResizeArray<float[]>(), ResizeArray<float[]>()
        let mutable leftCandidates, rightCandidates = copy f, copy g
        let mutable leftGeneration, rightGeneration = None, None
        let mutable leftFactor, rightFactor = None, None
        let mutable multiplicationColumns, solveColumns = 0, 0
        let prepare coefficient =
            let shifted = add coefficient (scale shift (identity (rows coefficient)))
            let lu = LinearSolvers.luFactorize shifted (1e-14 * maxAbs shifted)
            let size = rows coefficient
            let trace = { Operator = shifted
                          Lower = Array2D.init size size (fun i j -> if i=j then 1.0 elif i>j then lu.LU.[i,j] else 0.0)
                          Upper = Array2D.init size size (fun i j -> if i<=j then lu.LU.[i,j] else 0.0)
                          Permutation = lu.Pivot }
            lu, trace
        let generate (lu: LinearSolvers.LuFactorization) input =
            let pb = Array2D.init (rows input) (cols input) (fun i j -> input.[lu.Pivot.[i],j])
            let forward = copy pb
            for col in 0 .. cols input - 1 do
                for i in 0 .. rows input - 1 do
                    for j in 0 .. i-1 do forward.[i,col] <- forward.[i,col] - lu.LU.[i,j]*forward.[j,col]
            let vectors = Array.init (cols input) (fun j -> LinearSolvers.solveWithLu lu (Array.init (rows input) (fun i -> input.[i,j])))
            Array2D.init (rows input) (cols input) (fun i j -> vectors.[j].[i]),
            Some { Input = input; PermutedInput = pb; Forward = forward }
        let mutable finished = rho <= options.Tolerance
        while not finished && history.Count < options.MaxIterations do
            let newLeft, leftEvents = extend options.DeflationTolerance left leftCandidates
            let newRight, rightEvents = extend options.DeflationTolerance right rightCandidates
            if cols newLeft = 0 && cols newRight = 0 || left.Count = 0 || right.Count = 0 then
                reason <- "basis-exhausted"
                finished <- true
            else
                let v, w = columns n left, columns m right
                let av, btw = multiply a v, multiply (transpose b) w
                let ar = multiply (transpose v) av
                let br = multiply (transpose btw) w
                let cr = multiply (multiply (transpose v) c) w
                let op = add (kronecker (identity right.Count) ar) (kronecker (transpose br) (identity left.Count))
                // A singular projected operator is reported, never hidden by a full-space fallback.
                let factor =
                    try Some (LinearSolvers.luFactorize op (1e-14 * maxAbs op))
                    with :? ArgumentException -> None
                match factor with
                | None ->
                    reason <- "singular-projected-system"
                    finished <- true
                | Some lu ->
                    let rhs = vectorize cr
                    let pb = Array.init rhs.Length (fun i -> rhs.[lu.Pivot.[i]])
                    let forward = Array.copy pb
                    for i in 0 .. rhs.Length - 1 do
                        for j in 0 .. i - 1 do forward.[i] <- forward.[i] - lu.LU.[i,j] * forward.[j]
                    let y = unvectorize left.Count right.Count (LinearSolvers.solveWithLu lu rhs)
                    x <- multiply (multiply v y) (transpose w)
                    let r = residual a b c x
                    rho <- frobeniusNorm r / denominator
                    let orth q = frobeniusNorm (subtract (multiply (transpose q) q) (identity (cols q)))
                    history.Add
                        { Iteration = history.Count + 1; V = v; W = w
                          LeftCandidates = leftCandidates; RightCandidates = rightCandidates
                          LeftGeneration = leftGeneration; RightGeneration = rightGeneration
                          LeftOrthogonalization = leftEvents; RightOrthogonalization = rightEvents
                          AV = av; BtW = btw; ReducedA = ar; ReducedB = br; ReducedC = cr
                          Operator = op
                          Lower = Array2D.init rhs.Length rhs.Length (fun i j -> if i = j then 1.0 elif i > j then lu.LU.[i,j] else 0.0)
                          Upper = Array2D.init rhs.Length rhs.Length (fun i j -> if i <= j then lu.LU.[i,j] else 0.0)
                          Permutation = lu.Pivot; RightHandSide = rhs; PermutedRightHandSide = pb; ForwardSolution = forward
                          Y = y; Solution = x; ResidualMatrix = r; GalerkinResidual = multiply (multiply (transpose v) r) w
                          RelativeResidual = rho; LeftOrthogonality = orth v; RightOrthogonality = orth w }
                    if not (Double.IsFinite rho) || not (isFinite x) then
                        reason <- "numerical-failure"
                        finished <- true
                    elif rho <= options.Tolerance then
                        reason <- "converged"
                        finished <- true
                    elif history.Count < options.MaxIterations then
                        if methodName = "polynomial" then
                            leftCandidates <- multiply a newLeft
                            rightCandidates <- multiply (transpose b) newRight
                            multiplicationColumns <- multiplicationColumns + cols newLeft + cols newRight
                        else
                            // Factor only once per side; no explicit inverse, no oracle spectrum.
                            try
                                if leftFactor.IsNone then leftFactor <- Some (prepare a)
                                if rightFactor.IsNone then rightFactor <- Some (prepare (transpose b))
                                let lc, lg = generate (fst leftFactor.Value) newLeft
                                let rc, rg = generate (fst rightFactor.Value) newRight
                                leftCandidates <- lc
                                rightCandidates <- rc
                                leftGeneration <- lg
                                rightGeneration <- rg
                                solveColumns <- solveColumns + cols newLeft + cols newRight
                            with :? ArgumentException ->
                                reason <- "singular-shifted-system"
                                finished <- true
        { Solution = x; Converged = reason = "converged"; StopReason = reason; RelativeResidual = rho; History = history.ToArray()
          LeftShiftFactor = Option.map snd leftFactor; RightShiftFactor = Option.map snd rightFactor
          BasisMultiplicationColumns = multiplicationColumns; ShiftSolveColumns = solveColumns
          ShiftFactorizations = (if leftFactor.IsSome then 1 else 0) + (if rightFactor.IsSome then 1 else 0) }

    /// Backwards-compatible polynomial entry point.
    let solve a b f g options = solveWithMethod "polynomial" 1.0 a b f g options

    /// Positive diagonal coefficients: exact solution computed entrywise, independently of LU.
    let controlCase n rank =
        if n < 2 || rank < 1 || rank > min 2 n then invalidArg "rank" "Use n >= 2 and rank 1 or 2."
        let a = diagonal (Array.init n (fun i -> 1.0 + 3.0 * float i / float (n-1)))
        let b = diagonal (Array.init n (fun i -> 2.0 + 4.0 * float i / float (n-1)))
        let f = Array2D.init n rank (fun i j -> if j = 0 then 1.0 / sqrt (float n) else (float i + 1.0) / float n)
        let g = Array2D.init n rank (fun i j -> if j = 0 then (1.0 + float i / float n) / sqrt (float n) else cos (float (i+1)))
        let c = multiply f (transpose g)
        let exact = Array2D.init n n (fun i j -> c.[i,j] / (a.[i,i] + b.[j,j]))
        a, b, f, g, exact
