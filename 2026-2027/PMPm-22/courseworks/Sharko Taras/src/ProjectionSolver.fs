namespace CourseWork2

open System.Diagnostics
open Matrix
open LinearSolvers
open UqmeNewtonSolver

module ProjectionSolver =
    type ProjectionOptions =
        { MaxProjectedIterations: int
          BasisTolerance: float
          MaxBasisExpansions: int }

    type ProjectionResult =
        { Solution: T
          Converged: bool
          ProjectedIterations: int
          FullNewtonIterations: int
          BasisDimension: int
          BasisExpansions: int
          ReducedSystemDimension: int
          UsedFallback: bool
          ProjectedElapsedMilliseconds: float
          FullNewtonElapsedMilliseconds: int64
          FinalRelativeResidual: float }

    let defaultProjectionOptions =
        { MaxProjectedIterations = 3
          BasisTolerance = 1e-12
          MaxBasisExpansions = 2 }

    let private dot (a: float[]) (b: float[]) =
        Array.map2 (*) a b |> Array.sum

    let private norm (vector: float[]) =
        sqrt (dot vector vector)

    let orthonormalize tolerance (matrices: T list) =
        let mutable vectors: float[] list = []
        for matrix in matrices do
            let mutable candidate = vectorize matrix
            for basisVector in vectors do
                let coefficient = dot candidate basisVector
                for i in 0 .. candidate.Length - 1 do candidate.[i] <- candidate.[i] - coefficient * basisVector.[i]
            let length = norm candidate
            if length > tolerance then
                vectors <- vectors @ [ candidate |> Array.map (fun value -> value / length) ]
        vectors
        |> List.map (fun vector -> unvectorize (int (sqrt (float vector.Length))) (int (sqrt (float vector.Length))) vector)

    let basisFromHistory tolerance (history: NewtonIteration list) =
        history |> List.map (fun item -> item.Correction) |> orthonormalize tolerance

    let private projectedCorrection (problem: QuadraticProblem) (x: T) (basis: T list) =
        if List.isEmpty basis then None
        else
            try
                let n = rows x
                let dimension = n * n
                let rhs = residual problem x |> negate |> vectorize
                let images = basis |> List.map (fun direction -> applyLinearized problem x direction |> vectorize) |> List.toArray
                let basisCount = images.Length
                let normal = Array2D.zeroCreate basisCount basisCount
                let reducedRhs = Array.zeroCreate basisCount
                for i in 0 .. basisCount - 1 do
                    for j in 0 .. basisCount - 1 do normal.[i, j] <- dot images.[i] images.[j]
                    reducedRhs.[i] <- dot images.[i] rhs
                let coefficients =
                    luFactorize normal 1e-14
                    |> fun factorization -> solveWithLu factorization reducedRhs
                let correctionVector = Array.zeroCreate dimension
                for i in 0 .. basisCount - 1 do
                    let direction = vectorize (List.item i basis)
                    for j in 0 .. dimension - 1 do correctionVector.[j] <- correctionVector.[j] + coefficients.[i] * direction.[j]
                Some (unvectorize n n correctionVector)
            with _ -> None

    let solveWithBasis (problem: QuadraticProblem) (initialGuess: T) exactSolution options projectionOptions basis =
        let scale = max (frobeniusNorm problem.C) 1.0
        let projectedTimer = Stopwatch.StartNew()
        let mutable x = copy initialGuess
        let mutable iteration = 0
        let mutable relativeResidual = frobeniusNorm (residual problem x) / scale
        while iteration < projectionOptions.MaxProjectedIterations && relativeResidual > options.Tolerance do
            match projectedCorrection problem x basis with
            | None -> iteration <- projectionOptions.MaxProjectedIterations
            | Some correction ->
                x <- add x correction
                relativeResidual <- frobeniusNorm (residual problem x) / scale
                iteration <- iteration + 1
        let projectedConverged = relativeResidual <= options.Tolerance
        projectedTimer.Stop()
        let fallbackResult = solve problem x exactSolution options
        { Solution = fallbackResult.Solution
          Converged = fallbackResult.Converged
          ProjectedIterations = iteration
          FullNewtonIterations = fallbackResult.Iterations
          BasisDimension = basis.Length
          ReducedSystemDimension = basis.Length
          UsedFallback = not projectedConverged
          BasisExpansions = 0
          ProjectedElapsedMilliseconds = projectedTimer.Elapsed.TotalMilliseconds
          FullNewtonElapsedMilliseconds = fallbackResult.ElapsedMilliseconds
          FinalRelativeResidual = fallbackResult.FinalRelativeResidual }

    let solveWithAdaptiveBasis (problem: QuadraticProblem) (initialGuess: T) exactSolution options projectionOptions basis =
        let scale = max (frobeniusNorm problem.C) 1.0
        let projectedTimer = Stopwatch.StartNew()
        let mutable x = copy initialGuess
        let mutable activeBasis = basis
        let mutable iteration = 0
        let mutable expansions = 0
        let mutable relativeResidual = frobeniusNorm (residual problem x) / scale

        let tryExpandBasis currentBasis currentX =
            if expansions >= projectionOptions.MaxBasisExpansions then currentBasis
            else
                try
                    let directCorrection = oneNewtonCorrection problem currentX options
                    let expanded = orthonormalize projectionOptions.BasisTolerance (currentBasis @ [ directCorrection ])
                    if expanded.Length > currentBasis.Length then
                        expansions <- expansions + 1
                        expanded
                    else
                        expansions <- projectionOptions.MaxBasisExpansions
                        currentBasis
                with _ ->
                    expansions <- projectionOptions.MaxBasisExpansions
                    currentBasis

        while iteration < projectionOptions.MaxProjectedIterations && relativeResidual > options.Tolerance do
            match projectedCorrection problem x activeBasis with
            | None ->
                let expanded = tryExpandBasis activeBasis x
                if expanded.Length = activeBasis.Length then iteration <- projectionOptions.MaxProjectedIterations
                else activeBasis <- expanded
            | Some correction ->
                let candidate = add x correction
                let candidateResidual = frobeniusNorm (residual problem candidate) / scale
                if candidateResidual < relativeResidual * (1.0 - 1e-10) then
                    x <- candidate
                    relativeResidual <- candidateResidual
                    iteration <- iteration + 1
                else
                    let expanded = tryExpandBasis activeBasis x
                    if expanded.Length = activeBasis.Length then iteration <- projectionOptions.MaxProjectedIterations
                    else activeBasis <- expanded

        let projectedConverged = relativeResidual <= options.Tolerance
        projectedTimer.Stop()
        let fallbackResult = solve problem x exactSolution options
        { Solution = fallbackResult.Solution
          Converged = fallbackResult.Converged
          ProjectedIterations = iteration
          FullNewtonIterations = fallbackResult.Iterations
          BasisDimension = activeBasis.Length
          BasisExpansions = expansions
          ReducedSystemDimension = activeBasis.Length
          UsedFallback = not projectedConverged
          ProjectedElapsedMilliseconds = projectedTimer.Elapsed.TotalMilliseconds
          FullNewtonElapsedMilliseconds = fallbackResult.ElapsedMilliseconds
          FinalRelativeResidual = fallbackResult.FinalRelativeResidual }
