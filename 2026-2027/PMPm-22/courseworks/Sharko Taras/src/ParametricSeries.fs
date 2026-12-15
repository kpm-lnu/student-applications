namespace CourseWork2

open Matrix
open UqmeNewtonSolver
open ProjectionSolver

module ParametricSeries =
    type SeriesPoint =
        { Parameter: float
          Cold: NewtonResult
          Warm: NewtonResult
          Projection: ProjectionResult }

    type SeriesReport =
        { Points: SeriesPoint list
          ColdIterations: int
          WarmIterations: int
          ProjectionWork: int
          ProjectionFallbacks: int
          WarmElapsedMilliseconds: int64
          ProjectionElapsedMilliseconds: float
          WarmStartSavings: int
          MaximumWarmResidual: float }

    let private denseDiagonallyDominant n diagonalValue coupling =
        Array2D.init n n (fun i j ->
            if i = j then diagonalValue
            else coupling * (1.0 + float ((i + 3 * j) % 5)) / float n)

    let private targetSolution n parameter =
        Array2D.init n n (fun i j ->
            let baseValue =
                if i = j then 0.08 + 0.01 * float (i % 3)
                else 0.01 * float ((i + j) % 4)
            let perturbation = 0.0025 * parameter * sin (float ((i + 1) * 11 + (j + 1) * 5))
            baseValue + perturbation)

    let problemAt n parameter =
        let a = denseDiagonallyDominant n 1.0 0.08
        let baseB = denseDiagonallyDominant n 2.0 0.06
        let parameterShift = diagonal [| for i in 0 .. n - 1 -> 0.05 * parameter * float (i + 1) / float n |]
        let b = add baseB parameterShift
        let xStar = targetSolution n parameter
        createProblemFromExact a b xStar, xStar

    let runWithProjectionOptions n parameters options projectionOptions =
        let mutable previous = create n n 0.0
        let mutable previousPrevious: T option = None
        let mutable previousHistory: NewtonIteration list = []
        let points =
            parameters
            |> List.map (fun parameter ->
                let problem, exact = problemAt n parameter
                let cold = solve problem (create n n 0.0) (Some exact) options
                let warm = solve problem previous (Some exact) options
                let seedHistory = if List.isEmpty previousHistory then cold.History else previousHistory
                let secantDirections =
                    previousPrevious
                    |> Option.map (fun older -> [ subtract previous older ])
                    |> Option.defaultValue []
                let correctionDirections = seedHistory |> List.map (fun item -> item.Correction)
                let projectionBasis = orthonormalize projectionOptions.BasisTolerance (secantDirections @ correctionDirections)
                let projection = solveWithAdaptiveBasis problem previous (Some exact) options projectionOptions projectionBasis
                previousPrevious <- Some(copy previous)
                previous <- copy warm.Solution
                previousHistory <- warm.History
                { Parameter = parameter; Cold = cold; Warm = warm; Projection = projection })
        let coldIterations = points |> List.sumBy (fun point -> point.Cold.Iterations)
        let warmIterations = points |> List.sumBy (fun point -> point.Warm.Iterations)
        let projectionWork = points |> List.sumBy (fun point -> point.Projection.ProjectedIterations + point.Projection.FullNewtonIterations)
        let projectionFallbacks = points |> List.filter (fun point -> point.Projection.UsedFallback) |> List.length
        let warmElapsedMilliseconds = points |> List.sumBy (fun point -> point.Warm.ElapsedMilliseconds)
        let projectionElapsedMilliseconds =
            points
            |> List.sumBy (fun point -> point.Projection.ProjectedElapsedMilliseconds + float point.Projection.FullNewtonElapsedMilliseconds)
        { Points = points
          ColdIterations = coldIterations
          WarmIterations = warmIterations
          ProjectionWork = projectionWork
          ProjectionFallbacks = projectionFallbacks
          WarmElapsedMilliseconds = warmElapsedMilliseconds
          ProjectionElapsedMilliseconds = projectionElapsedMilliseconds
          WarmStartSavings = coldIterations - warmIterations
          MaximumWarmResidual = points |> List.map (fun point -> point.Warm.FinalRelativeResidual) |> List.max }

    let run n parameters options =
        runWithProjectionOptions n parameters options defaultProjectionOptions
