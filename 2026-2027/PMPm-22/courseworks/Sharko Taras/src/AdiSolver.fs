namespace CourseWork2

open System
open Matrix
open LinearSolvers

module AdiSolver =
    type AdiOptions =
        { Shift: float
          MaxIterations: int
          Tolerance: float }

    type AdiResult =
        { Solution: T
          Converged: bool
          Iterations: int
          RelativeResidual: float }

    type AdiIteration =
        { Iteration: int
          XHalf: T
          Solution: T
          ResidualMatrix: T
          RelativeResidual: float }

    let private solveColumns factorization (rhs: T) =
        let result = Array2D.zeroCreate (rows rhs) (cols rhs)
        for j in 0 .. cols rhs - 1 do
            let column = Array.init (rows rhs) (fun i -> rhs.[i, j])
            let solved = solveWithLu factorization column
            for i in 0 .. rows rhs - 1 do result.[i, j] <- solved.[i]
        result

    let private iterate record (a: T) (b: T) (c: T) options initialGuess =
        let n, m = rows a, rows b
        if n = 0 || m = 0 || cols a <> n || cols b <> m || rows c <> n || cols c <> m then
            invalidArg "c" "Expected square A, B and an n-by-m right-hand side."
        if rows initialGuess <> n || cols initialGuess <> m then
            invalidArg "initialGuess" "The initial guess must have the same dimensions as C."
        let leftShift = scale options.Shift (identity n)
        let rightShift = scale options.Shift (identity m)
        // A fixed shift keeps both coefficients constant. Factor each on its first use.
        let leftLU = lazy (luFactorize (add a leftShift) 1e-14)
        let rightLU = lazy (luFactorize (transpose (add b rightShift)) 1e-14)
        let leftMinus, rightMinus = subtract a leftShift, subtract b rightShift
        let scalarZeroB = m = 1 && b.[0,0] = 0.0 && options.Shift <> 0.0
        let residual x = subtract (add (multiply a x) (multiply x b)) c
        let mutable x = initialGuess
        let denominator = max (frobeniusNorm c) 1.0
        let mutable relativeResidual = frobeniusNorm (residual x) / denominator
        let mutable iteration = 0
        while iteration < options.MaxIterations && relativeResidual > options.Tolerance do
            let half = solveColumns leftLU.Value (subtract c (multiply x rightMinus))
            // For B=[0], eliminating C via the first half-step gives x_next = 2*x_half - x.
            x <- if scalarZeroB then subtract (scale 2.0 half) x
                 else
                     let rhs = subtract c (multiply leftMinus half)
                     transpose (solveColumns rightLU.Value (transpose rhs))
            let r = residual x
            relativeResidual <- frobeniusNorm r / denominator
            iteration <- iteration + 1
            record { Iteration = iteration; XHalf = half; Solution = x
                     ResidualMatrix = r; RelativeResidual = relativeResidual }
        { Solution = x
          Converged = relativeResidual <= options.Tolerance
          Iterations = iteration
          RelativeResidual = relativeResidual }

    let solve a b c options initialGuess =
        iterate ignore a b c options initialGuess

    let solveWithHistory a b c options initialGuess =
        let history = ResizeArray<AdiIteration>()
        let result = iterate history.Add a b c options initialGuess
        result, history.ToArray()
