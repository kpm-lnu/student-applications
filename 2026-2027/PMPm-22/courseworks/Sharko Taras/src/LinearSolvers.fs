namespace CourseWork2

open System
open Matrix

module LinearSolvers =
    type LuFactorization =
        { LU: T
          Pivot: int[] }

    let private swapRows (a: T) r1 r2 =
        if r1 <> r2 then
            for j in 0 .. cols a - 1 do
                let value = a.[r1, j]
                a.[r1, j] <- a.[r2, j]
                a.[r2, j] <- value

    // Doolittle LU with partial pivoting at every elimination step.
    let luFactorize (a: T) pivotTolerance =
        if rows a <> cols a then invalidArg "a" "LU factorization requires a square matrix."
        let n = rows a
        let lu = copy a
        let pivot = Array.init n id

        for k in 0 .. n - 1 do
            let pivotRow =
                [| k .. n - 1 |]
                |> Array.maxBy (fun i -> abs lu.[i, k])

            if abs lu.[pivotRow, k] <= pivotTolerance then
                invalidArg "a" "Matrix is singular or too ill-conditioned for the selected pivot tolerance."

            swapRows lu k pivotRow
            let oldPivot = pivot.[k]
            pivot.[k] <- pivot.[pivotRow]
            pivot.[pivotRow] <- oldPivot

            for i in k + 1 .. n - 1 do
                lu.[i, k] <- lu.[i, k] / lu.[k, k]
                for j in k + 1 .. n - 1 do
                    lu.[i, j] <- lu.[i, j] - lu.[i, k] * lu.[k, j]

        { LU = lu; Pivot = pivot }

    let solveWithLu factorization (rhs: float[]) =
        let lu = factorization.LU
        let n = rows lu
        if rhs.Length <> n then invalidArg "rhs" "Right-hand side has the wrong length."

        let permuted = Array.init n (fun i -> rhs.[factorization.Pivot.[i]])
        let y = Array.copy permuted
        for i in 0 .. n - 1 do
            for j in 0 .. i - 1 do
                y.[i] <- y.[i] - lu.[i, j] * y.[j]

        let x = Array.copy y
        for i in n - 1 .. -1 .. 0 do
            for j in i + 1 .. n - 1 do
                x.[i] <- x.[i] - lu.[i, j] * x.[j]
            x.[i] <- x.[i] / lu.[i, i]
        x

    let solveLu (a: T) (rhs: float[]) = solveWithLu (luFactorize a 1e-14) rhs

    // Independent reference implementation used for comparison tests.
    let solveDirect (a: T) (rhs: float[]) =
        if rows a <> cols a then invalidArg "a" "Direct solve requires a square matrix."
        let n = rows a
        if rhs.Length <> n then invalidArg "rhs" "Right-hand side has the wrong length."
        let coefficients = copy a
        let values = Array.copy rhs

        for k in 0 .. n - 1 do
            let pivotRow = [| k .. n - 1 |] |> Array.maxBy (fun i -> abs coefficients.[i, k])
            if abs coefficients.[pivotRow, k] <= 1e-14 then invalidArg "a" "Singular matrix."
            swapRows coefficients k pivotRow
            let value = values.[k]
            values.[k] <- values.[pivotRow]
            values.[pivotRow] <- value
            for i in k + 1 .. n - 1 do
                let factor = coefficients.[i, k] / coefficients.[k, k]
                coefficients.[i, k] <- 0.0
                for j in k + 1 .. n - 1 do
                    coefficients.[i, j] <- coefficients.[i, j] - factor * coefficients.[k, j]
                values.[i] <- values.[i] - factor * values.[k]

        let solution = Array.copy values
        for i in n - 1 .. -1 .. 0 do
            for j in i + 1 .. n - 1 do
                solution.[i] <- solution.[i] - coefficients.[i, j] * solution.[j]
            solution.[i] <- solution.[i] / coefficients.[i, i]
        solution

    let residual (a: T) (x: float[]) (rhs: float[]) =
        let computed =
            Array.init (rows a) (fun i ->
                let mutable sum = 0.0
                for j in 0 .. cols a - 1 do sum <- sum + a.[i, j] * x.[j]
                sum)
        computed
        |> Array.mapi (fun i value -> value - rhs.[i])
        |> vectorNorm

    let relativeResidual (a: T) (x: float[]) (rhs: float[]) =
        let denominator = max (vectorNorm rhs) Double.Epsilon
        residual a x rhs / denominator

    let solveMatrixEquationDirect (left: T) (right: T) (rhs: T) =
        let n, m = rows left, rows right
        if n = 0 || m = 0 || cols left <> n || cols right <> m || rows rhs <> n || cols rhs <> m then
            invalidArg "rhs" "Expected square coefficients and an n-by-m right-hand side."
        let operatorMatrix =
            add (kronecker (identity m) left) (kronecker (transpose right) (identity n))
        unvectorize n m (solveDirect operatorMatrix (vectorize rhs))
