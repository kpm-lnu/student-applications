namespace CourseWork2

open System.Diagnostics
open Matrix
open LinearSolvers

module UqmeNewtonSolver =
    type QuadraticProblem =
        { A: T
          B: T
          C: T }

    type NewtonOptions =
        { MaxIterations: int
          Tolerance: float
          PivotTolerance: float }

    type NewtonIteration =
        { Iteration: int
          Solution: T
          Correction: T
          ResidualMatrix: T
          Residual: float
          RelativeResidual: float
          Error: float option
          StepNorm: float
          MinimumPivot: float }

    type NewtonResult =
        { Solution: T
          InitialGuess: T
          Converged: bool
          Iterations: int
          InitialRelativeResidual: float
          FinalResidual: float
          FinalRelativeResidual: float
          FinalError: float option
          ElapsedMilliseconds: int64
          History: NewtonIteration list }

    let residual (problem: QuadraticProblem) (x: T) =
        let xSquared = multiply x x
        add (add (multiply problem.A xSquared) (multiply problem.B x)) problem.C

    // The Newton equation is (A X + B) H + A H X = -F(X).
    let private jacobian (problem: QuadraticProblem) (x: T) =
        let n = rows x
        let left = add (multiply problem.A x) problem.B
        add (kronecker (identity n) left) (kronecker (transpose x) problem.A)

    // Exposed for reduced/projected Newton experiments; the full solver uses the same operator.
    let linearizedSystem (problem: QuadraticProblem) (x: T) = jacobian problem x

    // Matrix-free action of the same Newton operator:
    // J_X(H) = (A X + B) H + A H X.
    let applyLinearized (problem: QuadraticProblem) (x: T) (h: T) =
        let left = add (multiply problem.A x) problem.B
        add (multiply left h) (multiply problem.A (multiply h x))

    let oneNewtonCorrection (problem: QuadraticProblem) (x: T) options =
        let jacobianMatrix = jacobian problem x
        let factorization = luFactorize jacobianMatrix options.PivotTolerance
        solveWithLu factorization (vectorize (negate (residual problem x)))
        |> unvectorize (rows x) (cols x)

    let createProblemFromExact (a: T) (b: T) (xStar: T) =
        let c = negate (add (multiply a (multiply xStar xStar)) (multiply b xStar))
        { A = a; B = b; C = c }

    let solve (problem: QuadraticProblem) (initialGuess: T) exactSolution options =
        let stopwatch = Stopwatch.StartNew()
        let scale = max (frobeniusNorm problem.C) 1.0
        let initial = copy initialGuess
        let mutable x = copy initial
        let mutable history: NewtonIteration list = []
        let mutable iteration = 0
        let initialResidualMatrix = residual problem x
        let initialResidual = frobeniusNorm initialResidualMatrix
        let mutable currentResidual = initialResidual
        let mutable converged = currentResidual / scale <= options.Tolerance

        while not converged && iteration < options.MaxIterations do
            let jacobianMatrix = jacobian problem x
            let factorization = luFactorize jacobianMatrix options.PivotTolerance
            let step =
                solveWithLu factorization (vectorize (negate (residual problem x)))
                |> unvectorize (rows x) (cols x)
            let minimumPivot =
                [| for i in 0 .. rows factorization.LU - 1 -> abs factorization.LU.[i, i] |]
                |> Array.min
            x <- add x step
            iteration <- iteration + 1
            let residualMatrix = residual problem x
            currentResidual <- frobeniusNorm residualMatrix
            let currentError = exactSolution |> Option.map (fun expected -> relativeError x expected)
            history <-
                { Iteration = iteration
                  Solution = copy x
                  Correction = copy step
                  ResidualMatrix = residualMatrix
                  Residual = currentResidual
                  RelativeResidual = currentResidual / scale
                  Error = currentError
                  StepNorm = frobeniusNorm step
                  MinimumPivot = minimumPivot }
                :: history
            converged <- currentResidual / scale <= options.Tolerance

        stopwatch.Stop()
        { Solution = x
          InitialGuess = initial
          Converged = converged
          Iterations = iteration
          InitialRelativeResidual = initialResidual / scale
          FinalResidual = currentResidual
          FinalRelativeResidual = currentResidual / scale
          FinalError = exactSolution |> Option.map (fun expected -> relativeError x expected)
          ElapsedMilliseconds = stopwatch.ElapsedMilliseconds
          History = List.rev history }
