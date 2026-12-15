namespace CourseWork2

open Matrix
open LinearSolvers
open UqmeNewtonSolver

module ControlCases =
    let private denseDiagonallyDominant n diagonalValue coupling =
        Array2D.init n n (fun i j ->
            if i = j then diagonalValue
            else coupling * (1.0 + float ((i + 3 * j) % 5)) / float n)

    let private exactSolution n =
        Array2D.init n n (fun i j ->
            if i = j then 0.08 + 0.01 * float (i % 3)
            else 0.01 * float ((i + j) % 4))

    let createNewtonCase n =
        let a = denseDiagonallyDominant n 1.0 0.08
        let b = denseDiagonallyDominant n 2.0 0.06
        let xStar = exactSolution n
        createProblemFromExact a b xStar, xStar

    let defaultNewtonOptions =
        { MaxIterations = 40
          Tolerance = 1e-11
          PivotTolerance = 1e-14 }

    let runNewtonCase n =
        let problem, expected = createNewtonCase n
        let initial = create n n 0.0
        solve problem initial (Some expected) defaultNewtonOptions

    let linearControlCase n =
        let left = diagonal [| for i in 0 .. n - 1 -> 1.0 + float i / float n |]
        let right = diagonal [| for i in 0 .. n - 1 -> 2.0 + float i / float n |]
        let expected = exactSolution n
        let rhs = add (multiply left expected) (multiply expected right)
        left, right, rhs, expected

    let compareDirectAndLu n =
        let left, right, rhs, expected = linearControlCase n
        let operatorMatrix =
            add (kronecker (identity n) left) (kronecker (transpose right) (identity n))
        let rhsVector = vectorize rhs
        let luVector = solveLu operatorMatrix rhsVector
        let directVector = solveDirect operatorMatrix rhsVector
        let luSolution = unvectorize n n luVector
        let directSolution = unvectorize n n directVector
        relativeError luSolution expected, relativeError directSolution expected, relativeError luSolution directSolution
