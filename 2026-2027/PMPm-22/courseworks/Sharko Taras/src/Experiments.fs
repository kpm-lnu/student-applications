namespace CourseWork2

open Matrix
open UqmeNewtonSolver

module Experiments =
    type InitialGuessKind =
        | Zero
        | HalfExact
        | Exact
        | Perturbed

    type InitialGuessExperiment =
        { Kind: InitialGuessKind
          Result: NewtonResult }

    let private perturbed (expected: T) =
        Array2D.init (rows expected) (cols expected) (fun i j ->
            expected.[i, j] + 0.02 * sin (float ((i + 1) * 13 + (j + 1) * 7)))

    let initialGuess kind (expected: T) =
        match kind with
        | Zero -> create (rows expected) (cols expected) 0.0
        | HalfExact -> scale 0.5 expected
        | Exact -> copy expected
        | Perturbed -> perturbed expected

    let runInitialGuessExperiment problem expected options kind =
        let result = solve problem (initialGuess kind expected) (Some expected) options
        { Kind = kind; Result = result }

    let compareInitialGuesses problem expected options =
        [ Zero; HalfExact; Exact; Perturbed ]
        |> List.map (runInitialGuessExperiment problem expected options)
