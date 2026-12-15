namespace CourseWork2

open Matrix

/// Teaching traces are separate from the solver so benchmarks do not store dense LU snapshots.
module LabExperiments =
    type NewtonTrace =
        { PreviousSolution: T
          SquaredSolution: T
          QuadraticTerm: T
          LinearTerm: T
          ResidualBefore: T
          LeftCoefficient: T
          Jacobian: T
          Lower: T
          Upper: T
          Permutation: int[]
          RightHandSide: float[]
          PermutedRightHandSide: float[]
          ForwardSolution: float[]
          CorrectionVector: float[] }

    let newtonTrace (problem: UqmeNewtonSolver.QuadraticProblem) (result: UqmeNewtonSolver.NewtonResult) =
        let mutable previous = result.InitialGuess
        result.History
        |> List.map (fun step ->
            let x = previous
            let squared = multiply x x
            let residual = UqmeNewtonSolver.residual problem x
            let jacobian = UqmeNewtonSolver.linearizedSystem problem x
            let factor = LinearSolvers.luFactorize jacobian 1e-14
            let size = rows jacobian
            let lower = Array2D.init size size (fun i j -> if i = j then 1.0 elif i > j then factor.LU.[i,j] else 0.0)
            let upper = Array2D.init size size (fun i j -> if i <= j then factor.LU.[i,j] else 0.0)
            let rhs = vectorize (negate residual)
            let permuted = Array.init size (fun i -> rhs.[factor.Pivot.[i]])
            let y = Array.copy permuted
            for i in 0 .. size - 1 do
                for j in 0 .. i - 1 do y.[i] <- y.[i] - lower.[i,j] * y.[j]
            previous <- step.Solution
            { PreviousSolution = x; SquaredSolution = squared
              QuadraticTerm = multiply problem.A squared; LinearTerm = multiply problem.B x
              ResidualBefore = residual; LeftCoefficient = add (multiply problem.A x) problem.B
              Jacobian = jacobian; Lower = lower; Upper = upper; Permutation = factor.Pivot
              RightHandSide = rhs; PermutedRightHandSide = permuted; ForwardSolution = y
              CorrectionVector = vectorize step.Correction })
        |> List.toArray

    type MechanicalSample =
        { Time: float
          Displacement: float[]
          Velocity: float[]
          Acceleration: float[]
          Force: float[]
          SpringForce: float[]
          DampingForce: float[]
          Energy: float }

    let mechanicalTrace mass stiffness damping displacement duration step forceAmplitude frequency =
        let parameters = MechanicalModel.createChain
                            [|mass; 1.2 * mass; 0.8 * mass|]
                            [|2.0 * stiffness; stiffness; 1.4 * stiffness; stiffness|]
                            (Array.create 4 damping)
        let initial: MechanicalModel.State =
            { Displacement = [|displacement; 0.0; 0.0|]; Velocity = Array.zeroCreate 3 }
        let forceAt time = [|forceAmplitude * sin (2.0 * System.Math.PI * frequency * time); 0.0; 0.0|]
        let apply (matrix: T) (values: float[]) = Array.init 3 (fun i -> Array.sumBy (fun j -> matrix.[i,j] * values.[j]) [|0..2|])
        let stiffnessMatrix = MechanicalModel.stiffnessMatrix parameters
        let dampingMatrix = MechanicalModel.dampingMatrix parameters
        let samples =
            TimeIntegration.integrate parameters duration step initial forceAt
            |> List.map (fun sample ->
                let force = forceAt sample.Time
                { Time = sample.Time; Displacement = sample.State.Displacement; Velocity = sample.State.Velocity
                  Acceleration = MechanicalModel.acceleration parameters sample.State force 1.0
                  Force = force; SpringForce = apply stiffnessMatrix sample.State.Displacement
                  DampingForce = apply dampingMatrix sample.State.Velocity; Energy = sample.Energy })
            |> List.toArray
        parameters, samples
