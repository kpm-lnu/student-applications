namespace CourseWork2

open System
open Matrix
open MechanicalModel

module VibrationAnalysis =
    type Mode =
        { Index: int
          AngularFrequency: float
          FrequencyHz: float
          DampingRatio: float
          Shape: float[] }

    type ModalAnalysis =
        { Modes: Mode list
          Iterations: int
          OffDiagonalNorm: float }

    let private dot (a: float[]) (b: float[]) =
        Array.map2 (*) a b |> Array.sum

    let private matrixVector (a: T) (v: float[]) =
        Array.init (rows a) (fun i ->
            let mutable sum = 0.0
            for j in 0 .. cols a - 1 do sum <- sum + a.[i, j] * v.[j]
            sum)

    let private symmetricJacobi (input: T) tolerance maxIterations =
        if rows input <> cols input then invalidArg "input" "Jacobi decomposition requires a square matrix."
        let n = rows input
        let a = copy input
        let vectors = identity n
        let mutable iteration = 0
        let mutable offDiagonal = Double.PositiveInfinity

        let offDiagonalNorm () =
            let mutable sum = 0.0
            for i in 0 .. n - 1 do
                for j in 0 .. n - 1 do
                    if i <> j then sum <- sum + a.[i, j] * a.[i, j]
            sqrt sum

        while iteration < maxIterations && offDiagonal > tolerance do
            let mutable p = 0
            let mutable q = if n > 1 then 1 else 0
            let mutable largest = 0.0
            for i in 0 .. n - 1 do
                for j in i + 1 .. n - 1 do
                    if abs a.[i, j] > largest then
                        largest <- abs a.[i, j]
                        p <- i
                        q <- j

            if largest <= tolerance then
                offDiagonal <- offDiagonalNorm ()
                iteration <- maxIterations
            else
                let angle = 0.5 * atan2 (2.0 * a.[p, q]) (a.[q, q] - a.[p, p])
                let cosine = cos angle
                let sine = sin angle

                for k in 0 .. n - 1 do
                    let apk = a.[p, k]
                    let aqk = a.[q, k]
                    a.[p, k] <- cosine * apk - sine * aqk
                    a.[q, k] <- sine * apk + cosine * aqk
                for k in 0 .. n - 1 do
                    let akp = a.[k, p]
                    let akq = a.[k, q]
                    a.[k, p] <- cosine * akp - sine * akq
                    a.[k, q] <- sine * akp + cosine * akq
                for k in 0 .. n - 1 do
                    let vkp = vectors.[k, p]
                    let vkq = vectors.[k, q]
                    vectors.[k, p] <- cosine * vkp - sine * vkq
                    vectors.[k, q] <- sine * vkp + cosine * vkq
                iteration <- iteration + 1
                offDiagonal <- offDiagonalNorm ()

        a, vectors, iteration, offDiagonal

    let analyzeModes (parameters: ChainParameters) tolerance maxIterations =
        let n = parameters.Masses.Length
        let stiffness = stiffnessMatrix parameters
        let damping = dampingMatrix parameters
        let scaled =
            Array2D.init n n (fun i j ->
                stiffness.[i, j] / sqrt (parameters.Masses.[i] * parameters.Masses.[j]))
        let diagonalized, eigenvectors, iterations, offDiagonalNorm = symmetricJacobi scaled tolerance maxIterations
        let eigenvalues = [| for i in 0 .. n - 1 -> diagonalized.[i, i] |]
        let order = [| 0 .. n - 1 |] |> Array.sortBy (fun index -> eigenvalues.[index])
        let modes =
            order
            |> Array.mapi (fun modeIndex eigenIndex ->
                let eigenvalue = max eigenvalues.[eigenIndex] 0.0
                let angularFrequency = sqrt eigenvalue
                let shape =
                    Array.init n (fun i -> eigenvectors.[i, eigenIndex] / sqrt parameters.Masses.[i])
                let normalization = shape |> Array.map abs |> Array.max |> max Double.Epsilon
                let normalizedShape = shape |> Array.map (fun value -> value / normalization)
                let dampingApplied = matrixVector damping shape
                let dampingRatio =
                    if angularFrequency <= tolerance then 0.0
                    else max 0.0 (dot shape dampingApplied / (2.0 * angularFrequency))
                { Index = modeIndex + 1
                  AngularFrequency = angularFrequency
                  FrequencyHz = angularFrequency / (2.0 * Math.PI)
                  DampingRatio = dampingRatio
                  Shape = normalizedShape })
            |> Array.toList
        { Modes = modes
          Iterations = iterations
          OffDiagonalNorm = offDiagonalNorm }
