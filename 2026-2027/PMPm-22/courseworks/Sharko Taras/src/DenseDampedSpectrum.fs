namespace CourseWork2

open System
open System.Numerics
open Matrix
open LinearSolvers
open MechanicalModel

module DenseDampedSpectrum =
    type DenseQuadraticModel =
        { Mass: T
          Damping: T
          Stiffness: T }

    type SpectrumResult =
        { Eigenvalues: Complex list
          Iterations: int
          PolynomialResidual: float
          StateDimension: int }

    type private Polynomial = Complex[]

    let private validateModel model =
        let n = rows model.Mass
        if n < 1 || cols model.Mass <> n then invalidArg "Mass" "Mass matrix must be non-empty and square."
        if rows model.Damping <> n || cols model.Damping <> n then invalidArg "Damping" "Damping matrix has the wrong shape."
        if rows model.Stiffness <> n || cols model.Stiffness <> n then invalidArg "Stiffness" "Stiffness matrix has the wrong shape."

    let create mass damping stiffness =
        let model = { Mass = mass; Damping = damping; Stiffness = stiffness }
        validateModel model
        model

    let fromChain (parameters: ChainParameters) =
        create (massMatrix parameters) (dampingMatrix parameters) (stiffnessMatrix parameters)

    let private complexMatrixCopy (matrix: Complex[,]) = Array2D.init (Array2D.length1 matrix) (Array2D.length2 matrix) (fun i j -> matrix.[i, j])

    let private complexMultiply (left: Complex[,]) (right: Complex[,]) =
        let n = Array2D.length1 left
        let inner = Array2D.length2 left
        let m = Array2D.length2 right
        if inner <> Array2D.length1 right then invalidArg "right" "Complex matrix dimensions do not match."
        Array2D.init n m (fun i j ->
            let mutable value = Complex.Zero
            for k in 0 .. inner - 1 do value <- value + left.[i, k] * right.[k, j]
            value)

    let private complexTrace (matrix: Complex[,]) =
        let mutable value = Complex.Zero
        for i in 0 .. Array2D.length1 matrix - 1 do value <- value + matrix.[i, i]
        value

    let private complexIdentity n = Array2D.init n n (fun i j -> if i = j then Complex.One else Complex.Zero)

    let private complexDeterminant (matrix: Complex[,]) =
        let a = complexMatrixCopy matrix
        let n = Array2D.length1 a
        let mutable determinant = Complex.One
        let mutable valid = true
        for k in 0 .. n - 1 do
            let pivotRow = [| k .. n - 1 |] |> Array.maxBy (fun i -> a.[i, k].Magnitude)
            if a.[pivotRow, k].Magnitude <= 1e-18 then valid <- false
            else
                if pivotRow <> k then
                    for j in 0 .. n - 1 do
                        let value = a.[k, j]
                        a.[k, j] <- a.[pivotRow, j]
                        a.[pivotRow, j] <- value
                    determinant <- -determinant
                determinant <- determinant * a.[k, k]
                for i in k + 1 .. n - 1 do
                    let factor = a.[i, k] / a.[k, k]
                    for j in k + 1 .. n - 1 do a.[i, j] <- a.[i, j] - factor * a.[k, j]
        if valid then determinant else Complex.Zero

    let private trim (polynomial: Polynomial) =
        let mutable last = polynomial.Length - 1
        while last > 0 && polynomial.[last].Magnitude <= 1e-14 do last <- last - 1
        polynomial.[0..last]

    let private evaluate (polynomial: Polynomial) (z: Complex) =
        polynomial |> Array.rev |> Array.fold (fun value coefficient -> value * z + coefficient) Complex.Zero

    let private derivative (polynomial: Polynomial) =
        if polynomial.Length <= 1 then [| Complex.Zero |]
        else Array.init (polynomial.Length - 1) (fun i -> Complex(float (i + 1), 0.0) * polynomial.[i + 1])

    let private monic (polynomial: Polynomial) =
        let leading = polynomial.[polynomial.Length - 1]
        if leading.Magnitude <= Double.Epsilon then invalidArg "polynomial" "Characteristic polynomial has zero leading coefficient."
        polynomial |> Array.map (fun value -> value / leading)

    // Faddeev-LeVerrier builds det(lambda I - S) without forming a symbolic determinant.
    let private characteristicPolynomial (state: Complex[,]) =
        let dimension = Array2D.length1 state
        let coefficients = Array.zeroCreate<Complex> (dimension + 1)
        coefficients.[dimension] <- Complex.One
        let mutable previous = complexIdentity dimension
        for k in 1 .. dimension do
            let product = complexMultiply state previous
            let coefficient = -complexTrace product / Complex(float k, 0.0)
            coefficients.[dimension - k] <- coefficient
            let next = complexMatrixCopy product
            for i in 0 .. dimension - 1 do next.[i, i] <- next.[i, i] + coefficient
            previous <- next
        trim coefficients

    let private durandKerner (polynomial: Polynomial) tolerance maxIterations =
        let normalized = monic polynomial
        let degree = normalized.Length - 1
        if degree = 1 then [| -normalized.[0] |], 0
        else
            let radius = 1.0 + (normalized.[0 .. degree - 1] |> Array.map (fun coefficient -> coefficient.Magnitude) |> Array.max)
            let mutable roots =
                Array.init degree (fun index ->
                    let angle = 2.0 * Math.PI * float index / float degree
                    let perturbation = 1.0 + 1e-6 * float index / float (max 1 degree)
                    Complex(radius * perturbation * cos angle, radius * perturbation * sin angle))
            let mutable iteration = 0
            let mutable maximumCorrection = Double.PositiveInfinity
            while iteration < maxIterations && maximumCorrection > tolerance do
                let next = Array.zeroCreate<Complex> degree
                maximumCorrection <- 0.0
                for i in 0 .. degree - 1 do
                    let mutable denominator = Complex.One
                    for j in 0 .. degree - 1 do
                        if i <> j then denominator <- denominator * (roots.[i] - roots.[j])
                    if denominator.Magnitude <= 1e-24 then invalidArg "polynomial" "Durand-Kerner encountered nearly coincident iterates."
                    let correction = evaluate normalized roots.[i] / denominator
                    next.[i] <- roots.[i] - correction
                    maximumCorrection <- max maximumCorrection correction.Magnitude
                roots <- next
                iteration <- iteration + 1
            if maximumCorrection > tolerance then invalidArg "maxIterations" "Dense characteristic-polynomial iteration did not converge."
            roots, iteration

    let private refineRoot (polynomial: Polynomial) tolerance root =
        let derivativePolynomial = derivative polynomial
        let mutable current = root
        let mutable iteration = 0
        let mutable residual = (evaluate polynomial current).Magnitude
        while iteration < 30 && residual > tolerance do
            let slope = evaluate derivativePolynomial current
            if slope.Magnitude <= 1e-24 then iteration <- 30
            else
                current <- current - evaluate polynomial current / slope
                residual <- (evaluate polynomial current).Magnitude
                iteration <- iteration + 1
        current

    let stateMatrix (model: DenseQuadraticModel) =
        validateModel model
        let n = rows model.Mass
        let solveMass (right: T) =
            Array2D.init n n (fun i j ->
                let rhs = [| for row in 0 .. n - 1 -> right.[row, j] |]
                (solveLu model.Mass rhs).[i])
        let massInverseD = solveMass model.Damping
        let massInverseK = solveMass model.Stiffness
        Array2D.init (2 * n) (2 * n) (fun i j ->
            if i < n && j >= n && i = j - n then Complex.One
            elif i < n then Complex.Zero
            elif j < n then Complex(-massInverseK.[i - n, j], 0.0)
            else Complex(-massInverseD.[i - n, j - n], 0.0))

    let characteristicPolynomialOf (model: DenseQuadraticModel) =
        stateMatrix model |> characteristicPolynomial

    let determinantResidual (model: DenseQuadraticModel) (eigenvalue: Complex) =
        validateModel model
        let n = rows model.Mass
        let matrix = Array2D.init n n (fun i j ->
            Complex(eigenvalue.Real * eigenvalue.Real - eigenvalue.Imaginary * eigenvalue.Imaginary, 2.0 * eigenvalue.Real * eigenvalue.Imaginary) * Complex(model.Mass.[i, j], 0.0)
            + eigenvalue * Complex(model.Damping.[i, j], 0.0)
            + Complex(model.Stiffness.[i, j], 0.0))
        complexDeterminant matrix

    let analyze (model: DenseQuadraticModel) tolerance maxIterations =
        let state = stateMatrix model
        let polynomial = characteristicPolynomial state
        let normalized = monic polynomial
        let roots, iterations = durandKerner normalized tolerance maxIterations
        let refinedRoots = roots |> Array.map (refineRoot normalized (tolerance * 0.1))
        let coefficientScale = max 1.0 (normalized |> Array.map (fun coefficient -> coefficient.Magnitude) |> Array.max)
        let residual = refinedRoots |> Array.map (fun root -> (evaluate normalized root).Magnitude / coefficientScale) |> Array.max
        { Eigenvalues = refinedRoots |> Array.sortBy (fun value -> value.Real) |> Array.toList
          Iterations = iterations
          PolynomialResidual = residual
          StateDimension = Array2D.length1 state }

    let fromChainAndAnalyze (parameters: ChainParameters) tolerance maxIterations =
        fromChain parameters |> fun model -> analyze model tolerance maxIterations
