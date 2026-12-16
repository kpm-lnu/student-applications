namespace CourseWork2

open System
open System.Numerics
open MechanicalModel

module DampedSpectrum =
    type SpectrumResult =
        { Eigenvalues: Complex list
          Iterations: int
          PolynomialResidual: float }

    type private Polynomial = Complex[]

    let private trim (polynomial: Polynomial) =
        let mutable last = polynomial.Length - 1
        while last > 0 && polynomial.[last].Magnitude <= 1e-14 do
            last <- last - 1
        polynomial.[0..last]

    let private subtract (a: Polynomial) (b: Polynomial) =
        let result = Array.zeroCreate<Complex> (max a.Length b.Length)
        for i in 0 .. result.Length - 1 do
            let left = if i < a.Length then a.[i] else Complex.Zero
            let right = if i < b.Length then b.[i] else Complex.Zero
            result.[i] <- left - right
        trim result

    let private multiply (a: Polynomial) (b: Polynomial) =
        let result = Array.zeroCreate<Complex> (a.Length + b.Length - 1)
        for i in 0 .. a.Length - 1 do
            for j in 0 .. b.Length - 1 do
                result.[i + j] <- result.[i + j] + a.[i] * b.[j]
        trim result

    let private scale (factor: Complex) (a: Polynomial) =
        a |> Array.map (fun value -> factor * value) |> trim

    let private evaluate (polynomial: Polynomial) (z: Complex) =
        polynomial
        |> Array.rev
        |> Array.fold (fun value coefficient -> value * z + coefficient) Complex.Zero

    let private derivative (polynomial: Polynomial) =
        if polynomial.Length <= 1 then [| Complex.Zero |]
        else Array.init (polynomial.Length - 1) (fun i -> Complex(float (i + 1), 0.0) * polynomial.[i + 1])

    let private characteristicPolynomial (parameters: ChainParameters) =
        let n = parameters.Masses.Length
        let diagonal index =
            [| Complex(float (parameters.Springs.[index] + parameters.Springs.[index + 1]), 0.0)
               Complex(float (parameters.Dampers.[index] + parameters.Dampers.[index + 1]), 0.0)
               Complex(parameters.Masses.[index], 0.0) |]
        let offDiagonal index =
            [| Complex(-parameters.Springs.[index + 1], 0.0)
               Complex(-parameters.Dampers.[index + 1], 0.0) |]

        let mutable previousPrevious = [| Complex.One |]
        let mutable previous = diagonal 0
        if n = 1 then previous
        else
            for index in 1 .. n - 1 do
                let linkSquared = multiply (offDiagonal (index - 1)) (offDiagonal (index - 1))
                let next = subtract (multiply (diagonal index) previous) (multiply linkSquared previousPrevious)
                previousPrevious <- previous
                previous <- next
            previous

    let private monic (polynomial: Polynomial) =
        let leading = polynomial.[polynomial.Length - 1]
        if leading.Magnitude <= Double.Epsilon then invalidArg "polynomial" "Characteristic polynomial has zero leading coefficient."
        scale (Complex.One / leading) polynomial

    let private durandKerner (polynomial: Polynomial) tolerance maxIterations =
        let monicPolynomial = monic polynomial
        let degree = monicPolynomial.Length - 1
        if degree = 1 then [| -monicPolynomial.[0] |], 0
        else
            let radius = 1.0 + (monicPolynomial.[0 .. degree - 1] |> Array.map (fun coefficient -> coefficient.Magnitude) |> Array.max)
            let mutable roots =
                Array.init degree (fun index ->
                    let angle = 2.0 * Math.PI * float index / float degree
                    Complex(radius * cos angle, radius * sin angle))
            let mutable iteration = 0
            let mutable maximumCorrection = Double.PositiveInfinity
            while iteration < maxIterations && maximumCorrection > tolerance do
                let next = Array.zeroCreate<Complex> degree
                maximumCorrection <- 0.0
                for i in 0 .. degree - 1 do
                    let mutable denominator = Complex.One
                    for j in 0 .. degree - 1 do
                        if i <> j then denominator <- denominator * (roots.[i] - roots.[j])
                    if denominator.Magnitude <= 1e-24 then
                        invalidArg "polynomial" "Durand-Kerner encountered nearly coincident iterates."
                    let correction = evaluate monicPolynomial roots.[i] / denominator
                    next.[i] <- roots.[i] - correction
                    maximumCorrection <- max maximumCorrection correction.Magnitude
                roots <- next
                iteration <- iteration + 1
            if maximumCorrection > tolerance then invalidArg "maxIterations" "Characteristic-polynomial root iteration did not converge."
            roots, iteration

    let private refineRoot (polynomial: Polynomial) tolerance root =
        let derivativePolynomial = derivative polynomial
        let mutable current = root
        let mutable iteration = 0
        let mutable residual = (evaluate polynomial current).Magnitude
        while iteration < 25 && residual > tolerance do
            let slope = evaluate derivativePolynomial current
            if slope.Magnitude <= 1e-24 then iteration <- 25
            else
                current <- current - evaluate polynomial current / slope
                residual <- (evaluate polynomial current).Magnitude
                iteration <- iteration + 1
        current

    let stateMatrix (parameters: ChainParameters) =
        let n = parameters.Masses.Length
        let stiffness = stiffnessMatrix parameters
        let damping = dampingMatrix parameters
        Array2D.init (2 * n) (2 * n) (fun i j ->
            if i < n && j >= n && i = j - n then Complex.One
            elif i < n then Complex.Zero
            elif j < n then Complex(-stiffness.[i - n, j] / parameters.Masses.[i - n], 0.0)
            else Complex(-damping.[i - n, j - n] / parameters.Masses.[i - n], 0.0))

    let analyze (parameters: ChainParameters) tolerance maxIterations =
        let polynomial = characteristicPolynomial parameters
        let roots, iterations = durandKerner polynomial tolerance maxIterations
        let normalized = monic polynomial
        let refinedRoots = roots |> Array.map (refineRoot normalized (tolerance * 0.1))
        let residual = refinedRoots |> Array.map (evaluate normalized >> fun value -> value.Magnitude) |> Array.max
        { Eigenvalues = refinedRoots |> Array.sortBy (fun value -> value.Real) |> Array.toList
          Iterations = iterations
          PolynomialResidual = residual }

    let frequencyHz (eigenvalue: Complex) = abs eigenvalue.Imaginary / (2.0 * Math.PI)
    let decayRate (eigenvalue: Complex) = -eigenvalue.Real
    let dampingRatio (eigenvalue: Complex) =
        let magnitude = eigenvalue.Magnitude
        if magnitude <= Double.Epsilon then 0.0 else max 0.0 (-eigenvalue.Real / magnitude)
