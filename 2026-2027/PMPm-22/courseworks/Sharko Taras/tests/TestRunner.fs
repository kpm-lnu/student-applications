open System
open System.Numerics
open CourseWork2
open CourseWork2.ControlCases
open CourseWork2.AdiSolver
open CourseWork2.SylvesterBiCgStabSolver
open CourseWork2.Experiments
open CourseWork2.UqmeNewtonSolver
open CourseWork2.MechanicalModel
open CourseWork2.VibrationAnalysis
open CourseWork2.DampedSpectrum
open CourseWork2.DenseDampedSpectrum
open CourseWork2.FrequencyResponse
open CourseWork2.ParametricSeries
open CourseWork2.ProjectionSolver
open CourseWork2.TimeIntegration
open CourseWork2.EngineeringCase

let assertTrue condition message =
    if not condition then failwith message

let assertLessThan value limit message =
    if Double.IsNaN value || value >= limit then failwithf "%s: %.6e >= %.6e" message value limit

let independentlyScaledSylvesterResidual left right solution rhs =
    let residual =
        Matrix.subtract
            (Matrix.add (Matrix.multiply left solution) (Matrix.multiply solution right))
            rhs
    let solutionNorm = Matrix.frobeniusNorm solution
    let denominator =
        max
            (Matrix.frobeniusNorm left * solutionNorm
             + solutionNorm * Matrix.frobeniusNorm right
             + Matrix.frobeniusNorm rhs)
            Double.Epsilon
    Matrix.frobeniusNorm residual / denominator

let complexDeterminant (matrix: Complex[,]) =
    let n = Array2D.length1 matrix
    let a = Array2D.init n n (fun i j -> matrix.[i, j])
    let mutable determinant = Complex.One
    let mutable valid = true
    for k in 0 .. n - 1 do
        let pivotRow = [| k .. n - 1 |] |> Array.maxBy (fun i -> a.[i, k].Magnitude)
        if a.[pivotRow, k].Magnitude <= 1e-14 then valid <- false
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

let testNewton n =
    let result = runNewtonCase n
    assertTrue result.Converged (sprintf "Newton did not converge for %dx%d" n n)
    assertLessThan result.FinalRelativeResidual 1e-9 (sprintf "Relative residual for %dx%d" n n)
    assertLessThan (result.FinalError |> Option.defaultValue Double.NaN) 1e-8 (sprintf "Error for %dx%d" n n)
    printfn "PASS Newton %dx%d: iterations=%d residual=%.3e error=%.3e" n n result.Iterations result.FinalRelativeResidual (result.FinalError |> Option.defaultValue Double.NaN)

let testLuAgainstDirect n =
    let luError, directError, difference = compareDirectAndLu n
    assertLessThan luError 1e-10 (sprintf "LU exact-solution error for %dx%d" n n)
    assertLessThan directError 1e-10 (sprintf "Direct exact-solution error for %dx%d" n n)
    assertLessThan difference 1e-10 (sprintf "LU/direct difference for %dx%d" n n)
    printfn "PASS LU/direct %dx%d: difference=%.3e" n n difference

let testAdi n =
    let left, right, rhs, expected = linearControlCase n
    let options =
        { Shift = 1.0
          MaxIterations = 100
          Tolerance = 1e-11 }
    let result = AdiSolver.solve left right rhs options (Matrix.create n n 0.0)
    assertTrue result.Converged (sprintf "ADI did not converge for %dx%d" n n)
    assertLessThan result.RelativeResidual 1e-10 (sprintf "ADI residual for %dx%d" n n)
    assertLessThan (Matrix.relativeError result.Solution expected) 1e-10 (sprintf "ADI error for %dx%d" n n)
    printfn "PASS ADI %dx%d: iterations=%d residual=%.3e" n n result.Iterations result.RelativeResidual

let testSylvesterBiCgStab () =
    let options =
        { MaxIterations = 200
          Tolerance = 1e-10
          BreakdownTolerance = 1e-30 }

    let verify name errorTolerance left right rhs expected =
        let iterative: SylvesterBiCgStabSolver.SylvesterResult =
            SylvesterBiCgStabSolver.solve left right rhs options (Matrix.create (Matrix.rows left) (Matrix.rows right) 0.0)
        let reference = SylvesterBiCgStabSolver.solveReferenceWithLu left right rhs
        let recomputedResidual = independentlyScaledSylvesterResidual left right iterative.Solution rhs
        assertTrue iterative.Converged (sprintf "BiCGSTAB did not converge for %s" name)
        assertTrue (Matrix.isFinite iterative.Solution) (sprintf "BiCGSTAB finite solution for %s" name)
        assertTrue (iterative.Iterations <= options.MaxIterations) (sprintf "BiCGSTAB iteration limit for %s" name)
        match iterative.Termination with
        | ReachedTolerance -> ()
        | termination -> failwithf "BiCGSTAB unexpected termination for %s: %A" name termination
        assertLessThan iterative.RelativeResidual 1e-10 (sprintf "BiCGSTAB residual for %s" name)
        assertLessThan recomputedResidual 2e-10 (sprintf "BiCGSTAB independently recomputed residual for %s" name)
        assertLessThan (abs (iterative.RelativeResidual - recomputedResidual)) 1e-14 (sprintf "BiCGSTAB reported residual for %s" name)
        assertLessThan (Matrix.relativeError iterative.Solution expected) errorTolerance (sprintf "BiCGSTAB exact-solution error for %s" name)
        assertLessThan (Matrix.relativeError iterative.Solution reference) errorTolerance (sprintf "BiCGSTAB/LU difference for %s" name)
        assertTrue (iterative.OperatorApplications > 0) (sprintf "BiCGSTAB operator count for %s" name)
        assertTrue (iterative.OperatorApplications >= iterative.Iterations + 2) (sprintf "BiCGSTAB lower operator-count bound for %s" name)
        assertTrue (iterative.OperatorApplications <= 2 * iterative.Iterations + 2) (sprintf "BiCGSTAB operator-count convention for %s" name)
        printfn "PASS Sylvester BiCGSTAB %s: iterations=%d residual=%.3e operator=%d" name iterative.Iterations iterative.RelativeResidual iterative.OperatorApplications

    let denseLeft = array2D [| [| 3.0; 1.0 |]; [| 1.0; 4.0 |] |]
    let denseRight = array2D [| [| 2.0; -1.0 |]; [| -1.0; 3.0 |] |]
    let denseExpected = array2D [| [| 1.0; -2.0 |]; [| 3.0; 0.5 |] |]
    let denseRhs = array2D [| [| 10.0; -12.5 |]; [| 18.5; -1.5 |] |]
    verify "known dense" 1e-10 denseLeft denseRight denseRhs denseExpected

    let nonnormalLeft =
        array2D [| [| 2.0; 4.0; 0.0 |]
                   [| 0.0; 3.0; -3.0 |]
                   [| 0.0; 0.0; 4.0 |] |]
    let nonnormalRight =
        array2D [| [| 1.0; -2.0; 0.0 |]
                   [| 0.0; 2.0; 3.0 |]
                   [| 0.0; 0.0; 5.0 |] |]
    let nonnormalExpected =
        array2D [| [| 1.0; -1.0; 2.0 |]
                   [| 0.5; 3.0; -2.0 |]
                   [| -1.0; 1.5; 0.25 |] |]
    let nonnormalRhs =
        array2D [| [| 5.0; 6.0; 3.0 |]
                   [| 5.0; 9.5; -7.75 |]
                   [| -5.0; 11.0; 6.75 |] |]
    verify "nonnormal" 1e-10 nonnormalLeft nonnormalRight nonnormalRhs nonnormalExpected

    let illConditionedLeft =
        Matrix.diagonal [| 1.0; 2.0 |]
    let illConditionedRight = Matrix.diagonal [| -0.9999; 4.0 |]
    let illConditionedExpected = array2D [| [| 1.0; -2.0 |]; [| 3.0; 0.5 |] |]
    let illConditionedRhs = array2D [| [| 0.0001; -10.0 |]; [| 3.0003; 3.0 |] |]
    // A small residual is the primary assertion here: the deliberately ill-conditioned
    // operator amplifies forward error, so this bound is intentionally looser.
    verify "ill-conditioned" 1e-6 illConditionedLeft illConditionedRight illConditionedRhs illConditionedExpected

    let rectangularLeft = Matrix.diagonal [| 1.0; 2.0 |]
    let rectangularRight = Matrix.diagonal [| 3.0; 5.0; 8.0 |]
    let rectangularExpected =
        array2D [| [| 1.0; -2.0; 3.0 |]
                   [| 4.0; 0.5; -1.0 |] |]
    let rectangularRhs =
        array2D [| [| 4.0; -12.0; 27.0 |]
                   [| 20.0; 3.5; -10.0 |] |]
    verify "rectangular" 1e-10 rectangularLeft rectangularRight rectangularRhs rectangularExpected

    let exactInitial =
        SylvesterBiCgStabSolver.solve denseLeft denseRight denseRhs options denseExpected
    assertTrue exactInitial.Converged "BiCGSTAB exact initial guess convergence"
    assertTrue (exactInitial.Iterations = 0) "BiCGSTAB exact initial guess should avoid iterations"

let testNewtonTrace n =
    let problem, expected = createNewtonCase n
    let result = UqmeNewtonSolver.solve problem (Matrix.create n n 0.0) (Some expected) defaultNewtonOptions
    assertTrue (result.History.Length = result.Iterations) (sprintf "Trace length for %dx%d" n n)
    for item in result.History do
        assertTrue (Matrix.rows item.Solution = n && Matrix.cols item.Solution = n) (sprintf "Trace solution shape for %dx%d" n n)
        assertTrue (Matrix.rows item.Correction = n && Matrix.cols item.Correction = n) (sprintf "Trace correction shape for %dx%d" n n)
        assertTrue (item.MinimumPivot > 0.0) (sprintf "Trace pivot for %dx%d" n n)
    printfn "PASS trace %dx%d: stored=%d steps" n n result.History.Length

let testInitialGuessExperiments n =
    let problem, expected = createNewtonCase n
    let experiments = compareInitialGuesses problem expected defaultNewtonOptions
    assertTrue (experiments.Length = 4) (sprintf "Initial-guess experiment count for %dx%d" n n)
    for experiment in experiments do
        assertTrue experiment.Result.Converged (sprintf "Initial-guess convergence for %dx%d" n n)
    printfn "PASS initial guesses %dx%d: %d converged" n n experiments.Length

let testMechanicalModel () =
    let parameters = createChain [| 1.0; 1.5; 2.0 |] [| 80.0; 100.0; 120.0; 90.0 |] [| 1.0; 2.0; 3.0; 1.5 |]
    let stiffness = stiffnessMatrix parameters
    let damping = dampingMatrix parameters
    for matrix in [ stiffness; damping ] do
        for i in 0 .. Matrix.rows matrix - 1 do
            for j in 0 .. Matrix.cols matrix - 1 do
                assertLessThan (abs (matrix.[i, j] - matrix.[j, i])) 1e-12 "Mechanical matrix symmetry"
    let rest = { Displacement = [| 0.0; 0.0; 0.0 |]; Velocity = [| 0.0; 0.0; 0.0 |] }
    let zeroAcceleration = acceleration parameters rest [| 0.0; 0.0; 0.0 |] 1.0
    for value in zeroAcceleration do assertLessThan (abs value) 1e-12 "Mechanical rest acceleration"
    let displaced = { rest with Displacement = [| 0.1; -0.05; 0.02 |] }
    assertTrue (energy parameters displaced > 0.0) "Mechanical potential energy"
    printfn "PASS mechanical model: symmetric M/D/K assembly and energy check"

let testModalAnalysis () =
    let parameters = createChain [| 1.0; 1.5; 2.0 |] [| 80.0; 100.0; 120.0; 90.0 |] [| 1.0; 2.0; 3.0; 1.5 |]
    let analysis = analyzeModes parameters 1e-12 200
    assertTrue (analysis.Modes.Length = 3) "Modal analysis mode count"
    let frequencies = analysis.Modes |> List.map (fun mode -> mode.FrequencyHz) |> List.toArray
    for i in 0 .. frequencies.Length - 1 do
        assertTrue (frequencies.[i] > 0.0) "Modal frequency positivity"
        if i > 0 then assertTrue (frequencies.[i] >= frequencies.[i - 1]) "Modal frequency ordering"
    for mode in analysis.Modes do assertTrue (mode.DampingRatio >= 0.0) "Modal damping ratio"
    assertLessThan analysis.OffDiagonalNorm 1e-9 "Modal Jacobi residual"
    printfn "PASS modal analysis: %d modes, residual=%.3e" analysis.Modes.Length analysis.OffDiagonalNorm

let testDampedSpectrum () =
    let parameters = createChain [| 1.0; 1.5; 2.0 |] [| 80.0; 100.0; 120.0; 90.0 |] [| 1.0; 2.0; 3.0; 1.5 |]
    let spectrum = DampedSpectrum.analyze parameters 1e-10 2000
    assertTrue (spectrum.Eigenvalues.Length = 6) "Damped spectrum eigenvalue count"
    assertLessThan spectrum.PolynomialResidual 1e-7 "Damped spectrum polynomial residual"
    for eigenvalue in spectrum.Eigenvalues do
        assertTrue (eigenvalue.Real < 1e-8) "Damped spectrum stability"
    let state = DampedSpectrum.stateMatrix parameters
    let stateResidual eigenvalue =
        let dimension = Array2D.length1 state
        let shifted =
            Array2D.init dimension dimension (fun i j ->
                (if i = j then eigenvalue else Complex.Zero) - state.[i, j])
        (complexDeterminant shifted).Magnitude
    let maximumStateResidual = spectrum.Eigenvalues |> List.map stateResidual |> List.max
    assertLessThan maximumStateResidual 1e-5 "State-matrix characteristic residual"
    let frequencies = spectrum.Eigenvalues |> List.map DampedSpectrum.frequencyHz |> List.filter (fun value -> value > 1e-8)
    assertTrue (frequencies.Length >= 2) "Damped spectrum oscillatory modes"
    let scalar = createChain [| 2.0 |] [| 18.0; 18.0 |] [| 1.0; 1.0 |]
    let scalarSpectrum = DampedSpectrum.analyze scalar 1e-12 2000
    let expectedReal = -0.5
    let expectedImaginary = sqrt 71.0 / 2.0
    for root in scalarSpectrum.Eigenvalues do
        assertLessThan (abs (root.Real - expectedReal)) 1e-8 "Scalar damped-spectrum real part"
        assertLessThan (abs (abs root.Imaginary - expectedImaginary)) 1e-8 "Scalar damped-spectrum imaginary part"
    printfn "PASS damped spectrum: roots=%d iterations=%d polynomial=%.3e state-det=%.3e" spectrum.Eigenvalues.Length spectrum.Iterations spectrum.PolynomialResidual maximumStateResidual

let testDenseDampedSpectrum () =
    let mass = Matrix.diagonal [| 1.0; 1.5; 2.0 |]
    let damping =
        array2D [| [| 1.4; 0.15; 0.05 |]
                   [| 0.12; 2.0; 0.2 |]
                   [| 0.04; 0.18; 1.7 |] |]
    let stiffness =
        array2D [| [| 80.0; -3.0; 0.5 |]
                   [| -2.5; 100.0; -2.0 |]
                   [| 0.4; -1.8; 120.0 |] |]
    let model = DenseDampedSpectrum.create mass damping stiffness
    let spectrum = DenseDampedSpectrum.analyze model 1e-10 5000
    assertTrue (spectrum.Eigenvalues.Length = 6) "Dense damped spectrum eigenvalue count"
    assertLessThan spectrum.PolynomialResidual 1e-7 "Dense damped spectrum polynomial residual"
    for eigenvalue in spectrum.Eigenvalues do assertTrue (eigenvalue.Real < 1e-8) "Dense damped spectrum stability"
    let determinantResidual = spectrum.Eigenvalues |> List.map (DenseDampedSpectrum.determinantResidual model >> Complex.Abs) |> List.max
    assertLessThan determinantResidual 1e-5 "Dense damped spectrum determinant residual"
    let chainParameters = createChain [| 1.0; 1.5; 2.0 |] [| 80.0; 100.0; 120.0; 90.0 |] [| 1.0; 2.0; 3.0; 1.5 |]
    let chainGeneral = DenseDampedSpectrum.fromChainAndAnalyze chainParameters 1e-10 5000
    let chainSpecialized = DampedSpectrum.analyze chainParameters 1e-10 2000
    let positiveFrequencies roots = roots |> List.map DampedSpectrum.frequencyHz |> List.filter (fun value -> value > 1e-8) |> List.sort
    let generalFrequencies = positiveFrequencies chainGeneral.Eigenvalues
    let specializedFrequencies = positiveFrequencies chainSpecialized.Eigenvalues
    assertTrue (generalFrequencies.Length = specializedFrequencies.Length) "Dense/specialized spectrum frequency count"
    for (generalFrequency, specializedFrequency) in List.zip generalFrequencies specializedFrequencies do
        assertLessThan (abs (generalFrequency - specializedFrequency)) 1e-5 "Dense/specialized spectrum frequency agreement"
    printfn "PASS dense damped spectrum: dimension=%d roots=%d polynomial=%.3e determinant=%.3e" spectrum.StateDimension spectrum.Eigenvalues.Length spectrum.PolynomialResidual determinantResidual

let testParametricSeries () =
    let report = ParametricSeries.run 5 [ 0.0; 0.25; 0.5; 0.75; 1.0 ] defaultNewtonOptions
    assertTrue (report.Points.Length = 5) "Parametric series point count"
    assertTrue (report.WarmIterations <= report.ColdIterations) "Warm-start iteration count"
    assertTrue (report.WarmStartSavings > 0) "Warm-start savings"
    assertTrue (report.Points |> List.exists (fun point -> point.Projection.BasisExpansions > 0)) "Adaptive basis expansion"
    for point in report.Points do
        assertTrue point.Cold.Converged "Cold parametric convergence"
        assertTrue point.Warm.Converged "Warm parametric convergence"
        assertTrue point.Projection.Converged "Projected parametric convergence"
        assertLessThan point.Warm.FinalRelativeResidual 1e-9 "Warm parametric residual"
        assertLessThan point.Projection.FinalRelativeResidual 1e-9 "Projected parametric residual"
    let fineReport = ParametricSeries.run 5 [ 0.0; 0.01; 0.02; 0.03; 0.04 ] defaultNewtonOptions
    printfn "PASS parametric continuation: cold=%d warm=%d projection-work=%d fallbacks=%d savings=%d; warm-ms=%d projection-ms=%.3f; fine-step warm=%d projection-work=%d fallbacks=%d" report.ColdIterations report.WarmIterations report.ProjectionWork report.ProjectionFallbacks report.WarmStartSavings report.WarmElapsedMilliseconds report.ProjectionElapsedMilliseconds fineReport.WarmIterations fineReport.ProjectionWork fineReport.ProjectionFallbacks
    for point in report.Points do
        printfn "  theta=%.2f cold=%d warm=%d projection=%d+%d basis=%d expansions=%d fallback=%b" point.Parameter point.Cold.Iterations point.Warm.Iterations point.Projection.ProjectedIterations point.Projection.FullNewtonIterations point.Projection.BasisDimension point.Projection.BasisExpansions point.Projection.UsedFallback

let testProjectionSensitivity () =
    let tolerances = [ 1e-8; 1e-10; 1e-12; 1e-14 ]
    let reports =
        tolerances
        |> List.map (fun tolerance ->
            let projectionOptions = { defaultProjectionOptions with BasisTolerance = tolerance }
            ParametricSeries.runWithProjectionOptions 5 [ 0.0; 0.25; 0.5 ] defaultNewtonOptions projectionOptions)
    for report in reports do
        assertTrue (report.Points |> List.forall (fun point -> point.Projection.Converged)) "Projection sensitivity convergence"
        assertTrue (report.ProjectionFallbacks <= report.Points.Length) "Projection sensitivity fallback count"
    let work = reports |> List.map (fun report -> report.ProjectionWork) |> List.distinct
    assertTrue (work.Length = 1) "Projection sensitivity should be stable on the control grid"
    printfn "PASS projection sensitivity: tolerances=%d, stable-work=%d, fallbacks=%d" reports.Length work.Head reports.Head.ProjectionFallbacks

let testProjectionBasis () =
    let problem, expected = createNewtonCase 5
    let probeX = Matrix.scale 0.3 expected
    let probeH = Matrix.scale 0.07 expected
    let explicitOperator = UqmeNewtonSolver.linearizedSystem problem probeX
    let explicitColumn = Matrix.multiply explicitOperator (Matrix.unvectorize 25 1 (Matrix.vectorize probeH))
    let explicitAction = Matrix.unvectorize 5 5 (Array.init 25 (fun i -> explicitColumn.[i, 0]))
    assertLessThan (Matrix.relativeError (UqmeNewtonSolver.applyLinearized problem probeX probeH) explicitAction) 1e-12 "Matrix-free Newton operator"
    let reference = UqmeNewtonSolver.solve problem (Matrix.create 5 5 0.0) (Some expected) defaultNewtonOptions
    let basis = basisFromHistory 1e-12 reference.History
    let result = solveWithBasis problem (Matrix.create 5 5 0.0) (Some expected) defaultNewtonOptions defaultProjectionOptions basis
    assertTrue (basis.Length > 0) "Projection basis construction"
    assertTrue result.Converged "Projected Newton convergence"
    assertLessThan result.FinalRelativeResidual 1e-9 "Projected Newton residual"
    printfn "PASS projected Newton: basis=%d projected=%d fallback-full=%d residual=%.3e" result.BasisDimension result.ProjectedIterations result.FullNewtonIterations result.FinalRelativeResidual

let testTimeIntegration () =
    let parameters = createChain [| 1.0; 1.5 |] [| 80.0; 100.0; 120.0 |] [| 3.0; 4.0; 3.0 |]
    let initial = { Displacement = [| 0.1; -0.05 |]; Velocity = [| 0.0; 0.0 |] }
    let zeroForce _ = [| 0.0; 0.0 |]
    let samples = integrate parameters 2.0 0.0005 initial zeroForce
    assertTrue (samples.Length = 4001) "Time integration sample count"
    let initialEnergy = samples.Head.Energy
    let finalEnergy = samples |> List.last |> fun sample -> sample.Energy
    assertTrue (finalEnergy < initialEnergy) "Damped free-vibration energy decay"
    let maximumEnergy = samples |> List.map (fun sample -> sample.Energy) |> List.max
    assertLessThan (maximumEnergy - initialEnergy) 1e-8 "Damped free-vibration energy growth"
    let forced t = [| 2.0 * sin (3.0 * t); 0.0 |]
    let reference = finalState parameters 1.0 0.000625 initial forced
    let coarse = finalState parameters 1.0 0.01 initial forced
    let medium = finalState parameters 1.0 0.005 initial forced
    let stateError sample =
        let displacementError = Array.map2 (fun a b -> (a - b) * (a - b)) (sample.State.Displacement) reference.State.Displacement |> Array.sum
        let velocityError = Array.map2 (fun a b -> (a - b) * (a - b)) (sample.State.Velocity) reference.State.Velocity |> Array.sum
        sqrt (displacementError + velocityError)
    assertTrue (stateError medium < stateError coarse) "Time-step refinement"
    printfn "PASS time integration: energy %.3e -> %.3e, refinement %.3e -> %.3e" initialEnergy finalEnergy (stateError coarse) (stateError medium)

let testFrequencyResponse () =
    let parameters = createChain [| 1.0; 1.5; 2.0 |] [| 80.0; 100.0; 120.0; 90.0 |] [| 1.0; 2.0; 3.0; 1.5 |]
    let frequencies = [ for index in 1 .. 80 -> float index * 0.05 ]
    let response = sweep parameters parameters.Dampers frequencies 0 1.0
    let peak = peakResponse response
    assertTrue (response.Length = frequencies.Length) "Frequency-response sample count"
    assertTrue (peak.Amplitude > 0.0) "Frequency-response positivity"
    let atPeak = response |> List.maxBy (fun point -> point.Amplitude)
    assertLessThan (abs (peak.Amplitude - atPeak.Amplitude)) 1e-14 "Frequency-response peak consistency"
    let candidates = optimizeSingleLink parameters frequencies [ 0.25; 0.5; 1.0; 2.0; 4.0 ] 0 1.0
    assertTrue (candidates.Length = (parameters.Masses.Length + 1) * 5) "Damper candidate count"
    let best = candidates.Head
    assertTrue (best.PeakAmplitude <= peak.Amplitude) "Damper optimization did not improve peak"
    printfn "PASS frequency response: peak %.3e at %.3f Hz; best link=%d damper=%.3f peak=%.3e" peak.Amplitude peak.FrequencyHz best.Link best.Coefficient best.PeakAmplitude

let testEngineeringCase () =
    let report = EngineeringCase.run precisionPlatform
    assertTrue (report.BaselinePeakAmplitude > 0.0) "Engineering baseline response"
    assertTrue (report.BestDamper.PeakAmplitude <= report.BaselinePeakAmplitude) "Engineering damper optimization"
    assertTrue report.StableBaseline "Engineering baseline stability"
    assertLessThan report.DensePolynomialResidual 1e-7 "Engineering dense polynomial residual"
    assertTrue (report.OptimizedTimePeak <= report.BaselineTimePeak) "Engineering time-domain damping improvement"
    printfn "PASS engineering case: baseline %.3e m -> %.3e m at %.3f Hz; damper link=%d coefficient=%.1f; frequency improvement=%.1f%%; time improvement=%.1f%%" report.BaselinePeakAmplitude report.BestDamper.PeakAmplitude report.BaselinePeakFrequencyHz (report.BestDamper.Link + 1) report.BestDamper.Coefficient (100.0 * (1.0 - report.BestDamper.PeakAmplitude / report.BaselinePeakAmplitude)) report.TimePeakReductionPercent

[<EntryPoint>]
let main _ =
    try
        for n in [ 2; 5; 10 ] do
            testNewton n
            testLuAgainstDirect n
            testAdi n
            testNewtonTrace n
            testInitialGuessExperiments n
        testSylvesterBiCgStab ()
        SylvesterProjectionTests.run ()
        SylvesterRecyclingTests.run ()
        SmallSylvesterSchurTests.run ()
        SmallSvdTests.run ()
        ColdAugmentedTests.run ()
        LowRankNormTests.run ()
        OperatorSubsetTests.run ()
        testMechanicalModel ()
        testModalAnalysis ()
        testDampedSpectrum ()
        testDenseDampedSpectrum ()
        testParametricSeries ()
        testProjectionSensitivity ()
        testProjectionBasis ()
        testTimeIntegration ()
        testFrequencyResponse ()
        testEngineeringCase ()
        printfn "All Course Work 2 tests passed."
        0
    with error ->
        eprintfn "TEST FAILURE: %s" error.Message
        1
