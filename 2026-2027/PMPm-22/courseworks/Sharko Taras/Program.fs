open System
open CourseWork2
open CourseWork2.ControlCases
open CourseWork2.MechanicalModel
open CourseWork2.VibrationAnalysis
open CourseWork2.DampedSpectrum
open CourseWork2.DenseDampedSpectrum
open CourseWork2.FrequencyResponse
open CourseWork2.ParametricSeries
open CourseWork2.ProjectionSolver
open CourseWork2.EngineeringCase

[<EntryPoint>]
let main _ =
    printfn "Course Work 2 — quadratic matrix equation baseline"
    printfn "Newton equation: A X^2 + B X + C = 0"
    printfn ""

    for n in [ 2; 5; 10 ] do
        let result = runNewtonCase n
        let luError, directError, solverDifference = compareDirectAndLu n
        printfn "n=%2d | converged=%-5b | iterations=%2d | residual=%.3e | error=%.3e | time=%d ms" n result.Converged result.Iterations result.FinalRelativeResidual (result.FinalError |> Option.defaultValue Double.NaN) result.ElapsedMilliseconds
        printfn "     LU/direct linear check: LU error=%.3e, direct error=%.3e, difference=%.3e" luError directError solverDifference

    printfn ""
    printfn "The ADI baseline is available in CourseWork2.AdiSolver for A X + X B = C."
    printfn ""
    printfn "Mechanical mass-spring-damper model"
    let parameters = createChain [| 1.0; 1.5; 2.0 |] [| 80.0; 100.0; 120.0; 90.0 |] [| 1.0; 2.0; 3.0; 1.5 |]
    let modes = analyzeModes parameters 1e-12 200
    printfn "Modal Jacobi residual=%.3e" modes.OffDiagonalNorm
    for mode in modes.Modes do printfn "  mode %d: %.4f Hz, damping estimate=%.4f" mode.Index mode.FrequencyHz mode.DampingRatio
    let spectrum = DampedSpectrum.analyze parameters 1e-10 2000
    printfn "Damped spectrum: roots=%d, polynomial residual=%.3e" spectrum.Eigenvalues.Length spectrum.PolynomialResidual
    for eigenvalue in spectrum.Eigenvalues do printfn "  lambda=%A, frequency=%.4f Hz, decay=%.4f" eigenvalue (DampedSpectrum.frequencyHz eigenvalue) (DampedSpectrum.decayRate eigenvalue)
    let denseModel =
        DenseDampedSpectrum.create
            (Matrix.diagonal [| 1.0; 1.5; 2.0 |])
            (array2D [| [| 1.4; 0.15; 0.05 |]; [| 0.12; 2.0; 0.2 |]; [| 0.04; 0.18; 1.7 |] |])
            (array2D [| [| 80.0; -3.0; 0.5 |]; [| -2.5; 100.0; -2.0 |]; [| 0.4; -1.8; 120.0 |] |])
    let denseSpectrum = DenseDampedSpectrum.analyze denseModel 1e-10 5000
    printfn "Dense damped spectrum: state-dimension=%d, roots=%d, polynomial residual=%.3e" denseSpectrum.StateDimension denseSpectrum.Eigenvalues.Length denseSpectrum.PolynomialResidual
    let responseFrequencies = [ for index in 1 .. 80 -> float index * 0.05 ]
    let response = sweep parameters parameters.Dampers responseFrequencies 0 1.0
    let peak = peakResponse response
    let candidates = optimizeSingleLink parameters responseFrequencies [ 0.25; 0.5; 1.0; 2.0; 4.0 ] 0 1.0
    let best = candidates.Head
    printfn "Frequency response: peak=%.3e at %.3f Hz; best damper link=%d coefficient=%.3f peak=%.3e (improvement=%.1f%%)" peak.Amplitude peak.FrequencyHz best.Link best.Coefficient best.PeakAmplitude (100.0 * (1.0 - best.PeakAmplitude / peak.Amplitude))
    let engineering = EngineeringCase.run precisionPlatform
    printfn "Applied case: %s" engineering.Definition.Name
    printfn "  baseline resonance: %.3e m at %.3f Hz" engineering.BaselinePeakAmplitude engineering.BaselinePeakFrequencyHz
    printfn "  recommended change: damper link %d -> %.1f N*s/m; frequency-response peak %.3e m (improvement %.1f%%)" (engineering.BestDamper.Link + 1) engineering.BestDamper.Coefficient engineering.BestDamper.PeakAmplitude (100.0 * (1.0 - engineering.BestDamper.PeakAmplitude / engineering.BaselinePeakAmplitude))
    printfn "  time-domain peak: %.3e m -> %.3e m (reduction %.1f%%); stable=%b; dense polynomial residual=%.3e" engineering.BaselineTimePeak engineering.OptimizedTimePeak engineering.TimePeakReductionPercent engineering.StableBaseline engineering.DensePolynomialResidual
    let series = ParametricSeries.run 5 [ 0.0; 0.25; 0.5; 0.75; 1.0 ] defaultNewtonOptions
    let expansions = series.Points |> List.sumBy (fun point -> point.Projection.BasisExpansions)
    printfn "Parametric series n=5: cold=%d, warm=%d, projection work=%d, fallbacks=%d, adaptive expansions=%d" series.ColdIterations series.WarmIterations series.ProjectionWork series.ProjectionFallbacks expansions
    printfn "Projection tolerance sensitivity (n=5, theta=0/0.25/0.5)"
    for tolerance in [ 1e-8; 1e-10; 1e-12; 1e-14 ] do
        let projectionOptions = { defaultProjectionOptions with BasisTolerance = tolerance }
        let sensitivity = ParametricSeries.runWithProjectionOptions 5 [ 0.0; 0.25; 0.5 ] defaultNewtonOptions projectionOptions
        let sensitivityExpansions = sensitivity.Points |> List.sumBy (fun point -> point.Projection.BasisExpansions)
        printfn "  basis-tol=%.0e | work=%d | fallback=%d | expansions=%d | max-warm-residual=%.3e" tolerance sensitivity.ProjectionWork sensitivity.ProjectionFallbacks sensitivityExpansions sensitivity.MaximumWarmResidual
    printfn "Scaling probe: three nearby parameter values"
    let median (values: float list) =
        let ordered = values |> List.sort
        ordered.[ordered.Length / 2]
    for n in [ 5; 10; 15 ] do
        let probes = [ 1 .. 3 ] |> List.map (fun _ -> ParametricSeries.run n [ 0.0; 0.25; 0.5 ] defaultNewtonOptions)
        let probe = probes.Head
        let warmMedian = probes |> List.map (fun item -> float item.WarmElapsedMilliseconds) |> median
        let projectionMedian = probes |> List.map (fun item -> item.ProjectionElapsedMilliseconds) |> median
        printfn "  n=%d | cold=%d | warm=%d (median %.1f ms) | projection=%d (median %.3f ms) | fallback=%d" n probe.ColdIterations probe.WarmIterations warmMedian probe.ProjectionWork projectionMedian probe.ProjectionFallbacks
    0
