namespace CourseWork2

open System
open MechanicalModel
open FrequencyResponse
open DampedSpectrum
open DenseDampedSpectrum
open TimeIntegration

module EngineeringCase =
    type CaseDefinition =
        { Name: string
          Parameters: ChainParameters
          DriveIndex: int
          ForceAmplitude: float
          Frequencies: float list
          CandidateDampers: float list
          Duration: float
          Step: float }

    type CaseReport =
        { Definition: CaseDefinition
          BaselinePeakAmplitude: float
          BaselinePeakFrequencyHz: float
          BestDamper: DampingCandidate
          BaselineTimePeak: float
          OptimizedTimePeak: float
          TimePeakReductionPercent: float
          StableBaseline: bool
          DensePolynomialResidual: float }

    let precisionPlatform =
        { Name = "Three-module precision platform"
          // SI-compatible engineering benchmark: kg, N/m, N*s/m, N, Hz.
          Parameters = createChain [| 120.0; 180.0; 240.0 |] [| 160000.0; 90000.0; 100000.0; 180000.0 |] [| 160.0; 110.0; 130.0; 180.0 |]
          DriveIndex = 1
          ForceAmplitude = 50.0
          Frequencies = [ for index in 0 .. 150 -> 0.5 + float index * 0.05 ]
          CandidateDampers = [ 50.0; 80.0; 110.0; 130.0; 160.0; 180.0; 240.0; 320.0 ]
          Duration = 8.0
          Step = 0.002 }

    let private withDamper (parameters: ChainParameters) link coefficient =
        let dampers = Array.copy parameters.Dampers
        dampers.[link] <- coefficient
        createChain parameters.Masses parameters.Springs dampers

    let private maximumDisplacementAfter startTime samples =
        samples
        |> List.filter (fun sample -> sample.Time >= startTime)
        |> List.collect (fun sample -> sample.State.Displacement |> Array.toList)
        |> List.map abs
        |> List.max

    let run (definition: CaseDefinition) =
        let parameters = definition.Parameters
        let response = sweep parameters parameters.Dampers definition.Frequencies definition.DriveIndex definition.ForceAmplitude
        let baselinePeak = peakResponse response
        let candidates = optimizeSingleLink parameters definition.Frequencies definition.CandidateDampers definition.DriveIndex definition.ForceAmplitude
        let best = candidates.Head
        let baselineSpectrum = DampedSpectrum.analyze parameters 1e-10 5000
        let denseSpectrum = DenseDampedSpectrum.fromChainAndAnalyze parameters 1e-10 5000
        let forceAt frequency t =
            let force = Array.zeroCreate parameters.Masses.Length
            force.[definition.DriveIndex] <- definition.ForceAmplitude * sin (2.0 * Math.PI * frequency * t)
            force
        let initial = { Displacement = Array.zeroCreate parameters.Masses.Length; Velocity = Array.zeroCreate parameters.Masses.Length }
        let baselineSamples = integrate parameters definition.Duration definition.Step initial (forceAt baselinePeak.FrequencyHz)
        let optimizedParameters = withDamper parameters best.Link best.Coefficient
        let optimizedSamples = integrate optimizedParameters definition.Duration definition.Step initial (forceAt baselinePeak.FrequencyHz)
        let baselineTimePeak = maximumDisplacementAfter (definition.Duration * 0.5) baselineSamples
        let optimizedTimePeak = maximumDisplacementAfter (definition.Duration * 0.5) optimizedSamples
        { Definition = definition
          BaselinePeakAmplitude = baselinePeak.Amplitude
          BaselinePeakFrequencyHz = baselinePeak.FrequencyHz
          BestDamper = best
          BaselineTimePeak = baselineTimePeak
          OptimizedTimePeak = optimizedTimePeak
          TimePeakReductionPercent = 100.0 * (1.0 - optimizedTimePeak / baselineTimePeak)
          StableBaseline = baselineSpectrum.Eigenvalues |> List.forall (fun eigenvalue -> eigenvalue.Real < 1e-8)
          DensePolynomialResidual = denseSpectrum.PolynomialResidual }
