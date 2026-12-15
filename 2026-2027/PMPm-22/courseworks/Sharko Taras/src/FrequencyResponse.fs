namespace CourseWork2

open Matrix
open LinearSolvers
open MechanicalModel

module FrequencyResponse =
    type ResponsePoint =
        { FrequencyHz: float
          Amplitude: float }

    type DampingCandidate =
        { Link: int
          Coefficient: float
          PeakAmplitude: float }

    let private parametersWithDampers (parameters: ChainParameters) (dampers: float[]) =
        createChain parameters.Masses parameters.Springs dampers

    let private dynamicBlock (parameters: ChainParameters) (dampers: float[]) frequencyHz =
        let n = parameters.Masses.Length
        let omega = 2.0 * System.Math.PI * frequencyHz
        let damping = dampingMatrix (parametersWithDampers parameters dampers)
        let stiffness = stiffnessMatrix parameters
        let block = Array2D.zeroCreate (2 * n) (2 * n)
        for i in 0 .. n - 1 do
            for j in 0 .. n - 1 do
                let realPart = stiffness.[i, j] - (if i = j then parameters.Masses.[i] * omega * omega else 0.0)
                let imaginaryPart = omega * damping.[i, j]
                block.[i, j] <- realPart
                block.[i, j + n] <- -imaginaryPart
                block.[i + n, j] <- imaginaryPart
                block.[i + n, j + n] <- realPart
        block

    let responseAt (parameters: ChainParameters) (dampers: float[]) frequencyHz driveIndex forceAmplitude =
        let n = parameters.Masses.Length
        if dampers.Length <> n + 1 then invalidArg "dampers" "Use one damper for each wall and gap."
        if driveIndex < 0 || driveIndex >= n then invalidArg "driveIndex" "Drive index is outside the model."
        let rhs = Array.zeroCreate (2 * n)
        rhs.[driveIndex] <- forceAmplitude
        let solution = solveLu (dynamicBlock parameters dampers frequencyHz) rhs
        Array.init n (fun i -> sqrt (solution.[i] * solution.[i] + solution.[i + n] * solution.[i + n]))
        |> Array.max

    let sweep (parameters: ChainParameters) (dampers: float[]) frequencies driveIndex forceAmplitude =
        frequencies
        |> List.map (fun frequency ->
            { FrequencyHz = frequency
              Amplitude = responseAt parameters dampers frequency driveIndex forceAmplitude })

    let peakResponse response =
        response |> List.maxBy (fun point -> point.Amplitude)

    let optimizeSingleLink (parameters: ChainParameters) frequencies coefficients driveIndex forceAmplitude =
        [ for link in 0 .. parameters.Masses.Length do
            for coefficient in coefficients do
                let dampers = Array.copy parameters.Dampers
                dampers.[link] <- coefficient
                let peak =
                    sweep parameters dampers frequencies driveIndex forceAmplitude
                    |> peakResponse
                yield
                    { Link = link
                      Coefficient = coefficient
                      PeakAmplitude = peak.Amplitude } ]
        |> List.sortBy (fun candidate -> candidate.PeakAmplitude)
