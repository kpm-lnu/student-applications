namespace CourseWork2

open Matrix

module MechanicalModel =
    type ChainParameters =
        { Masses: float[]
          Springs: float[]
          Dampers: float[] }

    type State =
        { Displacement: float[]
          Velocity: float[] }

    let private validate (parameters: ChainParameters) =
        let n = parameters.Masses.Length
        if n < 1 then invalidArg "Masses" "At least one mass is required."
        if parameters.Springs.Length <> n + 1 then invalidArg "Springs" "Use one spring for each wall and one for each gap."
        if parameters.Dampers.Length <> n + 1 then invalidArg "Dampers" "Use one damper for each wall and one for each gap."
        if parameters.Masses |> Array.exists (fun mass -> mass <= 0.0) then invalidArg "Masses" "Masses must be positive."
        if parameters.Springs |> Array.exists (fun spring -> spring < 0.0) then invalidArg "Springs" "Spring coefficients cannot be negative."
        if parameters.Dampers |> Array.exists (fun damper -> damper < 0.0) then invalidArg "Dampers" "Damper coefficients cannot be negative."

    let createChain (masses: float[]) (springs: float[]) (dampers: float[]) =
        let parameters = { Masses = masses; Springs = springs; Dampers = dampers }
        validate parameters
        parameters

    let private assembleInteraction (n: int) (coefficients: float[]) =
        let result = Array2D.zeroCreate n n
        // coefficients[0] connects the first mass to the left wall;
        // coefficients[n] connects the last mass to the right wall.
        result.[0, 0] <- result.[0, 0] + coefficients.[0]
        result.[n - 1, n - 1] <- result.[n - 1, n - 1] + coefficients.[n]
        for gap in 1 .. n - 1 do
            let coefficient = coefficients.[gap]
            let left = gap - 1
            let right = gap
            result.[left, left] <- result.[left, left] + coefficient
            result.[right, right] <- result.[right, right] + coefficient
            result.[left, right] <- result.[left, right] - coefficient
            result.[right, left] <- result.[right, left] - coefficient
        result

    let massMatrix parameters =
        validate parameters
        diagonal parameters.Masses

    let stiffnessMatrix parameters =
        validate parameters
        assembleInteraction parameters.Masses.Length parameters.Springs

    let dampingMatrix parameters =
        validate parameters
        assembleInteraction parameters.Masses.Length parameters.Dampers

    let private matrixVector (a: T) (v: float[]) =
        Array.init (rows a) (fun i ->
            let mutable sum = 0.0
            for j in 0 .. cols a - 1 do sum <- sum + a.[i, j] * v.[j]
            sum)

    let acceleration (parameters: ChainParameters) (state: State) (force: float[]) (timeScale: float) =
        validate parameters
        let n = parameters.Masses.Length
        if state.Displacement.Length <> n || state.Velocity.Length <> n || force.Length <> n then invalidArg "state" "State and force dimensions must match the model."
        let restoring = matrixVector (stiffnessMatrix parameters) state.Displacement
        let damping = matrixVector (dampingMatrix parameters) state.Velocity
        Array.init n (fun i -> timeScale * (force.[i] - damping.[i] - restoring.[i]) / parameters.Masses.[i])

    let energy (parameters: ChainParameters) (state: State) =
        validate parameters
        let kinetic =
            Array.map2 (fun mass velocity -> 0.5 * mass * velocity * velocity) parameters.Masses state.Velocity
            |> Array.sum
        let stiffness = stiffnessMatrix parameters
        let restoring = matrixVector stiffness state.Displacement
        let potential =
            Array.map2 (fun displacement force -> 0.5 * displacement * force) state.Displacement restoring
            |> Array.sum
        kinetic + potential
