namespace CourseWork2

open MechanicalModel

module TimeIntegration =
    type Sample =
        { Time: float
          State: State
          Energy: float }

    let private validateStep duration step =
        if duration < 0.0 then invalidArg "duration" "Duration cannot be negative."
        if step <= 0.0 then invalidArg "step" "Integration step must be positive."

    // Semi-implicit Euler, matching the browser animation:
    // v_(k+1) = v_k + h a(q_k,v_k,t_k), q_(k+1) = q_k + h v_(k+1).
    let integrate parameters duration step initialState forceAt =
        validateStep duration step
        let mutable time = 0.0
        let mutable state = initialState
        let samples = ResizeArray<Sample>()
        samples.Add({ Time = time; State = state; Energy = energy parameters state })
        let steps = int (ceil (duration / step))
        for _ in 1 .. steps do
            let currentStep = min step (duration - time)
            if currentStep > 0.0 then
                let accelerationNow = acceleration parameters state (forceAt time) 1.0
                let velocity = Array.init state.Velocity.Length (fun i -> state.Velocity.[i] + currentStep * accelerationNow.[i])
                let displacement = Array.init state.Displacement.Length (fun i -> state.Displacement.[i] + currentStep * velocity.[i])
                state <- { Displacement = displacement; Velocity = velocity }
                time <- time + currentStep
                samples.Add({ Time = time; State = state; Energy = energy parameters state })
        samples |> Seq.toList

    let finalState parameters duration step initialState forceAt =
        integrate parameters duration step initialState forceAt
        |> List.last
