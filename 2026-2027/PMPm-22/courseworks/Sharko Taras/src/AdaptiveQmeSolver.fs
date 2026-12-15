namespace CourseWork2

open System
open Matrix

/// Matrix-form restarted GMRES Newton, with refreshed correction recycling.
/// No n^2-square Jacobian or full Newton solve occurs on this path.
module AdaptiveQmeSolver =
    type Options =
        { MaxIterations: int; ResidualTolerance: float
          KrylovDimension: int; MaxCycles: int; RecycleDirections: int
          MaxForcing: float; ForcingFloor: float; MaxBacktracks: int }
    let defaultOptions =
        { MaxIterations = 40; ResidualTolerance = 1e-13
          KrylovDimension = 24; MaxCycles = 4; RecycleDirections = 0
          MaxForcing = 0.15; ForcingFloor = 1e-12; MaxBacktracks = 40 }
    type Status =
        | ResidualToleranceReached
        | IterationLimit
        | LinearToleranceNotReached
        | StepRejected
        | NonFiniteArithmetic
    type LinearResult =
        { Correction: T; ReachedTolerance: bool; RelativeResidual: float
          OperatorApplications: int; KrylovSteps: int; Cycles: int
          RecycledDirections: int; UsedDiagonalPreconditioner: bool }
    type Iteration =
        { Index: int; RelativeResidual: float; ScaledResidual: float
          ForcingTarget: float; LinearRelativeResidual: float
          StepLength: float; CurvatureRatio: float; Linear: LinearResult }
    type Result =
        { Solution: T; Status: Status; RelativeResidual: float
          History: Iteration list; OperatorApplications: int }

    let private norm (a:T) =
        let size = maxAbs a
        if size = 0.0 then 0.0
        else size * sqrt (seq { for i in 0..rows a-1 do for j in 0..cols a-1 do yield (a.[i,j]/size)**2.0 } |> Seq.sum)
    let private validate (p:UqmeNewtonSolver.QuadraticProblem) (x:T) =
        let n = rows x
        if n=0 || cols x<>n then invalidArg "x" "A nonempty square matrix is required."
        for a in [p.A;p.B;p.C;x] do
            if rows a<>n || cols a<>n || not(isFinite a) then invalidArg "problem" "Finite square matrices of equal size are required."
    let private normalize (p:UqmeNewtonSolver.QuadraticProblem) =
        let size = max (maxAbs p.A) (max (maxAbs p.B) (maxAbs p.C))
        if size=0.0 then p else
            { UqmeNewtonSolver.QuadraticProblem.A = map (fun v->v/size) p.A
              B = map (fun v->v/size) p.B; C = map (fun v->v/size) p.C }
    let private relative (p:UqmeNewtonSolver.QuadraticProblem) x fNorm =
        let xn = norm x
        let denominator = norm p.A*xn*xn + norm p.B*xn + norm p.C
        if not(Double.IsFinite denominator) then nan
        elif denominator=0.0 then (if fNorm=0.0 then 0.0 else infinity)
        else fNorm/denominator
    let private validateOptions options =
        if options.MaxIterations<0 || options.KrylovDimension<1 || options.MaxCycles<1
           || options.RecycleDirections<0 || options.MaxBacktracks<0
           || not(Double.IsFinite options.ResidualTolerance) || options.ResidualTolerance<=0.0
           || not(Double.IsFinite options.MaxForcing) || options.MaxForcing<=0.0 || options.MaxForcing>=1.0
           || not(Double.IsFinite options.ForcingFloor) || options.ForcingFloor<0.0 || options.ForcingFloor>options.MaxForcing then
            invalidArg "options" "Invalid adaptive QME options."

    /// The forcing ratio is against ||F||, never against a reduced residual.
    /// Refreshed J_X images of old directions are included in the work count.
    let correction (p:UqmeNewtonSolver.QuadraticProblem) x forcing options (cache:T list) =
        validate p x
        validateOptions options
        if not(Double.IsFinite forcing) || forcing<=0.0 || forcing>=1.0 then invalidArg "forcing" "Forcing must lie strictly between zero and one."
        for direction in cache do validate p direction
        let n = rows x
        let left = add (multiply p.A x) p.B
        let mutable applications = 0
        let apply h =
            applications <- applications + 1
            add (multiply left h) (multiply p.A (multiply h x))
        let diagonal = Array2D.init n n (fun i j -> left.[i,i] + p.A.[i,i]*x.[j,j])
        let largest = maxAbs diagonal
        let useDiagonal = largest>0.0 && isFinite diagonal && (diagonal |> Seq.cast<float> |> Seq.forall (fun v -> abs v>1e-14*largest))
        let precondition v = if useDiagonal then map2 (/) v diagonal else copy v
        let f = UqmeNewtonSolver.residual p x
        let fNorm = norm f
        let rhs = negate f
        let mutable h = create n n 0.0
        let mutable r = copy rhs
        let images = ResizeArray<T>()
        let directions = ResizeArray<T>()
        let mutable recycled = 0
        // QR of refreshed images, transforming directions alongside them.
        // This avoids the squared-condition normal equations in the old pilot.
        for old in cache |> List.truncate options.RecycleDirections do
            let oldNorm = norm old
            if oldNorm>0.0 then
                let mutable d = scale (1.0/oldNorm) old
                let mutable w = apply d
                let original = norm w
                for _ in 1..2 do
                    for i in 0..images.Count-1 do
                        let alpha = frobeniusInner images.[i] w
                        w <- subtract w (scale alpha images.[i])
                        d <- subtract d (scale alpha directions.[i])
                let length = norm w
                if Double.IsFinite length && length>1e-12*original then
                    let c, u = scale (1.0/length) w, scale (1.0/length) d
                    let alpha = frobeniusInner c r
                    h <- add h (scale alpha u)
                    r <- subtract r (scale alpha c)
                    images.Add c
                    directions.Add u
                    recycled <- recycled+1
        r <- subtract rhs (apply h)
        let mutable current = if fNorm=0.0 then 0.0 else norm r/fNorm
        let mutable steps, cycles = 0, 0
        let mutable broken = false
        while Double.IsFinite current && current>forcing && cycles<options.MaxCycles && not broken do
            cycles <- cycles+1
            let initial = copy h
            let rNorm = norm r
            let v, z = ResizeArray<T>(), ResizeArray<T>()
            v.Add (scale (1.0/rNorm) r)
            let dimension = min options.KrylovDimension (n*n)
            let hs = Array2D.zeroCreate (dimension+1) dimension
            let cosine, sine = Array.zeroCreate dimension, Array.zeroCreate dimension
            let g = Array.zeroCreate (dimension+1)
            g.[0] <- rNorm
            let mutable j = 0
            let mutable cycleStopped = false
            while j<dimension && not cycleStopped && current>forcing do
                let direction = precondition v.[j]
                z.Add direction
                let mutable w = apply direction
                let original = norm w
                for _ in 1..2 do
                    for i in 0..j do
                        let alpha = frobeniusInner v.[i] w
                        hs.[i,j] <- hs.[i,j]+alpha
                        w <- subtract w (scale alpha v.[i])
                let nextNorm = norm w
                hs.[j+1,j] <- nextNorm
                let happy = nextNorm<=1e-14*original
                if not happy && Double.IsFinite nextNorm then v.Add (scale (1.0/nextNorm) w)
                for i in 0..j-1 do
                    let a,b = hs.[i,j],hs.[i+1,j]
                    hs.[i,j] <- cosine.[i]*a+sine.[i]*b
                    hs.[i+1,j] <- -sine.[i]*a+cosine.[i]*b
                let a,b = hs.[j,j],hs.[j+1,j]
                let size = max (abs a) (abs b)
                let rho = if size=0.0 then 0.0 else size*sqrt((a/size)**2.0+(b/size)**2.0)
                if rho=0.0 || not(Double.IsFinite rho) then
                    cycleStopped <- true
                    broken <- true
                else
                    cosine.[j] <- a/rho
                    sine.[j] <- b/rho
                    hs.[j,j] <- rho
                    hs.[j+1,j] <- 0.0
                    let gj = g.[j]
                    g.[j] <- cosine.[j]*gj
                    g.[j+1] <- -sine.[j]*gj
                    let y = Array.init (j+1) (fun i -> g.[i])
                    for i in j .. -1 .. 0 do
                        for k in i+1..j do y.[i] <- y.[i]-hs.[i,k]*y.[k]
                        y.[i] <- y.[i]/hs.[i,i]
                    h <- copy initial
                    for i in 0..j do h <- add h (scale y.[i] z.[i])
                    r <- subtract rhs (apply h)
                    current <- norm r/fNorm
                    steps <- steps+1
                    if happy || not(isFinite h) || not(Double.IsFinite current) then cycleStopped <- true
                    j <- j+1
            if j=0 || not(isFinite h) then broken <- true
        { Correction = h; ReachedTolerance = Double.IsFinite current && current<=forcing && isFinite h
          RelativeResidual = current; OperatorApplications = applications
          KrylovSteps = steps; Cycles = cycles; RecycledDirections = recycled
          UsedDiagonalPreconditioner = useDiagonal }

    let solve (problem:UqmeNewtonSolver.QuadraticProblem) initial options =
        validate problem initial
        validateOptions options
        let p = normalize problem
        let mutable x = copy initial
        let mutable f = UqmeNewtonSolver.residual p x
        let initialNorm = norm f
        let mutable fNorm = initialNorm
        let mutable rr = relative p x fNorm
        let mutable status = IterationLimit
        let mutable stopped = false
        let mutable cache = []
        let history = ResizeArray<Iteration>()
        let mutable applications = 0
        while not stopped do
            if not(isFinite f) || not(Double.IsFinite fNorm) || not(Double.IsFinite rr) then
                status <- NonFiniteArithmetic
                stopped <- true
            elif rr<=options.ResidualTolerance then
                status <- ResidualToleranceReached
                stopped <- true
            elif history.Count>=options.MaxIterations then stopped <- true
            else
                let forcing = max options.ForcingFloor (min options.MaxForcing (0.5*fNorm/initialNorm))
                let linear = correction p x forcing options cache
                applications <- applications+linear.OperatorApplications
                if not linear.ReachedTolerance then
                    status <- LinearToleranceNotReached
                    stopped <- true
                else
                    let h = linear.Correction
                    let curvature = multiply p.A (multiply h h)
                    let qNorm = norm curvature
                    let eta = linear.RelativeResidual
                    let safe = if qNorm=0.0 then 1.0 else min 1.0 ((1.0-eta)*fNorm/(2.0*qNorm))
                    let mutable t = 1.0
                    let mutable trialCount = 0
                    let mutable accepted = None
                    while accepted.IsNone && trialCount<=options.MaxBacktracks do
                        let trial = add x (scale t h)
                        let trialF = UqmeNewtonSolver.residual p trial
                        let trialNorm = norm trialF
                        let required = (1.0-0.5*t*(1.0-eta))*fNorm
                        if isFinite trial && isFinite trialF && Double.IsFinite trialNorm
                           && trialNorm<fNorm && trialNorm<=required then
                            accepted <- Some (trial,trialF,trialNorm)
                        else
                            t <- if trialCount=0 then min 0.5 safe else 0.5*t
                            trialCount <- trialCount+1
                    match accepted with
                    | None ->
                        status <- StepRejected
                        stopped <- true
                    | Some (trial,trialF,trialNorm) ->
                        let oldNorm = fNorm
                        x <- trial
                        f <- trialF
                        fNorm <- trialNorm
                        rr <- relative p x fNorm
                        history.Add
                            { Index = history.Count+1; RelativeResidual = rr; ScaledResidual = fNorm
                              ForcingTarget = forcing; LinearRelativeResidual = eta
                              StepLength = t; CurvatureRatio = qNorm/oldNorm
                              Linear = linear }
                        cache <- (h::cache) |> List.truncate options.RecycleDirections
        { Solution = x; Status = status; RelativeResidual = rr
          History = List.ofSeq history; OperatorApplications = applications }
