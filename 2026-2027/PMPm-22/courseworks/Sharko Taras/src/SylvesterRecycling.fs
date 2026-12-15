namespace CourseWork2

open System
open System.Diagnostics
open Matrix

/// Research pilot: bounded bases, no full matrix history, explicit failed-attempt costs.
/// Fixed-pole rational Galerkin; not an optimized or novel solver.
module SylvesterRecycling =
    type Problem = { A: T; B: T; F: T; G: T }
    type Options = { MaxBasis: int; Tolerance: float; Shift: float; GateThreshold: float }
    type State = { V: T; W: T; Y: T; X: T; Residual: T }
    type Compression = { OriginalLeft:int; OriginalRight:int; Retained:int; SingularValues:float[]; DiscardedNorm:float; SvdSweeps:int }
    type Iteration = { Action: string; LeftDimension: int; RightDimension: int; Residual: float }
    type Attempt =
        { State: State; Converged: bool; Reason: string; Iterations: Iteration[]
          Factorizations: int; SolveColumns: int; ProjectedSolves: int }
    type Outcome =
        { State: State; Converged: bool; Reason: string; Decision: string
          TransportResidual: float option; Attempts: Attempt[]; ElapsedMilliseconds: float
          AllocatedBytes: int64; RelativeResidual: float; Compression:Compression option }

    /// Compress the approximation's small core, then lift its dominant singular spaces.
    /// This is ordinary truncated SVD, not a new scientific algorithm.
    let compress keep (p:Problem) (state:State) =
        if keep<1 || rows state.Y<>cols state.V || cols state.Y<>cols state.W || rows state.Y=0 || cols state.Y=0 then
            invalidArg "keep" "Compression needs a nonempty compatible core and positive retained rank."
        let svd=SmallSvd.decompose state.Y
        let rank=min keep svd.Values.Length
        let take (a:T)=Array2D.init (rows a) rank (fun i j->a.[i,j])
        let l,r=take svd.Left,take svd.Right
        let v,w=multiply state.V l,multiply state.W r
        let y=diagonal(svd.Values |> Array.take rank)
        let x=multiply (multiply v y) (transpose w)
        let discarded=frobeniusNorm(subtract state.Y (multiply (multiply l y) (transpose r)))
        let residual=SylvesterProjectionSolver.residual p.A p.B (multiply p.F (transpose p.G)) x
        {V=v;W=w;Y=y;X=x;Residual=residual},
        {OriginalLeft=cols state.V;OriginalRight=cols state.W;Retained=rank;SingularValues=svd.Values;DiscardedNorm=discarded;SvdSweeps=svd.Sweeps}

    let private append (a: T) (b: T) =
        if rows a <> rows b then invalidArg "b" "Row counts differ."
        Array2D.init (rows a) (cols a + cols b) (fun i j -> if j < cols a then a.[i,j] else b.[i,j-cols a])

    let private extend cap (basis: T) candidates =
        let vectors = ResizeArray<float[]>(Array.init (cols basis) (fun j -> Array.init (rows basis) (fun i -> basis.[i,j])))
        let added = ResizeArray<float[]>()
        for j in 0 .. cols candidates-1 do
            if vectors.Count < cap then
                let u = Array.init (rows candidates) (fun i -> candidates.[i,j])
                let original = vectorNorm u
                for _ in 1..2 do
                    for q in vectors do
                        let h = Array.map2 (*) q u |> Array.sum
                        for i in 0 .. u.Length-1 do u.[i] <- u.[i]-h*q.[i]
                let length = vectorNorm u
                if length > 1e-12*original then
                    let q = Array.map (fun x -> x/length) u
                    vectors.Add q
                    added.Add q
        let matrix (v: ResizeArray<float[]>) = Array2D.init (rows basis) v.Count (fun i j -> v.[j].[i])
        matrix vectors, matrix added

    /// Exact algebraic transport for the SAME approximation, not a new theorem.
    let transport (previous: Problem) (current: Problem) (state: State) =
        let dc = subtract (multiply current.F (transpose current.G)) (multiply previous.F (transpose previous.G))
        subtract (add state.Residual (add (multiply (subtract current.A previous.A) state.X) (multiply state.X (subtract current.B previous.B)))) dc

    let private validate (p: Problem) (o: Options) =
        if rows p.A=0 || rows p.B=0 || rows p.A<>cols p.A || rows p.B<>cols p.B
           || rows p.F<>rows p.A || rows p.G<>rows p.B || cols p.F=0 || cols p.F<>cols p.G then
            invalidArg "p" "Incompatible Sylvester dimensions."
        if [p.A;p.B;p.F;p.G] |> List.exists (isFinite >> not) then invalidArg "p" "Nonfinite entries."
        if o.MaxBasis<1 || o.MaxBasis>min (rows p.A) (rows p.B) || not(Double.IsFinite o.Tolerance) || o.Tolerance<=0.
           || not(Double.IsFinite o.Shift) || o.Shift<=0. || not(Double.IsFinite o.GateThreshold) || o.GateThreshold<0. then
            invalidArg "o" "Invalid bounded-basis options."

    let private attempt reducedSolver freshRhs (p: Problem) (o: Options) (seed: State option) =
        let n,m = rows p.A,rows p.B
        let c = multiply p.F (transpose p.G)
        let denominator = max 1. (frobeniusNorm c)
        let empty = { V=create n 0 0.; W=create m 0 0.; Y=create 0 0 0.; X=create n m 0.; Residual=negate c }
        let mutable state = empty
        let mutable v,w = create n 0 0.,create m 0 0.
        let mutable frontierV,frontierW = p.F,p.G
        let mutable first = true
        let mutable reason = "basis-limit"
        let mutable doneNow = frobeniusNorm c / denominator <= o.Tolerance
        if doneNow then reason <- "converged"
        let mutable factors = None
        let mutable factorCount,solveCount,projectCount = 0,0,0
        let iterations = ResizeArray<Iteration>()
        let inverse coefficient rhs =
            let vectors = Array.init (cols rhs) (fun j -> LinearSolvers.solveWithLu coefficient (Array.init (rows rhs) (fun i -> rhs.[i,j])))
            solveCount <- solveCount+cols rhs
            Array2D.init (rows rhs) (cols rhs) (fun i j -> vectors.[j].[i])
        let expandInputs () =
            if factors.IsNone then
                let aa = add p.A (scale o.Shift (identity n))
                let fa = LinearSolvers.luFactorize aa (1e-14 * maxAbs aa)
                factorCount <- factorCount+1
                let bb = add (transpose p.B) (scale o.Shift (identity m))
                let fb = LinearSolvers.luFactorize bb (1e-14 * maxAbs bb)
                factorCount <- factorCount+1
                factors <- Some(fa,fb)
            let fa,fb = factors.Value
            inverse fa frontierV, inverse fb frontierW
        while not doneNow do
            try
                let action = if first && seed.IsSome then "reuse" elif seed.IsSome then "enrich" else "cold"
                if first && seed.IsSome then
                    v <- copy seed.Value.V
                    w <- copy seed.Value.W
                    // All old directions may cease to be invariant for the new operators.
                    frontierV <- if freshRhs then p.F else v
                    frontierW <- if freshRhs then p.G else w
                elif first then
                    let vv,nv = extend o.MaxBasis v p.F
                    let ww,nw = extend o.MaxBasis w p.G
                    v <- vv; w <- ww; frontierV <- nv; frontierW <- nw
                else
                    let iv,iw = expandInputs ()
                    let inputsV = if iterations.Count=1 && seed.IsSome then append p.F iv else iv
                    let inputsW = if iterations.Count=1 && seed.IsSome then append p.G iw else iw
                    let vv,nv = extend o.MaxBasis v inputsV
                    let ww,nw = extend o.MaxBasis w inputsW
                    v <- vv; w <- ww; frontierV <- nv; frontierW <- nw
                    if cols nv=0 && cols nw=0 then reason <- "basis-exhausted"; doneNow <- true
                first <- false
                if not doneNow && (cols v=0 || cols w=0) then reason <- "basis-exhausted"; doneNow <- true
                if not doneNow then
                    let ar = multiply (transpose v) (multiply p.A v)
                    let br = multiply (transpose w) (multiply p.B w)
                    let cr = multiply (multiply (transpose v) c) w
                    projectCount <- projectCount+1
                    let y =
                        if reducedSolver="complex-schur" then (SmallSylvesterSchur.solve ar br cr).Solution
                        else
                            let op = add (kronecker (identity(cols w)) ar) (kronecker (transpose br) (identity(cols v)))
                            let lu = LinearSolvers.luFactorize op (1e-14 * maxAbs op)
                            unvectorize (cols v) (cols w) (LinearSolvers.solveWithLu lu (vectorize cr))
                    let x = multiply (multiply v y) (transpose w)
                    let r = SylvesterProjectionSolver.residual p.A p.B c x
                    let rho = frobeniusNorm r / denominator
                    state <- { V=v; W=w; Y=y; X=x; Residual=r }
                    iterations.Add { Action=action; LeftDimension=cols v; RightDimension=cols w; Residual=rho }
                    if not (Double.IsFinite rho) || not(isFinite x) then reason <- "numerical-failure"; doneNow <- true
                    elif rho <= o.Tolerance then reason <- "converged"; doneNow <- true
                    elif cols v=o.MaxBasis && cols w=o.MaxBasis then reason <- "basis-limit"; doneNow <- true
            with
            | :? InvalidOperationException ->
                reason <- "reduced-solver-failure"
                doneNow <- true
            | :? ArgumentException ->
                reason <- "singular-system"
                doneNow <- true
        { State=state; Converged=reason="converged"; Reason=reason; Iterations=iterations.ToArray()
          Factorizations=factorCount; SolveColumns=solveCount; ProjectedSolves=projectCount }

    let solveConfigured reducedSolver keepRank freshRhs policy (p: Problem) (o: Options) (previous: (Problem * State) option) =
        if keepRank<0 || keepRank>=o.MaxBasis then invalidArg "keepRank" "Use zero to disable compression or retain 1..MaxBasis-1 columns."
        if not(List.contains reducedSolver ["kronecker";"complex-schur"]) then invalidArg "reducedSolver" "Unknown reduced solver."
        validate p o
        if not(List.contains policy ["cold";"always-reuse";"residual-gated"]) then invalidArg "policy" "Unknown policy."
        previous |> Option.iter (fun (old,s) ->
            validate old o
            if rows old.A<>rows p.A || rows old.B<>rows p.B || rows s.V<>rows p.A || rows s.W<>rows p.B
               || cols s.V>o.MaxBasis || cols s.W>o.MaxBasis || rows s.X<>rows p.A || cols s.X<>rows p.B
               || rows s.Residual<>rows p.A || cols s.Residual<>rows p.B then invalidArg "previous" "Incompatible cached state."
            for basis in [s.V;s.W] do
                if not(isFinite basis) || frobeniusNorm(subtract (multiply (transpose basis) basis) (identity(cols basis)))>1e-8 then
                    invalidArg "previous" "Cache bases must be orthonormal."
            if not(isFinite s.X) || not(isFinite s.Residual) then invalidArg "previous" "Nonfinite cache.")
        let before = GC.GetAllocatedBytesForCurrentThread()
        let timer = Stopwatch.StartNew()
        let transportResidual =
            if policy="residual-gated" then previous |> Option.map (fun (old,s) -> frobeniusNorm(transport old p s)/max 1. (frobeniusNorm(multiply p.F (transpose p.G))))
            else None
        let reuse = previous.IsSome && policy<>"cold" && (policy="always-reuse" || transportResidual.Value<=o.GateThreshold)
        let seed,compression,compressionFailed =
            try
                if reuse && keepRank>0 && cols (snd previous.Value).V>0 && cols (snd previous.Value).W>0 then
                    let old,state=previous.Value
                    let compressed,metadata=compress keepRank old state
                    Some compressed,Some metadata,false
                else (if reuse then Some(snd previous.Value) else None),None,false
            with :? InvalidOperationException -> None,None,true
        let initial =
            if compressionFailed then
                let n,m=rows p.A,rows p.B
                let empty={V=create n 0 0.;W=create m 0 0.;Y=create 0 0 0.;X=create n m 0.;Residual=negate(multiply p.F (transpose p.G))}
                {State=empty;Converged=false;Reason="compression-failure";Iterations=[||];Factorizations=0;SolveColumns=0;ProjectedSolves=0}
            else attempt reducedSolver freshRhs p o seed
        let attempts = if reuse && not initial.Converged then [|initial;attempt reducedSolver freshRhs p o None|] else [|initial|]
        let final = Array.last attempts
        timer.Stop()
        { State=final.State; Converged=final.Converged; Reason=final.Reason
          Decision=(if attempts.Length=2 then "reuse-then-restart" elif reuse then "reuse" elif previous.IsSome && policy="residual-gated" then "gate-restart" else "cold")
          TransportResidual=transportResidual; Attempts=attempts; ElapsedMilliseconds=timer.Elapsed.TotalMilliseconds
          AllocatedBytes=GC.GetAllocatedBytesForCurrentThread()-before
          Compression=compression
          RelativeResidual=frobeniusNorm final.State.Residual / max 1. (frobeniusNorm(multiply p.F (transpose p.G))) }

    let solveWithCompression reducedSolver keepRank policy p o previous = solveConfigured reducedSolver keepRank (keepRank>0) policy p o previous
    let solveWithReducedSolver reducedSolver policy p o previous = solveConfigured reducedSolver 0 false policy p o previous

    /// Preserve the R0 kernel choice so its original protocol remains reproducible.
    let solve policy p o previous = solveWithReducedSolver "kronecker" policy p o previous
