module ColdAugmentedTests

open CourseWork2
open CourseWork2.Matrix
open CourseWork2.SylvesterRecycling

let private check ok message=if not ok then failwith message
let private contained q vectors = frobeniusNorm(subtract vectors (multiply q (multiply (transpose q) vectors)))

let run () =
    // Exact counterexample from stage 22: the merged-basis recurrence loses M f.
    let m=diagonal [|1.;2.;3.;4.|]
    let u=array2D [[1.];[1.];[0.];[0.]]
    let f=array2D [[1.];[0.];[1.];[1.]]
    let q=array2D [[0.5];[-0.5];[1.];[1.]]
    let badInput=Array2D.init 4 3 (fun i j->if j=0 then u.[i,0] elif j=1 then f.[i,0] else (multiply m q).[i,0])
    let bad=ColdAugmentedBasis.start 4 badInput
    check (contained bad.Basis (multiply m f)>0.1) "Counterexample must detect lost cold direction"
    let first=ColdAugmentedBasis.start 4 f
    let second=ColdAugmentedBasis.advance 4 (multiply m) first
    let merged=ColdAugmentedBasis.merge 4 second u
    check (contained merged.Basis (multiply m f)<1e-12) "Independent chain must preserve M f"
    // Capacity: preserve the cold columns verbatim, omit cache contributions visibly.
    let capped=ColdAugmentedBasis.merge 2 second u
    check (capped.CacheAdded=0 && capped.CacheNotAdded=1 && capped.ContainmentError<1e-12) "Cold-first eviction"
    check (frobeniusNorm(subtract capped.Basis second.Basis)=0.) "Cold columns changed during merge"
    let mutable rejected=false
    try ColdAugmentedBasis.start 1 (identity 2) |> ignore with :? System.ArgumentException -> rejected<-true
    check rejected "Initial block rank must not be silently truncated"
    // Independent block recurrence and all accepted directions, including rank deficiency.
    let rng=System.Random 2301
    for n in [6;10] do
        let op=Array2D.init n n (fun i j->if i=j then 1.+float i/float n else 0.04*(rng.NextDouble()-0.5))
        let rhs=Array2D.init n 3 (fun i j->if j=2 then sin(float i) else (if j=0 then sin(float i) else cos(float i)))
        let cache=Array2D.init n 3 (fun _ _->rng.NextDouble()-0.5)
        let mutable chain=ColdAugmentedBasis.start n rhs
        let mutable control=ColdAugmentedBasis.start n rhs
        for _ in 1..n do
            let union=ColdAugmentedBasis.merge n chain cache
            for j in 0..cols chain.Basis-1 do
                let direction=Array2D.init n 1 (fun i _->chain.Basis.[i,j])
                check (contained union.Basis direction<1e-11) "A cold direction was lost"
            chain<-ColdAugmentedBasis.advance n (multiply op) chain
            control<-ColdAugmentedBasis.advance n (multiply op) control
            check (frobeniusNorm(subtract chain.Basis control.Basis)=0.) "Cache influenced recurrence"
    // Full solver: known phases only, no performance or fresh holdout claim.
    let options={MaxBasis=16;Tolerance=1e-8;Shift=1.;GateThreshold=0.05}
    let mutable checkedProblems=0
    let mutable maxContainment=0.
    for family in ["smooth-spd";"smooth-nonnormal";"jump-nonnormal";"rhs-change"] do
        let mutable previous=None
        for case in SylvesterSequenceCases.create family 24 11 5 do
            let cold=SylvesterAugmented.solve 0 true case.Problem options None
            let augmented=SylvesterAugmented.solve 3 true case.Problem options previous
            let legacy=solveWithReducedSolver "complex-schur" "cold" case.Problem options None
            check (cold.Converged && augmented.Converged) "Augmented correctness fixture did not converge"
            check (cold.ProjectedSolves=legacy.Attempts.[0].ProjectedSolves && relativeError cold.State.X legacy.State.X<1e-12) "Cold control changed"
            for result in [cold;augmented] do
                let p=case.Problem
                let c=multiply p.F (transpose p.G)
                let residual=frobeniusNorm(SylvesterProjectionSolver.residual p.A p.B c result.State.X)/max 1. (frobeniusNorm c)
                check (residual<=options.Tolerance && relativeError result.State.X case.Reference<1e-6) "True residual/reference"
                check (result.Factorizations<=2) "Repeated factorization in one augmented solve"
                for step in result.Steps do
                    for union,cb in [step.Left,step.ColdV;step.Right,step.ColdW] do
                        maxContainment<-max maxContainment union.ContainmentError
                        check (cols union.Basis<=options.MaxBasis && union.ContainmentError<1e-10) "Containment/budget"
                        for j in 0..cols cb-1 do
                            check (contained union.Basis (Array2D.init (rows cb) 1 (fun i _->cb.[i,j]))<1e-10) "Per-direction containment"
            for i in 0..min cold.Steps.Length augmented.Steps.Length-1 do
                check (frobeniusNorm(subtract cold.Steps.[i].ColdV augmented.Steps.[i].ColdV)=0.
                       && frobeniusNorm(subtract cold.Steps.[i].ColdW augmented.Steps.[i].ColdW)=0.) "Solver cold chains differ"
            previous<-Some(case.Problem,augmented.State)
            checkedProblems<-checkedProblems+1
    // A full projection union must not stop the independent recurrence before cold fills.
    let p={A=diagonal [|1.;3.;7.;15.|];B=diagonal [|2.;5.;9.;17.|];F=array2D [[1.];[1.];[1.];[1.]];G=array2D [[1.];[2.];[3.];[4.]]}
    let q3=Array2D.init 4 3 (fun i j->if i=j then 1. else 0.)
    let cache={V=q3;W=q3;Y=diagonal [|4.;3.;2.|];X=diagonal [|4.;3.;2.;0.|];Residual=create 4 4 0.}
    let limited=SylvesterAugmented.solve 2 true p {options with MaxBasis=3;Tolerance=1e-14} (Some(p,cache))
    check (limited.Steps.Length=3 && not limited.Converged && limited.Reason="basis-limit") "Full union prematurely stopped cold recurrence"
    check (limited.Steps.[0].Left.CacheAdded=2 && limited.Steps.[2].Left.CacheAdded=0) "Cache not evicted as cold basis grows"
    let zero={p with F=identity 4;G=create 4 4 0.}
    let zr=SylvesterAugmented.solve 0 true zero {options with MaxBasis=1} None
    check (zr.Converged && zr.ProjectedSolves=0 && zr.Factorizations=0) "Zero RHS fast path"
    let rectangular={A=diagonal [|1.;2.;4.|];B=diagonal [|2.;3.;5.;7.|];F=array2D [[1.;0.];[1.;1.];[0.;1.]];G=array2D [[1.;0.];[0.;1.];[1.;1.];[2.;1.]]}
    let rr=SylvesterAugmented.solve 0 true rectangular {options with MaxBasis=3;Tolerance=1e-7} None
    let rc=multiply rectangular.F (transpose rectangular.G)
    let ractual=frobeniusNorm(SylvesterProjectionSolver.residual rectangular.A rectangular.B rc rr.State.X)/max 1. (frobeniusNorm rc)
    check (rr.Converged=(ractual<=1e-7) && rr.ProjectedSolves>0) "Rectangular block status"
    let singular={p with A=identity 4;B=negate(identity 4)}
    let sr=SylvesterAugmented.solve 0 true singular {options with MaxBasis=4} None
    check (not sr.Converged && sr.Reason="invalid-or-singular-system") "Singular reduced solve must not succeed"
    printfn "PASS cold-preserving augmentation: %d paired problems; max containment %.3e" checkedProblems maxContainment
