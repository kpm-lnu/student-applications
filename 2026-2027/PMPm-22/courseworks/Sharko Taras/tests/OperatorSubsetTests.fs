module OperatorSubsetTests
open CourseWork2
open CourseWork2.Matrix
let private check ok message=if not ok then failwith message
let run () =
    let a=diagonal [|1.;1000.|]
    let y=diagonal [|1.;0.01|]
    let choose policy=OperatorSubset.select policy 1 (multiply a) (multiply a) (identity 2) y (identity 2)
    let svd,swap,exact=choose "svd",choose "joint-swap",choose "exhaustive"
    check (abs(svd.OperatorLoss-20.)<1e-12 && abs(swap.OperatorLoss-2.)<1e-12 && exact.Selected=[|1|]) "Weighted SPD subset counterexample"
    let rng=System.Random 2501
    let mutable total=0
    let mutable localGaps=0
    for index in 0..29 do
        let n=4
        let a=Array2D.init n n (fun i j->if i=j then 1.+float i else 3.*(rng.NextDouble()-0.5))
        let b=Array2D.init n n (fun i j->if i=j then 2.+float i else 3.*(rng.NextDouble()-0.5))
        let y=diagonal [|1.;0.8;0.6;0.4|]
        let selected=OperatorSubset.select "exhaustive" 2 (multiply a) (multiply (transpose b)) (identity n) y (identity n)
        let greedy=OperatorSubset.select "joint-swap" 2 (multiply a) (multiply (transpose b)) (identity n) y (identity n)
        let losses=
            [| for i in 0..3 do
                   for j in i+1..3 do
                       let d=Array2D.init 4 4 (fun r c->if r=c && r<>i && r<>j then y.[r,c] else 0.)
                       yield LowRankNorm.norm(add (multiply a d) (multiply d b)) |]
        let optimum=Array.min losses
        check (abs(selected.OperatorLoss-optimum)<1e-11) "Independent dense exhaustive optimum"
        check (greedy.OperatorLoss<=greedy.SvdOperatorLoss+1e-12 && greedy.OperatorLoss>=optimum-1e-11) "Swap bounds"
        if greedy.OperatorLoss>optimum+1e-10 then localGaps<-localGaps+1
        total<-total+1
    let zero=OperatorSubset.select "exhaustive" 3 id id (identity 2) (create 2 2 0.) (identity 2)
    check (zero.Selected.Length=0 && zero.OperatorLoss=0.) "Zero numerical rank"
    let all=OperatorSubset.select "joint-swap" 9 id id (identity 2) y (identity 2)
    check (all.Selected.Length=2 && all.OperatorLoss<1e-12) "Keep upper bound"
    let o:SylvesterRecycling.Options={MaxBasis=16;Tolerance=1e-8;Shift=1.;GateThreshold=0.05}
    for family in ["smooth-spd";"smooth-nonnormal";"jump-nonnormal";"rhs-change"] do
        let cases=SylvesterSequenceCases.create family 24 11 3
        let old=SylvesterAugmented.solve 0 false cases.[0].Problem o None
        for policy in ["joint-swap";"exhaustive"] do
            let r=SylvesterAugmented.solveWithSelection policy 3 true cases.[1].Problem o (Some(cases.[0].Problem,old.State))
            check (r.Converged && r.Selection.IsSome) "Selector integration"
            check (relativeError r.State.X cases.[1].Reference<1e-6) "Selector reference"
            for s in r.Steps do check (s.Left.ContainmentError<1e-10 && s.Right.ContainmentError<1e-10) "Selection lost cold space"
    printfn "PASS joint subset selection: SPD counterexample, %d dense exhaustive checks (%d local gaps), zero/all and 8 integration solves" total localGaps
