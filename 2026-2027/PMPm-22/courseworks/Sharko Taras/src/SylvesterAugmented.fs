namespace CourseWork2

open System
open System.Diagnostics
open Matrix
open SylvesterRecycling

/// Cold-preserving augmentation pilot. Fixed pole; dense operators; no claim of novelty.
module SylvesterAugmented =
    type Step =
        { Left:ColdAugmentedBasis.Union; Right:ColdAugmentedBasis.Union
          ColdV:T; ColdW:T; State:State; RelativeResidual:float }
    type Result =
        { State:State; Converged:bool; Reason:string; Steps:Step[]; Compression:Compression option; Selection:OperatorSubset.Result option
          Factorizations:int; SolveColumns:int; ProjectedSolves:int; ElapsedMilliseconds:float }

    /// keep=0 is the paired cold control. Benchmarks disable optional full matrix snapshots.
    let solveWithSelection selection keep capture (p:Problem) (o:Options) (previous:(Problem*State) option) =
        if not(List.contains selection ["svd";"joint-swap";"exhaustive"]) then invalidArg "selection" "Unknown selection policy."
        let n,m=rows p.A,rows p.B
        if n=0 || m=0 || cols p.A<>n || cols p.B<>m || rows p.F<>n || rows p.G<>m
           || cols p.F=0 || cols p.F<>cols p.G || ([p.A;p.B;p.F;p.G] |> List.exists(isFinite >> not)) then
            invalidArg "p" "Invalid Sylvester problem."
        if o.MaxBasis<1 || o.MaxBasis>min n m || keep<0 || keep>=o.MaxBasis
           || not(Double.IsFinite o.Tolerance) || o.Tolerance<=0. || not(Double.IsFinite o.Shift) || o.Shift<=0. then
            invalidArg "o" "Invalid budget, retained rank, tolerance or shift."
        previous |> Option.iter(fun (old,s)->
            if rows old.A<>n || cols old.A<>n || rows old.B<>m || cols old.B<>m
               || rows old.F<>n || rows old.G<>m || cols old.F<>cols old.G
               || rows s.V<>n || rows s.W<>m || cols s.V>o.MaxBasis || cols s.W>o.MaxBasis
               || rows s.Y<>cols s.V || cols s.Y<>cols s.W
               || ([old.A;old.B;old.F;old.G;s.V;s.W;s.Y] |> List.exists(isFinite >> not)) then
                invalidArg "previous" "Invalid cached factors."
            for q in [s.V;s.W] do
                if frobeniusNorm(subtract (multiply (transpose q) q) (identity(cols q)))>1e-8 then
                    invalidArg "previous" "Cache must be orthonormal.")
        let timer=Stopwatch.StartNew()
        let c=multiply p.F (transpose p.G)
        let denominator=max 1. (frobeniusNorm c)
        let empty={V=create n 0 0.;W=create m 0 0.;Y=create 0 0 0.;X=create n m 0.;Residual=negate c}
        let mutable state=empty
        let mutable rho=frobeniusNorm c/denominator
        let mutable reason=if rho<=o.Tolerance then "converged" else "basis-limit"
        let mutable doneNow=rho<=o.Tolerance
        let mutable compression=None
        let mutable selectionResult=None
        let mutable factors=None
        let mutable factorCount,solveCount,projectCount=0,0,0
        let steps=ResizeArray<Step>()
        try
            let cacheV,cacheW=
                if keep=0 || previous.IsNone || doneNow then empty.V,empty.W
                else
                    let old,s=previous.Value
                    if cols s.V=0 || cols s.W=0 then empty.V,empty.W
                    elif selection="svd" then
                        let compressed,metadata=compress keep old s
                        compression<-Some metadata
                        compressed.V,compressed.W
                    else
                        let chosen=OperatorSubset.select selection keep (multiply p.A) (multiply (transpose p.B)) s.V s.Y s.W
                        selectionResult<-Some chosen
                        compression<-Some {OriginalLeft=cols s.V;OriginalRight=cols s.W;Retained=chosen.Selected.Length
                                           SingularValues=chosen.SingularValues;DiscardedNorm=chosen.DiscardedNorm;SvdSweeps=chosen.SvdSweeps}
                        chosen.V,chosen.W
            let mutable left=if doneNow then {ColdAugmentedBasis.Basis=empty.V;ColdAugmentedBasis.Frontier=empty.V} else ColdAugmentedBasis.start o.MaxBasis p.F
            let mutable right=if doneNow then {ColdAugmentedBasis.Basis=empty.W;ColdAugmentedBasis.Frontier=empty.W} else ColdAugmentedBasis.start o.MaxBasis p.G
            let inverse lu rhs=
                solveCount<-solveCount+cols rhs
                let vectors=Array.init (cols rhs) (fun j->LinearSolvers.solveWithLu lu (Array.init (rows rhs) (fun i->rhs.[i,j])))
                Array2D.init (rows rhs) (cols rhs) (fun i j->vectors.[j].[i])
            while not doneNow do
                let v=ColdAugmentedBasis.merge o.MaxBasis left cacheV
                let w=ColdAugmentedBasis.merge o.MaxBasis right cacheW
                if cols v.Basis=0 || cols w.Basis=0 then
                    reason<-"basis-exhausted";doneNow<-true
                else
                    let ar=multiply (transpose v.Basis) (multiply p.A v.Basis)
                    let br=multiply (transpose w.Basis) (multiply p.B w.Basis)
                    let cr=multiply (multiply (transpose v.Basis) c) w.Basis
                    projectCount<-projectCount+1
                    let y=(SmallSylvesterSchur.solve ar br cr).Solution
                    let x=multiply (multiply v.Basis y) (transpose w.Basis)
                    let r=SylvesterProjectionSolver.residual p.A p.B c x
                    rho<-frobeniusNorm r/denominator
                    state<-{V=v.Basis;W=w.Basis;Y=y;X=x;Residual=r}
                    if capture then steps.Add {Left=v;Right=w;ColdV=left.Basis;ColdW=right.Basis;State=state;RelativeResidual=rho}
                    if not(Double.IsFinite rho) || not(isFinite x) then reason<-"numerical-failure";doneNow<-true
                    elif rho<=o.Tolerance then reason<-"converged";doneNow<-true
                    // A full UNION is not a stop condition: cold expansion can evict old directions.
                    elif cols left.Basis=o.MaxBasis && cols right.Basis=o.MaxBasis then reason<-"basis-limit";doneNow<-true
                    else
                        if factors.IsNone then
                            let aa=add p.A (scale o.Shift (identity n))
                            let fa=LinearSolvers.luFactorize aa (1e-14*maxAbs aa)
                            factorCount<-factorCount+1
                            let bb=add (transpose p.B) (scale o.Shift (identity m))
                            let fb=LinearSolvers.luFactorize bb (1e-14*maxAbs bb)
                            factorCount<-factorCount+1
                            factors<-Some(fa,fb)
                        let fa,fb=factors.Value
                        let nl=ColdAugmentedBasis.advance o.MaxBasis (inverse fa) left
                        let nr=ColdAugmentedBasis.advance o.MaxBasis (inverse fb) right
                        if cols nl.Basis=cols left.Basis && cols nr.Basis=cols right.Basis then
                            reason<-"basis-exhausted";doneNow<-true
                        left<-nl;right<-nr
        with
        | :? InvalidOperationException -> reason<-"numerical-failure"
        | :? ArgumentException -> reason<-"invalid-or-singular-system"
        timer.Stop()
        {State=state;Converged=reason="converged";Reason=reason;Steps=steps.ToArray();Compression=compression;Selection=selectionResult
         Factorizations=factorCount;SolveColumns=solveCount;ProjectedSolves=projectCount;ElapsedMilliseconds=timer.Elapsed.TotalMilliseconds}

    /// Preserve the R1-D default; alternative selectors are opt-in research modes.
    let solve keep capture p o previous = solveWithSelection "svd" keep capture p o previous
