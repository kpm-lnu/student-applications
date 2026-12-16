namespace CourseWork2

open System
open System.Collections.Generic
open Matrix

/// Joint operator loss on subsets of the existing small-core SVD atoms.
/// Not optimization over all rank-k matrices; swap search is only a local heuristic.
module OperatorSubset =
    type Result =
        { V:T; W:T; Y:T; Selected:int[]; SingularValues:float[]; SvdSweeps:int
          OperatorLoss:float; SvdOperatorLoss:float; DiscardedNorm:float
          Evaluations:int; SwapSteps:int; Reason:string; CancellationWarning:bool }

    let select methodName keep (applyA:T->T) (applyBt:T->T) (v:T) (y:T) (w:T) =
        if not(List.contains methodName ["svd";"joint-swap";"exhaustive"]) then invalidArg "methodName" "Unknown subset policy."
        if keep<0 || rows v=0 || rows w=0 || rows y=0 || cols y=0 || cols v<>rows y || cols w<>cols y
           || ([v;y;w] |> List.exists(isFinite >> not)) then invalidArg "y" "Invalid finite core/bases or retained rank."
        for q in [v;w] do
            if LowRankNorm.norm(subtract (multiply (transpose q) q) (identity(cols q)))>1e-8 then
                invalidArg "v" "SVD subset comparison requires orthonormal bases."
        let svd=SmallSvd.decompose y
        let rank=svd.Values.Length
        let k=min keep rank
        if rank>16 then invalidArg "y" "Diagnostic subset selector supports numerical rank <=16."
        let av,btw=applyA v,applyBt w
        if rows av<>rows v || cols av<>cols v || rows btw<>rows w || cols btw<>cols w || not(isFinite av && isFinite btw) then
            invalidArg "applyA" "Operator actions must preserve dimensions and be finite."
        let core (selected:int[]) =
            Array2D.init (rows y) (cols y) (fun i j->selected |> Array.sumBy(fun t->svd.Left.[i,t]*svd.Values.[t]*svd.Right.[j,t]))
        let cache=Dictionary<string,LowRankNorm.Result>()
        let score (selected:int[]) =
            let key=String.Join(",",selected)
            match cache.TryGetValue key with
            | true,value -> value
            | _ ->
                if cache.Count>=4096 then invalidOp "Subset evaluation budget exceeded."
                // Include the numerically omitted SVD tail by subtracting from original Y.
                let d=subtract y (core selected)
                let value=LowRankNorm.operatorImage (fun _->av) (fun _->btw) v d w
                cache.Add(key,value)
                value
        let initial=[|0..k-1|]
        let baseline=score initial
        let mutable selected=initial
        let mutable best=baseline
        let mutable swaps=0
        let mutable reason="svd"
        if methodName="exhaustive" then
            let mutable combinations=1L
            for i in 1..k do combinations<-combinations*int64(rank-k+i)/int64 i
            if combinations>4096L then invalidArg "keep" "Exhaustive comparison exceeds 4096 subsets."
            let rec enumerate start remaining prefix =
                if remaining=0 then
                    let candidate=List.rev prefix |> List.toArray
                    let cost=score candidate
                    if cost.Norm<best.Norm then selected<-candidate;best<-cost
                else
                    for i in start..rank-remaining do enumerate (i+1) (remaining-1) (i::prefix)
            enumerate 0 k []
            reason<-"exhaustive-subsets"
        elif methodName="joint-swap" then
            let mutable searching=true
            while searching && swaps<16 do
                let mutable winner=selected
                let mutable winnerCost=best
                for old in selected do
                    for added in 0..rank-1 do
                        if not(Array.contains added selected) then
                            let candidate=selected |> Array.map(fun i->if i=old then added else i) |> Array.sort
                            let cost=score candidate
                            if cost.Norm<winnerCost.Norm then winner<-candidate;winnerCost<-cost
                if winnerCost.Norm<best.Norm*(1.-1e-12) then
                    selected<-winner;best<-winnerCost;swaps<-swaps+1
                else searching<-false
            reason<-if searching then "swap-limit" else "one-swap-stationary"
        let take (a:T)=Array2D.init (rows a) k (fun i j->a.[i,selected.[j]])
        {V=multiply v (take svd.Left);W=multiply w (take svd.Right)
         Y=diagonal(selected |> Array.map(fun i->svd.Values.[i]));Selected=selected;SingularValues=svd.Values;SvdSweeps=svd.Sweeps
         OperatorLoss=best.Norm;SvdOperatorLoss=baseline.Norm;DiscardedNorm=LowRankNorm.norm(subtract y (core selected))
         Evaluations=cache.Count;SwapSteps=swaps;Reason=reason;CancellationWarning=best.CancellationWarning}
