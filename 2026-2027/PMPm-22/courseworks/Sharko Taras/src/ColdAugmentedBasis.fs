namespace CourseWork2

open System
open Matrix

/// Independent fixed-pole Krylov chain plus a cold-first projection basis.
/// The cache never participates in the recurrence. This is an engineering invariant, not novelty.
module ColdAugmentedBasis =
    type Chain = { Basis:T; Frontier:T }
    type Union =
        { Basis:T; ColdDimension:int; CacheAdded:int; CacheNotAdded:int
          ContainmentError:float; OrthogonalityError:float }

    let private validateMatrix name (a:T) =
        if rows a=0 || not(isFinite a) then invalidArg name "Expected finite matrix with positive row count."

    let private orthogonality q =
        frobeniusNorm(subtract (multiply (transpose q) q) (identity(cols q)))

    let private extend cap (basis:T) (candidates:T) =
        let vectors=ResizeArray<float[]>(Array.init (cols basis) (fun j->Array.init (rows basis) (fun i->basis.[i,j])))
        let added=ResizeArray<float[]>()
        for j in 0..cols candidates-1 do
            if vectors.Count<cap then
                let u=Array.init (rows candidates) (fun i->candidates.[i,j])
                let original=vectorNorm u
                for _ in 1..2 do
                    for q in vectors do
                        let h=Array.map2 (*) q u |> Array.sum
                        for i in 0..u.Length-1 do u.[i]<-u.[i]-h*q.[i]
                let length=vectorNorm u
                if not(Double.IsFinite length) then invalidOp "Nonfinite orthogonalization."
                if length>1e-12*original then
                    let q=Array.map (fun x->x/length) u
                    vectors.Add q
                    added.Add q
        let matrix (vs:ResizeArray<float[]>)=Array2D.init (rows basis) vs.Count (fun i j->vs.[j].[i])
        {Basis=matrix vectors;Frontier=matrix added}

    let private validateCap cap n =
        if cap<1 || cap>n then invalidArg "cap" "Basis cap must be within ambient dimension."

    let start cap rhs =
        validateMatrix "rhs" rhs
        validateCap cap (rows rhs)
        // Do not silently truncate an independent initial block.
        let full=extend (rows rhs) (create (rows rhs) 0 0.) rhs
        if cols full.Basis>cap then invalidArg "cap" "Initial RHS rank exceeds basis budget."
        full

    let advance cap (apply:T->T) (chain:Chain) =
        validateMatrix "chain" chain.Basis
        validateCap cap (rows chain.Basis)
        if cols chain.Basis>cap || rows chain.Frontier<>rows chain.Basis || not(isFinite chain.Frontier)
           || orthogonality chain.Basis>1e-8 then invalidArg "chain" "Invalid independent chain."
        if cols chain.Basis=cap || cols chain.Frontier=0 then
            {chain with Frontier=create (rows chain.Basis) 0 0.}
        else
            let candidates=apply chain.Frontier
            if rows candidates<>rows chain.Basis || cols candidates<>cols chain.Frontier || not(isFinite candidates) then
                invalidArg "apply" "Operator must preserve block dimensions and return finite entries."
            extend cap chain.Basis candidates

    /// Preserve every accepted cold direction first; omit cache columns if dependent or over budget.
    /// CacheNotAdded deliberately combines dependence and capacity, not a count of lost dimensions.
    let merge cap (chain:Chain) (cache:T) =
        validateMatrix "chain" chain.Basis
        validateMatrix "cache" cache
        validateCap cap (rows chain.Basis)
        if rows cache<>rows chain.Basis || cols chain.Basis>cap || orthogonality chain.Basis>1e-8 then
            invalidArg "chain" "Invalid dimensions, budget or cold orthogonality."
        let result=extend cap chain.Basis cache
        let q=result.Basis
        let missing=subtract chain.Basis (multiply q (multiply (transpose q) chain.Basis))
        let containment=frobeniusNorm missing
        let ortho=orthogonality q
        if not(Double.IsFinite containment && Double.IsFinite ortho) || containment>1e-8 || ortho>1e-8 then
            invalidOp "Cold-space containment or orthogonality check failed."
        {Basis=q;ColdDimension=cols chain.Basis;CacheAdded=cols result.Frontier
         CacheNotAdded=cols cache-cols result.Frontier;ContainmentError=containment;OrthogonalityError=ortho}
