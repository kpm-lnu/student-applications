namespace CourseWork2

open System
open Matrix

/// One-sided Jacobi thin SVD for small real matrices; no squared-condition Gram eigensolve.
module SmallSvd =
    type Result = { Left:T; Right:T; Values:float[]; Sweeps:int; RelativeReconstructionError:float }
    let private normScaled (a:T) =
        let size=maxAbs a
        if size=0. then 0. else
            let mutable sum=0.
            for i in 0..rows a-1 do
                for j in 0..cols a-1 do sum<-sum+(a.[i,j]/size)**2.
            size*sqrt sum
    let decompose (input:T) =
        if rows input=0 || cols input=0 || max (rows input) (cols input)>128 || not(isFinite input) then invalidArg "input" "Finite nonempty matrix of order <=128 required."
        let flipped=rows input<cols input
        let source=if flipped then transpose input else copy input
        let n,m=rows source,cols source
        let size=maxAbs source
        let b=if size=0. then copy source else Array2D.map(fun x->x/size) source
        let v=identity m
        let mutable sweeps=0
        let mutable changed=true
        while changed && sweeps<80 do
            changed<-false
            for p in 0..m-2 do
                for q in p+1..m-1 do
                    let mutable alpha,beta,gamma=0.,0.,0.
                    for i in 0..n-1 do
                        alpha<-alpha+b.[i,p]*b.[i,p]
                        beta<-beta+b.[i,q]*b.[i,q]
                        gamma<-gamma+b.[i,p]*b.[i,q]
                    let threshold=2e-14*sqrt alpha*sqrt beta
                    if abs gamma>threshold && alpha>1e-28 && beta>1e-28 then
                        changed<-true
                        let zeta=(beta-alpha)/(2.*gamma)
                        let t=(if zeta>=0. then 1. else -1.)/(abs zeta+sqrt(1.+zeta*zeta))
                        let c=1./sqrt(1.+t*t)
                        let s=c*t
                        for i in 0..n-1 do
                            let x,y=b.[i,p],b.[i,q]
                            b.[i,p]<-c*x-s*y
                            b.[i,q]<-s*x+c*y
                        for i in 0..m-1 do
                            let x,y=v.[i,p],v.[i,q]
                            v.[i,p]<-c*x-s*y
                            v.[i,q]<-s*x+c*y
            sweeps<-sweeps+1
        if changed then invalidOp "Jacobi SVD sweep limit."
        let norms=Array.init m (fun j->sqrt([|0..n-1|] |> Array.sumBy(fun i->b.[i,j]*b.[i,j])))
        let largest=Array.max norms
        let selected=[|0..m-1|] |> Array.filter(fun j->norms.[j]>max 1e-14 (1e-13*largest)) |> Array.sortByDescending(fun j->norms.[j])
        let u=Array2D.init n selected.Length (fun i j->b.[i,selected.[j]]/norms.[selected.[j]])
        let w=Array2D.init m selected.Length (fun i j->v.[i,selected.[j]])
        let values=selected |> Array.map(fun j->norms.[j]*size)
        let left,right=if flipped then w,u else u,w
        let rebuilt=multiply (multiply left (diagonal values)) (transpose right)
        let error=if size=0. then 0. else normScaled(subtract (Array2D.map(fun x->x/size) input) (Array2D.map(fun x->x/size) rebuilt))/normScaled(Array2D.map(fun x->x/size) input)
        let orth q=frobeniusNorm(subtract (multiply (transpose q) q) (identity(cols q)))
        if not(Double.IsFinite error) || error>1e-10 || orth left>1e-10 || orth right>1e-10 then invalidOp "SVD failed reconstruction/orthogonality verification."
        {Left=left;Right=right;Values=values;Sweeps=sweeps;RelativeReconstructionError=error}
