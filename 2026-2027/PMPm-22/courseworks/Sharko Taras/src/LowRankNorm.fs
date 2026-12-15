namespace CourseWork2

open System
open Matrix

/// Householder-based norms of factored matrices, without Gram matrices or rank truncation.
/// This standard QR identity is not a novelty claim or a relative-accuracy certificate.
module LowRankNorm =
    type Result =
        { Norm:float; CancellationIndicator:float; CancellationWarning:bool
          FactorColumns:int; CoreRows:int; CoreColumns:int }

    let private safeMax (a:T) = if rows a=0 || cols a=0 then 0. else maxAbs a
    let norm (a:T) =
        if not(isFinite a) then invalidArg "a" "Finite entries required."
        let s=safeMax a
        if s=0. then 0. else
            let mutable total=0.
            for i in 0..rows a-1 do
                for j in 0..cols a-1 do total<-total+(a.[i,j]/s)**2.
            s*sqrt total

    // Multiply positive scales without overflowing an intermediate product unnecessarily.
    let private scaledProduct values =
        if Array.exists ((=) 0.) values then 0.
        else
            let mutable exponent=0
            let mutable mantissa=1.
            for x in values do
                let e=Math.ILogB x
                exponent<-exponent+e
                mantissa<-mantissa*Math.ScaleB(x,-e)
            Math.ScaleB(mantissa,exponent)

    // Economy R, including wide/rank-deficient input. No numerical-rank threshold is used.
    let private qrR (a:T) =
        let r=copy a
        let d=min (rows a) (cols a)
        for j in 0..d-1 do
            let tail=Array2D.init (rows a-j) 1 (fun i _->r.[i+j,j])
            let length=norm tail
            if length>0. then
                let alpha=if r.[j,j]>=0. then -length else length
                let u=Array.init (rows a-j) (fun i->r.[i+j,j]/length)
                u.[0]<-u.[0]-alpha/length
                let un=sqrt(Array.sumBy(fun x->x*x) u)
                for i in 0..u.Length-1 do u.[i]<-u.[i]/un
                for k in j+1..cols a-1 do
                    let mutable h=0.
                    for i in 0..u.Length-1 do h<-h+u.[i]*r.[i+j,k]
                    for i in 0..u.Length-1 do r.[i+j,k]<-r.[i+j,k]-2.*u.[i]*h
                r.[j,j]<-alpha
                for i in j+1..rows a-1 do r.[i,j]<-0.
        Array2D.init d (cols a) (fun i j->r.[i,j])

    /// ||L R^T||_F = ||R_L R_R^T||_F, with separately scaled factors.
    let product (left:T) (right:T) =
        if rows left=0 || rows right=0 || cols left<>cols right || not(isFinite left && isFinite right) then
            invalidArg "left" "Finite factors with positive row counts and equal column counts required."
        let k=cols left
        let ls,rs=safeMax left,safeMax right
        if ls=0. || rs=0. then
            {Norm=0.;CancellationIndicator=0.;CancellationWarning=false;FactorColumns=k;CoreRows=min (rows left) k;CoreColumns=min (rows right) k}
        else
            let l=Array2D.map(fun x->x/ls) left
            let r=Array2D.map(fun x->x/rs) right
            let rl,rr=qrR l,qrR r
            let core=multiply rl (transpose rr)
            let small=norm core
            let indicator=small/(norm l*norm r)
            let result=scaledProduct [|small;ls;rs|]
            if not(Double.IsFinite result) then invalidOp "Factored norm exceeds floating-point range."
            {Norm=result;CancellationIndicator=indicator;CancellationWarning=indicator<1e-12
             FactorColumns=k;CoreRows=rows core;CoreColumns=cols core}

    let private join (a:T) (b:T) =
        if rows a<>rows b then invalidArg "b" "Row mismatch."
        Array2D.init (rows a) (cols a+cols b) (fun i j->if j<cols a then a.[i,j] else b.[i,j-cols a])

    /// E=V D W^T; returns ||A E+E B|| via supplied operator actions, never forming E.
    let operatorImage (applyA:T->T) (applyBt:T->T) (v:T) (d:T) (w:T) =
        if rows v=0 || rows w=0 || cols v<>rows d || cols w<>cols d || not(isFinite v && isFinite d && isFinite w) then
            invalidArg "d" "Incompatible finite low-rank factors."
        let av=applyA v
        let btw=applyBt w
        if rows av<>rows v || cols av<>cols v || rows btw<>rows w || cols btw<>cols w then
            invalidArg "applyA" "Operator actions must preserve factor dimensions."
        let dt=transpose d
        product (join av v) (join (multiply w dt) (multiply btw dt))

    /// AX+XB-FG^T for X=V D W^T. The transpose-B action is essential for nonsymmetric B.
    let residual (applyA:T->T) (applyBt:T->T) (v:T) (d:T) (w:T) (f:T) (g:T) =
        if rows v=0 || rows w=0 || cols v<>rows d || cols w<>cols d || rows f<>rows v || rows g<>rows w
           || cols f<>cols g || ([v;d;w;f;g] |> List.exists(isFinite >> not)) then
            invalidArg "d" "Incompatible finite residual factors."
        let av=applyA v
        let btw=applyBt w
        if rows av<>rows v || cols av<>cols v || rows btw<>rows w || cols btw<>cols w then
            invalidArg "applyA" "Operator actions must preserve factor dimensions."
        let dt=transpose d
        product (join (join av v) (negate f)) (join (join (multiply w dt) (multiply btw dt)) g)
