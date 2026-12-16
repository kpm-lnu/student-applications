namespace CourseWork2

open Matrix
open SylvesterRecycling

/// Deterministic sequence fixtures, with independent triangular-coordinate reference.
module SylvesterSequenceCases =
    type Case = { Index: int; Parameter: float; Problem: Problem; Reference: T }
    let private rotation n angle offset =
        let q = identity n
        let rotate i j theta =
            let c,s = cos theta,sin theta
            for k in 0..n-1 do
                let u,v = q.[i,k],q.[j,k]
                q.[i,k] <- c*u-s*v
                q.[j,k] <- s*u+c*v
        for i in 0..2..n-2 do rotate i (i+1) (angle*(1.+0.2*sin(float i+offset)))
        for i in 0..n/2-1 do rotate i (i+n/2) (0.7*angle)
        q

    let create family n seed count =
        if n<2 || n>128 || n%2<>0 || count<1 || count>50 then invalidArg "n" "Use even 2<=n<=128 and 1<=count<=50."
        if not(List.contains family ["smooth-spd";"smooth-nonnormal";"jump-nonnormal";"rhs-change"]) then invalidArg "family" "Unknown sequence."
        let phase = float seed*0.037
        let gamma = if family="smooth-spd" || family="rhs-change" then 0. else 1.2
        Array.init count (fun index ->
            let theta = float index
            let jump = if family="jump-nonnormal" && index>=count/2 then 1.1 else 0.
            let qa = rotation n (0.008*theta+jump) phase
            let qb = rotation n (-0.011*theta-0.7*jump) (phase+0.4)
            let aa = Array.init n (fun i -> 1.+3.*float i/float(n-1)+0.1*sin(float i+phase)+0.003*theta)
            let bb = Array.init n (fun i -> 2.+4.*float i/float(n-1)+0.1*cos(float i+phase)-0.002*theta)
            let a0 = Array2D.init n n (fun i j -> if i=j then aa.[i] elif j=i+1 then gamma else 0.)
            let b0 = Array2D.init n n (fun i j -> if i=j then bb.[i] elif j=i+1 then 0.8*gamma else 0.)
            let rate = if family="rhs-change" then 0.3 else 0.002
            let f = Array2D.init n 1 (fun i _ -> (1.+0.4*sin(0.7*float(i+1)+phase+rate*theta))/sqrt(float n))
            let g = Array2D.init n 1 (fun i _ -> (1.+0.3*cos(0.9*float(i+1)-phase-1.3*rate*theta))/sqrt(float n))
            let c0 = multiply (multiply (transpose qa) (multiply f (transpose g))) qb
            let reference0 = create n n 0.
            for i in n-1 .. -1 .. 0 do
                for j in 0..n-1 do
                    let below = if i+1<n then gamma*reference0.[i+1,j] else 0.
                    let previous = if j>0 then 0.8*gamma*reference0.[i,j-1] else 0.
                    reference0.[i,j] <- (c0.[i,j]-below-previous)/(aa.[i]+bb.[j])
            { Index=index; Parameter=theta
              Problem={ A=multiply (multiply qa a0) (transpose qa); B=multiply (multiply qb b0) (transpose qb); F=f; G=g }
              Reference=multiply (multiply qa reference0) (transpose qb) })
