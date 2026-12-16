namespace CourseWork2

open System
open System.Numerics
open Matrix

/// Managed small-matrix research implementation, not a replacement for LAPACK.
/// Complex unitary Schur + triangular substitution avoids an (mn)-square Kronecker matrix.
module SmallSylvesterSchur =
    type Decomposition = { Triangular: Complex[,]; Unitary: Complex[,]; Iterations: int; RelativeResidual: float; Orthogonality: float }
    type Result = { Solution: T; Left: Decomposition; Right: Decomposition; BackwardResidual: float; ImaginaryRatio: float }
    let private eye n = Array2D.init n n (fun i j -> if i=j then Complex.One else Complex.Zero)
    let private adjoint (a:Complex[,]) = Array2D.init (a.GetLength 1) (a.GetLength 0) (fun i j -> Complex.Conjugate a.[j,i])
    let private product (a:Complex[,]) (b:Complex[,]) =
        Array2D.init (a.GetLength 0) (b.GetLength 1) (fun i j ->
            let mutable v=Complex.Zero
            for k in 0..a.GetLength(1)-1 do v<-v+a.[i,k]*b.[k,j]
            v)
    let private norm (a:Complex[,]) =
        // Scaled sum of squares, including tiny/large inputs.
        let mutable largest=0.
        for x in a |> Seq.cast<Complex> do largest<-max largest x.Magnitude
        if largest=0. then 0. else
            let mutable sum=0.
            for x in a |> Seq.cast<Complex> do sum<-sum+(x.Magnitude/largest)**2.
            largest*sqrt sum
    let private difference (a:Complex[,]) (b:Complex[,]) = Array2D.init (a.GetLength 0) (a.GetLength 1) (fun i j->a.[i,j]-b.[i,j])
    let private asComplex (a:T) = Array2D.init (rows a) (cols a) (fun i j->Complex(a.[i,j],0.))

    /// Unit Householder vector, with cancellation-avoiding phase.
    let private reflector (x:Complex[]) =
        let mx=x |> Array.map(fun z->z.Magnitude) |> Array.max
        if mx=0. then Array.zeroCreate x.Length else
            let v=x |> Array.map(fun z->z/mx)
            let length=sqrt(v |> Array.sumBy(fun z->z.Magnitude*z.Magnitude))
            let phase=if v.[0].Magnitude=0. then Complex.One else v.[0]/v.[0].Magnitude
            v.[0]<-v.[0]+phase*length
            let vn=sqrt(v |> Array.sumBy(fun z->z.Magnitude*z.Magnitude))
            Array.map(fun z->z/vn) v

    /// T <- H T H, U <- U H. O(n * length(v)); no dense Q is formed.
    let private similarity (t:Complex[,]) (u:Complex[,]) start (v:Complex[]) =
        let n=t.GetLength 0
        for j in 0..n-1 do
            let mutable h=Complex.Zero
            for i in 0..v.Length-1 do h<-h+Complex.Conjugate(v.[i])*t.[start+i,j]
            for i in 0..v.Length-1 do t.[start+i,j]<-t.[start+i,j]-2.*v.[i]*h
        for i in 0..n-1 do
            let mutable h,g=Complex.Zero,Complex.Zero
            for j in 0..v.Length-1 do
                h<-h+t.[i,start+j]*v.[j]
                g<-g+u.[i,start+j]*v.[j]
            for j in 0..v.Length-1 do
                t.[i,start+j]<-t.[i,start+j]-2.*h*Complex.Conjugate(v.[j])
                u.[i,start+j]<-u.[i,start+j]-2.*g*Complex.Conjugate(v.[j])

    let decompose (a:T) =
        let n=rows a
        if n=0 || n<>cols a || n>128 || not(isFinite a) then invalidArg "a" "Finite square matrix of order 1..128 required."
        let size=maxAbs a
        let divisor=if size=0. then 1. else size
        let original=Array2D.init n n (fun i j->Complex(a.[i,j]/divisor,0.))
        let t=Array2D.copy original
        let u=eye n
        // One O(n^3) Hessenberg reduction; subsequent implicit single-shift steps are O(n^2).
        for k in 0..n-3 do
            let v=reflector(Array.init (n-k-1) (fun i->t.[k+1+i,k]))
            similarity t u (k+1) v
            for i in k+2..n-1 do t.[i,k]<-Complex.Zero
        let mutable active=n
        let mutable iterations=0
        let tolerance=2e-14
        while active>1 && iterations<2000*n do
            let k=active-1
            let tail=sqrt([|0..k-1|] |> Array.sumBy(fun j->t.[k,j].Magnitude**2.))
            if tail<=tolerance then
                for j in 0..k-1 do t.[k,j]<-Complex.Zero
                active<-active-1
            else
                let aa,bb,cc,dd=t.[k-1,k-1],t.[k-1,k],t.[k,k-1],t.[k,k]
                let mid=(aa+dd)/2.
                let disc=Complex.Sqrt(((aa-dd)/2.)*((aa-dd)/2.)+bb*cc)
                let s1,s2=mid+disc,mid-disc
                // Periodic exceptional shift breaks exact cycles (e.g. cyclic permutation blocks).
                let shift=
                    if iterations>0 && iterations%20=0 then dd+Complex(0.125*tail,0.125*tail)
                    elif (s1-dd).Magnitude<(s2-dd).Magnitude then s1 else s2
                // Chase the single-shift bulge with two-entry reflectors.
                for p in 0..active-2 do
                    let x=if p=0 then [|t.[0,0]-shift;t.[1,0]|] else [|t.[p,p-1];t.[p+1,p-1]|]
                    similarity t u p (reflector x)
                    if p>0 then t.[p+1,p-1]<-Complex.Zero
                iterations<-iterations+1
        if active>1 then invalidOp "Complex Schur iteration limit; no decomposition returned."
        let residual=norm(difference (product original u) (product u t))/max (norm original) Double.Epsilon
        let orthogonality=norm(difference (product (adjoint u) u) (eye n))
        if not(Double.IsFinite residual) || residual>1e-10 || orthogonality>1e-10 then invalidOp "Schur decomposition failed a posteriori verification."
        {Triangular=Array2D.map(fun z->z*divisor) t;Unitary=u;Iterations=iterations;RelativeResidual=residual;Orthogonality=orthogonality}

    let solve (a:T) (b:T) (c:T) =
        let n,m=rows a,rows b
        if n=0 || m=0 || n<>cols a || m<>cols b || rows c<>n || cols c<>m || not(isFinite c) then invalidArg "c" "Incompatible finite Sylvester inputs."
        let left,right=decompose a,decompose b
        // Common coefficient scaling keeps sums and triangular substitution away from overflow.
        let scaleAB=max (maxAbs a) (maxAbs b)
        if scaleAB=0. then invalidArg "a" "Zero Sylvester operator is not uniquely solvable."
        let ta=Array2D.map(fun z->z/scaleAB) left.Triangular
        let tb=Array2D.map(fun z->z/scaleAB) right.Triangular
        let rhs=product (adjoint left.Unitary) (product (asComplex c) right.Unitary)
        let y=Array2D.create n m Complex.Zero
        for i in n-1 .. -1 .. 0 do
            for j in 0..m-1 do
                let mutable value=rhs.[i,j]/scaleAB
                for k in i+1..n-1 do value<-value-ta.[i,k]*y.[k,j]
                for k in 0..j-1 do value<-value-y.[i,k]*tb.[k,j]
                let denominator=ta.[i,i]+tb.[j,j]
                if denominator.Magnitude<=1e-13 then invalidArg "a" "Sylvester eigenvalue sum too small for this research solver."
                y.[i,j]<-value/denominator
        let xc=product left.Unitary (product y (adjoint right.Unitary))
        let x=Array2D.init n m (fun i j->xc.[i,j].Real)
        let xn=norm xc
        let imaginary=norm(Array2D.map(fun (z:Complex)->Complex(z.Imaginary,0.)) xc)/max xn Double.Epsilon
        // Validate the original real equation after dividing all data by a common magnitude.
        let common=max scaleAB (maxAbs c)
        let scaledA=Array2D.map(fun v->v/common) a
        let scaledB=Array2D.map(fun v->v/common) b
        let scaledC=Array2D.map(fun v->v/common) c
        let residual=subtract (add (multiply scaledA x) (multiply x scaledB)) scaledC
        let denominator=(frobeniusNorm scaledA+frobeniusNorm scaledB)*frobeniusNorm x+frobeniusNorm scaledC
        let backward=if denominator=0. then 0. else frobeniusNorm residual/denominator
        if not(isFinite x) || not(Double.IsFinite backward) || backward>1e-10 || not(Double.IsFinite imaginary) || imaginary>1e-9 then
            invalidOp "Sylvester solution failed real-equation verification."
        {Solution=x;Left=left;Right=right;BackwardResidual=backward;ImaginaryRatio=imaginary}
