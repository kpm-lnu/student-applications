module LowRankNormTests

open System
open CourseWork2
open CourseWork2.Matrix

let private check ok message=if not ok then failwith message
let private close actual expected scale message=check (abs(actual-expected)<=2e-12*max scale 1e-300) message

let run () =
    let rng=Random 2401
    let random n m=Array2D.init n m (fun _ _->rng.NextDouble()-0.5)
    let mutable cases=0
    for n,m,k in [1,1,1;2,3,5;8,11,3;13,7,5;20,20,8;5,2,0] do
        let l,r=random n k,random m k
        let dense=LowRankNorm.norm(multiply l (transpose r))
        for ls,rs in [1.,1.;1e150,1e-150;1e-150,1e150;1e100,1e100;1e-100,1e-100] do
            let result=LowRankNorm.product (scale ls l) (scale rs r)
            let expected=(dense*ls)*rs
            close result.Norm expected expected "Scaled/rectangular QR norm"
            check (result.CoreRows<=k && result.CoreColumns<=k) "Core unexpectedly has ambient dimensions"
            cases<-cases+1
    // Rank deficiency, exact cancellation, and small nonzero cancellation without a rank cutoff.
    let u=array2D [[1.;1.];[0.;0.]]
    for delta in [0.;1e-8;1e-12;1e-14] do
        let r=array2D [[1.;-1.+delta];[0.;0.]]
        let exact=abs(1.+r.[0,1])
        let result=LowRankNorm.product u r
        close result.Norm exact 1. "Cancellation absolute error"
        if delta>0. then check (abs(result.Norm-exact)<1e-15) "Lost small direction in QR"
        if delta<=1e-12 then check result.CancellationWarning "Cancellation warning missing"
    let r=array2D [[1.;-1.+1e-10];[0.;0.]]
    let gram=frobeniusInner (multiply (transpose u) u) (multiply (transpose r) r)
    check (gram=0.) "Expected Gram cancellation counterexample"
    check ((LowRankNorm.product u r).Norm>9e-11) "QR also falsely returned zero"
    // General nonsymmetric, rectangular factors (orthonormality is not required).
    for n,m,rv,rw in [5,7,2,3;9,6,4,2;3,4,5,6] do
        let a,b,v,w,d=random n n,random m m,random n rv,random m rw,random rv rw
        let e=multiply (multiply v d) (transpose w)
        let expected=LowRankNorm.norm(add (multiply a e) (multiply e b))
        let actual=LowRankNorm.operatorImage (multiply a) (multiply (transpose b)) v d w
        close actual.Norm expected expected "Operator image/transposed B"
        let f,g=random n 2,random m 2
        let residual=LowRankNorm.residual (multiply a) (multiply (transpose b)) v d w f g
        let explicit=LowRankNorm.norm(subtract (add (multiply a e) (multiply e b)) (multiply f (transpose g)))
        close residual.Norm explicit explicit "Full residual factors"
    // The trace formula is valid for orthonormal V/W, but can lose positivity numerically.
    let a=identity 2
    let b=scale (-1.+1e-8) (identity 2)
    let d=diagonal [|1.;0.5|]
    let direct=LowRankNorm.norm(add (multiply a d) (multiply d b))
    let factored=LowRankNorm.operatorImage (multiply a) (multiply (transpose b)) (identity 2) d (identity 2)
    close factored.Norm direct 1. "Near singular Sylvester cancellation"
    let coupledA=array2D [[1.;10.];[0.;2.]]
    let coupledB=add (negate coupledA) (scale 0.001 (identity 2))
    let coupled d=LowRankNorm.operatorImage (multiply coupledA) (multiply (transpose coupledB)) (identity 2) d (identity 2)
    let individual=coupled(diagonal [|1.;0.|])
    let joint=coupled(identity 2)
    check (individual.Norm>10. && joint.Norm<0.002) "Operator direction contributions are not additive"
    // A large ambient problem accessed only through actions; no n-by-n operators.
    let n,m=5000,6000
    let v,w=Array2D.init n 1 (fun _ _->1./sqrt(float n)),Array2D.init m 1 (fun _ _->1./sqrt(float m))
    let large=LowRankNorm.operatorImage (scale 2.) (scale 3.) v (array2D [[4.]]) w
    close large.Norm 20. 20. "Operator actions without dense matrices"
    check (large.CoreRows=2 && large.CoreColumns=2) "Large probe core size"
    let mutable rejected=false
    try LowRankNorm.product (array2D [[nan]]) (identity 1) |> ignore with :? ArgumentException -> rejected<-true
    check rejected "Nonfinite factors accepted"
    printfn "PASS factored QR norms: %d scaled shapes, cancellation, nonsymmetric/rectangular residuals, 5000x6000 action-only probe" cases
