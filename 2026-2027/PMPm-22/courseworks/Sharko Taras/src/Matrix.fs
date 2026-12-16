namespace CourseWork2

open System

module Matrix =
    type T = float[,]

    let rows (a: T) = Array2D.length1 a
    let cols (a: T) = Array2D.length2 a

    let copy (a: T) =
        Array2D.init (rows a) (cols a) (fun i j -> a.[i, j])

    let create rowCount colCount value = Array2D.create rowCount colCount value

    let identity n =
        Array2D.init n n (fun i j -> if i = j then 1.0 else 0.0)

    let diagonal (values: float[]) =
        Array2D.init values.Length values.Length (fun i j -> if i = j then values.[i] else 0.0)

    let map f (a: T) = Array2D.init (rows a) (cols a) (fun i j -> f a.[i, j])

    let map2 f (a: T) (b: T) =
        if rows a <> rows b || cols a <> cols b then invalidArg "b" "Matrix dimensions do not match."
        Array2D.init (rows a) (cols a) (fun i j -> f a.[i, j] b.[i, j])

    let add = map2 (+)
    let subtract = map2 (-)
    let scale alpha = map (fun value -> alpha * value)
    let negate = scale -1.0

    let multiply (a: T) (b: T) =
        if cols a <> rows b then invalidArg "b" "Incompatible matrix dimensions."
        Array2D.init (rows a) (cols b) (fun i j ->
            let mutable sum = 0.0
            for k in 0 .. cols a - 1 do
                sum <- sum + a.[i, k] * b.[k, j]
            sum)

    let transpose (a: T) = Array2D.init (cols a) (rows a) (fun i j -> a.[j, i])

    let frobeniusNorm (a: T) =
        let mutable sum = 0.0
        for i in 0 .. rows a - 1 do
            for j in 0 .. cols a - 1 do
                sum <- sum + a.[i, j] * a.[i, j]
        sqrt sum

    let frobeniusInner (a: T) (b: T) =
        if rows a <> rows b || cols a <> cols b then invalidArg "b" "Frobenius inner product requires equal matrix dimensions."
        let mutable sum = 0.0
        for i in 0 .. rows a - 1 do
            for j in 0 .. cols a - 1 do
                sum <- sum + a.[i, j] * b.[i, j]
        sum

    let vectorNorm (v: float[]) =
        v |> Array.sumBy (fun value -> value * value) |> sqrt

    let maxAbs (a: T) =
        seq {
            for i in 0 .. rows a - 1 do
                for j in 0 .. cols a - 1 do
                    yield abs a.[i, j]
        }
        |> Seq.max

    let isFinite (a: T) =
        seq {
            for i in 0 .. rows a - 1 do
                for j in 0 .. cols a - 1 do
                    yield Double.IsFinite a.[i, j]
        }
        |> Seq.forall id

    // Column-major ordering: vec(A X) = (I ⊗ A) vec(X).
    let vectorize (a: T) =
        Array.init (rows a * cols a) (fun index -> a.[index % rows a, index / rows a])

    let unvectorize rowCount colCount (values: float[]) =
        if values.Length <> rowCount * colCount then invalidArg "values" "Vector length does not match matrix dimensions."
        Array2D.init rowCount colCount (fun i j -> values.[j * rowCount + i])

    let kronecker (a: T) (b: T) =
        Array2D.init (rows a * rows b) (cols a * cols b) (fun i j ->
            a.[i / rows b, j / cols b] * b.[i % rows b, j % cols b])

    let relativeError (approximation: T) (exact: T) =
        let denominator = max (frobeniusNorm exact) Double.Epsilon
        frobeniusNorm (subtract approximation exact) / denominator
