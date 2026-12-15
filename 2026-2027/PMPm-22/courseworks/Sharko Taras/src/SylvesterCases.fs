namespace CourseWork2

open System
open Matrix

/// Deterministic control families with references independent of Krylov and Kronecker LU.
module SylvesterCases =
    type Case =
        { Id: string; Title: string; Description: string
          ParameterName: string; ParameterValue: float
          A: T; B: T; F: T; G: T; Reference: T
          ReferenceMethod: string; ReferenceDescription: string; ReferenceTex: string
          EigenvaluesA: float[]; EigenvaluesB: float[]; Symmetric: bool }

    let private factors n rank =
        let f = Array2D.init n rank (fun i j ->
            (if j = 0 then 1.0 + 0.3 * sin (float (i+1)) else cos (0.7 * float (i+1))) / sqrt (float n))
        let g = Array2D.init n rank (fun i j ->
            (if j = 0 then 1.0 + 0.2 * cos (float (i+1)) else sin (1.1 * float (i+1))) / sqrt (float n))
        f, g

    let nonnormality a =
        let norm = frobeniusNorm a
        if norm = 0.0 then 0.0
        else
            let at = transpose a
            frobeniusNorm (subtract (multiply at a) (multiply a at)) / (norm * norm)

    let create family difficulty n rank =
        if not (List.contains n [2;5;10;15]) || not (List.contains rank [1;2]) then
            invalidArg "n" "Supported dimensions: 2, 5, 10, 15; factor columns: 1 or 2."
        let choose mild moderate hard =
            match difficulty with
            | "mild" -> mild | "moderate" -> moderate | "hard" -> hard
            | _ -> invalidArg "difficulty" "Unknown difficulty."
        match family with
        | "diagonal" ->
            let _, _, f, g, _ = SylvesterProjectionSolver.controlCase n rank
            let spread = choose 0.1 1.0 10.0
            let aa = Array.init n (fun i -> 1.0 + spread * 3.0 * float i / float (n-1))
            let bb = Array.init n (fun i -> 2.0 + spread * 4.0 * float i / float (n-1))
            let c = multiply f (transpose g)
            { Id = "positive-diagonal-low-rank-v2"; Title = "Діагональний контроль"
              Description = "Збільшення s розширює спектр при незмінній мінімальній сумі власних значень. Середній рівень відтворює попередній приклад."
              ParameterName = "s"; ParameterValue = spread
              A = diagonal aa; B = diagonal bb; F = f; G = g
              Reference = Array2D.init n n (fun i j -> c.[i,j] / (aa.[i] + bb.[j]))
              ReferenceMethod = "entrywise-diagonal"
              ReferenceDescription = "Поелементна формула для діагональних A та B; обчислена у подвійній точності."
              ReferenceTex = "(X_{ref})_{ij}=C_{ij}/(a_i+b_j)"
              EigenvaluesA = aa; EigenvaluesB = bb; Symmetric = true }
        | "spd-tridiagonal" ->
            let mu = choose 1.0 0.1 0.001
            let t = Array2D.init n n (fun i j -> if i = j then 2.0 elif abs(i-j) = 1 then -1.0 else 0.0)
            let a = add t (scale mu (identity n))
            let b = add (scale 1.5 t) (scale (2.0*mu) (identity n))
            let f, g = factors n rank
            let c = multiply f (transpose g)
            // Exact eigensystem of tridiag(-1,2,-1); no computed eigenvectors or LU.
            let q = Array2D.init n n (fun i j -> sqrt (2.0 / float(n+1)) * sin (float((i+1)*(j+1)) * Math.PI / float(n+1)))
            let eigenT = Array.init n (fun i -> 2.0 - 2.0*cos(float(i+1)*Math.PI/float(n+1)))
            let aa, bb = Array.map ((+) mu) eigenT, Array.map (fun x -> 1.5*x+2.0*mu) eigenT
            let cc = multiply (multiply (transpose q) c) q
            let yy = Array2D.init n n (fun i j -> cc.[i,j] / (aa.[i]+bb.[j]))
            { Id = "spd-tridiagonal-low-rank-v1"; Title = "Симетрична тридіагональна"
              Description = "A = T + μI, B = 1.5T + 2μI, T = tridiag(−1, 2, −1). Менше μ збільшує число обумовленості оператора за фіксованого n."
              ParameterName = "μ"; ParameterValue = mu; A = a; B = b; F = f; G = g
              Reference = multiply (multiply q yy) (transpose q)
              ReferenceMethod = "analytic-sine-eigenbasis"
              ReferenceDescription = "Незалежний контроль через відомий синусний базис тридіагональної матриці; без LU та проекційного розв’язувача."
              ReferenceTex = "X_{ref}=QZQ^T,\\quad Z_{ij}=(Q^TCQ)_{ij}/(a_i+b_j)"
              EigenvaluesA = aa; EigenvaluesB = bb; Symmetric = true }
        | "nonnormal" ->
            let gamma = choose 0.25 1.0 3.0
            let aa = Array.init n (fun i -> 1.0 + float i / float(n-1))
            let bb = Array.init n (fun i -> 2.0 + float i / float(n-1))
            let a = Array2D.init n n (fun i j -> if i=j then aa.[i] elif j=i+1 then gamma else 0.0)
            let b = Array2D.init n n (fun i j -> if i=j then bb.[i] elif j=i+1 then gamma else 0.0)
            let f, g = factors n rank
            let c = multiply f (transpose g)
            let x = create n n 0.0
            // Dependency order: lower row first, then previous column of current row.
            for i in n-1 .. -1 .. 0 do
                for j in 0 .. n-1 do
                    let below = if i+1 < n then gamma*x.[i+1,j] else 0.0
                    let previous = if j > 0 then gamma*x.[i,j-1] else 0.0
                    x.[i,j] <- (c.[i,j] - below - previous) / (aa.[i]+bb.[j])
            { Id = "upper-bidiagonal-nonnormal-v1"; Title = "Несиметрична ненормальна"
              Description = "A та B верхні двохдіагональні. γ змінює наддіагональ, а власні значення залишаються тими самими. Спектральна відстань тут не визначає обумовленість."
              ParameterName = "γ"; ParameterValue = gamma; A = a; B = b; F = f; G = g; Reference = x
              ReferenceMethod = "triangular-entry-recurrence"
              ReferenceDescription = "Незалежна рекуренція за елементами: рядки знизу вгору, стовпці зліва направо. Еталон також має похибку округлення."
              ReferenceTex = "(X_{ref})_{ij}=\\frac{C_{ij}-\\gamma X_{i+1,j}-\\gamma X_{i,j-1}}{a_i+b_j}"
              EigenvaluesA = aa; EigenvaluesB = bb; Symmetric = false }
        | _ -> invalidArg "family" "Unknown matrix family."

    /// The four examples in chapter 4 of the coursework.
    let tryCreateCoursework exampleId =
        match exampleId with
        | "diagonal-2" | "triangular-2" ->
            let diagonalCase = exampleId = "diagonal-2"
            let t = if diagonalCase then 0.0 else 2.0
            let reference, referenceTex =
                if diagonalCase then
                    array2D [[1.0 / 3.0; 0.2]; [0.2; 1.0 / 7.0]], "x_{ij}=1/(a_i+b_j)"
                else
                    array2D [[0.2; 3.0 / 35.0]; [0.2; 3.0 / 35.0]], "X_*=\\frac{1}{35}\\begin{bmatrix}7&3\\\\7&3\\end{bmatrix}"
            Some
                { Id = exampleId
                  Title = if diagonalCase then "Діагональні матриці порядку 2" else "Ненормальні трикутні матриці порядку 2"
                  Description = if diagonalCase then "Обидва базиси починаються з вектора (1, 1)ᵀ і зростають до розмірності 2."
                                else "Стовпці розв’язку пропорційні вектору f. На другому кроці до базису W додається вектор, а V і далі містить один вектор."
                  ParameterName = "t"; ParameterValue = t
                  A = array2D [[1.0; t]; [0.0; 3.0]]; B = array2D [[2.0; t]; [0.0; 4.0]]
                  F = array2D [[1.0]; [1.0]]; G = array2D [[1.0]; [1.0]]
                  Reference = reference; ReferenceMethod = "exact-by-substitution"
                  ReferenceDescription = "Точний розв’язок перевірено підстановкою в AX + XB = C."
                  ReferenceTex = referenceTex
                  EigenvaluesA = [|1.0; 3.0|]; EigenvaluesB = [|2.0; 4.0|]; Symmetric = diagonalCase }
        | "energy-3" ->
            let a = array2D [[1.0; 0.5; 0.0]; [0.5; 1.0; 3.0]; [0.0; 3.0; 13.0]]
            // A is symmetric positive definite, so its singular values are its eigenvalues.
            let eigenvalues = (SmallSvd.decompose a).Values |> Array.sort
            Some
                { Id = exampleId; Title = "Зростання нев’язки на проміжному кроці"
                  Description = "При B = [0] матричне рівняння зводиться до Ax = e₁. Нев’язка методів Крилова зростає на другому кроці."
                  ParameterName = "n"; ParameterValue = 3.0
                  A = a; B = array2D [[0.0]]; F = array2D [[1.0]; [0.0]; [0.0]]; G = array2D [[1.0]]
                  Reference = array2D [[16.0 / 3.0]; [-26.0 / 3.0]; [2.0]]; ReferenceMethod = "exact-by-substitution"
                  ReferenceDescription = "Підстановка точного вектора дає Ax = e₁."
                  ReferenceTex = "x_*=(16/3,-26/3,2)^T"
                  EigenvaluesA = eigenvalues; EigenvaluesB = [|0.0|]; Symmetric = true }
        | "tridiagonal-15" ->
            let fixture = create "spd-tridiagonal" "mild" 15 1
            Some { fixture with Id = exampleId; Title = "Тридіагональна задача порядку 15" }
        | _ -> None
