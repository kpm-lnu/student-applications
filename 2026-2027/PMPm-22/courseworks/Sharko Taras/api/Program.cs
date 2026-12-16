using CourseWork2;
using Microsoft.FSharp.Core;

var builder = WebApplication.CreateBuilder(args);
// This local research application logs to its terminal; it does not require Windows Event Log access.
builder.Logging.ClearProviders();
builder.Logging.AddConsole();
var app = builder.Build();
app.UseDefaultFiles();
app.UseStaticFiles();

app.MapGet("/api/health", () => Results.Ok(new { status = "ok", engine = "F#" }));
app.MapPost("/api/experiments/newton", (NewtonRequest request) =>
{
    if (request.Dimension is not (2 or 5 or 10)
        || !double.IsFinite(request.Tolerance)
        || request.Tolerance < 1e-14 || request.Tolerance > 1e-4
        || request.MaxIterations < 1 || request.MaxIterations > 100)
        return Results.BadRequest(new { error = "Оберіть n = 2, 5 або 10, допуск від 1e-14 до 1e-4 і від 1 до 100 ітерацій." });

    var (problem, exact) = ControlCases.createNewtonCase(request.Dimension);
    var result = UqmeNewtonSolver.solve(problem,
        new double[request.Dimension, request.Dimension],
        FSharpOption<double[,]>.Some(exact),
        new UqmeNewtonSolver.NewtonOptions(request.MaxIterations, request.Tolerance, 1e-14));
    // DTOs expose ordinary JSON arrays, not F# options or CLR rectangular arrays.
    var traces = LabExperiments.newtonTrace(problem, result);
    var history = result.History.Select((step, index) => new
    {
        iteration = step.Iteration,
        relativeResidual = step.RelativeResidual,
        relativeError = step.Error?.Value,
        stepNorm = step.StepNorm,
        absoluteResidual = step.Residual,
        minimumPivot = step.MinimumPivot,
        solution = ToRows(step.Solution),
        correction = ToRows(step.Correction),
        residualMatrix = ToRows(step.ResidualMatrix),
        previousSolution = ToRows(traces[index].PreviousSolution),
        squaredSolution = ToRows(traces[index].SquaredSolution),
        quadraticTerm = ToRows(traces[index].QuadraticTerm),
        linearTerm = ToRows(traces[index].LinearTerm),
        residualBefore = ToRows(traces[index].ResidualBefore),
        leftCoefficient = ToRows(traces[index].LeftCoefficient),
        jacobian = ToRows(traces[index].Jacobian),
        lower = ToRows(traces[index].Lower),
        upper = ToRows(traces[index].Upper),
        permutation = traces[index].Permutation,
        rightHandSide = traces[index].RightHandSide,
        permutedRightHandSide = traces[index].PermutedRightHandSide,
        forwardSolution = traces[index].ForwardSolution,
        correctionVector = traces[index].CorrectionVector
    }).ToArray();
    return Results.Ok(new
    {
        schemaVersion = 2,
        caseId = "dense-known-solution-v1",
        dataOrigin = "synthetic",
        engine = "F# / UqmeNewtonSolver",
        request,
        converged = result.Converged,
        iterations = result.Iterations,
        initialRelativeResidual = result.InitialRelativeResidual,
        relativeResidual = result.FinalRelativeResidual,
        relativeError = result.FinalError?.Value,
        residualDefinition = "||AX²+BX+C||F / max(||C||F, 1)",
        elapsedMilliseconds = result.ElapsedMilliseconds,
        initialGuess = ToRows(result.InitialGuess),
        initialResidualMatrix = ToRows(UqmeNewtonSolver.residual(problem, result.InitialGuess)),
        traceDescription = "Newton iterations with reconstructed F# LU factors; elapsedMilliseconds excludes trace reconstruction",
        a = ToRows(problem.A), b = ToRows(problem.B), c = ToRows(problem.C),
        solution = ToRows(result.Solution), exactSolution = ToRows(exact), history
    });
});

app.MapPost("/api/experiments/mechanical", (MechanicalRequest request) =>
{
    if (!InRange(request.Mass, 0.5, 3) || !InRange(request.Stiffness, 2, 30)
        || !InRange(request.Damping, 0, 2) || !InRange(request.Displacement, -0.3, 0.3)
        || !InRange(request.Duration, 1, 20) || !InRange(request.ForceAmplitude, 0, 2)
        || !InRange(request.Frequency, 0.2, 2) || request.Step is not (0.005 or 0.01 or 0.02))
        return Results.BadRequest(new { error = "Параметри поза межами демонстраційної моделі. Крок: 0.005, 0.01 або 0.02 с; тривалість: 1–20 с." });
    var (parameters, samples) = LabExperiments.mechanicalTrace(request.Mass, request.Stiffness,
        request.Damping, request.Displacement, request.Duration, request.Step, request.ForceAmplitude, request.Frequency);
    return Results.Ok(new
    {
        schemaVersion = 1, caseId = "synthetic-three-mass-chain-v1", dataOrigin = "synthetic",
        method = "semi-implicit-euler", engine = "F# / TimeIntegration", request,
        units = new { time = "s", mass = "kg", displacement = "m", stiffness = "N/m", damping = "N s/m", energy = "J" },
        masses = parameters.Masses, springs = parameters.Springs, dampers = parameters.Dampers,
        m = ToRows(MechanicalModel.massMatrix(parameters)),
        d = ToRows(MechanicalModel.dampingMatrix(parameters)),
        k = ToRows(MechanicalModel.stiffnessMatrix(parameters)),
        samples = samples.Select(sample => new
        {
            time = sample.Time, displacement = sample.Displacement, velocity = sample.Velocity,
            acceleration = sample.Acceleration, force = sample.Force,
            springForce = sample.SpringForce, dampingForce = sample.DampingForce, energy = sample.Energy
        })
    });
});

app.MapPost("/api/experiments/sylvester-projection", (ProjectionRequest request) =>
{
    if (request.Method is not ("polynomial" or "rational") || !InRange(request.Shift, 0.001, 100)
        || !InRange(request.AdiShift, 0.001, 100))
        return Results.BadRequest(new { error = "Перевірте метод і зсуви. Допустимий зсув від 0,001 до 100." });

    SylvesterCases.Case fixture;
    if (request.ExampleId is not null)
    {
        var example = SylvesterCases.tryCreateCoursework(request.ExampleId);
        if (example is null)
            return Results.BadRequest(new { error = "Невідомий приклад курсової." });
        fixture = example.Value;
        int order = fixture.A.GetLength(0);
        request = request with { Dimension = order, Rank = fixture.F.GetLength(1), Family = request.ExampleId,
            Difficulty = "coursework", Tolerance = request.ExampleId == "tridiagonal-15" ? 1e-11 : 1e-12,
            MaxIterations = order };
    }
    else
    {
        if (request.Dimension is not (2 or 5 or 10 or 15) || request.Rank is not (1 or 2)
            || request.Family is not ("diagonal" or "spd-tridiagonal" or "nonnormal")
            || request.Difficulty is not ("mild" or "moderate" or "hard")
            || !InRange(request.Tolerance, 1e-14, 1e-4) || request.MaxIterations is < 1 or > 15)
            return Results.BadRequest(new { error = "Перевірте тип задачі, розмір, ранг, допуск і ліміт кроків." });
        fixture = SylvesterCases.create(request.Family, request.Difficulty, request.Dimension, request.Rank);
    }
    var (a, b, f, g, exact) = (fixture.A, fixture.B, fixture.F, fixture.G, fixture.Reference);
    var c = Matrix.multiply(f, Matrix.transpose(g));
    var options = new SylvesterProjectionSolver.Options(request.MaxIterations, request.Tolerance, 1e-12);
    var result = SylvesterProjectionSolver.solveWithMethod(request.Method, request.Shift, a, b, f, g, options);
    var otherMethod = request.Method == "polynomial" ? "rational" : "polynomial";
    var other = SylvesterProjectionSolver.solveWithMethod(otherMethod, request.Shift, a, b, f, g, options);
    var direct = LinearSolvers.solveMatrixEquationDirect(a, b, c);
    var adiOptions = new AdiSolver.AdiOptions(request.AdiShift, request.ExampleId is null ? 500 : 1000, request.Tolerance);
    var initialGuess = new double[a.GetLength(0), b.GetLength(0)];
    var (adi, adiSteps) = request.ExampleId is null
        ? Tuple.Create(AdiSolver.solve(a, b, c, adiOptions, initialGuess), Array.Empty<AdiSolver.AdiIteration>())
        : AdiSolver.solveWithHistory(a, b, c, adiOptions, initialGuess);
    var denominator = Math.Max(Matrix.frobeniusNorm(c), 1);
    object Orth(SylvesterProjectionSolver.Orthogonalization e) => new
    {
        input = e.Input, firstPass = e.FirstPass, secondPass = e.SecondPass,
        remainder = e.Remainder, remainderNorm = e.RemainderNorm, accepted = e.Accepted
    };
    object? Factor(FSharpOption<SylvesterProjectionSolver.ShiftFactor> factor) => factor is null ? null : new
    {
        matrix = ToRows(factor.Value.Operator), lower = ToRows(factor.Value.Lower),
        upper = ToRows(factor.Value.Upper), permutation = factor.Value.Permutation
    };
    object? Generation(FSharpOption<SylvesterProjectionSolver.CandidateSolve> generation) => generation is null ? null : new
    {
        input = ToRows(generation.Value.Input), permutedInput = ToRows(generation.Value.PermutedInput),
        forward = ToRows(generation.Value.Forward)
    };
    object Work(SylvesterProjectionSolver.Result r) => new
    {
        basisMultiplicationColumns = r.BasisMultiplicationColumns, shiftSolveColumns = r.ShiftSolveColumns,
        shiftFactorizations = r.ShiftFactorizations,
        description = "Only basis generation; excludes projection, reduced solves, residuals and trace storage. Not elapsed time."
    };
    return Results.Ok(new
    {
        schemaVersion = 3, caseId = fixture.Id, dataOrigin = "synthetic", request,
        caseInfo = new
        {
            title = fixture.Title, description = fixture.Description,
            parameterName = fixture.ParameterName, parameterValue = fixture.ParameterValue,
            referenceMethod = fixture.ReferenceMethod, referenceDescription = fixture.ReferenceDescription,
            referenceTex = fixture.ReferenceTex,
            referenceResidual = Matrix.frobeniusNorm(SylvesterProjectionSolver.residual(a,b,c,exact)) / denominator,
            symmetric = fixture.Symmetric, eigenvaluesA = fixture.EigenvaluesA, eigenvaluesB = fixture.EigenvaluesB,
            spectralSeparation = fixture.EigenvaluesA.Min() + fixture.EigenvaluesB.Min(),
            operatorCondition2 = fixture.Symmetric ? (double?)((fixture.EigenvaluesA.Max() + fixture.EigenvaluesB.Max()) / (fixture.EigenvaluesA.Min() + fixture.EigenvaluesB.Min())) : null,
            nonnormalityA = SylvesterCases.nonnormality(a), nonnormalityB = SylvesterCases.nonnormality(b)
        },
        method = $"two-sided-{request.Method}-block-krylov-galerkin", engine = "F# / SylvesterProjectionSolver",
        pole = request.Method == "rational" ? (double?)-request.Shift : null,
        work = Work(result), leftShiftFactor = Factor(result.LeftShiftFactor), rightShiftFactor = Factor(result.RightShiftFactor),
        residualDefinition = "||AX+XB-C||F / max(||C||F, 1)",
        deflationTolerance = 1e-12, converged = result.Converged, stopReason = result.StopReason,
        iterations = result.History.Length, relativeResidual = result.RelativeResidual,
        initialRelativeResidual = Matrix.frobeniusNorm(c) / denominator,
        relativeError = Matrix.relativeError(result.Solution, exact),
        a = ToRows(a), b = ToRows(b), f = ToRows(f), g = ToRows(g), c = ToRows(c),
        exactSolution = ToRows(exact), solution = ToRows(result.Solution),
        comparison = new
        {
            projection = new { method = otherMethod, shift = request.Shift, converged = other.Converged, stopReason = other.StopReason,
                iterations = other.History.Length, relativeResidual = other.RelativeResidual, relativeError = Matrix.relativeError(other.Solution, exact),
                solution = ToRows(other.Solution), work = Work(other),
                history = other.History.Select(s => new { iteration = s.Iteration, leftDimension = s.V.GetLength(1), rightDimension = s.W.GetLength(1), relativeResidual = s.RelativeResidual }) },
            direct = new { solution = ToRows(direct), relativeError = Matrix.relativeError(direct, exact),
                relativeResidual = Matrix.frobeniusNorm(SylvesterProjectionSolver.residual(a,b,c,direct)) / denominator },
            adi = new { shift = adiOptions.Shift, maxIterations = adiOptions.MaxIterations, converged = adi.Converged,
                iterations = adi.Iterations, relativeResidual = adi.RelativeResidual,
                relativeError = Matrix.relativeError(adi.Solution, exact), solution = ToRows(adi.Solution),
                history = adiSteps.Select(s => new { iteration = s.Iteration, half = ToRows(s.XHalf),
                    solution = ToRows(s.Solution), residualMatrix = ToRows(s.ResidualMatrix), relativeResidual = s.RelativeResidual }) }
        },
        history = result.History.Select(s => new
        {
            iteration = s.Iteration, leftDimension = s.V.GetLength(1), rightDimension = s.W.GetLength(1),
            v = ToRows(s.V), w = ToRows(s.W), leftCandidates = ToRows(s.LeftCandidates), rightCandidates = ToRows(s.RightCandidates),
            leftGeneration = Generation(s.LeftGeneration), rightGeneration = Generation(s.RightGeneration),
            leftOrthogonalization = s.LeftOrthogonalization.Select(Orth), rightOrthogonalization = s.RightOrthogonalization.Select(Orth),
            av = ToRows(s.AV), btW = ToRows(s.BtW), reducedA = ToRows(s.ReducedA), reducedB = ToRows(s.ReducedB), reducedC = ToRows(s.ReducedC),
            reducedOperator = ToRows(s.Operator), lower = ToRows(s.Lower), upper = ToRows(s.Upper), permutation = s.Permutation,
            rightHandSide = s.RightHandSide, permutedRightHandSide = s.PermutedRightHandSide, forwardSolution = s.ForwardSolution,
            y = ToRows(s.Y), solution = ToRows(s.Solution), residualMatrix = ToRows(s.ResidualMatrix), galerkinResidual = ToRows(s.GalerkinResidual),
            relativeResidual = s.RelativeResidual, relativeError = Matrix.relativeError(s.Solution, exact),
            energyErrorSquared = request.ExampleId == "energy-3"
                ? (double?)SylvesterProjectionSolver.energyErrorSquared(a, b, exact, s.Solution) : null,
            leftOrthogonality = s.LeftOrthogonality, rightOrthogonality = s.RightOrthogonality
        })
    });
});

app.Run();

static bool InRange(double value, double minimum, double maximum) =>
    double.IsFinite(value) && value >= minimum && value <= maximum;

static double[][] ToRows(double[,] matrix) =>
    Enumerable.Range(0, matrix.GetLength(0))
        .Select(i => Enumerable.Range(0, matrix.GetLength(1)).Select(j => matrix[i, j]).ToArray()).ToArray();

public sealed record NewtonRequest(int Dimension = 5, double Tolerance = 1e-11, int MaxIterations = 40);
public sealed record ProjectionRequest(int Dimension = 5, int Rank = 1, double Tolerance = 1e-11, int MaxIterations = 10,
    string Family = "diagonal", string Difficulty = "moderate", string Method = "polynomial", double Shift = 1,
    string? ExampleId = null, double AdiShift = 2);
public sealed record MechanicalRequest(double Mass = 1, double Stiffness = 12, double Damping = 0.35,
    double Displacement = 0.15, double Duration = 10, double Step = 0.01, double ForceAmplitude = 0, double Frequency = 1);
