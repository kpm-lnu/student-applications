"""Verify and train PINNs for the Poisson and cubic boundary-value problems."""

import argparse
import csv
import platform
from importlib.metadata import PackageNotFoundError, version
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from math import isfinite, pi, sqrt
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import nn
from torch.func import functional_call, grad, jacrev, vmap

INTERIOR_POINTS = 500
EVALUATION_POINTS = 1001
PDE_WEIGHT = 1.0
BOUNDARY_WEIGHT = 1.0
ADAM_LEARNING_RATE = 1e-3
GRADIENT_TOLERANCE = 1e-9
STEP_TOLERANCE = 1e-12
MAX_TRIALS = 40
ARMIJO_CONSTANT = 1e-4


def exact_solution(points):
    return torch.sin(pi * points)


def equation_residual(second, values, points, cubic_coefficient):
    reference = exact_solution(points)
    residual = -second - pi**2 * reference
    if cubic_coefficient:
        residual = residual + cubic_coefficient * (values.pow(3) - reference.pow(3))
    return residual


def boundary_value_residuals(solution, interior, boundary, *, cubic_coefficient=0.0):
    """Compute unweighted equation and boundary residuals."""
    points = interior.detach().requires_grad_(True)
    values = solution(points)
    # Each output depends on its own input point.
    first = torch.autograd.grad(values.sum(), points, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), points, create_graph=True)[0]
    equation = equation_residual(second, values, points, cubic_coefficient)
    return equation, solution(boundary)


def residual_vector(equation, boundary):
    """Stack the two weighted blocks from Section 2.1."""
    return torch.cat(
        (
            sqrt(PDE_WEIGHT / equation.numel()) * equation.flatten(),
            sqrt(BOUNDARY_WEIGHT / boundary.numel()) * boundary.flatten(),
        )
    )


def training_loss(residual):
    return 0.5 * residual.square().sum()


def time_limit_reached(deadline):
    return deadline is not None and perf_counter() >= deadline


def explicit_jacobian(residual, parameters, deadline=None):
    """Differentiate each residual with respect to all network parameters."""
    rows = []
    for index, entry in enumerate(residual):
        if time_limit_reached(deadline):
            return None
        derivatives = torch.autograd.grad(
            entry, parameters, retain_graph=index < residual.numel() - 1
        )
        rows.append(torch.cat([part.flatten() for part in derivatives]))
    return torch.stack(rows)


def solution_at_parameters(model, theta):
    """Evaluate the network at a trial vector without changing its weights."""
    named_parameters = tuple(model.named_parameters())
    sizes = [parameter.numel() for _, parameter in named_parameters]
    replacement = {
        name: part.reshape_as(parameter)
        for (name, parameter), part in zip(named_parameters, theta.split(sizes))
    }

    def solution(points):
        return functional_call(model, replacement, (points,))

    return solution


def make_vectorized_jacobian(model, interior, boundary, cubic_coefficient):
    """Batch independent single-point derivatives, keeping the parameter axis last."""
    def value(theta, x):
        return solution_at_parameters(model, theta)(x.reshape(1, 1)).reshape(())

    second = grad(grad(value, argnums=1), argnums=1)

    def interior_residual(theta, x):
        return equation_residual(second(theta, x), value(theta, x), x, cubic_coefficient)

    interior_rows = vmap(jacrev(interior_residual), in_dims=(None, 0))
    boundary_rows = vmap(jacrev(value), in_dims=(None, 0))

    def build(theta):
        equation = interior_rows(theta, interior.flatten())
        endpoints = boundary_rows(theta, boundary.flatten())
        return torch.cat((sqrt(PDE_WEIGHT / interior.numel()) * equation,
                          sqrt(BOUNDARY_WEIGHT / boundary.numel()) * endpoints))

    return build


def profile_jacobian(model, interior, boundary, residuals, vectorized):
    """Time the two assembly paths at the same initialization, with the residual available."""
    theta = torch.cat([p.detach().flatten() for p in model.parameters()])
    samples = {"rowwise": [], "vectorized": []}
    for repeat in range(6):
        order = ("rowwise", "vectorized") if repeat % 2 == 0 else ("vectorized", "rowwise")
        for mode in order:
            if mode == "rowwise":
                variable = theta.detach().requires_grad_(True)
                solution = solution_at_parameters(model, variable)
                residual = residual_vector(*residuals(solution, interior, boundary))
                start = perf_counter()
                explicit_jacobian(residual, (variable,))
            else:
                start = perf_counter()
                vectorized(theta)
            elapsed = perf_counter() - start
            if repeat:
                samples[mode].append(elapsed)
    row = median(samples["rowwise"])
    batched = median(samples["vectorized"])
    print(f"Jacobian assembly, median of 5: rowwise={1000*row:.2f} ms, "
          f"vectorized={1000*batched:.2f} ms, speedup={row/batched:.2f}x")

    matrix = vectorized(theta)
    r = residual_vector(*residuals(solution_at_parameters(model, theta), interior, boundary)).detach()
    identity = torch.eye(theta.numel(), dtype=theta.dtype)
    damping_values = (1e-4, 1e-2, 1.0)
    timings = {"QR": [], "cached SVD": []}
    for repeat in range(6):
        order = tuple(timings) if repeat % 2 == 0 else tuple(reversed(timings))
        for mode in order:
            start = perf_counter()
            if mode == "QR":
                for damping in damping_values:
                    levenberg_marquardt_direction(matrix, r, damping, identity)
            else:
                factors = lm_svd_model(matrix, r)
                for damping in damping_values:
                    lm_filtered_step(factors, damping)
            duration = perf_counter() - start
            if repeat:
                timings[mode].append(duration)
    for mode, durations in timings.items():
        print(f"LM {mode}, 3 damping values at fixed J, median of 5: {1000*median(durations):.2f} ms")


def verify(model, interior, boundary, residuals=boundary_value_residuals, vectorized=None):
    exact_equation, exact_boundary = residuals(exact_solution, interior, boundary)
    exact_residual = torch.cat((exact_equation.flatten(), exact_boundary.flatten()))
    torch.testing.assert_close(
        exact_residual, torch.zeros_like(exact_residual), rtol=0, atol=1e-12
    )

    named_parameters = tuple(model.named_parameters())
    parameters = tuple(parameter for _, parameter in named_parameters)
    equation, boundary_errors = residuals(model, interior, boundary)
    residual = residual_vector(equation, boundary_errors)

    # Differentiate the scalar loss written directly as two weighted means.
    direct_loss = 0.5 * (
        PDE_WEIGHT * equation.square().mean()
        + BOUNDARY_WEIGHT * boundary_errors.square().mean()
    )
    torch.testing.assert_close(direct_loss, training_loss(residual))
    derivatives = torch.autograd.grad(direct_loss, parameters, retain_graph=True)
    gradient = torch.cat([part.flatten() for part in derivatives])
    jacobian = explicit_jacobian(residual, parameters)
    theta = torch.cat([parameter.detach().flatten() for parameter in parameters])
    if vectorized is not None:
        batched = vectorized(theta)
        torch.testing.assert_close(batched, jacobian, rtol=1e-10, atol=1e-12)
        print(f"Maximum |J(vectorized) - J(rowwise)|: {(batched-jacobian).abs().max().item():.3e}")
        check_lm_directions(batched, residual.detach())
        jacobian = batched
    reconstructed_gradient = jacobian.T @ residual.detach()
    torch.testing.assert_close(gradient, reconstructed_gradient, rtol=1e-9, atol=1e-11)
    generator = torch.Generator().manual_seed(1)
    direction = torch.randn(theta.shape, dtype=theta.dtype, generator=generator)
    direction /= torch.linalg.vector_norm(direction)

    def residual_at(vector):
        solution = solution_at_parameters(model, vector)
        return residual_vector(*residuals(solution, interior, boundary)).detach()

    step = 1e-5
    difference = (residual_at(theta + step * direction) - residual_at(theta - step * direction))
    finite_difference = difference / (2 * step)
    directional_derivative = jacobian @ direction
    torch.testing.assert_close(directional_derivative, finite_difference, rtol=1e-5, atol=1e-8)

    print(f"Maximum exact-solution residual: {exact_residual.abs().max().item():.3e}")
    print(f"Jacobian shape: {tuple(jacobian.shape)}")
    print(f"Maximum |grad(loss) - J^T R|: {(gradient - reconstructed_gradient).abs().max().item():.3e}")
    print(f"Maximum |Jv - finite difference|: {(directional_derivative - finite_difference).abs().max().item():.3e}")
    print("Verification passed.")


def report_step(method, iteration, loss, solution, dtype):
    grid = torch.linspace(0.0, 1.0, EVALUATION_POINTS, dtype=dtype).reshape(-1, 1)
    reference = exact_solution(grid)
    with torch.no_grad():
        error = solution(grid) - reference
        relative_l2 = torch.linalg.vector_norm(error) / torch.linalg.vector_norm(reference)
    relative_l2 = relative_l2.item()
    max_error = error.abs().max().item()
    print(
        f"{method} step {iteration}: loss={loss:.3e}, "
        f"relative L2={relative_l2:.3e}, max error={max_error:.3e}"
    )
    return {"loss": loss, "relative_l2": relative_l2, "max_error": max_error}


class TrainingClock:
    """Optimization time excludes diagnostic callbacks, including functional model setup."""

    def __init__(self, budget):
        self.started = perf_counter()
        self.deadline = self.started + budget if budget is not None else None
        self.monitor_seconds = 0.0

    def elapsed(self):
        return perf_counter() - self.started - self.monitor_seconds

    def observe(self, callback, state, step):
        before = perf_counter()
        if self.deadline is not None and before > self.deadline:
            return
        callback(state, step, before - self.started - self.monitor_seconds)
        duration = perf_counter() - before
        self.monitor_seconds += duration
        if self.deadline is not None:
            self.deadline += duration


class AccuracyTarget:
    """Observe the initial point and each accepted update on the fixed test grid."""

    def __init__(self, threshold, dtype):
        self.threshold = threshold
        self.grid = torch.linspace(0.0, 1.0, EVALUATION_POINTS, dtype=dtype).reshape(-1, 1)
        self.reference = exact_solution(self.grid)
        self.reference_norm = torch.linalg.vector_norm(self.reference)
        self.first_seconds = None
        self.first_step = None

    def observe(self, solution, step, elapsed):
        with torch.no_grad():
            error = torch.linalg.vector_norm(solution(self.grid) - self.reference) / self.reference_norm
            reached = error.item() < self.threshold
        if reached and self.first_step is None:
            self.first_seconds = elapsed
            self.first_step = step


def run_adam(
    model, interior, boundary, steps, residuals=boundary_value_residuals, *,
    seconds=None, history=None, target=None, final_callback=None,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=ADAM_LEARNING_RATE)
    parameters = tuple(model.parameters())
    initial_theta = torch.cat([parameter.detach().flatten() for parameter in parameters])
    last_theta = initial_theta
    clock = TrainingClock(seconds)
    residual = residual_vector(*residuals(model, interior, boundary))
    loss = training_loss(residual)
    initial_loss = final_loss = loss.item()
    if target is not None:
        clock.observe(target.observe, model, 0)
    if history is not None:
        history.append((0, 0.0, initial_loss))
    reason = "step limit"
    iteration = 0
    evaluations = 1
    while steps is None or iteration < steps:
        if time_limit_reached(clock.deadline):
            reason = "time limit"
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        residual = residual_vector(*residuals(model, interior, boundary))
        loss = training_loss(residual)
        evaluations += 1
        if time_limit_reached(clock.deadline):
            reason = "time limit"
            break
        final_loss = loss.item()
        iteration += 1
        if clock.deadline is not None:
            last_theta = torch.cat([parameter.detach().flatten() for parameter in parameters])
        if target is not None:
            clock.observe(target.observe, model, iteration)
        if history is not None:
            history.append((iteration, clock.elapsed(), final_loss))
    elapsed = clock.elapsed()
    report_step("Adam", 0, initial_loss, solution_at_parameters(model, initial_theta), interior.dtype)
    final_solution = model if clock.deadline is None else solution_at_parameters(model, last_theta)
    if final_callback is not None:
        final_callback(last_theta if clock.deadline is not None else torch.cat([p.detach().flatten() for p in parameters]))
    metrics = report_step("Adam", iteration, final_loss, final_solution, interior.dtype)
    print(f"Adam stop: {reason}; training time={elapsed:.3f} s")
    return {
        **metrics,
        "steps": iteration,
        "elapsed_seconds": elapsed,
        "monitor_seconds": clock.monitor_seconds,
        "wall_seconds": elapsed + clock.monitor_seconds,
        "stop_reason": reason,
        "residual_evaluations": evaluations,
        "trial_evaluations": 0,
        "jacobian_evaluations": 0,
    }


def gauss_newton_direction(jacobian, residual):
    left, singular, right_t = torch.linalg.svd(jacobian, full_matrices=False)
    cutoff = max(jacobian.shape) * torch.finfo(jacobian.dtype).eps * singular[0]
    retained = singular > cutoff
    coefficients = (left[:, retained].T @ residual) / singular[retained]
    return -(right_t[retained, :].T @ coefficients)


def levenberg_marquardt_direction(jacobian, residual, damping, identity):
    augmented_matrix = torch.cat((jacobian, sqrt(damping) * identity))
    rhs = torch.cat((-residual, torch.zeros_like(identity[0])))
    orthogonal, triangular = torch.linalg.qr(augmented_matrix, mode="reduced")
    projected = (orthogonal.T @ rhs).unsqueeze(1)
    return torch.linalg.solve_triangular(triangular, projected, upper=True).squeeze(1)


def lm_svd_model(jacobian, residual):
    left, singular, right_t = torch.linalg.svd(jacobian, full_matrices=False)
    return singular, right_t, left.T @ residual


def lm_filtered_step(model, damping):
    singular, right_t, projection = model
    return -(right_t.T @ ((singular / (singular.square() + damping)) * projection))


def timed_call(times, key, function, *args):
    if times is None:
        return function(*args)
    started = perf_counter()
    result = function(*args)
    times[key] += perf_counter() - started
    return result


def gauss_newton_trials(theta, residual, jacobian, gradient, loss, evaluate, deadline=None, times=None):
    direction = timed_call(times, "linear_solve_seconds", gauss_newton_direction, jacobian, residual)
    slope = (gradient @ direction).item()
    if not isfinite(slope) or slope >= 0:
        return None, 0, "no descent direction", None

    scale = 1.0
    for trial in range(1, MAX_TRIALS + 1):
        if time_limit_reached(deadline):
            return None, trial - 1, "time limit", None
        step = scale * direction
        trial_loss = training_loss(evaluate(theta + step)).item()
        if time_limit_reached(deadline):
            return None, trial, "time limit", None
        if trial_loss < loss and trial_loss <= loss + ARMIJO_CONSTANT * scale * slope:
            return step, trial, f"Armijo scale={scale:.3e}", trial_loss
        scale *= 0.5
    return None, trial, "Armijo trial limit", None


def levenberg_marquardt_trials(
    theta, residual, jacobian, gradient, loss, evaluate, damping, deadline=None, times=None
):
    model = timed_call(times, "linear_solve_seconds", lm_svd_model, jacobian, residual)
    for trial in range(1, MAX_TRIALS + 1):
        if time_limit_reached(deadline):
            return None, trial - 1, damping, "time limit", None
        step = timed_call(times, "linear_solve_seconds", lm_filtered_step, model, damping)
        if time_limit_reached(deadline):
            return None, trial - 1, damping, "time limit", None
        predicted = (-(gradient @ step) - training_loss(jacobian @ step)).item()
        trial_loss = training_loss(evaluate(theta + step)).item()
        if time_limit_reached(deadline):
            return None, trial, damping, "time limit", None
        if isfinite(predicted) and predicted > 0 and isfinite(trial_loss):
            ratio = (loss - trial_loss) / predicted
            if isfinite(ratio) and ratio >= 0.1:
                accepted_damping = damping
                if ratio > 0.75:
                    damping *= 0.5
                elif ratio < 0.25:
                    damping *= 2.0
                detail = f"mu={accepted_damping:.3e}, rho={ratio:.3f}"
                return step, trial, damping, detail, trial_loss
        damping *= 2.0
    return None, trial, damping, "damping trial limit", None


def solve_nls(method, theta, evaluate, steps, *, jacobian_at=None, seconds=None,
              history=None, observe=None):
    """Shared outer iteration for the PINN and the independent solver check."""
    times = dict(jacobian_seconds=0.0, linear_solve_seconds=0.0, trial_residual_seconds=0.0)
    trial_evaluate = partial(timed_call, times, "trial_residual_seconds", evaluate)
    clock = TrainingClock(seconds)
    trials = 0
    residual_evaluations = 0
    jacobian_evaluations = 0
    iteration = 0
    damping = None
    small_update = False
    last_accepted = None
    gradient_norm = None
    while True:
        if iteration and time_limit_reached(clock.deadline):
            reason = "time limit"
            break
        variable = theta.detach().requires_grad_(True)
        residual = evaluate(variable)
        residual_evaluations += 1
        loss = training_loss(residual).item()
        if iteration == 0:
            initial_loss = loss
            if history is not None:
                history.append((0, 0.0, initial_loss))
            if observe is not None:
                clock.observe(observe, theta, 0)
        if time_limit_reached(clock.deadline):
            reason = "time limit"
            break
        if jacobian_at is None:
            jacobian = timed_call(times, "jacobian_seconds", explicit_jacobian,
                                  residual, (variable,), clock.deadline)
        else:
            jacobian = timed_call(times, "jacobian_seconds", jacobian_at, theta)
        if jacobian is None:
            reason = "time limit"
            break
        jacobian_evaluations += 1
        if time_limit_reached(clock.deadline):
            reason = "time limit"
            break
        residual = residual.detach()
        gradient = jacobian.T @ residual
        gradient_norm = gradient.abs().max().item()

        if gradient_norm <= GRADIENT_TOLERANCE:
            reason = "gradient tolerance"
            break
        if small_update:
            reason = "stagnation"
            break
        if iteration == steps:
            reason = "step limit"
            break

        if method == "GN":
            step, used_trials, detail, accepted_loss = gauss_newton_trials(
                theta, residual, jacobian, gradient, loss, trial_evaluate, clock.deadline, times
            )
        else:
            if damping is None:
                damping = 1e-3 * jacobian.square().sum(dim=0).max().item()
            step, used_trials, damping, detail, accepted_loss = levenberg_marquardt_trials(
                theta, residual, jacobian, gradient, loss, trial_evaluate, damping, clock.deadline, times
            )
        trials += used_trials
        if step is None:
            reason = detail
            break

        candidate = theta + step
        small_update = (
            torch.linalg.vector_norm(candidate - theta).item()
            <= STEP_TOLERANCE * (1 + torch.linalg.vector_norm(theta).item())
        )
        theta = candidate
        loss = accepted_loss
        iteration += 1
        gradient_norm = None
        last_accepted = detail
        if observe is not None:
            clock.observe(observe, theta, iteration)
        if history is not None:
            history.append((iteration, clock.elapsed(), loss))

    elapsed = clock.elapsed()
    stats = {
        **times,
        "loss": loss,
        "gradient_inf": gradient_norm,
        "steps": iteration,
        "elapsed_seconds": elapsed,
        "monitor_seconds": clock.monitor_seconds,
        "wall_seconds": elapsed + clock.monitor_seconds,
        "stop_reason": reason,
        "residual_evaluations": trials + residual_evaluations,
        "trial_evaluations": trials,
        "jacobian_evaluations": jacobian_evaluations,
    }
    return theta, initial_loss, stats, last_accepted


def run_least_squares(method, model, interior, boundary, steps, residuals=boundary_value_residuals,
                      *, seconds=None, history=None, jacobian_at=None, target=None, final_callback=None):
    theta = torch.cat([p.detach().flatten() for p in model.parameters()])

    def evaluate(vector):
        return residual_vector(*residuals(solution_at_parameters(model, vector), interior, boundary))

    def observe(vector, step, elapsed):
        target.observe(solution_at_parameters(model, vector), step, elapsed)

    theta, initial_loss, stats, last = solve_nls(
        method, theta, evaluate, steps, jacobian_at=jacobian_at, seconds=seconds,
        history=history, observe=observe if target is not None else None,
    )
    if final_callback is not None:
        final_callback(theta)
    metrics = report_step(method, 0, initial_loss, model, interior.dtype)
    if stats["steps"]:
        metrics = report_step(method, stats["steps"], stats["loss"],
                              solution_at_parameters(model, theta), interior.dtype)
    gradient = stats["gradient_inf"]
    gradient_text = "unavailable" if gradient is None else f"{gradient:.3e}"
    print(f"{method} stop: {stats['stop_reason']}; accepted steps={stats['steps']}, "
          f"residual evaluations={stats['residual_evaluations']}, trial evaluations={stats['trial_evaluations']}, "
          f"Jacobian evaluations={stats['jacobian_evaluations']}, gradient infinity norm={gradient_text}, "
          f"training time={stats['elapsed_seconds']:.3f} s")
    if last is not None:
        print(f"{method} last accepted step: {last}")
    return {**stats, **metrics}


def verify_solvers(compare_scipy=False):
    def residual(z):
        x, y = z
        return torch.stack((10 * (y - x.square()), 1 - x))

    def jacobian(z):
        x = z[0]
        return torch.stack((torch.stack((-20 * x, x.new_tensor(10.0))), z.new_tensor([-1, 0])))

    start = torch.tensor([-1.2, 1.0], dtype=torch.float64)
    reference = torch.ones_like(start)
    if compare_scipy:
        from scipy.optimize import least_squares
        independent = least_squares(lambda z: residual(torch.from_numpy(z)).numpy(), start.numpy(),
                                    jac=lambda z: jacobian(torch.from_numpy(z)).numpy(), method="lm")
        if not independent.success:
            raise RuntimeError(independent.message)
        reference = torch.from_numpy(independent.x)
        torch.testing.assert_close(reference, torch.ones_like(start), atol=1e-8, rtol=0)
        print(f"SciPy LM reference loss: {independent.cost:.3e}")
    for method in ("GN", "LM"):
        z, _, stats, _ = solve_nls(method, start, residual, 200, jacobian_at=jacobian)
        torch.testing.assert_close(z, reference, atol=1e-8, rtol=0)
        if stats["loss"] > 1e-16 or stats["stop_reason"] != "gradient tolerance":
            raise AssertionError(f"{method} failed Rosenbrock verification: {stats}")
        print(f"Rosenbrock {method}: steps={stats['steps']}, loss={stats['loss']:.3e}, "
              f"max |z-(1,1)|={(z-1).abs().max().item():.3e}")


def compare_pinn_scipy(model, interior, boundary):
    """Seed-zero Poisson cross-check with identical full residuals and Jacobians."""
    from scipy.optimize import least_squares

    theta = torch.cat([p.detach().flatten() for p in model.parameters()])
    jacobian = make_vectorized_jacobian(model, interior, boundary, 0.0)

    def residual(z):
        solution = solution_at_parameters(model, z)
        return residual_vector(*boundary_value_residuals(solution, interior, boundary))

    scipy_result = least_squares(lambda z: residual(torch.from_numpy(z)).detach().numpy(),
                                 theta.numpy(), jac=lambda z: jacobian(torch.from_numpy(z)).numpy(),
                                 method="lm", max_nfev=150)
    own, _, stats, _ = solve_nls("LM", theta, residual, 150, jacobian_at=jacobian)
    for name, z, status in (("SciPy LM", torch.from_numpy(scipy_result.x), scipy_result.message),
                            ("PINN LM", own, stats["stop_reason"])):
        r = residual(z).detach()
        report_step(name, "final", training_loss(r).item(), solution_at_parameters(model, z), z.dtype)
        print(f"{name} Poisson final: gradient_inf={(jacobian(z).T @ r).abs().max().item():.3e}, stop={status}")


def verify_nonzero_residual():
    def residual(z):
        x = z[0]
        return torch.stack((x, 1 + x.square()))

    start = torch.tensor([1.0], dtype=torch.float64)
    for method in ("GN", "LM"):
        z, _, stats, _ = solve_nls(method, start, residual, 100, jacobian_at=jacrev(residual))
        torch.testing.assert_close(z, torch.zeros_like(z), atol=1e-7, rtol=0)
        if abs(stats["loss"] - 0.5) > 1e-14:
            raise AssertionError(stats)
        print(f"Nonzero residual {method}: x={z.item():.3e}, loss={stats['loss']:.12g}, "
              f"stop={stats['stop_reason']}")


def check_lm_directions(jacobian, residual):
    model = lm_svd_model(jacobian, residual)
    identity = torch.eye(jacobian.shape[1], dtype=jacobian.dtype)
    for damping in (1e-4, 1e-2, 1.0):
        qr = levenberg_marquardt_direction(jacobian, residual, damping, identity)
        torch.testing.assert_close(lm_filtered_step(model, damping), qr, atol=1e-9, rtol=1e-8)


def make_model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(1, 20),
        nn.Tanh(),
        nn.Linear(20, 20),
        nn.Tanh(),
        nn.Linear(20, 1),
    ).to(dtype=torch.float64)


def residuals_for_problem(problem):
    cubic_coefficient = 1.0 if problem == "cubic" else 0.0
    print(f"Problem: {problem} (alpha={cubic_coefficient:g})")
    return partial(boundary_value_residuals, cubic_coefficient=cubic_coefficient)


def benchmark_environment():
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Windows":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    try:
        numpy_version = version("numpy")
    except PackageNotFoundError:
        numpy_version = "unavailable"
    return dict(os=platform.platform(), cpu=cpu, python_version=platform.python_version(),
                torch_version=torch.__version__, numpy_version=numpy_version,
                torch_threads=torch.get_num_threads(), torch_build=" ".join(torch.__config__.show().split()))


def run_benchmark(
    problems, seeds, interior, boundary, seconds, output, history_output=None, *,
    collect_history=False, jacobian_mode="vectorized", target_error=None, nls_only=False, spectrum_output=None,
):
    environment = benchmark_environment()
    fields = (
        "problem", "seed", "method", "budget_seconds", "elapsed_seconds", "steps",
        "loss", "relative_l2", "max_error", "stop_reason",
        "residual_evaluations", "trial_evaluations", "jacobian_evaluations",
        "jacobian_mode", "jacobian_seconds", "linear_solve_seconds", "trial_residual_seconds",
        "wall_seconds", "monitor_seconds", "gradient_inf", "target_error", "target_seconds", "target_step", *environment,
    )
    if history_output is not None and Path(history_output).exists():
        raise FileExistsError(history_output)
    if spectrum_output and Path(spectrum_output).exists():
        raise FileExistsError(spectrum_output)
    trajectories = {}
    with ExitStack() as files:
        results = files.enter_context(open(output, "x", newline="", encoding="utf-8"))
        writer = csv.DictWriter(results, fieldnames=fields)
        writer.writeheader()
        results.flush()
        if history_output is not None:
            history_file = files.enter_context(open(history_output, "x", newline="", encoding="utf-8"))
            history_writer = csv.writer(history_file)
            history_writer.writerow(("problem", "seed", "method", "step", "elapsed_seconds", "loss"))
            history_file.flush()
        spectra = None
        if spectrum_output:
            spectra = csv.writer(files.enter_context(open(spectrum_output, "x", newline="", encoding="utf-8")))
            spectra.writerow(("problem", "seed", "method", "index", "singular_value", "cutoff", "rank", "effective_condition"))
        for problem in problems:
            residuals = residuals_for_problem(problem)
            alpha = float(problem == "cubic")
            initial = make_model(seeds[0])
            verify(initial, interior, boundary, residuals,
                   make_vectorized_jacobian(initial, interior, boundary, alpha))
            for seed in seeds:
                model = make_model(seed)
                jacobian_at = (make_vectorized_jacobian(model, interior, boundary, alpha)
                               if jacobian_mode == "vectorized" else None)
                def record_spectrum(label, theta):
                    matrix = make_vectorized_jacobian(model, interior, boundary, alpha)(theta)
                    values = torch.linalg.svdvals(matrix)
                    cutoff = max(matrix.shape) * torch.finfo(matrix.dtype).eps * values[0].item()
                    retained = values[values > cutoff]
                    condition = (values[0] / retained[-1]).item() if retained.numel() else None
                    spectra.writerows((problem, seed, label, j, value, cutoff, retained.numel(), condition)
                                      for j, value in enumerate(values.tolist(), 1))

                save_spectrum = spectra is not None and seed == seeds[0]
                if save_spectrum:
                    record_spectrum("initial", torch.cat([p.detach().flatten() for p in model.parameters()]))
                for method in (("GN", "LM") if nls_only else ("Adam", "GN", "LM")):
                    print(f"Benchmark: {problem}, seed={seed}, method={method}, budget={seconds:g} s")
                    history = [] if collect_history or history_output is not None else None
                    target = AccuracyTarget(target_error, interior.dtype) if target_error is not None else None
                    callback = partial(record_spectrum, method) if save_spectrum else None
                    if method == "Adam":
                        metrics = run_adam(
                            deepcopy(model), interior, boundary, None, residuals,
                            seconds=seconds, history=history, target=target, final_callback=callback,
                        )
                    else:
                        metrics = run_least_squares(
                            method, model, interior, boundary, None, residuals,
                            seconds=seconds, history=history, jacobian_at=jacobian_at, target=target, final_callback=callback,
                        )
                    writer.writerow({
                        "problem": problem, "seed": seed, "method": method,
                        "budget_seconds": seconds, "jacobian_mode": jacobian_mode if method != "Adam" else "",
                        "target_error": target_error, "target_seconds": target.first_seconds if target else None,
                        "target_step": target.first_step if target else None, **metrics, **environment,
                    })
                    results.flush()
                    if history_output is not None:
                        history_writer.writerows((problem, seed, method, *row) for row in history)
                        history_file.flush()
                    if collect_history:
                        trajectories[problem, seed, method] = history
    print(f"Results saved to {output}")
    with open(output, newline="", encoding="utf-8") as summary:
        rows = list(csv.DictReader(summary))
    for problem in problems:
        for method in ("Adam", "GN", "LM"):
            group = [r for r in rows if r["problem"] == problem and r["method"] == method]
            if not group:
                continue
            error = median(100 * float(r["relative_l2"]) for r in group)
            print(f"{problem} {method}: median final E2={error:.5g}%")
            if target_error is not None:
                hits = [float(r["target_seconds"]) for r in group if r["target_seconds"]]
                print(f"  E2 < {target_error:g}: {len(hits)}/{len(group)} observed")
            if method != "Adam":
                for field in ("jacobian_seconds", "linear_solve_seconds", "trial_residual_seconds"):
                    fraction = median(float(r[field]) / float(r["elapsed_seconds"]) for r in group)
                    print(f"  {field}: median share={100*fraction:.2f}%")
    if history_output is not None:
        print(f"Training history saved to {history_output}")
    return trajectories


def read_training_history(path):
    trajectories = {}
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"problem", "seed", "method", "step", "elapsed_seconds", "loss"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Expected a training-history CSV generated with --history.")
        for row in reader:
            key = row["problem"], int(row["seed"]), row["method"]
            point = int(row["step"]), float(row["elapsed_seconds"]), float(row["loss"])
            trajectories.setdefault(key, []).append(point)
    for series in trajectories.values():
        series.sort()
    return trajectories


def plot_training_history(trajectories, output=None, *, show=False, axis="time", seed=None):
    if seed is not None:
        trajectories = {key: series for key, series in trajectories.items() if key[1] == seed}
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    styles = {
        "Adam": ("Adam", "#176b8a", "-"),
        "GN": ("Gauss-Newton", "#a65724", "--"),
        "LM": ("Levenberg-Marquardt", "#237a57", "-."),
    }
    problems = {"poisson": "Poisson problem", "cubic": "Cubic problem"}
    pairs = sorted({(problem, seed) for problem, seed, _ in trajectories},
                   key=lambda pair: (pair[1], pair[0] != "poisson", pair[0]))
    if not pairs:
        raise ValueError("The training history contains no recorded updates or initial states.")

    columns = min(2, len(pairs))
    rows = (len(pairs) + columns - 1) // columns
    height = 2.8 * rows + 1.1
    fig, axes = plt.subplots(rows, columns, figsize=(4.5 * columns, height), squeeze=False, sharey=True)
    losses = [loss for series in trajectories.values() for _, _, loss in series if isfinite(loss)]
    positive_losses = [loss for loss in losses if loss > 0]
    plotted_methods = set()
    for ax, (problem, seed) in zip(axes.flat, pairs):
        for method, (_, color, linestyle) in styles.items():
            series = trajectories.get((problem, seed, method), ())
            if not series:
                continue
            steps, times, values = zip(*series)
            coordinates = times if axis == "time" else steps
            ax.step(coordinates, values, where="post", color=color, linestyle=linestyle,
                    marker="o" if len(series) == 1 else None, linewidth=1.6)
            plotted_methods.add(method)
        ax.set_title(f"{problems.get(problem, problem)} | seed={seed}", loc="left", fontsize=11)
        if positive_losses:
            if min(losses) > 0:
                ax.set_yscale("log")
            else:
                ax.set_yscale("symlog", linthresh=min(positive_losses))
        ax.set_xlim(left=0)
        ax.grid(True, alpha=0.25)
        ax.set_axisbelow(True)
    for ax in list(axes.flat)[len(pairs):]:
        ax.set_axis_off()
    if not plotted_methods:
        plt.close(fig)
        raise ValueError("The training history contains no Adam, GN, or LM records.")

    fig.suptitle("Training loss over time" if axis == "time" else "Training loss by accepted update",
                 fontsize=15, fontweight="bold")
    fig.supylabel("Training loss")
    fig.supxlabel("Elapsed training time (s)" if axis == "time" else "Accepted update", y=0.51 / height)
    handles = [Line2D([], [], label=label, color=color, linestyle=linestyle, linewidth=1.6)
               for method, (label, color, linestyle) in styles.items() if method in plotted_methods]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.07 / height),
               ncol=min(3, len(handles)), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0.02, 0.68 / height, 0.99, 1 - 0.28 / height))
    if output is not None:
        image_format = Path(output).suffix.lower().lstrip(".")
        with open(output, "xb") as file:
            fig.savefig(file, format=image_format, dpi=180)
        print(f"Convergence plot saved to {output}")
    if show:
        plt.show()
    plt.close(fig)


def read_benchmark_plot_data(path):
    groups = {}
    budgets = set()
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = {"problem", "seed", "method", "budget_seconds", "relative_l2",
                   "trial_evaluations", "steps"}
        if not columns.issubset(reader.fieldnames or ()):
            raise ValueError("Use a benchmark summary CSV containing relative_l2 and trial_evaluations.")
        for row in reader:
            problem, method = row["problem"], row["method"]
            if problem not in ("poisson", "cubic") or method not in ("Adam", "GN", "LM"):
                raise ValueError(f"Unsupported benchmark row for {problem} and {method}.")
            error = 100 * float(row["relative_l2"])
            trials, steps = int(row["trial_evaluations"]), int(row["steps"])
            budget = float(row["budget_seconds"])
            if not isfinite(error) or error < 0 or min(trials, steps) < 0:
                raise ValueError("The benchmark CSV contains invalid errors or update counts.")
            if method != "Adam" and trials < steps:
                raise ValueError("Trial evaluations must cover all accepted GN and LM updates.")
            if not isfinite(budget) or budget <= 0:
                raise ValueError("The benchmark time budget must be positive and finite.")
            group = groups.setdefault((problem, method), {})
            seed = int(row["seed"])
            if seed in group:
                raise ValueError(f"Duplicate benchmark row for {problem}, {method}, seed {seed}.")
            group[seed] = error, trials, steps
            budgets.add(budget)
    if len(budgets) != 1:
        raise ValueError("The benchmark CSV must contain runs at one common time budget.")
    return groups, budgets.pop()


def plot_benchmark_summary(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    groups, budget = read_benchmark_plot_data(path)
    names = {"Adam": "Adam", "GN": "Gauss-Newton", "LM": "Levenberg-Marquardt"}
    colors = {"Adam": "#176b8a", "GN": "#a65724", "LM": "#237a57"}
    problems = {"poisson": "Poisson problem", "cubic": "Cubic problem"}
    selected = [problem for problem in problems if any(key[0] == problem for key in groups)]
    outputs = [path.with_name(f"{path.stem}_{kind}.pdf") for kind in ("errors", "trials")]
    for output in outputs:
        if output.exists():
            raise FileExistsError(f"{output} already exists.")

    figure, axes = plt.subplots(1, len(selected), figsize=(4.45 * len(selected), 4.35),
                                sharey=True, squeeze=False)
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.24, top=0.83, wspace=0.16)
    figure.suptitle(f"Accuracy at a {budget:g}-second training budget", fontweight="bold", fontsize=15)
    error_values = [error for group in groups.values() for error, _, _ in group.values()]
    if min(error_values) > 0:
        axes[0, 0].set_yscale("log")
    for ax, problem in zip(axes[0], selected):
        ax.set_title(problems[problem], loc="left")
        ax.grid(axis="y", alpha=0.25)
        paired = {}
        for index, method in enumerate(names):
            group = groups.get((problem, method), {})
            values = [group[seed][0] for seed in sorted(group)]
            if values:
                offsets = [0.30 * (i / max(len(values) - 1, 1) - 0.5)
                           for i in range(len(values))]
                positions = [index + offset for offset in offsets] if len(values) > 1 else [index]
                for seed, x, y in zip(sorted(group), positions, values):
                    paired.setdefault(seed, []).append((x, y))
                ax.scatter(positions, values, color=colors[method], zorder=3, s=28)
                ax.hlines(median(values), index - 0.24, index + 0.24, color="#132337", lw=1.7,
                          zorder=4)
        for points in paired.values():
            if len(points) > 1:
                x, y = zip(*points)
                ax.plot(x, y, color="#778797", lw=0.8, alpha=0.6, zorder=2)
        ax.set_xticks(range(len(names)), ("Adam", "Gauss-Newton", "Levenberg-\nMarquardt"))
        ax.set_xlim(-0.45, 2.45)
    axes[0, 0].set_ylabel(r"Relative $L_2$ error (%)")
    figure.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color="#526882", label="Individual run"),
        Line2D([], [], color="#778797", lw=0.8, label="Same seed"),
        Line2D([], [], color="#132337", label="Median"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.035), frameon=False, ncol=3)

    trials_figure, trials_ax = plt.subplots(figsize=(7.8, 4.3))
    trials_figure.subplots_adjust(left=0.17, right=0.97, bottom=0.22, top=0.84)
    trials_figure.suptitle("Trial evaluations per accepted update", fontweight="bold", fontsize=15)
    largest_ratio = 0.0
    for index, problem in enumerate(selected):
        for offset, method in ((-0.18, "GN"), (0.18, "LM")):
            group = groups.get((problem, method), {})
            if not group:
                continue
            total_trials = sum(trials for _, trials, _ in group.values())
            total_steps = sum(steps for _, _, steps in group.values())
            ratio = total_trials / total_steps if total_steps else 0.0
            largest_ratio = max(largest_ratio, ratio)
            x = index + offset
            trials_ax.bar(x, ratio, width=0.31, color=colors[method], zorder=3)
            label = f"{ratio:.2f}\n({total_trials} / {total_steps})" if total_steps else "No updates"
            trials_ax.annotate(label, (x, ratio), xytext=(0, 4), textcoords="offset points",
                               ha="center", fontsize=9)
    trials_ax.set_ylim(0.0, max(1.0, 1.24 * largest_ratio))
    trials_ax.set_ylabel("Trial evaluations / accepted updates")
    trials_ax.set_xticks(range(len(selected)), [problems[problem] for problem in selected])
    trials_ax.set_xlim(-0.55, len(selected) - 0.45)
    trials_ax.set_axisbelow(True)
    trials_ax.grid(axis="y", alpha=0.25)
    trials_figure.legend(handles=[Patch(color=colors[m], label=names[m]) for m in ("GN", "LM")],
                         loc="lower center", bbox_to_anchor=(0.5, 0.035), frameon=False, ncol=2)

    for fig, output in zip((figure, trials_figure), outputs):
        with output.open("xb") as file:
            fig.savefig(file, format="pdf")
        plt.close(fig)
        print(f"Benchmark plot saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("poisson", "cubic", "both"), default="poisson")
    parser.add_argument("--adam-steps", type=int, default=0, help="run Adam after verification")
    parser.add_argument("--gn-steps", type=int, default=0, help="maximum accepted Gauss-Newton steps")
    parser.add_argument("--lm-steps", type=int, default=0, help="maximum accepted Levenberg-Marquardt steps")
    parser.add_argument("--benchmark-seconds", type=float, help="time budget per method and seed")
    parser.add_argument("--nls-only", action="store_true", help="benchmark GN and LM only")
    parser.add_argument("--spectra", help="save initial and final spectra for the first benchmark seed")
    parser.add_argument("--jacobian", choices=("rowwise", "vectorized"), default="vectorized",
                        help="Jacobian assembly for GN and LM (default: vectorized)")
    parser.add_argument("--target-error", type=float, help="track first relative L2 below this fraction (e.g. 0.01)")
    parser.add_argument("--compare-scipy-pinn", action="store_true", help="independent LM check on Poisson at seed 0")
    parser.add_argument("--verify-scipy", action="store_true", help="also compare the Rosenbrock result with SciPy LM")
    parser.add_argument("--profile-jacobian", action="store_true",
                        help="time both Jacobians at seed 0 outside a training benchmark")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="benchmark seeds")
    parser.add_argument("--output", default="benchmark_results.csv", help="new CSV for benchmark results")
    parser.add_argument("--history", help="new CSV for the initial loss and loss after each accepted update")
    parser.add_argument("--plot", help="save the convergence plot as a new PDF or PNG")
    parser.add_argument("--plot-seed", type=int, help="show only this initialization in convergence plots")
    parser.add_argument("--plot-axis", choices=("time", "steps"), default="time")
    parser.add_argument("--show-plot", action="store_true", help="open the convergence plot in a window")
    parser.add_argument("--plot-history", help="plot a previously saved history CSV")
    parser.add_argument("--plot-benchmark", type=Path, help="build the two summary PDFs from a benchmark CSV")
    args = parser.parse_args()
    step_limits = (args.adam_steps, args.gn_steps, args.lm_steps)
    wants_plot = args.plot is not None or args.show_plot
    if (args.nls_only or args.spectra) and args.benchmark_seconds is None:
        parser.error("--nls-only and --spectra require --benchmark-seconds")
    if args.spectra and Path(args.spectra).resolve() in {Path(p).resolve() for p in (args.output, args.history, args.plot) if p}:
        parser.error("--spectra requires its own output file")
    if args.profile_jacobian and (args.benchmark_seconds is not None or args.plot_history or args.plot_benchmark):
        parser.error("--profile-jacobian is a separate diagnostic. Use it with --problem.")
    if args.target_error is not None and (args.benchmark_seconds is None
            or not isfinite(args.target_error) or args.target_error <= 0):
        parser.error("--target-error requires a positive finite fraction and --benchmark-seconds")
    if min(step_limits) < 0:
        parser.error("step limits must be nonnegative")
    if args.plot_benchmark is not None:
        if args.benchmark_seconds is not None or any(step_limits) or args.history is not None:
            parser.error("--plot-benchmark reads an existing CSV. Omit training options.")
        if args.plot_history is not None or wants_plot:
            parser.error("Run --plot-benchmark separately from convergence plotting.")
    if args.history is not None:
        if args.benchmark_seconds is None:
            parser.error("--history requires --benchmark-seconds")
        if Path(args.output).resolve() == Path(args.history).resolve():
            parser.error("--output and --history must name different files")
    if args.benchmark_seconds is not None:
        if not isfinite(args.benchmark_seconds) or args.benchmark_seconds <= 0:
            parser.error("--benchmark-seconds must be positive and finite")
        if any(step_limits):
            parser.error("choose either step limits or a benchmark time budget")
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("benchmark seeds must be distinct")
    if args.plot_history is not None:
        if not wants_plot:
            parser.error("--plot-history requires --plot or --show-plot")
        if args.benchmark_seconds is not None or any(step_limits):
            parser.error("--plot-history uses an existing CSV. Omit the training options.")
    if wants_plot or args.plot_benchmark is not None:
        if wants_plot and args.plot_history is None and args.benchmark_seconds is None:
            parser.error("plotting requires --benchmark-seconds or --plot-history")
        if args.plot is not None:
            plot_path = Path(args.plot)
            if plot_path.suffix.lower() not in (".pdf", ".png"):
                parser.error("--plot must have a .pdf or .png extension")
            used_paths = (args.output, args.history, args.plot_history)
            if any(path is not None and Path(path).resolve() == plot_path.resolve() for path in used_paths):
                parser.error("--plot must name a separate file")
            if plot_path.exists():
                parser.error(f"{plot_path} already exists. Choose a new filename.")
        try:
            import matplotlib
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            parser.error("Plotting requires Matplotlib. Install it with python -m pip install matplotlib.")
    if args.plot_benchmark is not None:
        try:
            plot_benchmark_summary(args.plot_benchmark)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if args.plot_history is not None:
        try:
            trajectories = read_training_history(args.plot_history)
            plot_training_history(trajectories, args.plot, show=args.show_plot, axis=args.plot_axis, seed=args.plot_seed)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return

    torch.set_num_threads(1)
    try:
        verify_solvers(args.verify_scipy)
        verify_nonzero_residual()
    except ModuleNotFoundError as error:
        if error.name != "scipy":
            raise
        parser.error("--verify-scipy requires SciPy. Install it with python -m pip install scipy.")
    grid = torch.linspace(0.0, 1.0, INTERIOR_POINTS + 2, dtype=torch.float64)
    interior = grid[1:-1].reshape(-1, 1)
    boundary = grid[[0, -1]].reshape(-1, 1)
    problems = ("poisson", "cubic") if args.problem == "both" else (args.problem,)
    if args.compare_scipy_pinn:
        try:
            compare_pinn_scipy(make_model(0), interior, boundary)
        except ModuleNotFoundError as error:
            if error.name != "scipy":
                raise
            parser.error("--compare-scipy-pinn requires scipy")
    if args.benchmark_seconds is not None:
        try:
            trajectories = run_benchmark(
                problems, args.seeds, interior, boundary, args.benchmark_seconds,
                args.output, args.history, collect_history=wants_plot,
                jacobian_mode=args.jacobian, target_error=args.target_error,
                nls_only=args.nls_only, spectrum_output=args.spectra,
            )
            if wants_plot:
                plot_training_history(trajectories, args.plot, show=args.show_plot, axis=args.plot_axis, seed=args.plot_seed)
        except FileExistsError as error:
            path = error.filename if error.filename is not None else args.history
            parser.error(f"{path} already exists. Choose a new filename.")
        return

    for problem in problems:
        model = make_model(0)
        residuals = residuals_for_problem(problem)
        vectorized = make_vectorized_jacobian(model, interior, boundary, float(problem == "cubic"))
        verify(model, interior, boundary, residuals, vectorized)
        if args.profile_jacobian:
            profile_jacobian(model, interior, boundary, residuals, vectorized)
        jacobian_at = vectorized if args.jacobian == "vectorized" else None
        if args.adam_steps:
            run_adam(deepcopy(model), interior, boundary, args.adam_steps, residuals)
        if args.gn_steps:
            run_least_squares("GN", model, interior, boundary, args.gn_steps, residuals, jacobian_at=jacobian_at)
        if args.lm_steps:
            run_least_squares("LM", model, interior, boundary, args.lm_steps, residuals, jacobian_at=jacobian_at)


if __name__ == "__main__":
    main()
