
import time
import os
import numpy as np
import matplotlib.pyplot as plt
from fenics import *

set_log_level(LogLevel.ERROR)

OUT = "ns_output"
if not os.path.exists(OUT):
    os.makedirs(OUT)


# ----------------------------------------------------------------------
#  1. ДОСЛІДЖЕННЯ ЗБІЖНОСТІ НА ТОЧНОМУ РОЗВ'ЯЗКУ (MMS)
# ----------------------------------------------------------------------

def mms_convergence(nu=1.0, mesh_sizes=(8, 16, 32, 64)):
    print("\n=== 1. ЗБІЖНІСТЬ НА ТОЧНОМУ РОЗВ'ЯЗКУ (MMS) ===")
    print(f"nu = {nu}")

    h_vals, err_u, err_p = [], [], []

    for N in mesh_sizes:
        mesh = UnitSquareMesh(N, N)
        h_vals.append(1.0 / N)

        Ve = VectorElement("Lagrange", mesh.ufl_cell(), 2)
        Qe = FiniteElement("Lagrange", mesh.ufl_cell(), 1)
        W = FunctionSpace(mesh, Ve * Qe)

        x = SpatialCoordinate(mesh)

        # точний розв'язок у символьному вигляді
        u_ex_ufl = as_vector((sin(pi * x[0]) * cos(pi * x[1]),
                              -cos(pi * x[0]) * sin(pi * x[1])))
        p_ex_ufl = sin(pi * x[0]) * sin(pi * x[1])

        # права частина: f = -nu*lap(u) + (u.grad)u + grad(p)
        f = (-nu * div(grad(u_ex_ufl))
             + dot(u_ex_ufl, nabla_grad(u_ex_ufl))
             + grad(p_ex_ufl))

        w = Function(W)
        u, p = split(w)
        v, q = TestFunctions(W)

        F = (nu * inner(grad(u), grad(v)) * dx
             + inner(dot(u, nabla_grad(u)), v) * dx
             - p * div(v) * dx
             + q * div(u) * dx
             - inner(f, v) * dx)

        u_ex_expr = Expression(
            ("sin(pi*x[0])*cos(pi*x[1])", "-cos(pi*x[0])*sin(pi*x[1])"), degree=4)
        p_ex_expr = Expression("sin(pi*x[0])*sin(pi*x[1])", degree=4)

        bc_u = DirichletBC(W.sub(0), u_ex_expr, "on_boundary")
        bc_p = DirichletBC(W.sub(1), p_ex_expr,
                           "near(x[0], 0.0) && near(x[1], 0.0)", "pointwise")

        solve(F == 0, w, [bc_u, bc_p],
              solver_parameters={"newton_solver": {
                  "relative_tolerance": 1e-10,
                  "maximum_iterations": 30,
                  "linear_solver": "mumps"}})

        u_h, p_h = w.split(deepcopy=True)

        eu = errornorm(u_ex_expr, u_h, "L2")
        ep = errornorm(p_ex_expr, p_h, "L2")
        err_u.append(eu)
        err_p.append(ep)
        print(f"  N={N:3d}  h={1.0/N:.4f}  ||e_u||={eu:.3e}  ||e_p||={ep:.3e}")

    # емпіричні порядки збіжності
    print("\n  Емпіричні порядки збіжності:")
    print("  " + "-" * 44)
    print(f"  {'N':>5} {'порядок u':>14} {'порядок p':>14}")
    print("  " + "-" * 44)
    rates = []
    for i in range(1, len(mesh_sizes)):
        ru = np.log(err_u[i - 1] / err_u[i]) / np.log(2)
        rp = np.log(err_p[i - 1] / err_p[i]) / np.log(2)
        rates.append((mesh_sizes[i], ru, rp))
        print(f"  {mesh_sizes[i]:5d} {ru:14.3f} {rp:14.3f}")
    print("  " + "-" * 44)
    print("  Теоретичні:        3.000          2.000")

    # графік
    plt.figure(figsize=(7, 5.5))
    h = np.array(h_vals)
    plt.loglog(h, err_u, "o-", lw=2, ms=7, label=r"$\|u - u_h\|_{L^2}$")
    plt.loglog(h, err_p, "s-", lw=2, ms=7, label=r"$\|p - p_h\|_{L^2}$")
    plt.loglog(h, err_u[0] * (h / h[0]) ** 3, "k--", lw=1.2, label=r"$O(h^3)$")
    plt.loglog(h, err_p[0] * (h / h[0]) ** 2, "k:", lw=1.5, label=r"$O(h^2)$")
    plt.xlabel(r"крок сітки $h$", fontsize=12)
    plt.ylabel(r"норма похибки в $L^2$", fontsize=12)
    plt.title("Збіжність елементів Тейлора-Худа $P_2/P_1$", fontsize=13)
    plt.grid(True, which="both", ls="--", alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{OUT}/convergence_ns.png", dpi=300)
    plt.close()
    print(f"\n  Графік: {OUT}/convergence_ns.png")

    np.savetxt(f"{OUT}/convergence_data.csv",
               np.column_stack((h_vals, err_u, err_p)),
               delimiter=",", header="h,err_u,err_p", comments="")
    return rates


def solve_picard(mesh, Re, tol=1e-9, max_iter=60, verbose=True):
    nu = 1.0 / Re

    Ve = VectorElement("Lagrange", mesh.ufl_cell(), 2)
    Qe = FiniteElement("Lagrange", mesh.ufl_cell(), 1)
    W = FunctionSpace(mesh, Ve * Qe)

    bcs = cavity_bcs(W)

    w = Function(W)          # поточне наближення
    w_prev = Function(W)     # попереднє наближення

    u, p = TrialFunctions(W)
    v, q = TestFunctions(W)
    u_prev, _ = split(w_prev)

    a = (nu * inner(grad(u), grad(v)) * dx
         + inner(dot(u_prev, nabla_grad(u)), v) * dx
         - p * div(v) * dx
         + q * div(u) * dx)
    L = inner(Constant((0.0, 0.0)), v) * dx

    history = []
    t0 = time.time()
    for k in range(1, max_iter + 1):
        solve(a == L, w, bcs, solver_parameters={"linear_solver": "mumps"})
        diff = errornorm(w, w_prev, "L2", degree_rise=0)
        history.append(diff)
        if verbose:
            print(f"    Пікар {k:3d}:  ||w_k - w_(k-1)|| = {diff:.3e}")
        w_prev.assign(w)
        if diff < tol:
            break

    elapsed = time.time() - t0
    converged = history[-1] < tol
    return w, history, elapsed, converged


def solve_newton(mesh, Re, tol=1e-9, max_iter=30, w_init=None, verbose=True):
    nu = 1.0 / Re

    Ve = VectorElement("Lagrange", mesh.ufl_cell(), 2)
    Qe = FiniteElement("Lagrange", mesh.ufl_cell(), 1)
    W = FunctionSpace(mesh, Ve * Qe)

    bcs = cavity_bcs(W)

    w = Function(W)
    if w_init is not None:
        w.assign(interpolate(w_init, W))

    u, p = split(w)
    v, q = TestFunctions(W)

    F = (nu * inner(grad(u), grad(v)) * dx
         + inner(dot(u, nabla_grad(u)), v) * dx
         - p * div(v) * dx
         + q * div(u) * dx)

    J = derivative(F, w)

    problem = NonlinearVariationalProblem(F, w, bcs, J)
    solver = NonlinearVariationalSolver(problem)
    prm = solver.parameters["newton_solver"]
    prm["relative_tolerance"] = tol
    prm["absolute_tolerance"] = tol
    prm["maximum_iterations"] = max_iter
    prm["linear_solver"] = "mumps"
    prm["error_on_nonconvergence"] = False

    t0 = time.time()
    n_iter, converged = solver.solve()
    elapsed = time.time() - t0

    if verbose:
        status = "збігся" if converged else "НЕ ЗБІГСЯ"
        print(f"    Ньютон: {n_iter} ітерацій, {status}, {elapsed:.2f} с")

    return w, n_iter, elapsed, converged


def cavity_bcs(W):
    lid = Expression(("1.0", "0.0"), degree=1)

    bc_lid = DirichletBC(W.sub(0), lid,
                         "on_boundary && near(x[1], 1.0)")
    bc_walls = DirichletBC(W.sub(0), Constant((0.0, 0.0)),
                           "on_boundary && (near(x[0], 0.0) || "
                           "near(x[0], 1.0) || near(x[1], 0.0))")
    bc_p = DirichletBC(W.sub(1), Constant(0.0),
                       "near(x[0], 0.0) && near(x[1], 0.0)", "pointwise")
    return [bc_lid, bc_walls, bc_p]


def compare_linearizations(N=48, Re_list=(100, 400, 1000, 2000)):
    print("\n=== 2. ПОРІВНЯННЯ МЕТОДІВ ЛІНЕАРИЗАЦІЇ ===")
    print(f"Сітка {N}x{N}, елементи P2/P1\n")

    mesh = UnitSquareMesh(N, N)
    rows = []

    for Re in Re_list:
        print(f"  Re = {Re}")

        print("    -- Пікар --")
        _, hist_p, t_p, conv_p = solve_picard(mesh, Re, verbose=False)
        n_p = len(hist_p)
        print(f"    Пікар:  {n_p} ітерацій, "
              f"{'збігся' if conv_p else 'НЕ ЗБІГСЯ'}, {t_p:.2f} с")

        print("    -- Ньютон (з нульового наближення) --")
        _, n_n, t_n, conv_n = solve_newton(mesh, Re, verbose=False)
        print(f"    Ньютон: {n_n} ітерацій, "
              f"{'збігся' if conv_n else 'НЕ ЗБІГСЯ'}, {t_n:.2f} с")

        rows.append((Re, n_p, t_p, conv_p, n_n, t_n, conv_n))
        print()

    # зведена таблиця
    print("  " + "=" * 72)
    print(f"  {'Re':>6} | {'Пікар: іт.':>11} {'час, с':>8} {'збіжн.':>7} | "
          f"{'Ньютон: іт.':>12} {'час, с':>8} {'збіжн.':>7}")
    print("  " + "=" * 72)
    for Re, n_p, t_p, c_p, n_n, t_n, c_n in rows:
        print(f"  {Re:6d} | {n_p:11d} {t_p:8.2f} {'так' if c_p else 'НІ':>7} | "
              f"{n_n:12d} {t_n:8.2f} {'так' if c_n else 'НІ':>7}")
    print("  " + "=" * 72)

    with open(f"{OUT}/linearization_comparison.csv", "w") as fh:
        fh.write("Re,picard_iter,picard_time,picard_conv,"
                 "newton_iter,newton_time,newton_conv\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")

    return rows



def cavity_flow(N=64, Re_list=(100, 400, 1000)):
    print("\n=== 3. ТЕЧІЯ В КАВЕРНІ ===")
    print(f"Сітка {N}x{N}\n")

    mesh = UnitSquareMesh(N, N)
    w_prev = None
    results = {}

    for Re in Re_list:
        print(f"  Re = {Re}")
        w, n_iter, t, conv = solve_newton(mesh, Re, w_init=w_prev, verbose=False)
        print(f"    Ньютон: {n_iter} ітерацій, "
              f"{'збігся' if conv else 'НЕ ЗБІГСЯ'}, {t:.2f} с")

        if not conv:
            print(f"    Ньютон не збігся, переходимо на Пікара")
            w, hist, t, conv = solve_picard(mesh, Re, verbose=False)
            print(f"    Пікар: {len(hist)} ітерацій, {t:.2f} с")

        w_prev = w.copy(deepcopy=True)

        u_h, p_h = w.split(deepcopy=True)
        u_h.rename("Velocity", "velocity")
        p_h.rename("Pressure", "pressure")

        # перевірка нестисливості
        div_u = project(div(u_h), FunctionSpace(mesh, "CG", 1))
        print(f"    ||div u||_L2 = {norm(div_u, 'L2'):.3e}")

        # профілі вздовж центральних ліній
        s = np.linspace(0.0, 1.0, 201)
        ux_vert = np.array([u_h(0.5, yy)[0] for yy in s])   # u_x при x = 0.5
        uy_horiz = np.array([u_h(xx, 0.5)[1] for xx in s])  # u_y при y = 0.5

        np.savetxt(f"{OUT}/profile_Re{Re}.csv",
                   np.column_stack((s, ux_vert, uy_horiz)),
                   delimiter=",", header="s,ux_at_x05,uy_at_y05", comments="")

        with XDMFFile(f"{OUT}/cavity_Re{Re}.xdmf") as xdmf:
            xdmf.parameters["functions_share_mesh"] = True
            xdmf.write(u_h, 0)
            xdmf.write(p_h, 0)

        results[Re] = (s, ux_vert, uy_horiz)
        print()

    # зведений графік профілів
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for Re in Re_list:
        s, ux, uy = results[Re]
        axes[0].plot(ux, s, lw=2, label=f"Re = {Re}")
        axes[1].plot(s, uy, lw=2, label=f"Re = {Re}")

    axes[0].set_xlabel(r"$u_x$", fontsize=12)
    axes[0].set_ylabel(r"$y$", fontsize=12)
    axes[0].set_title(r"Профіль $u_x$ на лінії $x = 0.5$", fontsize=12)
    axes[0].grid(True, ls="--", alpha=0.6)
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].legend(fontsize=11)

    axes[1].set_xlabel(r"$x$", fontsize=12)
    axes[1].set_ylabel(r"$u_y$", fontsize=12)
    axes[1].set_title(r"Профіль $u_y$ на лінії $y = 0.5$", fontsize=12)
    axes[1].grid(True, ls="--", alpha=0.6)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(f"{OUT}/cavity_profiles.png", dpi=300)
    plt.close()
    print(f"  Графік: {OUT}/cavity_profiles.png")

    return results


def mesh_study(Re=1000, mesh_sizes=(32, 48, 64, 96)):
    print(f"\n=== 4. СІТКОВА НЕЗАЛЕЖНІСТЬ (Re = {Re}) ===\n")

    plt.figure(figsize=(7, 6))
    out = []

    for N in mesh_sizes:
        mesh = UnitSquareMesh(N, N)

        # продовження за Re для стійкості
        w = None
        for Re_step in [100, 400, Re] if Re > 400 else [100, Re]:
            w, n_it, t, conv = solve_newton(mesh, Re_step, w_init=w, verbose=False)

        u_h, _ = w.split(deepcopy=True)
        s = np.linspace(0, 1, 201)
        ux = np.array([u_h(0.5, yy)[0] for yy in s])

        u_min = ux.min()
        y_min = s[ux.argmin()]
        print(f"  N={N:3d}:  min(u_x) = {u_min:.5f} при y = {y_min:.4f}")
        out.append((N, u_min, y_min))

        plt.plot(ux, s, lw=1.8, label=f"{N}x{N}")

    plt.xlabel(r"$u_x$", fontsize=12)
    plt.ylabel(r"$y$", fontsize=12)
    plt.title(f"Сіткова незалежність, Re = {Re}", fontsize=13)
    plt.grid(True, ls="--", alpha=0.6)
    plt.axvline(0, color="k", lw=0.8)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{OUT}/mesh_study_Re{Re}.png", dpi=300)
    plt.close()

    np.savetxt(f"{OUT}/mesh_study_Re{Re}.csv", np.array(out),
               delimiter=",", header="N,min_ux,y_at_min", comments="")
    print(f"\n  Графік: {OUT}/mesh_study_Re{Re}.png")
    return out


if __name__ == "__main__":
    t_start = time.time()

    mms_convergence(nu=1.0)
    compare_linearizations(N=48, Re_list=(100, 400, 1000, 2000))
    cavity_flow(N=64, Re_list=(100, 400, 1000))
    mesh_study(Re=1000, mesh_sizes=(32, 48, 64, 96))

    print(f"\n{'=' * 60}")
    print(f"ВСЕ ГОТОВО. Загальний час: {time.time() - t_start:.1f} с")
    print(f"Результати у теці {OUT}/")
    print(f"{'=' * 60}")
