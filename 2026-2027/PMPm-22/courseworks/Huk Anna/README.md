# pinn-nonlinear-least-squares
Nonlinear least-squares optimization for physics-informed neural networks: Gauss–Newton and Levenberg–Marquardt methods, Jacobian vectorization, and numerical experiments.

# Nonlinear Least-Squares Methods for PINN Training

This repository contains the computational implementation
and numerical experiments developed as part of a course
paper on nonlinear least-squares optimization for
physics-informed neural networks (PINNs).

The project establishes a foundation for further research
within a master's thesis.

## Research objectives

- Formulate PINN training as a nonlinear least-squares problem.
- Implement Gauss–Newton and Levenberg–Marquardt optimization.
- Investigate vectorized Jacobian construction.
- Improve the efficiency of repeated LM damping trials
  through SVD reuse.
- Compare optimization methods under a common computational
  budget.

## Implemented methods

- Adam
- Gauss–Newton with Armijo backtracking
- Levenberg–Marquardt with adaptive damping
- Rowwise Jacobian construction
- Vectorized Jacobian construction using `jacrev` and `vmap`
- SVD-based linear subproblem solution

## Test problems

The numerical experiments consider two one-dimensional
boundary-value problems:

1. Poisson equation.
2. Nonlinear equation with a cubic reaction term.

Both problems have the analytical solution

$$
u(x)=\sin(\pi x), \qquad x\in[0,1].
$$

The PINN architecture consists of two hidden layers
with 20 neurons each and hyperbolic tangent activation
functions.

## Experimental design

- Network architecture: 1–20–20–1
- Trainable parameters: 481
- Interior collocation points: 500
- Boundary points: 2
- Evaluation points: 1001
- Random seeds: 0, 1, 2, 3, 4
- Optimization budget: 60 seconds per run
- Numerical precision: Float64
- Computing device: CPU

The main experiment consists of 30 training runs.
The control experiment consists of 20 training runs.

## Main results

The vectorized Jacobian implementation accelerated
Jacobian construction by factors of 117.10 and 127.56
for the Poisson and cubic problems, respectively.

Gauss–Newton achieved the lowest final solution error,
while Levenberg–Marquardt reached a relative error below
1% in the shortest median time.

### Median final relative L2 error (%)

| Problem | Adam | Gauss–Newton | Levenberg–Marquardt |
|---|---:|---:|---:|
| Poisson | 1.055e-2 | 1.978e-9 | 1.465e-5 |
| Cubic | 2.919e-3 | 1.479e-9 | 1.935e-5 |

These results are specific to the investigated problems,
network architecture, and computational environment.

## Installation

Python 3.12 was used for the numerical experiments.

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the experiments

### Numerical verification

```bash
python pinn_poisson.py --problem both
```

### Main experiment

```bash
python pinn_poisson.py --problem both --jacobian vectorized --benchmark-seconds 60 --seeds 0 1 2 3 4 --target-error 0.01 --output main_60s.csv --history main_history.csv --spectra main_spectra.csv
```

### Control experiment

```bash
python pinn_poisson.py --problem both --jacobian rowwise --nls-only --benchmark-seconds 60 --seeds 0 1 2 3 4 --target-error 0.01 --output rowwise_60s.csv
```

### Computational profiling

```bash
python pinn_poisson.py --problem both --profile-jacobian
```

The program protects existing output files from being
overwritten. Use new filenames when repeating experiments.

## Visualization

The figures can be reproduced from the saved experimental
data without repeating the training experiments.

```bash
python pinn_poisson.py --plot-benchmark results/main_60s.csv
```

```bash
python pinn_poisson.py --plot-history results/main_history.csv --plot-axis time --plot-seed 0 --plot convergence_time.pdf
```

```bash
python pinn_poisson.py --plot-history results/main_history.csv --plot-axis steps --plot-seed 0 --plot convergence_iterations.pdf
```

## Repository structure

- `pinn_poisson.py` — computational implementation.
- `requirements.txt` — Python dependencies.
- `results/` — experimental data and profiling results.
- `figures/` — numerical visualizations.

## Computational environment

The reported experiments were performed using:

- Windows 10
- Intel Core i5-6200U CPU @ 2.30 GHz
- Python 3.12.0
- PyTorch 2.15.0+cpu
- NumPy 1.26.2
- One PyTorch CPU thread

Execution times may vary depending on the hardware
and software environment.

## Future research

Possible extensions include higher-dimensional differential
equations, hybrid optimization strategies, adaptive
residual weighting, and matrix-free nonlinear
least-squares methods.
