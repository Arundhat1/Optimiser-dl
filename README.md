# Optimiser Convergence Visualiser

A from-scratch NumPy implementation and experimental study of classical and adaptive optimisation algorithms used in machine learning.

The project implements SGD, Momentum, Adagrad, RMSProp, and Adam without relying on autograd frameworks such as PyTorch or TensorFlow. It includes analytical gradient derivations, numerical gradient verification, convergence experiments, and learning-rate sensitivity analysis on standard optimisation benchmarks.

## Features

* SGD implemented from scratch
* Momentum implemented from scratch
* Adagrad implemented from scratch
* RMSProp implemented from scratch
* Adam implemented from scratch
* Numerical gradient checking via finite differences
* Rosenbrock and Beale benchmark functions
* Learning-rate sensitivity sweeps
* Convergence and divergence tracking
* Trajectory recording for visualisation

## Project Structure

```text
optimiser-dl/
│
├── optimizers.py
├── functions.py
├── experiments.py
├── test_all.py
│
├── lr_sweep_results.csv
└── rosenbrock_trajectories.npz
```

## Benchmark Functions

### Rosenbrock Function

A classic optimisation benchmark with a narrow curved valley that exposes issues related to ill-conditioning and optimisation stability.

### Beale Function

A non-convex benchmark with steep gradients and multiple regions of varying curvature.

## Implemented Optimisers

### SGD

Standard gradient descent update:

θ ← θ − α∇f(θ)

### Momentum

Accumulates an exponentially weighted moving average of gradients to reduce oscillation and accelerate convergence.

### Adagrad

Uses per-parameter adaptive learning rates based on accumulated squared gradients.

### RMSProp

Introduces an exponentially decaying average of squared gradients to avoid Adagrad's aggressive learning-rate decay.

### Adam

Combines momentum and adaptive learning-rate scaling with bias correction.

## Verification

Analytical gradients are verified against numerical gradients using central finite differences.

Implemented checks include:

* Rosenbrock gradient verification
* Beale gradient verification
* Momentum attenuation under oscillating gradients
* Momentum vs SGD convergence comparison
* Adagrad accumulator behaviour
* Adam bias correction validation
* Optimiser state reset behaviour

## Experimental Results

### Learning-Rate Stability

Learning-rate sweep across 13 logarithmically spaced values:

* SGD diverges at learning rates ≥ 0.00316
* Adam remains stable up to learning rate = 0.1
* Adam exhibits a substantially wider stable learning-rate region than SGD
* Adagrad remains stable but converges slowly due to monotonically shrinking effective learning rates

### Ill-Conditioned Quadratic Benchmark

Momentum achieved approximately 5.2× faster convergence than SGD:

* SGD: 1536 iterations
* Momentum: 298 iterations

### Rosenbrock Benchmark

Representative run:

* Momentum converged in 2565 iterations
* Adam converged in 4146 iterations
* SGD failed to satisfy the convergence criterion within 10000 iterations

## Running Experiments

Run tests:

```bash
python test_all.py
```

Run benchmarks:

```bash
python experiments.py
```

Outputs:

* `lr_sweep_results.csv`
* `rosenbrock_trajectories.npz`

## Future Work

* Multi-seed statistical evaluation
* Additional benchmark functions
* Visualisation of optimisation trajectories
* Learning-rate sensitivity heatmaps
* Failure-mode analysis
* Noise robustness experiments

## Technologies

* Python
* NumPy
* Pandas
* Matplotlib

```
```
