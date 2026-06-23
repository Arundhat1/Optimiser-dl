"""
optimizers.py
-------------
From-scratch NumPy implementations of optimisation algorithms.

Each optimiser is a class with:
    .step(params, grad) -> new_params
    .reset()
    .trajectory   (list of param vectors visited)
    .grad_norms   (list of ||grad|| at each step)
"""

import numpy as np


class BaseOptimizer:
    """Common bookkeeping shared by all optimisers."""

    def __init__(self, lr):
        if lr < 0:
            raise ValueError(f"lr must be >= 0, got {lr}")
        self.lr = lr
        self.iterations = 0
        self.trajectory = []
        self.grad_norms = []

    def _record(self, params, grad):
        self.trajectory.append(np.array(params, dtype=float).copy())
        self.grad_norms.append(float(np.linalg.norm(grad)))

    def reset(self):
        self.iterations = 0
        self.trajectory = []
        self.grad_norms = []

    @property
    def name(self):
        return self.__class__.__name__


class SGD(BaseOptimizer):
    """
    Vanilla gradient descent.

    theta_t = theta_{t-1} - lr * grad_t
    """

    def __init__(self, lr=0.01):
        super().__init__(lr)

    def step(self, params, grad):
        params_new = params - self.lr * grad
        self.iterations += 1
        self._record(params_new, grad)
        return params_new


class Momentum(BaseOptimizer):
    """
    SGD with classical momentum.

    v_t     = beta * v_{t-1} + grad_t
    theta_t = theta_{t-1} - lr * v_t

    Velocity is an exponentially weighted sum of past gradients.
    Consistent directions accelerate; oscillating directions are
    attenuated (steady-state amplitude shrinks by a factor 1/(1+beta)
    for perfectly alternating gradients).
    """

    def __init__(self, lr=0.01, beta=0.9):
        super().__init__(lr)
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"beta must be in [0,1), got {beta}")
        self.beta = beta
        self.v = None

    def step(self, params, grad):
        if self.v is None:
            self.v = np.zeros_like(params, dtype=float)

        self.v = self.beta * self.v + grad
        params_new = params - self.lr * self.v

        self.iterations += 1
        self._record(params_new, grad)
        return params_new

    def reset(self):
        super().reset()
        self.v = None


class Adagrad(BaseOptimizer):
    """
    Adagrad: per-parameter adaptive learning rate based on the
    cumulative sum of squared gradients.

    G_t     = G_{t-1} + grad_t^2          (elementwise)
    theta_t = theta_{t-1} - lr * grad_t / (sqrt(G_t) + eps)

    Parameters with historically large gradients get smaller
    effective learning rates; parameters with small gradients
    get relatively larger steps. G only grows, so the effective
    learning rate monotonically shrinks -> can stall on long runs.
    """

    def __init__(self, lr=0.01, eps=1e-8):
        super().__init__(lr)
        self.eps = eps
        self.G = None

    def step(self, params, grad):
        if self.G is None:
            self.G = np.zeros_like(params, dtype=float)

        self.G += grad ** 2
        params_new = params - self.lr * grad / (np.sqrt(self.G) + self.eps)

        self.iterations += 1
        self._record(params_new, grad)
        return params_new

    def reset(self):
        super().reset()
        self.G = None


class RMSProp(BaseOptimizer):
    """
    RMSProp: like Adagrad but uses an exponentially decaying
    average of squared gradients instead of a running sum,
    so the effective learning rate does not monotonically
    decay to zero.

    E_t     = decay * E_{t-1} + (1 - decay) * grad_t^2
    theta_t = theta_{t-1} - lr * grad_t / (sqrt(E_t) + eps)
    """

    def __init__(self, lr=0.01, decay=0.9, eps=1e-8):
        super().__init__(lr)
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must be in [0,1), got {decay}")
        self.decay = decay
        self.eps = eps
        self.E = None

    def step(self, params, grad):
        if self.E is None:
            self.E = np.zeros_like(params, dtype=float)

        self.E = self.decay * self.E + (1 - self.decay) * grad ** 2
        params_new = params - self.lr * grad / (np.sqrt(self.E) + self.eps)

        self.iterations += 1
        self._record(params_new, grad)
        return params_new

    def reset(self):
        super().reset()
        self.E = None


class Adam(BaseOptimizer):
    """
    Adam: combines momentum (first moment) with RMSProp-style
    adaptive scaling (second moment), plus bias correction for
    the early steps where m and v are initialised at zero.

    m_t      = beta1 * m_{t-1} + (1 - beta1) * grad_t
    v_t      = beta2 * v_{t-1} + (1 - beta2) * grad_t^2
    m_hat_t  = m_t / (1 - beta1^t)
    v_hat_t  = v_t / (1 - beta2^t)
    theta_t  = theta_{t-1} - lr * m_hat_t / (sqrt(v_hat_t) + eps)
    """

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grad):
        if self.m is None:
            self.m = np.zeros_like(params, dtype=float)
            self.v = np.zeros_like(params, dtype=float)

        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad ** 2

        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)

        params_new = params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        self.iterations += 1
        self._record(params_new, grad)
        return params_new

    def reset(self):
        super().reset()
        self.m = None
        self.v = None
        self.t = 0
