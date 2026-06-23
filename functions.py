"""
functions.py
------------
Test functions for optimiser benchmarking, each with its
value and gradient.

All functions take params = np.array([x, y]).
"""

import numpy as np


def rosenbrock(params, a=1.0, b=100.0):
    """
    f(x,y) = (a - x)^2 + b*(y - x^2)^2

    Global minimum at (a, a^2), value 0.
    Narrow curved valley -> classic ill-conditioning test.
    """
    x, y = params
    return (a - x) ** 2 + b * (y - x ** 2) ** 2


def rosenbrock_grad(params, a=1.0, b=100.0):
    x, y = params
    dx = -2 * (a - x) - 4 * b * x * (y - x ** 2)
    dy = 2 * b * (y - x ** 2)
    return np.array([dx, dy])


def beale(params):
    """
    f(x,y) = (1.5 - x + x*y)^2
           + (2.25 - x + x*y^2)^2
           + (2.625 - x + x*y^3)^2

    Global minimum at (3, 0.5), value 0.
    Sharp corners -> tests stability at large gradients.
    """
    x, y = params
    t1 = 1.5 - x + x * y
    t2 = 2.25 - x + x * y ** 2
    t3 = 2.625 - x + x * y ** 3
    return t1 ** 2 + t2 ** 2 + t3 ** 2


def beale_grad(params):
    x, y = params
    t1 = 1.5 - x + x * y
    t2 = 2.25 - x + x * y ** 2
    t3 = 2.625 - x + x * y ** 3

    dt1_dx = -1 + y
    dt2_dx = -1 + y ** 2
    dt3_dx = -1 + y ** 3

    dt1_dy = x
    dt2_dy = 2 * x * y
    dt3_dy = 3 * x * y ** 2

    dx = 2 * t1 * dt1_dx + 2 * t2 * dt2_dx + 2 * t3 * dt3_dx
    dy = 2 * t1 * dt1_dy + 2 * t2 * dt2_dy + 2 * t3 * dt3_dy

    return np.array([dx, dy])
