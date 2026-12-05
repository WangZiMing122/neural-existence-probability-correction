"""Shared CV and coordinated-turn state prediction.

The state is [x, vx, y, vy] for CV and [x, vx, y, vy, omega] for CT.
Turn rate is estimated as a state in the CT model. Zero turn-rate noise
models a constant but unknown turn rate.
"""
from __future__ import annotations

import math
import numpy as np


def _turn_functions(theta):
    """Compute sinc, cosc and their derivatives at and away from zero."""
    theta = np.asarray(theta, dtype=float)
    small = np.abs(theta) < 1e-3
    t2 = theta * theta
    # Avoid division by zero in the eagerly evaluated branch of np.where.
    safe = np.where(small, 1.0, theta)
    sinc = np.where(small,
                    1 + t2 * (-1/6 + t2 * (1/120 + t2 * (-1/5040 + t2/362880))),
                    np.sin(theta) / safe)
    cosc = np.where(small,
                    theta * (1/2 + t2 * (-1/24 + t2 * (1/720 + t2 * (-1/40320 + t2/3628800)))),
                    2 * np.sin(theta/2) ** 2 / safe)
    dsinc = np.where(small,
                     theta * (-1/3 + t2 * (1/30 + t2 * (-1/840 + t2/45360))),
                     (theta * np.cos(theta) - np.sin(theta)) / safe ** 2)
    dcosc = np.where(small,
                     1/2 + t2 * (-1/8 + t2 * (1/144 + t2 * (-1/5760 + t2/403200))),
                     (theta * np.sin(theta) - 2 * np.sin(theta/2) ** 2) / safe ** 2)
    return sinc, cosc, dsinc, dcosc


def ct_transition_and_jacobian(states, dt):
    """Evaluate the nonlinear CT transition and analytic Jacobian in batches."""
    states = np.asarray(states, dtype=float)
    if states.ndim < 1 or states.shape[-1] != 5:
        raise ValueError("CT states must have final dimension 5")
    if not np.all(np.isfinite(states)) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("CT states and positive dt must be finite")
    theta = states[..., 4] * dt
    sinc, cosc, dsinc, dcosc = _turn_functions(theta)
    a, b = dt * sinc, dt * cosc
    da, db = dt * dt * dsinc, dt * dt * dcosc
    cosine, sine = np.cos(theta), np.sin(theta)
    vx, vy = states[..., 1], states[..., 3]
    result = states.copy()
    result[..., 0] = states[..., 0] + a * vx - b * vy
    result[..., 1] = cosine * vx - sine * vy
    result[..., 2] = states[..., 2] + b * vx + a * vy
    result[..., 3] = sine * vx + cosine * vy
    jac = np.zeros(states.shape[:-1] + (5, 5), dtype=float)
    jac[..., 0, 0] = jac[..., 2, 2] = jac[..., 4, 4] = 1.0
    jac[..., 0, 1], jac[..., 0, 3] = a, -b
    jac[..., 1, 1], jac[..., 1, 3] = cosine, -sine
    jac[..., 2, 1], jac[..., 2, 3] = b, a
    jac[..., 3, 1], jac[..., 3, 3] = sine, cosine
    # Preserve turn-rate uncertainty propagation even when the mean rate is zero.
    jac[..., 0, 4] = da * vx - db * vy
    jac[..., 1, 4] = -dt * (sine * vx + cosine * vy)
    jac[..., 2, 4] = db * vx + da * vy
    jac[..., 3, 4] = dt * (cosine * vx - sine * vy)
    return result, jac


def ct_transition(states, dt):
    """Return the predicted CT mean."""
    return ct_transition_and_jacobian(states, dt)[0]


class MotionModel:
    """CV/CT prediction and measurement-driven birth state construction."""
    def __init__(self, kind, dt, sigma_acc, sigma_omega):
        self.kind = str(kind).upper()
        if self.kind not in {"CV", "CT"}:
            raise ValueError("motion_model must be CV or CT")
        for name, value in [("dt", dt), ("sigma_acc", sigma_acc), ("sigma_omega", sigma_omega)]:
            if not math.isfinite(value) or value < 0 or (name == "dt" and value == 0):
                raise ValueError(name + " must be finite and nonnegative; dt must be positive")
        self.dt = float(dt)
        self.state_dim = 4 if self.kind == "CV" else 5
        self.F = (np.array([[1, dt, 0, 0], [0, 1, 0, 0],
                            [0, 0, 1, dt], [0, 0, 0, 1]], float)
                  if self.kind == "CV" else None)
        G = np.array([[dt*dt/2, 0], [dt, 0], [0, dt*dt/2], [0, dt]], float)
        # The acceleration model is constant over each scan interval.
        q4 = sigma_acc**2 * G @ G.T
        if self.kind == "CV":
            self.Q = q4
        else:
            self.Q = np.zeros((5, 5), dtype=float)
            self.Q[:4, :4] = q4
            self.Q[4, 4] = sigma_omega**2 * dt**2

    def predict(self, means, covariances):
        means, covariances = np.asarray(means), np.asarray(covariances)
        if means.ndim != 2 or means.shape[1] != self.state_dim:
            raise ValueError("track mean state dimension differs from motion model")
        if covariances.shape != (len(means), self.state_dim, self.state_dim):
            raise ValueError("track covariance shape differs from motion model")
        if self.kind == "CV":
            return means @ self.F.T, self.F @ covariances @ self.F.T + self.Q
        predicted, jac = ct_transition_and_jacobian(means, self.dt)
        covariance = jac @ covariances @ jac.swapaxes(-1, -2) + self.Q
        # Restore symmetry after the CT linearization.
        covariance = (covariance + covariance.swapaxes(-1, -2)) * .5
        return predicted, covariance

    def birth_mean(self, measurement):
        theta, radius = measurement
        mean = np.array([[radius*np.cos(theta), 0, radius*np.sin(theta), 0]])
        return mean if self.kind == "CV" else np.column_stack((mean, np.zeros(1)))

    def birth_covariance(self, position_sigma, velocity_sigma, turn_sigma):
        diagonal = [position_sigma**2, velocity_sigma**2, position_sigma**2, velocity_sigma**2]
        if self.kind == "CT":
            if not math.isfinite(turn_sigma) or turn_sigma <= 0:
                raise ValueError("birth_turn_sigma must be positive for unknown-turn CT")
            diagonal.append(turn_sigma**2)
        return np.diag(diagonal)[None, :, :]

