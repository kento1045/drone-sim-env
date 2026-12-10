"""Lightweight Acro-mode quadrotor simulator using NumPy and JSON."""

import json
import os

import numpy as np


class DroneSimulator:
    """Fixed-step simulation with body-to-world quaternion (w, x, y, z)."""

    def __init__(self, model_path, update_hz=100.0):
        """Load model parameters from JSON and initialize a fixed timestep."""
        self.update_hz = self._positive_number(update_hz, "update_hz")
        self.dt = 1.0 / self.update_hz

        with open(model_path, "r", encoding="utf-8") as model_file:
            model = json.load(model_file)

        try:
            self.mass = self._positive_number(model["mass"], "mass")
            self.gravity = self._positive_number(model["gravity"], "gravity")
            self.max_thrust = self._positive_number(
                model["max_thrust"], "max_thrust"
            )
            self.max_rate = np.deg2rad(self._axis_values(model, "max_rate"))
            self.rate_tau = self._axis_values(model, "rate_time_constant")
            self.thrust_tau = self._positive_number(
                model["thrust_time_constant"], "thrust_time_constant"
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid model JSON: {error}") from error

        self.reset()

    @staticmethod
    def _positive_number(value, name):
        """Validate a strictly positive, finite numeric parameter."""
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or value <= 0.0):
            raise ValueError(f"{name} must be positive and finite")
        return float(value)

    @classmethod
    def _axis_values(cls, model, name):
        """Read roll, pitch and yaw parameters in that order."""
        return np.array([
            cls._positive_number(model[name][axis], f"{name}.{axis}")
            for axis in ("roll", "pitch", "yaw")
        ], dtype=float)

    def reset(self):
        """Reset the vehicle state and control input."""
        self._position = np.zeros(3)
        self._velocity = np.zeros(3)
        self._quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        self._angular_velocity = np.zeros(3)
        self._thrust = 0.0
        self._control = np.zeros(4)
        self._step_count = 0

    def set_control(self, roll, pitch, yaw, throttle):
        """Set 1000–2000 stick commands, with 1500 centered and at half throttle."""
        values = np.array([roll, pitch, yaw, throttle], dtype=float)
        if (values.shape != (4,) or not np.all(np.isfinite(values))
                or np.any(values < 1000.0) or np.any(values > 2000.0)):
            raise ValueError("Control input must be between 1000 and 2000")
        values[:3] = (values[:3] - 1500.0) / 500.0
        values[3] = (values[3] - 1000.0) / 1000.0
        self._control = values

    @staticmethod
    def _multiply_quaternions(q, r):
        """Return the Hamilton product of two scalar-first quaternions."""
        w, x, y, z = q
        a, b, c, d = r
        return np.array([
            w*a - x*b - y*c - z*d,
            w*b + x*a + y*d - z*c,
            w*c - x*d + y*a + z*b,
            w*d + x*c - y*b + z*a,
        ])

    def update(self):
        """Advance simulation time by one fixed step, without waiting."""
        dt = self.dt
        roll, pitch, yaw, throttle = self._control

        # Right-handed FLU body axes: forward, left, up.
        # Positive stick commands mean right roll, nose down, right yaw.
        target_rate = np.array([roll, pitch, -yaw]) * self.max_rate
        rate_alpha = -np.expm1(-dt / self.rate_tau)
        self._angular_velocity += (
            target_rate - self._angular_velocity
        ) * rate_alpha

        # Integrate body angular velocity into the body-to-world rotation.
        speed = np.linalg.norm(self._angular_velocity)
        half_angle = 0.5 * speed * dt
        scale = np.sin(half_angle) / speed if speed else 0.5 * dt
        delta = np.empty(4)
        delta[0] = np.cos(half_angle)
        delta[1:] = self._angular_velocity * scale
        q = self._multiply_quaternions(self._quaternion, delta)
        self._quaternion = q / np.linalg.norm(q)

        # Linear throttle mapping with first-order thrust response.
        target_thrust = throttle * self.max_thrust
        self._thrust += (target_thrust - self._thrust) * (
            -np.expm1(-dt / self.thrust_tau)
        )

        # Rotate the body +Z thrust vector into the world frame.
        w, x, y, z = self._quaternion
        thrust_direction = np.array([
            2.0 * (x*z + w*y),
            2.0 * (y*z - w*x),
            1.0 - 2.0 * (x*x + y*y),
        ])
        acceleration = thrust_direction * (self._thrust / self.mass)
        acceleration[2] -= self.gravity

        # Integrate translation. No ground or collision model yet.
        self._position += self._velocity * dt + 0.5 * acceleration * dt**2
        self._velocity += acceleration * dt
        self._step_count += 1

    def get_time(self):
        """Return elapsed simulation time in seconds."""
        return self._step_count * self.dt

    def get_position(self):
        """Return a copy of world position (x, y, z) in meters."""
        return self._position.copy()

    def get_quaternion(self):
        """Return a copy of body-to-world quaternion (w, x, y, z)."""
        return self._quaternion.copy()

    def get_pose(self):
        """Return 6DoF pose as (position, quaternion)."""
        return self.get_position(), self.get_quaternion()

    def get_velocity(self):
        """Return a copy of world velocity in m/s."""
        return self._velocity.copy()

    def get_angular_velocity(self):
        """Return a copy of body angular velocity in rad/s (FLU)."""
        return self._angular_velocity.copy()


if __name__ == "__main__":
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "tinywhoop_65mm.json")
    simulator = DroneSimulator(model_path=model_path, update_hz=100)
    simulator.set_control(roll=1500, pitch=1500, yaw=1500, throttle=1500)
    for _ in range(100):
        simulator.update()
    position, quaternion = simulator.get_pose()
    print("Position:", position)
    print("Quaternion:", quaternion)
