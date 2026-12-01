#!/usr/bin/env python3
import os
import sys
import unittest
import sympy as sp
import numpy as np

if __name__ == '__main__':  # generating sympy code
  from rednose.helpers.ekf_sym import gen_code
else:
  from rednose.helpers.ekf_sym_pyx import EKF_sym_pyx # pylint: disable=no-name-in-module
  from rednose.helpers.ekf_sym import EKF_sym as EKF_sym2


GENERATED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), 'generated'))


class ObservationKind:
  UNKNOWN = 0
  NO_OBSERVATION = 1
  POSITION = 1

  names = [
    'Unknown',
    'No observation',
    'Position'
  ]

  @classmethod
  def to_string(cls, kind):
    return cls.names[kind]


class States:
  POSITION = slice(0, 1)
  VELOCITY = slice(1, 2)


class CompareFilter:
  name = "compare"

  initial_x = np.array([0.5, 0.0])
  initial_P_diag = np.array([1.0**2, 1.0**2])
  Q = np.diag([0.1**2, 2.0**2])
  obs_noise = {ObservationKind.POSITION: np.atleast_2d(0.1**2)}

  @staticmethod
  def generate_code(generated_dir):
    name = CompareFilter.name
    dim_state = CompareFilter.initial_x.shape[0]

    state_sym = sp.MatrixSymbol('state', dim_state, 1)
    state = sp.Matrix(state_sym)

    position = state[States.POSITION, :][0,:]
    velocity = state[States.VELOCITY, :][0,:]

    dt = sp.Symbol('dt')
    state_dot = sp.Matrix(np.zeros((dim_state, 1)))
    state_dot[States.POSITION.start, 0] = velocity
    f_sym = state + dt * state_dot

    obs_eqs = [
      [sp.Matrix([position]), ObservationKind.POSITION, None],
    ]

    gen_code(generated_dir, name, f_sym, dt, state_sym, obs_eqs, dim_state, dim_state)

  def __init__(self, generated_dir):
    dim_state = self.initial_x.shape[0]
    dim_state_err = self.initial_P_diag.shape[0]

    # init filter
    self.filter_py = EKF_sym_pyx(generated_dir, self.name, self.Q, self.initial_x, np.diag(self.initial_P_diag), dim_state, dim_state_err)
    self.filter_pyx = EKF_sym2(generated_dir, self.name, self.Q, self.initial_x, np.diag(self.initial_P_diag), dim_state, dim_state_err)

  def get_R(self, kind, n):
    obs_noise = self.obs_noise[kind]
    dim = obs_noise.shape[0]
    R = np.zeros((n, dim, dim))
    for i in range(n):
      R[i, :, :] = obs_noise
    return R


class TestCompare(unittest.TestCase):
  def test_batch_buffers_and_results(self):
    kf = CompareFilter(GENERATED_DIR)
    # Exercise conversion of strided, non-double inputs and multiple observations.
    z = np.array([[1, 0], [2, 0], [3, 0]], dtype=np.float32)[:, ::2]
    R = np.full((3, 2, 2), 0.01, dtype=np.float32)[:, ::2, ::2]
    result = kf.filter_py.predict_and_update_batch(0.0, ObservationKind.POSITION, z, R, [[], [], []])
    expected = kf.filter_pyx.predict_and_update_batch(0.0, ObservationKind.POSITION, z, R, [[], [], []])
    assert result is not None
    assert expected is not None
    for actual, reference in zip(result[:4], expected[:4]):
      np.testing.assert_allclose(actual, reference)
    np.testing.assert_allclose(result[6], expected[6])
    self.assertIs(result[7], z)
    saved_state = result[1].copy()
    state = kf.filter_py.state()
    state[:] = 100
    np.testing.assert_allclose(kf.filter_py.state(), saved_state)
    kf.filter_py.predict_and_update_batch(0.1, ObservationKind.POSITION, z, R, [[], [], []])
    np.testing.assert_array_equal(result[1], saved_state)
    # Resetting with None preserves the Python API's uninitialized time semantics.
    kf.filter_py.init_state(CompareFilter.initial_x, np.eye(2), None)
    self.assertTrue(np.isnan(kf.filter_py.get_filter_time()))

  def test_compare(self):
    np.random.seed(0)

    kf = CompareFilter(GENERATED_DIR)

    # Simple simulation
    dt = 0.01
    ts = np.arange(0, 5, step=dt)
    xs = np.empty(ts.shape)

    # Simulate
    x = 0.0
    for i, v in enumerate(np.sin(ts * 5)):
      xs[i] = x
      x += v * dt

    # insert late observation
    switch = (20, 40)
    ts[switch[0]], ts[switch[1]] = ts[switch[1]], ts[switch[0]]
    xs[switch[0]], xs[switch[1]] = xs[switch[1]], xs[switch[0]]

    for t, x in zip(ts, xs):
      # get measurement
      meas = np.random.normal(x, 0.1)
      z = np.array([[meas]])
      R = kf.get_R(ObservationKind.POSITION, 1)

      # Update kf
      kf.filter_py.predict_and_update_batch(t, ObservationKind.POSITION, z, R)
      kf.filter_pyx.predict_and_update_batch(t, ObservationKind.POSITION, z, R)

      self.assertAlmostEqual(kf.filter_py.get_filter_time(), kf.filter_pyx.get_filter_time())
      self.assertTrue(np.allclose(kf.filter_py.state(), kf.filter_pyx.state()))
      self.assertTrue(np.allclose(kf.filter_py.covs(), kf.filter_pyx.covs()))

  def test_rts_smooth(self):
    kf = CompareFilter(GENERATED_DIR)
    dt = 0.1
    ts = [0.0, 0.1, 0.2]
    zs = [1.0, 2.0, 5.0]
    R = kf.get_R(ObservationKind.POSITION, 1)

    estimates = [
      kf.filter_pyx.predict_and_update_batch(t, ObservationKind.POSITION, np.array([[z]]), R)
      for t, z in zip(ts, zs)
    ]
    saved_posts = [(e[1].copy(), e[3].copy()) for e in estimates]

    # Exact batch Gaussian posterior for the linear model x_{k+1} = F x_k + w_k, z_k = H x_k + v_k.
    F = np.array([[1.0, dt], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Qdt_inv = np.linalg.inv(kf.Q * dt)
    R_inv = np.linalg.inv(R[0])
    n, d = len(ts), 2
    lam = np.zeros((n * d, n * d))
    eta = np.zeros(n * d)
    P0_inv = np.linalg.inv(np.diag(kf.initial_P_diag))
    lam[:d, :d] += P0_inv
    eta[:d] += P0_inv @ kf.initial_x
    for k in range(n - 1):
      i, j = slice(k * d, (k + 1) * d), slice((k + 1) * d, (k + 2) * d)
      lam[i, i] += F.T @ Qdt_inv @ F
      lam[i, j] -= F.T @ Qdt_inv
      lam[j, i] -= Qdt_inv @ F
      lam[j, j] += Qdt_inv
    for k, z in enumerate(zs):
      i = slice(k * d, (k + 1) * d)
      lam[i, i] += H.T @ R_inv @ H
      eta[i] += H.T @ R_inv @ np.array([z])
    joint_cov = np.linalg.inv(lam)
    exact_means = (joint_cov @ eta).reshape(n, d)
    exact_covs = np.array([joint_cov[k * d:(k + 1) * d, k * d:(k + 1) * d] for k in range(n)])

    smoothed_x, smoothed_P = kf.filter_pyx.rts_smooth(estimates)
    np.testing.assert_allclose(smoothed_x, exact_means)
    np.testing.assert_allclose(smoothed_P, exact_covs)
    for est, (post_x, post_P) in zip(estimates, saved_posts):
      np.testing.assert_array_equal(est[1], post_x)
      np.testing.assert_array_equal(est[3], post_P)


if __name__ == "__main__":
  generated_dir = sys.argv[2]
  CompareFilter.generate_code(generated_dir)
