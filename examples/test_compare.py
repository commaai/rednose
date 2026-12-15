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

  def test_late_estimate_and_replayed_state(self):
    ordered = CompareFilter(GENERATED_DIR).filter_py
    delayed = CompareFilter(GENERATED_DIR).filter_py

    def observe(kf, t, values):
      z = np.asarray(values, dtype=np.float64).reshape(-1, 1)
      R = np.full((len(z), 1, 1), 0.01)
      return kf.predict_and_update_batch(t, ObservationKind.POSITION, z, R, [[] for _ in values])

    for kf in (ordered, delayed):
      observe(kf, 0., [0.])
    observe(delayed, 0.3, [4., 5.])
    for values in ([1., 2.], [3.]):
      # A second observation at the same time must also see the first checkpoint.
      expected = observe(ordered, 0.1, values)
      actual = observe(delayed, 0.1, values)
      self.assertIsNotNone(actual)
      for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)

    observe(ordered, 0.3, [4., 5.])
    self.assertEqual(delayed.get_filter_time(), ordered.get_filter_time())
    np.testing.assert_array_equal(delayed.state(), ordered.state())
    np.testing.assert_array_equal(delayed.covs(), ordered.covs())

  def test_paired_observations(self):
    single = CompareFilter(GENERATED_DIR).filter_py
    paired = CompareFilter(GENERATED_DIR).filter_py
    k = ObservationKind.POSITION
    z1, z2, R = np.array([[1.]]), np.array([[2.]]), np.array([[[0.01]]])

    def same():
      self.assertEqual(single.get_filter_time(), paired.get_filter_time())
      self.assertEqual(single.state().tobytes(), paired.state().tobytes())
      self.assertEqual(single.covs().tobytes(), paired.covs().tobytes())

    def check(t):
      ref = [single.predict_and_update_batch(t, k, z, R) for z in (z1, z2)]
      actual = paired._predict_and_update_pair(t, k, z1, R, k, z2, R)
      for left, right in zip(ref, actual, strict=True):
        if left is None or right is None:
          self.assertIs(left, right)
        else:
          for a, b in zip(left, right, strict=True):
            np.testing.assert_array_equal(a, b)
      same()

    check(0.)
    check(0.1)
    for t in (0.3, 0.6, 0.9):
      for f in (single, paired):
        f.predict_and_update_batch(t, k, z1, R)
    check(0.2)
    check(0.2)
    check(0.15)
    check(1.5)
    check(0.45)  # too old, even though retained
    check(0.5)  # exact age boundary
    for f in (single, paired):
      f.init_state(CompareFilter.initial_x, np.eye(2), None)
      for i in range(513):
        f.predict_and_update_batch(i / 1024, k, z1, R)
    check(0.)  # evicted
    check(1 / 1024)  # 511 strictly later checkpoints
    check(3 / 1024)
    check(0.6)
    for t in (np.nan, np.inf, -np.inf):
      with self.assertRaises(ValueError):
        paired._predict_and_update_pair(t, k, z1, R, k, z2, R)
    with self.assertRaises(ValueError):
      paired._predict_and_update_pair(0.55, k, z1, R, k, z2, np.zeros((1, 2, 2)))
    with self.assertRaises(ValueError):
      paired._predict_and_update_pair(0.55, k, z1, R, -1, z2, R)
    same()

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


if __name__ == "__main__":
  generated_dir = sys.argv[2]
  CompareFilter.generate_code(generated_dir)
