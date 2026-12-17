import numpy as np

from vgmot.kalman import KalmanFilterXYWH


def test_constant_velocity_is_learned():
    kf = KalmanFilterXYWH()
    mean, cov = kf.initiate(np.array([100, 100, 20, 50.0]))
    for t in range(1, 30):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, np.array([100 + 3 * t, 100, 20, 50.0]))
    pred, _ = kf.predict(mean, cov)
    assert abs(pred[0] - (100 + 3 * 30)) < 1.0
    assert abs(pred[4] - 3) < 0.3


def test_covariance_stays_symmetric_positive():
    kf = KalmanFilterXYWH()
    mean, cov = kf.initiate(np.array([0, 0, 10, 30.0]))
    for _ in range(50):
        mean, cov = kf.predict(mean, cov)
    np.testing.assert_allclose(cov, cov.T, atol=1e-8)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
