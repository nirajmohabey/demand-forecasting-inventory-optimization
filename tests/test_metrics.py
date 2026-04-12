import numpy as np
import pytest

from evaluation.metrics import bias, mae, smape


def test_mae_smape_bias():
    y = np.array([10.0, 20.0, 30.0])
    y_hat = np.array([12.0, 18.0, 30.0])
    assert mae(y, y_hat) == pytest.approx(4.0 / 3.0)
    assert bias(y, y_hat) == pytest.approx(0.0)
    assert smape(y, y_hat) >= 0
