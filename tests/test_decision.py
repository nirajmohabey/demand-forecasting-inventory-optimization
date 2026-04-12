import numpy as np
import pytest

from decision.policy import reorder_point, safety_stock_normal
from decision.simulation import simulate_inventory, simulation_costs


def test_safety_stock_and_rop():
    ss = safety_stock_normal(10.0, 4, 1.65)
    assert ss == pytest.approx(33.0, rel=1e-2)
    rop = reorder_point(50.0, 2, 10.0, 1.65)
    expected = 100.0 + 10.0 * (2**0.5) * 1.65
    assert rop == pytest.approx(expected, rel=1e-2)


def test_simulation_no_stockout_with_high_inventory():
    d = np.ones(20) * 5.0
    res = simulate_inventory(
        d,
        rop=1.0,
        starting_inventory=500.0,
        lead_time_weeks=1,
        unit_holding_cost=0.1,
        unit_stockout_cost=5.0,
    )
    assert res.total_stockout_units == 0.0
    assert res.service_level == 1.0
    c = simulation_costs(res, 0.1, 5.0)
    assert c["stockout_cost"] == 0.0
