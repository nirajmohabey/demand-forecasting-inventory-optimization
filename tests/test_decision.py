import numpy as np
import pytest

from decision.policy import reorder_point, safety_stock_normal
from decision.simulation import fixed_lot, simulate_inventory, simulation_costs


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
        order_qty=10,
    )
    assert res.total_stockout_units == 0.0
    assert res.service_level == 1.0
    c = simulation_costs(res, 0.1, 5.0)
    assert c["stockout_cost"] == 0.0


def test_future_demand_cannot_change_earlier_orders():
    lot = fixed_lot([80, 120], 2)
    assert lot == 400
    low = simulate_inventory([100, 100, 100, 0], 50, 0, 2, 1, 5, lot)
    high = simulate_inventory([100, 100, 100, 10000], 50, 0, 2, 1, 5, lot)
    assert low.orders == (400, 0, 0, 0)
    assert high.orders == (400, 0, 0, 400)
    # First lot arrives at week 3. Outstanding orders count towards position.
    assert low.total_stockout_units == 200
    assert low.n_stockout_weeks == 2
    assert low.service_level == pytest.approx(1 / 3)
    assert simulation_costs(low, 1, 5)["total_cost"] == 1600


def test_lot_must_be_known_before_simulation():
    assert fixed_lot([0], 2) == 1
    assert fixed_lot([], 2, order_qty=17) == 17
    with pytest.raises(ValueError, match="history"):
        fixed_lot([], 2)
    with pytest.raises(ValueError, match="order_qty"):
        simulate_inventory([1], 1, 1, 1, 1, 1)
    assert simulate_inventory([], 1, 1, 1, 1, 1).orders == ()


@pytest.mark.parametrize("demand", [[-1], [np.nan], [np.inf], [[1, 2]]])
def test_invalid_demand(demand):
    with pytest.raises(ValueError):
        fixed_lot(demand, 2)
    with pytest.raises(ValueError):
        simulate_inventory(demand, 1, 1, 1, 1, 1, 1)


@pytest.mark.parametrize("key,value", [
    ("rop", -1), ("starting_inventory", np.nan), ("lead_time_weeks", 0),
    ("lead_time_weeks", 1.5), ("order_qty", 0), ("order_qty", np.inf),
    ("unit_stockout_cost", -1), ("unit_holding_cost", np.nan),
])
def test_invalid_policy(key, value):
    params = dict(rop=1, starting_inventory=1, lead_time_weeks=1,
                  unit_holding_cost=1, unit_stockout_cost=1, order_qty=1)
    params[key] = value
    with pytest.raises(ValueError, match=key):
        simulate_inventory([1], **params)
    if key in {"order_qty", "lead_time_weeks"}:
        with pytest.raises(ValueError, match=key):
            fixed_lot([1], params["lead_time_weeks"], params["order_qty"])
