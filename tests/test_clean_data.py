
import pandas as pd
import pytest

from src.clean_data import build_tables


def test_joins_preserve_grain_and_money():
    orders = pd.DataFrame({
        "order_id": ["A", "B"],
        "customer_id": ["C1", "C2"],
        "order_status": ["delivered", "canceled"],
        "order_purchase_timestamp": [
            "2018-01-01", "2018-01-02"
        ],
        "order_approved_at": [None, None],
        "order_delivered_carrier_date": [None, None],
        "order_delivered_customer_date": [
            "2018-01-05", "2018-01-06"
        ],
        "order_estimated_delivery_date": [
            "2018-01-07", "2018-01-08"
        ],
    })

    customers = pd.DataFrame({
        "customer_id": ["C1", "C2"],
        "customer_unique_id": ["U1", "U1"],
    })

    items = pd.DataFrame({
        "order_id": ["A", "A", "B"],
        "order_item_id": [1, 2, 1],
        "price": [10.0, 20.0, 5.0],
        "freight_value": [2.0, 3.0, 1.0],
        "shipping_limit_date": [
            "2018-01-03", "2018-01-03", "2018-01-04"
        ],
    })

    fact_orders, fact_items, dim_customers = build_tables(
        orders, customers, items
    )

    assert len(fact_orders) == 2
    assert len(fact_items) == 3
    assert len(dim_customers) == 1

    order_a = fact_orders.set_index("order_id").loc["A"]
    order_b = fact_orders.set_index("order_id").loc["B"]

    assert order_a["item_value"] == pytest.approx(30)
    assert order_a["freight_value"] == pytest.approx(5)
    assert order_a["item_count"] == 2

    assert bool(order_a["is_delivery_kpi_eligible"])
    assert not bool(order_a["late_delivery"])

    assert not bool(order_b["is_delivery_kpi_eligible"])
    assert bool(order_b["non_delivered_with_date"])

    assert fact_orders["item_value"].sum() == pytest.approx(
        items["price"].sum()
    )
