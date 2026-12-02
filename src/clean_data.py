
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"

DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def validate_unique(df, columns, table_name):
    """Raise an error if a table's primary key is duplicated."""
    if df.duplicated(columns).any():
        raise ValueError(
            f"Duplicate keys found in {table_name}: {columns}"
        )


def build_tables(orders, customers, items):
    """Create analysis-ready order, item, and customer tables."""

    orders = orders.copy()
    customers = customers.copy()
    items = items.copy()

    # 1. Validate primary keys
    validate_unique(orders, ["order_id"], "orders")
    validate_unique(customers, ["customer_id"], "customers")
    validate_unique(
        items,
        ["order_id", "order_item_id"],
        "order_items"
    )

    # 2. Validate foreign keys
    if not orders["customer_id"].isin(
        customers["customer_id"]
    ).all():
        raise ValueError("Orders contain unknown customer IDs")

    if not items["order_id"].isin(
        orders["order_id"]
    ).all():
        raise ValueError("Items contain unknown order IDs")

    # 3. Convert timestamps
    for col in DATE_COLUMNS:
        orders[col] = pd.to_datetime(
            orders[col],
            errors="coerce"
        )

    items["shipping_limit_date"] = pd.to_datetime(
        items["shipping_limit_date"],
        errors="coerce"
    )

    # 4. Validate monetary columns
    for col in ["price", "freight_value"]:
        items[col] = pd.to_numeric(
            items[col],
            errors="raise"
        )

        if items[col].isna().any() or (items[col] < 0).any():
            raise ValueError(f"Invalid values in {col}")

    # 5. Preserve item-level transaction records
    fact_items = items.copy()

    # 6. Aggregate items to one row per order
    item_totals = (
        items.groupby("order_id", as_index=False)
        .agg(
            item_value=("price", "sum"),
            freight_value=("freight_value", "sum"),
            item_count=("order_item_id", "size"),
        )
    )

    # 7. Attach the stable customer identifier
    customer_keys = customers[
        ["customer_id", "customer_unique_id"]
    ]

    fact_orders = orders.merge(
        customer_keys,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    fact_orders = fact_orders.merge(
        item_totals,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    fact_orders["has_order_items"] = (
        fact_orders["item_count"].notna()
    )

    fact_orders[
        ["item_value", "freight_value"]
    ] = fact_orders[
        ["item_value", "freight_value"]
    ].fillna(0)

    fact_orders["item_count"] = (
        fact_orders["item_count"].fillna(0).astype(int)
    )

    # 8. Identify status/timestamp inconsistencies
    delivered = fact_orders["order_status"].eq("delivered")

    actual = fact_orders["order_delivered_customer_date"]
    estimated = fact_orders["order_estimated_delivery_date"]
    purchased = fact_orders["order_purchase_timestamp"]

    fact_orders["delivered_missing_date"] = (
        delivered & actual.isna()
    )

    fact_orders["non_delivered_with_date"] = (
        ~delivered & actual.notna()
    )

    # 9. Define valid delivery KPI population
    valid_delivery = (
        delivered
        & actual.notna()
        & estimated.notna()
        & purchased.notna()
        & actual.ge(purchased)
    )

    fact_orders["is_delivery_kpi_eligible"] = valid_delivery

    fact_orders["delivery_days"] = (
        (actual - purchased)
        .dt.total_seconds()
        .div(86400)
        .where(valid_delivery)
    )

    # Keep late-delivery status null for ineligible orders
    fact_orders["late_delivery"] = pd.Series(
        pd.NA,
        index=fact_orders.index,
        dtype="boolean"
    )

    fact_orders.loc[
        valid_delivery, "late_delivery"
    ] = actual.loc[valid_delivery].gt(
        estimated.loc[valid_delivery]
    )

    # 10. Create unique customer dimension
    dim_customers = (
        customers[["customer_unique_id"]]
        .drop_duplicates()
        .sort_values("customer_unique_id")
        .reset_index(drop=True)
    )

    # 11. Assert that joins preserved the data grain
    assert len(fact_orders) == len(orders)
    assert len(fact_items) == len(items)

    return fact_orders, fact_items, dim_customers


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(
        RAW_DIR / "olist_orders_dataset.csv"
    )

    customers = pd.read_csv(
        RAW_DIR / "olist_customers_dataset.csv"
    )

    items = pd.read_csv(
        RAW_DIR / "olist_order_items_dataset.csv"
    )

    fact_orders, fact_items, dim_customers = build_tables(
        orders, customers, items
    )

    for name, df in {
        "fact_orders": fact_orders,
        "fact_order_items": fact_items,
        "dim_customers": dim_customers,
    }.items():
        output = OUTPUT_DIR / f"{name}.parquet"
        df.to_parquet(output, index=False)
        print(f"{name}: {len(df):,} rows saved")

    print(
        "Delivered orders missing actual dates:",
        int(fact_orders["delivered_missing_date"].sum())
    )

    print(
        "Non-delivered orders with actual dates:",
        int(fact_orders["non_delivered_with_date"].sum())
    )

    print(
        "Eligible delivery KPI orders:",
        int(fact_orders["is_delivery_kpi_eligible"].sum())
    )

    print("Transformation pipeline completed.")


if __name__ == "__main__":
    main()
