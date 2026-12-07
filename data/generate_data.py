from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)
    n_rows = 1500

    day_idx = rng.integers(1, 11, size=n_rows)  # Indexed days i = 1..10
    hub = rng.choice(
        ["North_Hub", "West_Hub", "Central_Hub"],
        size=n_rows,
        p=[0.35, 0.35, 0.30],
    )
    carrier_tier = rng.choice(["Tier_1", "Tier_2"], size=n_rows, p=[0.65, 0.35])
    picking_load = rng.normal(loc=0.72, scale=0.15, size=n_rows).clip(0.30, 1.15)

    # Inject higher delays on days 4-6, high picking load, or Tier_2 carriers
    base_delay = rng.gamma(shape=2.0, scale=12.0, size=n_rows)
    day_penalty = np.where((day_idx >= 4) & (day_idx <= 6), 18.0, 0.0)
    load_penalty = np.where(picking_load > 0.90, 20.0, 0.0)
    tier_penalty = np.where(carrier_tier == "Tier_2", 10.0, 0.0)

    delay_minutes = np.round(base_delay + day_penalty + load_penalty + tier_penalty, 1)

    # SLA threshold is 45 minutes
    sla_status = np.where(
        delay_minutes <= 45.0,
        "on_time",
        np.where(delay_minutes <= 90.0, "minor_delay", "major_delay"),
    )

    df = pd.DataFrame(
        {
            "shipment_id": [f"SHP-{10000 + k}" for k in range(n_rows)],
            "day_idx": day_idx,
            "hub": hub,
            "carrier_tier": carrier_tier,
            "picking_load": np.round(picking_load, 3),
            "delay_minutes": delay_minutes,
            "sla_status": sla_status,
        }
    )

    out_path = Path(__file__).resolve().parent / "shipment_sla_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print("\nCounts by sla_status:\n", df["sla_status"].value_counts())
    print(
        "\nMajor delays by day_idx:\n",
        df[df["sla_status"] == "major_delay"]["day_idx"].value_counts().sort_index(),
    )


if __name__ == "__main__":
    main()