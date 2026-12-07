from pathlib import Path
import pandas as pd


def main() -> None:
    data_path = Path(__file__).resolve().parents[1] / "data" / "shipment_sla_data.csv"
    df = pd.read_csv(data_path)

    # 1. Sample space Omega: set of all shipment_ids
    omega = set(df["shipment_id"])

    # 2. Index set I = {1..10} (days) and A_i = major_delay shipments on day i
    days = sorted(df["day_idx"].unique())
    major_by_day = {
        i: set(df[(df["day_idx"] == i) & (df["sla_status"] == "major_delay")]["shipment_id"])
        for i in days
    }
    union_major_all_days = set().union(*major_by_day.values())

    # 3. Index set H (hubs) and B_h = SLA breach shipments (delay_minutes > 45.0) at hub h
    hubs = sorted(df["hub"].unique())
    breach_by_hub = {
        h: set(df[(df["hub"] == h) & (df["delay_minutes"] > 45.0)]["shipment_id"])
        for h in hubs
    }
    union_breach_all_hubs = set().union(*breach_by_hub.values())

    print(f"Total shipments |Omega|: {len(omega)}")
    print(f"Major delays union size |U A_i|: {len(union_major_all_days)}")
    for i in days:
        print(f"  Day {i:2d}: {len(major_by_day[i])} major delays")

    print(f"\nSLA breach (>45m) union size |U B_h|: {len(union_breach_all_hubs)}")
    for h in hubs:
        print(f"  {h:12s}: {len(breach_by_hub[h])} breaches")


if __name__ == "__main__":
    main()