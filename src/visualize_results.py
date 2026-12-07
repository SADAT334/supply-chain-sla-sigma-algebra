from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_path = repo_root / "data" / "shipment_sla_data.csv"
    out_dir = repo_root / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "sla_analysis_overview.png"

    df = pd.read_csv(data_path)
    sla_threshold = 45.0
    df["is_breach"] = (df["delay_minutes"] > sla_threshold).astype(float) * 100.0
    df["load_regime"] = np.where(df["picking_load"] > 0.90, "High (>0.90)", "Normal (<=0.90)")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)
    fig.suptitle(
        "Supply Chain SLA Breach Analysis — Event Space & Operational Drivers",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # 1. Breach rate by day_idx
    ax1 = axes[0, 0]
    daily = df.groupby("day_idx", as_index=False)["is_breach"].mean()
    colors_day = ["#E45756" if 4 <= d <= 6 else "#4C78A8" for d in daily["day_idx"]]
    ax1.bar(daily["day_idx"], daily["is_breach"], color=colors_day, edgecolor="black", linewidth=0.5)
    ax1.set_title("SLA Breach Rate (%) by Operational Day (Red = Days 4–6)")
    ax1.set_xlabel("Operational Day Index (i)")
    ax1.set_ylabel("SLA Breach Rate (%)")
    ax1.set_xticks(daily["day_idx"])
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # 2. Breach rate by carrier_tier
    ax2 = axes[0, 1]
    tier = df.groupby("carrier_tier", as_index=False)["is_breach"].mean()
    bars2 = ax2.bar(tier["carrier_tier"], tier["is_breach"], color=["#4C78A8", "#F58518"], width=0.5)
    ax2.set_title("SLA Breach Rate (%) by Carrier Tier")
    ax2.set_xlabel("Carrier Tier")
    ax2.set_ylabel("SLA Breach Rate (%)")
    ax2.set_ylim(0, max(50.0, tier["is_breach"].max() * 1.25))
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars2:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.0,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # 3. Breach rate by hub and picking load regime
    ax3 = axes[1, 0]
    piv = df.pivot_table(index="hub", columns="load_regime", values="is_breach", aggfunc="mean")
    piv = piv[["Normal (<=0.90)", "High (>0.90)"]]
    piv.plot(kind="bar", ax=ax3, color=["#72B7B2", "#E45756"])
    ax3.set_title("Breach Rate (%) by Hub & Picking Load Regime")
    ax3.set_xlabel("Fulfillment Hub (h)")
    ax3.set_ylabel("SLA Breach Rate (%)")
    ax3.tick_params(axis="x", rotation=0)
    ax3.legend(title="Picking Load")
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    # 4. Delay distribution with SLA cutoff
    ax4 = axes[1, 1]
    ax4.hist(df["delay_minutes"], bins=35, color="#54A24B", alpha=0.8, edgecolor="white")
    ax4.axvline(sla_threshold, color="#111111", linestyle="--", linewidth=2, label=f"SLA Cutoff ({sla_threshold:.0f}m)")
    ax4.set_title("Distribution of Delivery Delays (Minutes)")
    ax4.set_xlabel("Delivery Delay (Minutes)")
    ax4.set_ylabel("Shipment Count")
    ax4.legend()
    ax4.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_file, bbox_inches="tight")
    print(f"Saved chart to {out_file}")
    plt.show()


if __name__ == "__main__":
    main()