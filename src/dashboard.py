from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Supply Chain SLA Risk & Event Space Dashboard",
    page_icon="📦",
    layout="wide",
)


@st.cache_data
def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["peak_window"] = np.where(df["day_idx"].between(4, 6), "Peak Days (4-6)", "Standard Days")
    df["high_picking_load"] = np.where(df["picking_load"] > 0.90, "High Load (>0.90)", "Normal Load (<=0.90)")
    return df


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    csv_path = repo_root / "data" / "shipment_sla_data.csv"

    st.title("Supply Chain SLA Risk & Event Space Dashboard")
    st.caption(
        "Interactive monitoring of shipment outcomes (Ω), indexed operational windows (⋃ Aᵢ), "
        "and SLA breach drivers across hubs, days, and carrier tiers."
    )

    if not csv_path.exists():
        st.error(f"Dataset not found at {csv_path}. Run `python .\\data\\generate_data.py` first.")
        return

    df = load_data(csv_path)

    # --- Sidebar Filters ---
    st.sidebar.header("Filter Controls")

    sla_threshold = st.sidebar.slider(
        "SLA Breach Threshold (minutes)",
        min_value=15.0,
        max_value=120.0,
        value=45.0,
        step=5.0,
        help="Shipments with delay_minutes strictly above this threshold count as SLA breaches.",
    )

    selected_hubs = st.sidebar.multiselect(
        "Select Hubs (Index Set H)",
        options=sorted(df["hub"].unique()),
        default=sorted(df["hub"].unique()),
    )

    selected_tiers = st.sidebar.multiselect(
        "Select Carrier Tiers",
        options=sorted(df["carrier_tier"].unique()),
        default=sorted(df["carrier_tier"].unique()),
    )

    min_day, max_day = int(df["day_idx"].min()), int(df["day_idx"].max())
    day_range = st.sidebar.slider(
        "Operational Day Range (Index i)",
        min_value=min_day,
        max_value=max_day,
        value=(min_day, max_day),
    )

    if not selected_hubs or not selected_tiers:
        st.warning("Please select at least one Hub and one Carrier Tier in the sidebar.")
        return

    filtered = df[
        (df["hub"].isin(selected_hubs))
        & (df["carrier_tier"].isin(selected_tiers))
        & (df["day_idx"].between(day_range[0], day_range[1]))
    ].copy()

    filtered["is_breach"] = filtered["delay_minutes"] > sla_threshold
    filtered["breach_label"] = np.where(
        filtered["is_breach"],
        f"Breach (> {sla_threshold:.0f} min)",
        f"Within SLA (<= {sla_threshold:.0f} min)",
    )

    # --- Top KPI Row ---
    total_shipments = len(filtered)
    breach_count = int(filtered["is_breach"].sum())
    breach_rate = (breach_count / total_shipments * 100) if total_shipments > 0 else 0.0
    avg_delay = filtered["delay_minutes"].mean() if total_shipments > 0 else 0.0
    major_count = int((filtered["sla_status"] == "major_delay").sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Shipments |Ω_sub|", f"{total_shipments:,}")
    k2.metric("SLA Breach Count |⋃ B_h|", f"{breach_count:,}", f"{breach_rate:.1f}% breach rate")
    k3.metric("Mean Delivery Delay", f"{avg_delay:.1f} min")
    k4.metric("Major Delays (>90 min)", f"{major_count:,}")

    st.divider()

    # --- Row 1: Daily Breach Trend & Carrier Tier Comparison ---
    col_left, col_right = st.columns([1.3, 1.0])

    with col_left:
        daily_summary = (
            filtered.groupby("day_idx", as_index=False)
            .agg(
                shipments=("shipment_id", "count"),
                breaches=("is_breach", "sum"),
                breach_rate_pct=("is_breach", lambda s: s.mean() * 100),
                mean_delay_min=("delay_minutes", "mean"),
            )
            .sort_values("day_idx")
        )

        fig_daily = go.Figure()
        fig_daily.add_trace(
            go.Bar(
                x=daily_summary["day_idx"],
                y=daily_summary["breaches"],
                name="Breached Shipments (Count)",
                marker_color="#4C78A8",
                hovertemplate="Day %{x}<br>Breaches: %{y}<extra></extra>",
            )
        )
        fig_daily.add_trace(
            go.Scatter(
                x=daily_summary["day_idx"],
                y=daily_summary["breach_rate_pct"],
                name="Breach Rate (%)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#E45756", width=2.5),
                hovertemplate="Day %{x}<br>Breach Rate: %{y:.1f}%<extra></extra>",
            )
        )
        fig_daily.update_layout(
            title="Daily SLA Breaches & Breach Rate Across Operational Days (i)",
            xaxis=dict(title="Operational Day Index (day_idx)", dtick=1),
            yaxis=dict(title="Breached Shipments (Count)"),
            yaxis2=dict(
                title="Breach Rate (%)",
                overlaying="y",
                side="right",
                rangemode="tozero",
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            hovermode="x unified",
            height=380,
        )
        st.plotly_chart(fig_daily, use_container_width=True)

    with col_right:
        tier_summary = (
            filtered.groupby("carrier_tier", as_index=False)
            .agg(
                shipments=("shipment_id", "count"),
                breach_rate_pct=("is_breach", lambda s: s.mean() * 100),
                median_delay_min=("delay_minutes", "median"),
            )
        )
        fig_tier = px.bar(
            tier_summary,
            x="carrier_tier",
            y="breach_rate_pct",
            color="carrier_tier",
            text=tier_summary["breach_rate_pct"].map(lambda v: f"{v:.1f}%"),
            title="SLA Breach Rate (%) by Carrier Tier",
            labels={
                "carrier_tier": "Carrier Tier",
                "breach_rate_pct": "SLA Breach Rate (%)",
            },
            height=380,
        )
        fig_tier.update_traces(textposition="outside")
        fig_tier.update_layout(showlegend=False, yaxis=dict(range=[0, max(50, tier_summary["breach_rate_pct"].max() * 1.2)]))
        st.plotly_chart(fig_tier, use_container_width=True)

    # --- Row 2: Hub x Picking Load Heatmap & Delay Distribution ---
    col_b_left, col_b_right = st.columns(2)

    with col_b_left:
        heatmap_df = (
            filtered.groupby(["hub", "high_picking_load"], as_index=False)["is_breach"]
            .mean()
            .assign(breach_rate_pct=lambda d: d["is_breach"] * 100)
        )
        fig_heat = px.density_heatmap(
            heatmap_df,
            x="high_picking_load",
            y="hub",
            z="breach_rate_pct",
            text_auto=".1f",
            color_continuous_scale="YlOrRd",
            title="SLA Breach Rate (%) by Hub & Picking Load Regime",
            labels={
                "high_picking_load": "Picking Load Event Regime",
                "hub": "Fulfillment Hub (h)",
                "breach_rate_pct": "Breach Rate (%)",
            },
            height=360,
        )
        fig_heat.update_traces(texttemplate="%{z:.1f}%")
        st.plotly_chart(fig_heat, use_container_width=True)

    with col_b_right:
        fig_hist = px.histogram(
            filtered,
            x="delay_minutes",
            color="breach_label",
            nbins=35,
            barmode="overlay",
            opacity=0.75,
            title="Distribution of Delivery Delays (Minutes) & SLA Cutoff",
            labels={
                "delay_minutes": "Delivery Delay (Minutes)",
                "breach_label": "Event Classification (A vs Aᶜ)",
            },
            height=360,
        )
        fig_hist.add_vline(
            x=sla_threshold,
            line_dash="dash",
            line_color="black",
            annotation_text=f"SLA Cutoff ({sla_threshold:.0f}m)",
            annotation_position="top right",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # --- Expandable Data & Event Space Inspector ---
    with st.expander("Inspect Filtered Shipment Records & Event Space Definitions"):
        st.markdown(
            "- **Breach Event ($B$):** Shipments with `delay_minutes > SLA Breach Threshold`.\n"
            "- **Complement Event ($B^C$):** Shipments with `delay_minutes <= SLA Breach Threshold` (within SLA).\n"
            "- **Peak Operational Window:** `day_idx` between `4` and `6` (inclusive)."
        )
        st.dataframe(
            filtered[["shipment_id", "day_idx", "hub", "carrier_tier", "picking_load", "delay_minutes", "sla_status", "breach_label"]],
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()