from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


def is_sigma_algebra(family: list[frozenset[str]], omega: frozenset[str]) -> tuple[bool, list[str]]:
    """Verify (i) empty set in family, (ii) closed under complements, (iii) closed under finite/pairwise unions."""
    reasons: list[str] = []
    fs_set = set(family)

    if frozenset() not in fs_set:
        reasons.append("Missing empty set.")

    for event in family:
        comp = omega - event
        if comp not in fs_set:
            reasons.append(f"Missing complement for event of size {len(event)}.")
            break

    for e1, e2 in combinations(family, 2):
        if (e1 | e2) not in fs_set:
            reasons.append("Not closed under unions.")
            break

    return len(reasons) == 0, reasons


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_path = repo_root / "data" / "shipment_sla_data.csv"
    df = pd.read_csv(data_path)

    omega = frozenset(df["shipment_id"])
    n_total = len(omega)

    # --- STAGE 1: Index Sets & Unions ---
    days = sorted(df["day_idx"].unique())
    major_by_day = {
        i: frozenset(df[(df["day_idx"] == i) & (df["sla_status"] == "major_delay")]["shipment_id"])
        for i in days
    }
    union_major_days = frozenset().union(*major_by_day.values())

    hubs = sorted(df["hub"].unique())
    breach_by_hub = {
        h: frozenset(df[(df["hub"] == h) & (df["delay_minutes"] > 45.0)]["shipment_id"])
        for h in hubs
    }
    union_breach_hubs = frozenset().union(*breach_by_hub.values())

    print("=== STAGE 1: INDEX SETS & UNIONS ===")
    print(f"|Omega| = {n_total}")
    print(f"|U_{{i in I}} A_i| (major delays across days 1..10) = {len(union_major_days)} ({len(union_major_days)/n_total:.2%})")
    print(f"|U_{{h in H}} B_h| (SLA breaches >45m across hubs)   = {len(union_breach_hubs)} ({len(union_breach_hubs)/n_total:.2%})")

    # --- STAGE 2: Sigma-Algebra on SLA Status Partition ---
    m_set = frozenset(df[df["sla_status"] == "major_delay"]["shipment_id"])
    n_set = frozenset(df[df["sla_status"] == "minor_delay"]["shipment_id"])
    o_set = frozenset(df[df["sla_status"] == "on_time"]["shipment_id"])

    # Generated sigma-algebra from {M, N, O} (8 events)
    base_atoms = [m_set, n_set, o_set]
    sigma_ops: list[frozenset[str]] = [frozenset()]
    for r in range(1, len(base_atoms) + 1):
        for comb in combinations(base_atoms, r):
            sigma_ops.append(frozenset().union(*comb))

    # Incomplete family missing M^C (minor_delay U on_time)
    incomplete_family = [frozenset(), m_set, omega]

    ok_ops, reasons_ops = is_sigma_algebra(sigma_ops, omega)
    ok_inc, reasons_inc = is_sigma_algebra(incomplete_family, omega)

    print("\n=== STAGE 2: SIGMA-ALGEBRA CLOSURE ===")
    print(f"Generated SLA sigma-algebra (8 events) valid: {ok_ops}, reasons: {reasons_ops}")
    print(f"Incomplete family [empty, M, Omega] valid:   {ok_inc}, reasons: {reasons_inc}")

    # --- STAGE 3: Intersection of Two Stakeholder Sigma-Algebras ---
    # Stakeholder 1 (Ops): tracks high picking load (>0.90) and its complement
    high_load = frozenset(df[df["picking_load"] > 0.90]["shipment_id"])
    sigma_load = [frozenset(), high_load, omega - high_load, omega]

    # Stakeholder 2 (SLA): tracks any breach (>45m) and its complement
    any_breach = frozenset(df[df["delay_minutes"] > 45.0]["shipment_id"])
    sigma_breach = [frozenset(), any_breach, omega - any_breach, omega]

    # Intersection of two sigma-algebras is again a sigma-algebra (Lemma 1.4)
    sigma_common = [e for e in sigma_load if e in set(sigma_breach)]
    ok_common, _ = is_sigma_algebra(sigma_common, omega)
    overlap_count = len(high_load & any_breach)
    high_load_count = max(len(high_load), 1)

    print("\n=== STAGE 3: STAKEHOLDER INTERSECTION ===")
    print(f"Common sigma-algebra event count: {len(sigma_common)} (valid: {ok_common})")
    print(f"Breach rate when picking_load > 0.90: {overlap_count}/{high_load_count} ({overlap_count/high_load_count:.2%})")
    print(f"Overall breach rate:                  {len(any_breach)}/{n_total} ({len(any_breach)/n_total:.2%})")

    # --- STAGE 4: Operational Drivers & Baseline Risk Model ---
    df_feat = df.copy()
    df_feat["is_breach"] = (df_feat["delay_minutes"] > 45.0).astype(int)
    df_feat["peak_window"] = df_feat["day_idx"].between(4, 6).astype(int)
    df_feat["high_load_flag"] = (df_feat["picking_load"] > 0.90).astype(int)
    df_feat["tier2_flag"] = (df_feat["carrier_tier"] == "Tier_2").astype(int)

    print("\n=== STAGE 4: BREACH RATES BY DRIVER ===")
    print("By peak window (days 4-6 vs other):")
    print(df_feat.groupby("peak_window")["is_breach"].agg(["count", "mean"]))
    print("\nBy carrier tier:")
    print(df_feat.groupby("carrier_tier")["is_breach"].agg(["count", "mean"]))

    X = pd.get_dummies(
        df_feat[["day_idx", "picking_load", "peak_window", "high_load_flag", "tier2_flag", "hub"]],
        columns=["hub"],
        drop_first=True,
    )
    y = df_feat["is_breach"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    print(f"\nBaseline SLA Breach Classifier ROC-AUC: {auc:.3f}")


if __name__ == "__main__":
    main()