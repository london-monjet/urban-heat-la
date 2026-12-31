"""Tree canopy scenarios, then the equity overlay and a heat-priority score for every tract."""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import scenario_math as sm

PROC_DIR = config.ROOT / "data" / "processed"
RAW_DIR = config.ROOT / "data" / "raw"
FIG_DIR = config.ROOT / "outputs" / "figures"
RESULTS_DIR = config.ROOT / "outputs" / "results"
MODEL_PATH = config.ROOT / "models" / "heat_model_land.joblib"
ACS_PATH = RAW_DIR / f"acs_{config.ACS_YEAR}_la_county_tracts.csv"

EQUITY_COLUMNS = ["median_income", "poverty_rate", "pct_people_of_color", "pct_65_plus"]


def load_inputs():
    missing = [p for p in (PROC_DIR / "grid_features.parquet", MODEL_PATH, ACS_PATH) if not p.exists()]
    if missing:
        names = ", ".join(p.name for p in missing)
        raise SystemExit(
            f"Missing: {names}."
        )
    df = pd.read_parquet(PROC_DIR / "grid_features.parquet")
    train = df[df["usable"] & df["tract_geoid"].notna()].reset_index(drop=True)
    bundle = joblib.load(MODEL_PATH)
    acs = pd.read_csv(ACS_PATH, dtype={"GEOID": str})
    acs["GEOID"] = acs["GEOID"].str.zfill(11)
    return train, bundle, sm.acs_metrics(acs)


def run_scenarios(train, bundle):
    """Predict every usable cell as it is, then again with extra canopy. Returns the table plus diagnostics."""

    model, feats = bundle["model"], bundle["features"]
    ceiling = float(train["tree_canopy"].quantile(0.995))
    cap = min(config.CANOPY_CAP_PCT, ceiling)
    print(f"Canopy cap for the scenarios: {cap:.0f}% (the real data goes up to {ceiling:.0f}% at the 99.5th percentile)")

    base = model.predict(train[feats])
    train = train.copy()
    train["pred_base"] = base
    diagnostics = {}
    for d in config.CANOPY_DELTAS:
        scen = train[feats].copy()
        scen["tree_canopy"] = sm.apply_canopy_scenario(
            train["tree_canopy"], train["impervious"], d, cap, config.PLANTABLE_MAX_IMPERVIOUS
        )
        train[f"changed_{d}"] = scen["tree_canopy"].to_numpy() > train["tree_canopy"].to_numpy()
        train[f"cooling_{d}_c"] = base - model.predict(scen)      # positive = cooler
        changed = train[f"changed_{d}"]
        diagnostics[d] = {
            "share_changed": float(changed.mean()),
            "mean_cooling_changed": float(train.loc[changed, f"cooling_{d}_c"].mean()) if changed.any() else np.nan,
            "share_warming": float((train.loc[changed, f"cooling_{d}_c"] < -0.05).mean()) if changed.any() else np.nan,
        }
    return train, diagnostics


def canopy_response_curve(train, bundle, points=(0, 10, 20, 30, 40), n=5000):
    """Average predicted temperature if every sampled cell had exactly this much canopy."""

    model, feats = bundle["model"], bundle["features"]
    sample = train[feats].sample(min(n, len(train)), random_state=config.RANDOM_SEED)
    out = {}
    for c in points:
        s = sample.copy()
        s["tree_canopy"] = float(c)
        out[c] = float(model.predict(s).mean())
    return out


def build_tract_table(train, metrics):
    cool_cols = [f"cooling_{d}_c" for d in config.CANOPY_DELTAS]
    train = train.copy()
    train["plantable"] = (train["impervious"] < config.PLANTABLE_MAX_IMPERVIOUS).astype(float)
    cols = ["lst_c", "pred_base", "tree_canopy", "impervious", "plantable"] + cool_cols
    tracts = sm.summarize_by_tract(train, cols).rename(columns={"lst_c": "lst_mean_c", "pred_base": "pred_mean_c"})

    city_mean = float(train["lst_c"].mean())
    tracts = tracts[tracts["n_cells"] >= config.MIN_TRACT_CELLS].reset_index(drop=True)
    tracts["lst_above_city_c"] = tracts["lst_mean_c"] - city_mean
    tracts["lst_above_city_f"] = sm.c_to_f_difference(tracts["lst_above_city_c"])

    tracts = tracts.merge(metrics, on="GEOID", how="left", validate="one_to_one")

    tracts["heat_pct"] = sm.percentile_rank(tracts["lst_mean_c"]).to_numpy()
    tracts["vulnerability_pct"] = sm.vulnerability_score(tracts).to_numpy()
    mid = config.CANOPY_DELTAS[len(config.CANOPY_DELTAS) // 2]
    tracts["benefit_pct"] = sm.percentile_rank(tracts[f"cooling_{mid}_c"]).to_numpy()
    tracts["priority"] = sm.priority_score(
        tracts["heat_pct"], tracts["vulnerability_pct"], tracts["benefit_pct"], config.PRIORITY_WEIGHTS
    )
    tracts["priority_rank"] = tracts["priority"].rank(ascending=False, method="min")

    hot_cut = tracts["lst_mean_c"].quantile(config.HOT_TRACT_PERCENTILE)
    tracts["hot"] = tracts["lst_mean_c"] >= hot_cut
    tracts["hot_and_vulnerable"] = tracts["hot"] & (tracts["vulnerability_pct"] >= 0.5)
    return tracts, city_mean, mid


def print_summary(train, tracts, city_mean, mid, diagnostics, curve):
    print(f"\nCity mean surface temperature: {city_mean:.1f} deg C across {len(train):,} cells")
    print(f"Tracts analysed: {len(tracts):,} (each with at least {config.MIN_TRACT_CELLS} cells)")

    print("\nWhat the model says about canopy (average over a sample of cells):")
    base_t = curve[min(curve)]
    for c, t in curve.items():
        print(f"  {c:>2}% canopy: {t - base_t:+.2f} deg C compared with 0% canopy")

    print("\nScenarios:")
    for d, info in diagnostics.items():
        print(f"  +{d} points: trees added in {info['share_changed']:.0%} of cells; "
              f"those cells cool by {info['mean_cooling_changed']:.2f} deg C on average; "
              f"{info['share_warming']:.1%} of them show warming (should be near 0)")
        col = f"cooling_{d}_c"
        print(f"           tract average cooling: median {tracts[col].median():.2f}, "
              f"largest {tracts[col].max():.2f} deg C")

    hot = tracts[tracts["hot"]]
    hv = tracts[tracts["hot_and_vulnerable"]]
    print(f"\nHot tracts (hottest {1 - config.HOT_TRACT_PERCENTILE:.0%}): {len(hot):,}, "
          f"averaging {hot['lst_above_city_f'].mean():.1f} deg F above the city mean")
    print(f"Hot and above-median vulnerability: {len(hv):,}, "
          f"averaging {hv['lst_above_city_f'].mean():.1f} deg F above the city mean")

    print("\nEquity: average surface temperature by quarter of tracts (unweighted by population)")
    for col in EQUITY_COLUMNS:
        q = sm.quartile_table(tracts, col, ["lst_above_city_f", f"cooling_{mid}_c"])
        low, high = q["lst_above_city_f"].iloc[0], q["lst_above_city_f"].iloc[-1]
        print(f"  {col}: lowest quarter {low:+.1f} deg F, highest quarter {high:+.1f} deg F vs city mean")
    print("\nSpearman correlation of each measure with tract temperature:")
    for col in EQUITY_COLUMNS:
        print(f"  {col}: {tracts[col].corr(tracts['lst_mean_c'], method='spearman'):+.2f}")

    print(f"\nTen highest-priority tracts")
    top = tracts.nsmallest(10, "priority_rank")
    for _, r in top.iterrows():
        income = f"${r['median_income']:,.0f}" if pd.notna(r["median_income"]) else "n/a"
        print(f"  {r['GEOID']}: {r['lst_above_city_f']:+.1f} deg F, median income {income}, "
              f"poverty {r['poverty_rate']:.0%}, cools {r[f'cooling_{mid}_c']:.2f} deg C at +{mid}")


def save_equity_figure(tracts, mid, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    panels = [("median_income", "lst_above_city_f", "Median household income (quarters of tracts)",
               "Surface temperature vs city mean (deg F)", "#c0392b"),
              ("pct_people_of_color", "lst_above_city_f", "Share people of color (quarters of tracts)",
               "Surface temperature vs city mean (deg F)", "#c0392b"),
              ("median_income", f"cooling_{mid}_c", "Median household income (quarters of tracts)",
               f"Predicted cooling from +{mid} points of canopy (deg C)", "#2874a6")]
    for ax, (group, value, xl, yl, color) in zip(axes, panels):
        q = sm.quartile_table(tracts, group, [value])
        ax.bar(range(len(q)), q[value], color=color)
        ax.set_xticks(range(len(q)))
        ax.set_xticklabels([str(i).split(" ")[0] for i in q.index])
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.axhline(0, color="black", lw=0.8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_priority_map(train, tracts, spec, path):
    lookup = tracts.set_index("GEOID")["priority"]
    values = train["tract_geoid"].map(lookup).to_numpy()
    grid = np.full((spec["nrows"], spec["ncols"]), np.nan)
    grid[train["row"].to_numpy(), train["col"].to_numpy()] = values
    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(grid, cmap="magma_r", vmin=0, vmax=1)
    ax.set_title("Heat-priority score by tract\n(darker = hotter, more vulnerable, more to gain from trees)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.7, label="priority (0 to 1)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    spec = json.loads((PROC_DIR / "grid_spec.json").read_text(encoding="utf-8"))
    train, bundle, metrics = load_inputs()
    print(f"Scenarios use the model with these features: {bundle['features']}")

    train, diagnostics = run_scenarios(train, bundle)
    curve = canopy_response_curve(train, bundle)
    tracts, city_mean, mid = build_tract_table(train, metrics)
    print_summary(train, tracts, city_mean, mid, diagnostics, curve)

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tracts.to_parquet(PROC_DIR / "tract_results.parquet", index=False)
    tracts.to_csv(PROC_DIR / "tract_results.csv", index=False)

    rows = []
    for col in EQUITY_COLUMNS:
        q = sm.quartile_table(tracts, col, ["lst_above_city_f", f"cooling_{mid}_c"]).reset_index()
        q.insert(0, "measure", col)
        q = q.rename(columns={col: "quarter"})
        rows.append(q)
    pd.concat(rows).round(3).to_csv(RESULTS_DIR / "equity_summary.csv", index=False)

    save_equity_figure(tracts, mid, FIG_DIR / "equity_overlay.png")
    save_priority_map(train, tracts, spec, FIG_DIR / "priority_map.png")
    print("\nSaved data/processed/tract_results.parquet and .csv, outputs/results/equity_summary.csv, "
          "and two figures in outputs/figures/")


if __name__ == "__main__":
    main()