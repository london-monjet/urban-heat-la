"""Train models and score them honestly, on map blocks they have never seen."""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import model_math as mm

PROC_DIR = config.ROOT / "data" / "processed"
FIG_DIR = config.ROOT / "outputs" / "figures"
RESULTS_DIR = config.ROOT / "outputs" / "results"
MODEL_DIR = config.ROOT / "models"

# (label, model, feature set). The baseline and linear model are the yardsticks.
CANDIDATES = [
    ("Baseline: city median", "baseline", "all"),
    ("Linear regression", "linear", "all"),
    ("Random forest", "random_forest", "all"),
    ("Gradient boosting", "gradient_boosting", "all"),
    ("Gradient boosting, land features only", "gradient_boosting", "land"),
]
FEATURE_SETS = {"all": mm.FEATURES_ALL, "land": mm.FEATURES_LAND}


def load_training_table():
    path = PROC_DIR / "grid_features.parquet"
    if not path.exists():
        raise SystemExit("grid_features.parquet is missing.")
    df = pd.read_parquet(path)
    train = df[df["usable"]].reset_index(drop=True)
    if len(train) < 1000:
        raise SystemExit(f"Only {len(train):,} usable cells.")
    print(f"Training on {len(train):,} usable cells in {train['block_id'].nunique():,} map blocks")
    return train


def score_candidates(train):
    """Score every candidate with spatial blocks and, for comparison, with random splits."""

    y = train["lst_c"]
    spatial = mm.spatial_splits(train["block_id"], config.N_FOLDS)
    shuffled = mm.random_splits(len(train), config.N_FOLDS, config.RANDOM_SEED)

    rows, oof, importances = [], {}, {}
    for label, key, fset in CANDIDATES:
        X = train[FEATURE_SETS[fset]]
        print(f"  {label} ...")
        want_importance = key == "gradient_boosting"
        p_sp, folds, imp = mm.cross_validate(X, y, spatial, key, importance=want_importance)
        p_rd, _, _ = mm.cross_validate(X, y, shuffled, key)

        rows.append({
            "model": label,
            "spatial_rmse_c": mm.rmse(y, p_sp), "spatial_mae_c": mm.mae(y, p_sp), "spatial_r2": mm.r2(y, p_sp),
            "random_rmse_c": mm.rmse(y, p_rd), "random_r2": mm.r2(y, p_rd),
        })
        oof[label] = (p_sp, folds)
        if imp is not None:
            importances[label] = imp
    return pd.DataFrame(rows), oof, importances


def print_results(results):
    print("\nScores (lower RMSE is better, higher R2 is better):")
    show = results.copy()
    for c in show.columns[1:]:
        show[c] = show[c].round(2)
    print(show.to_string(index=False))

    best = results[results["model"] != "Baseline: city median"].sort_values("spatial_rmse_c").iloc[0]
    gap = best["random_r2"] - best["spatial_r2"]
    print(f"\nBest on unseen map blocks: {best['model']} "
          f"(RMSE {best['spatial_rmse_c']:.2f} deg C, R2 {best['spatial_r2']:.2f}).")
    print(f"A random split would have said R2 {best['random_r2']:.2f} (a difference of {gap:+.2f}).")
    base = results.iloc[0]
    if best["spatial_rmse_c"] >= base["spatial_rmse_c"]:
        print("WARNING: the best model is no better than the baseline.")


def save_importance_figure(importances, path):
    fig, axes = plt.subplots(1, len(importances), figsize=(6 * len(importances), 4.5), squeeze=False)
    for ax, (label, imp) in zip(axes[0], importances.items()):
        imp = imp.sort_values()
        ax.barh(imp.index, imp.values, color="#c0392b")
        ax.set_title(label)
        ax.set_xlabel("Error added when the feature is shuffled (deg C)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_predicted_vs_actual(y, pred, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    hb = ax.hexbin(y, pred, gridsize=60, bins="log", cmap="viridis", mincnt=1)
    lo, hi = float(min(y.min(), np.nanmin(pred))), float(max(y.max(), np.nanmax(pred)))
    ax.plot([lo, hi], [lo, hi], color="white", lw=1, ls="--")
    ax.set_xlabel("Measured surface temperature (deg C)")
    ax.set_ylabel("Predicted on unseen blocks (deg C)")
    fig.colorbar(hb, ax=ax, label="cells (log scale)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_residual_map(train, residual, spec, path):
    grid = np.full((spec["nrows"], spec["ncols"]), np.nan)
    grid[train["row"].to_numpy(), train["col"].to_numpy()] = residual
    limit = float(np.nanpercentile(np.abs(grid), 98))
    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_title("Prediction error on unseen blocks\n(red = model too hot, blue = model too cool)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.7, label="predicted minus measured (deg C)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    spec = json.loads((PROC_DIR / "grid_spec.json").read_text(encoding="utf-8"))
    train = load_training_table()

    print("Scoring each model")
    results, oof, importances = score_candidates(train)
    print_results(results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(RESULTS_DIR / "model_scores.csv", index=False)

    # Figures use the gradient boosting model that has every feature
    label = "Gradient boosting"
    pred, folds = oof[label]
    save_importance_figure(importances, FIG_DIR / "feature_importance.png")
    save_predicted_vs_actual(train["lst_c"], pred, FIG_DIR / "predicted_vs_actual.png")
    save_residual_map(train, pred - train["lst_c"].to_numpy(), spec, FIG_DIR / "residual_map.png")

    out = train[["cell_id", "lst_c"]].copy()
    out["pred_lst_c"] = pred.astype("float32")
    out["fold"] = folds
    out.to_parquet(PROC_DIR / "oof_predictions.parquet", index=False)

    # Final models: trained on every usable cell
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, fset in [("all", "all"), ("land", "land")]:
        model = mm.make_model("gradient_boosting")
        model.fit(train[FEATURE_SETS[fset]], train["lst_c"])
        joblib.dump({"model": model, "features": FEATURE_SETS[fset]}, MODEL_DIR / f"heat_model_{name}.joblib")

    print("\nSaved outputs/results/model_scores.csv, three figures in outputs/figures/, "
          "data/processed/oof_predictions.parquet, and models/heat_model_*.joblib")


if __name__ == "__main__":
    main()