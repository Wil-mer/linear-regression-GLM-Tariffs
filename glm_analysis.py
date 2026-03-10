# Project 2
# Wilmer Liljenström

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2


ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "GLM_KTH_Data_Train.csv"
EVAL_PATH = ROOT / "GLM_KTH_Data_Eval.csv"
OUTPUT_DIR = ROOT / "outputs"
FIGURES_DIR = ROOT / "figures"

TARGET_LOSS_RATIO = 0.90
RANDOM_STATE = 42
CV_FOLDS = 3

PERSONS_BINS = [0, 1, 5, 10, 25, 100, 1000, np.inf]
PERSONS_LABELS = ["1", "2-5", "6-10", "11-25", "26-100", "101-1000", "1000+"]

AGE_BINS = [0, 1, 3, 10, 20, 40, np.inf]
AGE_LABELS = ["0-1", "1-3", "3-10", "10-20", "20-40", "40+"]

ACTIVITY_GROUPS = {
    "Low": ["A", "D", "E", "F", "H", "N", "O", "T", "X"],
    "Mid": ["C", "G", "L", "M", "R", "S"],
    "High": ["B", "I", "J", "K", "P", "Q", "U"],
}
ACTIVITY_LEVELS = list(ACTIVITY_GROUPS)

TRAVEL_LEVELS = ["Sweden", "Nordic countries", "Europe", "Whole world"]
DANGER_LEVELS = ["Excluded", "Not Excluded"]

RATING_GROUPS = {
    "Other": ["AN", "C", "IR", "missing"],
    "A_B": ["A", "B"],
    "AA": ["AA"],
    "AAA": ["AAA"],
}
RATING_LEVELS = list(RATING_GROUPS)

BASE_LEVELS = {
    "persons_group": "1",
    "age_group": "0-1",
    "activity_group": "Low",
    "travel_group": "Sweden",
    "danger_group": "Excluded",
    "rating_group": "Other",
}

GROUP_LABELS = {
    "persons_group": "NumberOfPersons",
    "age_group": "CompanyAge",
    "activity_group": "ActivityGroup",
    "travel_group": "TravellingArea",
    "danger_group": "DangerousAreas",
    "rating_group": "FinancialGroup",
}

FORMULA_TERMS = {
    "persons_group": "C(persons_group, Treatment(reference='1'))",
    "age_group": "C(age_group, Treatment(reference='0-1'))",
    "activity_group": "C(activity_group, Treatment(reference='Low'))",
    "travel_group": "C(travel_group, Treatment(reference='Sweden'))",
    "danger_group": "C(danger_group, Treatment(reference='Excluded'))",
    "rating_group": "C(rating_group, Treatment(reference='Other'))",
}

CORE_KEYS = ["persons_group", "age_group", "activity_group", "danger_group"]
SELECTED_KEYS = CORE_KEYS + ["travel_group"]
RATING_AUGMENTED_KEYS = SELECTED_KEYS + ["rating_group"]


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    keys: list[str]


CANDIDATES = [
    CandidateSpec("core", CORE_KEYS),
    CandidateSpec("selected", SELECTED_KEYS),
    CandidateSpec("selected_plus_rating", RATING_AUGMENTED_KEYS),
]


def ensure_directories() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)


def ordered_categorical(values: pd.Series, categories: list[str]) -> pd.Categorical:
    return pd.Categorical(values, categories=categories, ordered=True)


def add_grouped_variables(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    persons = pd.cut(
        out["NumberOfPersons"],
        bins=PERSONS_BINS,
        labels=PERSONS_LABELS,
        include_lowest=True,
    )
    ages = pd.cut(
        out["CompanyAge"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
    )

    activity_map = {code: level for level, codes in ACTIVITY_GROUPS.items() for code in codes}
    rating_map = {code: level for level, codes in RATING_GROUPS.items() for code in codes}

    out["persons_group"] = ordered_categorical(pd.Series(persons.astype(str)), PERSONS_LABELS)
    out["age_group"] = ordered_categorical(pd.Series(ages.astype(str)), AGE_LABELS)
    out["activity_group"] = ordered_categorical(out["ActivityCode"].map(activity_map), ACTIVITY_LEVELS)
    out["travel_group"] = ordered_categorical(out["TravellingArea"], TRAVEL_LEVELS)
    out["danger_group"] = ordered_categorical(out["DangerousAreas"], DANGER_LEVELS)
    out["rating_group"] = ordered_categorical(out["FinancialRating"].map(rating_map), RATING_LEVELS)

    if "Duration" not in out:
        out["Duration"] = 1.0

    if "NumberOfClaims" in out and "ClaimCost" in out:
        out["avg_claim"] = np.where(
            out["NumberOfClaims"] > 0,
            out["ClaimCost"] / out["NumberOfClaims"],
            np.nan,
        )

    return out


def group_definition_table() -> pd.DataFrame:
    rows: list[dict[str, str]] = []

    for level in PERSONS_LABELS:
        rows.append({"variable": "NumberOfPersons", "group": level, "definition": level})

    age_definitions = {
        "0-1": "(0, 1]",
        "1-3": "(1, 3]",
        "3-10": "(3, 10]",
        "10-20": "(10, 20]",
        "20-40": "(20, 40]",
        "40+": "(40, inf)",
    }
    for level in AGE_LABELS:
        rows.append({"variable": "CompanyAge", "group": level, "definition": age_definitions[level]})

    for level, codes in ACTIVITY_GROUPS.items():
        rows.append(
            {
                "variable": "ActivityGroup",
                "group": level,
                "definition": ",".join(codes),
            }
        )

    for level in TRAVEL_LEVELS:
        rows.append({"variable": "TravellingArea", "group": level, "definition": level})

    for level in DANGER_LEVELS:
        rows.append({"variable": "DangerousAreas", "group": level, "definition": level})

    for level, codes in RATING_GROUPS.items():
        rows.append(
            {
                "variable": "FinancialGroup",
                "group": level,
                "definition": ",".join(codes),
            }
        )

    return pd.DataFrame(rows)


def experience_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    grouped = (
        df.groupby(group_col, observed=False)
        .agg(
            rows=("RiskYear", "size"),
            exposure=("Duration", "sum"),
            claims=("NumberOfClaims", "sum"),
            claim_rows=("NumberOfClaims", lambda x: int((x > 0).sum())),
            claim_cost=("ClaimCost", "sum"),
        )
        .reset_index()
    )

    grouped["frequency_per_year"] = grouped["claims"] / grouped["exposure"]
    grouped["average_severity"] = grouped["claim_cost"] / grouped["claims"].replace(0, np.nan)
    grouped["pure_premium"] = grouped["claim_cost"] / grouped["exposure"]
    grouped[group_col] = grouped[group_col].astype(str)
    grouped = grouped.rename(columns={group_col: "level"})
    return grouped


def fit_frequency_model(df: pd.DataFrame, keys: list[str]):
    formula = "NumberOfClaims ~ " + " + ".join(FORMULA_TERMS[key] for key in keys)
    return smf.glm(
        formula=formula,
        data=df,
        family=sm.families.Poisson(),
        offset=np.log(df["Duration"]),
    ).fit()


def fit_severity_model(df: pd.DataFrame, keys: list[str]):
    claim_df = df[df["NumberOfClaims"] > 0].copy()
    formula = "avg_claim ~ " + " + ".join(FORMULA_TERMS[key] for key in keys)
    return smf.glm(
        formula=formula,
        data=claim_df,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        var_weights=claim_df["NumberOfClaims"],
    ).fit()


def likelihood_ratio_test(model_small, model_big) -> tuple[float, int, float]:
    lr_stat = 2.0 * (model_big.llf - model_small.llf)
    df_diff = int(model_big.df_model - model_small.df_model)
    p_value = float(chi2.sf(lr_stat, df_diff))
    return float(lr_stat), df_diff, p_value


def kfold_indices(n_rows: int, n_folds: int, seed: int):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_rows)
    folds = np.array_split(indices, n_folds)
    for fold_idx in range(n_folds):
        test_idx = folds[fold_idx]
        train_idx = np.concatenate([folds[i] for i in range(n_folds) if i != fold_idx])
        yield train_idx, test_idx


def predict_compound_cost(
    freq_model,
    sev_model,
    df: pd.DataFrame,
    duration: pd.Series | np.ndarray | float,
) -> np.ndarray:
    offset = np.log(np.asarray(duration, dtype=float))
    predicted_frequency = np.asarray(freq_model.predict(df, offset=offset), dtype=float)
    predicted_severity = np.asarray(sev_model.predict(df), dtype=float)
    return predicted_frequency * predicted_severity


def cross_validated_claim_cost_metrics(df: pd.DataFrame, keys: list[str], n_folds: int, seed: int) -> tuple[float, float]:
    mse_values: list[float] = []
    mae_values: list[float] = []

    for train_idx, test_idx in kfold_indices(len(df), n_folds=n_folds, seed=seed):
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()
        freq_model = fit_frequency_model(train_df, keys)
        sev_model = fit_severity_model(train_df, keys)
        predicted_cost = predict_compound_cost(freq_model, sev_model, test_df, test_df["Duration"])
        error = test_df["ClaimCost"].to_numpy(dtype=float) - predicted_cost
        mse_values.append(float(np.mean(error**2)))
        mae_values.append(float(np.mean(np.abs(error))))

    return float(np.mean(mse_values)), float(np.mean(mae_values))


def candidate_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple]]:
    rows: list[dict[str, float | str | int]] = []
    fitted_models: dict[str, tuple] = {}

    for candidate in CANDIDATES:
        freq_model = fit_frequency_model(df, candidate.keys)
        sev_model = fit_severity_model(df, candidate.keys)
        cv_mse, cv_mae = cross_validated_claim_cost_metrics(df, candidate.keys, n_folds=CV_FOLDS, seed=RANDOM_STATE)
        fitted_models[candidate.name] = (freq_model, sev_model)
        rows.append(
            {
                "candidate": candidate.name,
                "n_variables": len(candidate.keys),
                "frequency_aic": float(freq_model.aic),
                "severity_aic": float(sev_model.aic),
                "combined_aic": float(freq_model.aic + sev_model.aic),
                "frequency_pearson_over_df": float(freq_model.pearson_chi2 / freq_model.df_resid),
                "severity_deviance_over_df": float(sev_model.deviance / sev_model.df_resid),
                "cv_claim_cost_mse": cv_mse,
                "cv_claim_cost_mae": cv_mae,
            }
        )

    metrics = pd.DataFrame(rows).sort_values("combined_aic").reset_index(drop=True)
    return metrics, fitted_models


def lrt_summary(fitted_models: dict[str, tuple]) -> pd.DataFrame:
    core_freq, core_sev = fitted_models["core"]
    sel_freq, sel_sev = fitted_models["selected"]
    rating_freq, rating_sev = fitted_models["selected_plus_rating"]

    tests = []
    for model_name, small, big in [
        ("frequency_add_travel", core_freq, sel_freq),
        ("severity_add_travel", core_sev, sel_sev),
        ("frequency_add_rating", sel_freq, rating_freq),
        ("severity_add_rating", sel_sev, rating_sev),
    ]:
        lr_stat, df_diff, p_value = likelihood_ratio_test(small, big)
        tests.append(
            {
                "comparison": model_name,
                "lr_stat": lr_stat,
                "df_diff": df_diff,
                "p_value": p_value,
            }
        )

    travel_lr = likelihood_ratio_test(core_freq, sel_freq)
    travel_sev_lr = likelihood_ratio_test(core_sev, sel_sev)
    rating_lr = likelihood_ratio_test(sel_freq, rating_freq)
    rating_sev_lr = likelihood_ratio_test(sel_sev, rating_sev)
    tests.append(
        {
            "comparison": "combined_add_travel",
            "lr_stat": travel_lr[0] + travel_sev_lr[0],
            "df_diff": travel_lr[1] + travel_sev_lr[1],
            "p_value": float(chi2.sf(travel_lr[0] + travel_sev_lr[0], travel_lr[1] + travel_sev_lr[1])),
        }
    )
    tests.append(
        {
            "comparison": "combined_add_rating",
            "lr_stat": rating_lr[0] + rating_sev_lr[0],
            "df_diff": rating_lr[1] + rating_sev_lr[1],
            "p_value": float(chi2.sf(rating_lr[0] + rating_sev_lr[0], rating_lr[1] + rating_sev_lr[1])),
        }
    )

    return pd.DataFrame(tests)


def build_reference_frame(**overrides) -> pd.DataFrame:
    row = BASE_LEVELS.copy()
    row.update(overrides)
    row["Duration"] = 1.0
    return pd.DataFrame([row])


def factor_table(freq_model, sev_model, keys: list[str]) -> tuple[pd.DataFrame, float, float, float]:
    baseline_df = build_reference_frame()
    base_frequency = float(freq_model.predict(baseline_df, offset=np.log([1.0]))[0])
    base_severity = float(sev_model.predict(baseline_df)[0])
    base_pure_premium = base_frequency * base_severity

    level_map = {
        "persons_group": PERSONS_LABELS,
        "age_group": AGE_LABELS,
        "activity_group": ACTIVITY_LEVELS,
        "travel_group": TRAVEL_LEVELS,
        "danger_group": DANGER_LEVELS,
    }

    rows: list[dict[str, float | str]] = []
    for key in keys:
        for level in level_map[key]:
            ref_df = build_reference_frame(**{key: level})
            frequency = float(freq_model.predict(ref_df, offset=np.log([1.0]))[0])
            severity = float(sev_model.predict(ref_df)[0])
            rows.append(
                {
                    "variable": GROUP_LABELS[key],
                    "level": level,
                    "frequency_factor": frequency / base_frequency,
                    "severity_factor": severity / base_severity,
                    "final_factor": (frequency / base_frequency) * (severity / base_severity),
                }
            )

    return pd.DataFrame(rows), base_frequency, base_severity, base_pure_premium


def portfolio_leveling(
    eval_df: pd.DataFrame,
    freq_model,
    sev_model,
    base_frequency: float,
    base_severity: float,
    base_pure_premium: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    predicted_claim_cost = predict_compound_cost(freq_model, sev_model, eval_df, duration=1.0)
    total_risk_factor = predicted_claim_cost / base_pure_premium

    forecast_claim_cost = float(np.sum(predicted_claim_cost))
    target_total_premium = forecast_claim_cost / TARGET_LOSS_RATIO
    total_risk_units = float(np.sum(total_risk_factor))
    gamma_0 = target_total_premium / total_risk_units

    premiums = eval_df[["PolID", "RiskYear"]].copy()
    premiums["predicted_annual_frequency"] = np.asarray(freq_model.predict(eval_df, offset=np.log(np.ones(len(eval_df)))), dtype=float)
    premiums["predicted_average_severity"] = np.asarray(sev_model.predict(eval_df), dtype=float)
    premiums["predicted_annual_claim_cost"] = predicted_claim_cost
    premiums["total_risk_factor"] = total_risk_factor
    premiums["premium"] = gamma_0 * premiums["total_risk_factor"]

    summary = pd.DataFrame(
        [
            {
                "baseline_annual_frequency": base_frequency,
                "baseline_average_severity": base_severity,
                "baseline_model_pure_premium": base_pure_premium,
                "forecast_claim_cost_eval": forecast_claim_cost,
                "target_loss_ratio": TARGET_LOSS_RATIO,
                "target_total_premium": target_total_premium,
                "total_risk_units_eval": total_risk_units,
                "gamma_0": gamma_0,
                "leveling_factor_vs_model_baseline": gamma_0 / base_pure_premium,
            }
        ]
    )

    return summary, premiums


def goodness_of_fit_table(freq_model, sev_model) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": "frequency",
                "family": "Poisson log-link",
                "n_obs": int(freq_model.nobs),
                "df_model": int(freq_model.df_model),
                "aic": float(freq_model.aic),
                "loglik": float(freq_model.llf),
                "deviance": float(freq_model.deviance),
                "pearson_chi2": float(freq_model.pearson_chi2),
                "deviance_over_df": float(freq_model.deviance / freq_model.df_resid),
                "pearson_over_df": float(freq_model.pearson_chi2 / freq_model.df_resid),
            },
            {
                "model": "severity",
                "family": "Gamma log-link",
                "n_obs": int(sev_model.nobs),
                "df_model": int(sev_model.df_model),
                "aic": float(sev_model.aic),
                "loglik": float(sev_model.llf),
                "deviance": float(sev_model.deviance),
                "pearson_chi2": float(sev_model.pearson_chi2),
                "deviance_over_df": float(sev_model.deviance / sev_model.df_resid),
                "pearson_over_df": float(sev_model.pearson_chi2 / sev_model.df_resid),
            },
        ]
    )


def main() -> None:
    ensure_directories()

    train_df = add_grouped_variables(pd.read_csv(TRAIN_PATH))
    eval_df = add_grouped_variables(pd.read_csv(EVAL_PATH))

    group_definition_table().to_csv(OUTPUT_DIR / "group_definitions.csv", index=False)
    for group_col in ["persons_group", "age_group", "activity_group", "travel_group", "danger_group", "rating_group"]:
        table = experience_table(train_df, group_col)
        table.to_csv(OUTPUT_DIR / f"experience_{group_col}.csv", index=False)

    metrics, fitted_models = candidate_metrics(train_df)
    metrics.to_csv(OUTPUT_DIR / "candidate_model_comparison.csv", index=False)

    lrt_table = lrt_summary(fitted_models)
    lrt_table.to_csv(OUTPUT_DIR / "likelihood_ratio_tests.csv", index=False)

    final_freq, final_sev = fitted_models["selected"]
    gof_table = goodness_of_fit_table(final_freq, final_sev)
    gof_table.to_csv(OUTPUT_DIR / "goodness_of_fit.csv", index=False)

    factor_df, base_frequency, base_severity, base_pure_premium = factor_table(final_freq, final_sev, SELECTED_KEYS)
    factor_df.to_csv(OUTPUT_DIR / "final_risk_factors.csv", index=False)

    portfolio_summary, premium_df = portfolio_leveling(
        eval_df,
        final_freq,
        final_sev,
        base_frequency,
        base_severity,
        base_pure_premium,
    )
    portfolio_summary.to_csv(OUTPUT_DIR / "portfolio_leveling_summary.csv", index=False)
    premium_df.to_csv(OUTPUT_DIR / "eval_premiums.csv", index=False)

    (OUTPUT_DIR / "frequency_model_summary.txt").write_text(final_freq.summary().as_text(), encoding="utf-8")
    (OUTPUT_DIR / "severity_model_summary.txt").write_text(final_sev.summary().as_text(), encoding="utf-8")

    print("Selected tariff variables:", ", ".join(SELECTED_KEYS))
    print(metrics.to_string(index=False))
    print()
    print(lrt_table.to_string(index=False))
    print()
    print(gof_table.to_string(index=False))
    print()
    print(portfolio_summary.to_string(index=False))


if __name__ == "__main__":
    main()
