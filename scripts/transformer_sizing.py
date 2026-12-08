"""
EE 5/430 - Analytical Methods for Power Systems
GridLAB-D Term Project
Task 3: Select and Verify the Transformer
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "Outputs" / "Task3_Transformer_Sizing"
PLOTS = OUTPUT / "Plots"

CASES = {
    "constant_power": (0.0, 0.0, 1.0),
    "constant_current": (0.0, 1.0, 0.0),
    "constant_impedance": (1.0, 0.0, 0.0),
    "mixed_zip": (0.4, 0.3, 0.3)
}

LABELS = {
    "constant_power": "Constant Power",
    "constant_current": "Constant Current",
    "constant_impedance": "Constant Impedance",
    "mixed_zip": "Mixed ZIP"
}

COLORS = {
    "constant_power": "#1f77b4",
    "constant_current": "#ff7f0e",
    "constant_impedance": "#2ca02c",
    "mixed_zip": "#d62728"
}

LINESTYLES = {
    "constant_power": "-",
    "constant_current": "--",
    "constant_impedance": "-.",
    "mixed_zip": ":"
}

EXPECTED = pd.date_range("2025-09-01", periods=1440, freq="min")
MIN_VOLTAGE = 0.95
MAX_VOLTAGE = 1.05
MAX_LOADING = 100.0
INTERVAL_MINUTES = 1
BASELINE_RATING = 400

# ============================================================
# 2. CSV LOADING AND VALIDATION
# ============================================================
def read_csv(path, columns, timed=False):
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(f"{path}: Missing columns {sorted(missing)}")

    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all():
            raise ValueError(f"{path}: Invalid values in {col}")

    if timed:
        df.index = pd.DatetimeIndex(
            pd.to_datetime(df["timestamp"], errors="raise")
        )
        if not df.index.equals(EXPECTED):
            raise ValueError(f"{path}: Incomplete or misaligned simulation")

    return df

# ============================================================
# 3. ANALYZE INDIVIDUAL SIMULATION CASE
# ============================================================
def analyze_case(rating, case, reference):
    folder = ROOT / "Outputs" / case / f"{rating:g}kVA"
    z, i, p = CASES[case]

    # Verify transformer rating and ZIP metadata
    meta = read_csv(
        folder / "transformer_summary.csv",
        ["ZIP_Z", "ZIP_I", "ZIP_P", "transformer_rating_kva"]
    )

    if len(meta) != 1:
        raise ValueError("Invalid transformer summary")

    recorded = meta.iloc[0][
        ["ZIP_Z", "ZIP_I", "ZIP_P", "transformer_rating_kva"]
    ].astype(float)

    if meta.iloc[0]["case"] != case:
        raise ValueError("ZIP case metadata mismatch")

    if not np.allclose(recorded, [z, i, p, rating]):
        raise ValueError("Transformer rating or ZIP fractions mismatch")

    # Read transformer input power
    transformer = read_csv(
        folder / "transformer_processed.csv",
        ["input_real_power_w", "input_reactive_power_var"],
        timed=True
    )

    transformer_kva = np.hypot(
        transformer["input_real_power_w"],
        transformer["input_reactive_power_var"]
    ) / 1000

    loading = transformer_kva / rating * 100

    # Read individual residential service measurements
    voltages = []
    real_powers = []
    reactive_powers = []
    voltage_names = []

    for n in range(1, 4):
        house = read_csv(
            folder / f"house{n}_processed.csv",
            [
                "voltage_1_pu",
                "voltage_2_pu",
                "voltage_12_pu",
                "service_real_power_w",
                "service_reactive_power_var",
                "nominal_household_power_w",
                "water_demand_gpm"
            ],
            timed=True
        )

        # Verify identical input profiles across simulations
        for col in ["nominal_household_power_w", "water_demand_gpm"]:
            key = (n, col)
            values = house[col].to_numpy()

            if key not in reference:
                reference[key] = values.copy()
            elif not np.allclose(reference[key], values, rtol=0, atol=1e-8):
                raise ValueError(f"House {n}: Input profile mismatch")

        # Include both line-to-neutral and line-to-line voltages
        hv = house[["voltage_1_pu", "voltage_2_pu", "voltage_12_pu"]].copy()
        hv.columns = [
            f"House {n} L1-N",
            f"House {n} L2-N",
            f"House {n} L1-L2"
        ]

        voltages.append(hv)
        voltage_names.extend(hv.columns)
        real_powers.append(house["service_real_power_w"])
        reactive_powers.append(house["service_reactive_power_var"])

    # Coincident residential apparent demand
    combined_p = sum(real_powers)
    combined_q = sum(reactive_powers)
    combined_kva = np.hypot(combined_p, combined_q) / 1000

    # Voltage envelope across all nine voltage measurements
    voltage = pd.concat(voltages, axis=1)
    minimum_voltage = voltage.min(axis=1)
    maximum_voltage = voltage.max(axis=1)

    # ========================================================
    # 4. OPERATING LIMIT VERIFICATION
    # ========================================================
    overload = loading > MAX_LOADING
    undervoltage = minimum_voltage < MIN_VOLTAGE
    overvoltage = maximum_voltage > MAX_VOLTAGE
    voltage_violation = undervoltage | overvoltage
    violation = overload | voltage_violation

    overload_minutes = int(overload.sum()) * INTERVAL_MINUTES
    voltage_minutes = int(voltage_violation.sum()) * INTERVAL_MINUTES

    # Identify first limiting condition
    first_time = ""
    first_type = "None"
    first_location = ""
    first_loading = np.nan
    first_voltage = np.nan

    if violation.any():
        first_time = violation[violation].index[0]
        conditions = []
        locations = []

        if overload.loc[first_time]:
            conditions.append("Transformer overload")
            locations.append("Shared transformer")

        if undervoltage.loc[first_time]:
            conditions.append("Undervoltage")
            locations.extend(
                voltage.columns[voltage.loc[first_time] < MIN_VOLTAGE]
            )

        if overvoltage.loc[first_time]:
            conditions.append("Overvoltage")
            locations.extend(
                voltage.columns[voltage.loc[first_time] > MAX_VOLTAGE]
            )

        first_type = " and ".join(conditions)
        first_location = "; ".join(locations)
        first_loading = loading.loc[first_time]

        if undervoltage.loc[first_time]:
            first_voltage = minimum_voltage.loc[first_time]
        elif overvoltage.loc[first_time]:
            first_voltage = maximum_voltage.loc[first_time]

    # ========================================================
    # 5. CASE SUMMARY
    # ========================================================
    peak_loading = float(loading.max())
    peak_kva = float(transformer_kva.max())
    min_v = float(minimum_voltage.min())
    max_v = float(maximum_voltage.max())

    summary = {
        "transformer_rating_kva": rating,
        "case": case,
        "ZIP_Z": z,
        "ZIP_I": i,
        "ZIP_P": p,
        "data_status": "Complete",
        "peak_coincident_service_kva": combined_kva.max(),
        "peak_coincident_service_time": combined_kva.idxmax(),
        "peak_transformer_input_kva": peak_kva,
        "peak_transformer_loading_percent": peak_loading,
        "peak_transformer_time": transformer_kva.idxmax(),
        "remaining_capacity_kva": rating - peak_kva,
        "loading_margin_percent": 100 - peak_loading,
        "minimum_service_voltage_pu": min_v,
        "minimum_voltage_time": minimum_voltage.idxmin(),
        "minimum_voltage_location": voltage.loc[
            minimum_voltage.idxmin()
        ].idxmin(),
        "maximum_service_voltage_pu": max_v,
        "maximum_voltage_time": maximum_voltage.idxmax(),
        "maximum_voltage_location": voltage.loc[
            maximum_voltage.idxmax()
        ].idxmax(),
        "lower_voltage_margin_pu": min_v - MIN_VOLTAGE,
        "upper_voltage_margin_pu": MAX_VOLTAGE - max_v,
        "overload_duration_minutes": overload_minutes,
        "undervoltage_duration_minutes": int(undervoltage.sum()),
        "overvoltage_duration_minutes": int(overvoltage.sum()),
        "voltage_violation_minutes": voltage_minutes,
        "total_violation_minutes": int(violation.sum()),
        "first_violation_time": first_time,
        "first_violation_type": first_type,
        "first_violation_location": first_location,
        "loading_at_first_violation_percent": first_loading,
        "voltage_at_first_violation_pu": first_voltage,
        "loading_pass": not overload.any(),
        "voltage_pass": not voltage_violation.any(),
        "overall_pass": not violation.any(),
        "status": "Fail" if violation.any() else "Pass",
        "notes": ""
    }

    curves = {
        "transformer_kva": transformer_kva,
        "loading": loading,
        "minimum_voltage": minimum_voltage,
        "maximum_voltage": maximum_voltage,
        "combined_kva": combined_kva
    }

    return summary, curves

# ============================================================
# 6. RECORD INCOMPLETE OR NON-CONVERGENT CASES
# ============================================================
def unavailable_case(rating, case, status, reason):
    return {
        "transformer_rating_kva": rating,
        "case": case,
        "data_status": status,
        "overall_pass": False,
        "status": status,
        "notes": reason
    }

def read_run_status(folder):
    path = folder / "run_status.txt"

    if not path.is_file():
        return ""

    return path.read_text(encoding="utf-8").strip().lower()

# ============================================================
# 7. CANDIDATE-LEVEL SUMMARY
# ============================================================
def summarize_candidates(results, ratings):
    rows = []

    for rating in ratings:
        subset = results[
            results["transformer_rating_kva"] == rating
        ]

        passed = subset["status"].eq("Pass").sum()
        failed = subset["status"].eq("Fail").sum()
        unavailable = len(CASES) - passed - failed
        complete = subset[subset["data_status"] == "Complete"]

        if failed > 0:
            status = "Fail"
        elif passed == len(CASES):
            status = "Pass"
        else:
            status = "Unverified"

        row = {
            "transformer_rating_kva": rating,
            "cases_passed": passed,
            "cases_failed": failed,
            "cases_unavailable": unavailable,
            "candidate_status": status
        }

        if not complete.empty:
            worst_loading = complete.loc[
                complete["peak_transformer_loading_percent"].idxmax()
            ]

            row.update({
                "maximum_transformer_input_kva":
                    complete["peak_transformer_input_kva"].max(),
                "maximum_loading_percent":
                    complete["peak_transformer_loading_percent"].max(),
                "worst_loading_case": worst_loading["case"],
                "minimum_service_voltage_pu":
                    complete["minimum_service_voltage_pu"].min(),
                "maximum_service_voltage_pu":
                    complete["maximum_service_voltage_pu"].max(),
                "maximum_overload_duration_minutes":
                    complete["overload_duration_minutes"].max(),
                "minimum_remaining_capacity_kva":
                    complete["remaining_capacity_kva"].min()
            })

        rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# 8. PLOT FORMATTING
# ============================================================
def format_time_axis(ax):
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlim(EXPECTED[0], EXPECTED[0] + pd.Timedelta(days=1))
    ax.grid(alpha=0.25)

def save_figure(fig, name, show):
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOTS / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(PLOTS / f"{name}.pdf", bbox_inches="tight")
    print(f"Saved: {name}.png and .pdf")

    if not show:
        plt.close(fig)

# ============================================================
# 9. TRANSFORMER LOADING COMPARISON
# ============================================================
def plot_loading(curves, ratings, show):
    fig, axes = plt.subplots(
        len(ratings), 1,
        figsize=(12, 3.8 * len(ratings)),
        sharex=True,
        squeeze=False
    )

    fig.suptitle("Transformer Loading Verification", fontsize=16)

    for row, rating in enumerate(ratings):
        ax = axes[row, 0]
        available = 0

        for case in CASES:
            key = (rating, case)

            if key not in curves:
                continue

            available += 1
            ax.plot(
                EXPECTED,
                curves[key]["loading"],
                color=COLORS[case],
                linestyle=LINESTYLES[case],
                label=LABELS[case],
                linewidth=1.3
            )

        ax.axhline(
            MAX_LOADING,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="100% Loading Limit"
        )

        if available == 0:
            ax.text(
                0.5, 0.5, "No verified simulation data",
                transform=ax.transAxes, ha="center"
            )

        ax.set_title(f"{rating:g} kVA Transformer ({available}/4 cases)")
        ax.set_ylabel("Loading (%)")
        ax.set_ylim(bottom=0)
        ax.legend(loc="best", ncol=3, fontsize=9)
        format_time_axis(ax)

    axes[-1, 0].set_xlabel("Local Time (PDT)")
    save_figure(fig, "transformer_loading_comparison", show)

# ============================================================
# 10. SERVICE VOLTAGE COMPARISON
# ============================================================
def plot_voltage(curves, ratings, show):
    fig, axes = plt.subplots(
        len(ratings), 2,
        figsize=(15, 3.8 * len(ratings)),
        sharex=True,
        squeeze=False
    )

    fig.suptitle("Residential Service Voltage Verification", fontsize=16)

    for row, rating in enumerate(ratings):
        for col, key in enumerate(["minimum_voltage", "maximum_voltage"]):
            ax = axes[row, col]
            available = 0

            for case in CASES:
                curve_key = (rating, case)

                if curve_key not in curves:
                    continue

                available += 1
                ax.plot(
                    EXPECTED,
                    curves[curve_key][key],
                    color=COLORS[case],
                    linestyle=LINESTYLES[case],
                    label=LABELS[case],
                    linewidth=1.3
                )

            ax.axhline(
                MIN_VOLTAGE, color="black",
                linestyle="--", linewidth=1.0,
                label="0.95 p.u. Limit"
            )

            ax.axhline(
                MAX_VOLTAGE, color="gray",
                linestyle="--", linewidth=1.0,
                label="1.05 p.u. Limit"
            )

            if available == 0:
                ax.text(
                    0.5, 0.5, "No verified simulation data",
                    transform=ax.transAxes, ha="center"
                )

            quantity = "Minimum" if col == 0 else "Maximum"
            ax.set_title(f"{rating:g} kVA - {quantity} Service Voltage")
            ax.set_ylabel("Voltage (p.u.)")
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.legend(loc="best", fontsize=8, ncol=2)
            format_time_axis(ax)

    axes[-1, 0].set_xlabel("Local Time (PDT)")
    axes[-1, 1].set_xlabel("Local Time (PDT)")
    save_figure(fig, "service_voltage_comparison", show)

# ============================================================
# 11. MAIN ANALYSIS
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Task 3 transformer sizing and verification"
    )

    parser.add_argument(
        "--ratings",
        nargs="+",
        type=float,
        default=[10, 15],
        help="Transformer candidate ratings in kVA"
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display comparison figures"
    )

    args = parser.parse_args()
    ratings = sorted(set(args.ratings))

    if any(not np.isfinite(r) or r <= 0 for r in ratings):
        parser.error("Transformer ratings must be positive and finite")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    results = []
    curves = {}
    reference = {}

    print("=" * 75)
    print("TASK 3 - TRANSFORMER SIZING AND VERIFICATION")
    print("=" * 75)

    # ========================================================
    # 12. INITIAL ESTIMATE FROM TASK 2
    # ========================================================
    baseline_path = (
        ROOT / "Outputs" / "Task2_Comparison" / "zip_comparison.csv"
    )

    baseline = read_csv(
        baseline_path,
        [
            "peak_transformer_input_kva",
            "peak_coincident_service_kva",
            "transformer_rating_kva"
        ]
    )

    if len(baseline) != 4 or set(baseline["case"]) != set(CASES):
        raise ValueError("Task 2 baseline must contain all four ZIP cases")

    if not np.allclose(baseline["transformer_rating_kva"], BASELINE_RATING):
        raise ValueError("Incorrect Task 2 baseline transformer rating")

    baseline_peak = baseline["peak_transformer_input_kva"].max()
    baseline_service_peak = baseline["peak_coincident_service_kva"].max()

    print(f"Baseline transformer: {BASELINE_RATING:g} kVA")
    print(f"Peak transformer input: {baseline_peak:.6f} kVA")
    print(f"Peak coincident service demand: {baseline_service_peak:.6f} kVA")

    estimates = pd.DataFrame({
        "transformer_rating_kva": ratings,
        "baseline_peak_input_kva": baseline_peak,
        "estimated_loading_percent": [
            baseline_peak / rating * 100 for rating in ratings
        ]
    })

    estimates.to_csv(OUTPUT / "initial_sizing_estimate.csv", index=False)

    print("\nINITIAL SIZING ESTIMATES")
    print(estimates.to_string(index=False))

    # Use baseline input profiles as the comparison reference
    for case in CASES:
        analyze_case(BASELINE_RATING, case, reference)

    # ========================================================
    # 13. PROCESS ALL CANDIDATE SIMULATIONS
    # ========================================================
    for rating in ratings:
        print(f"\nAnalyzing {rating:g} kVA transformer")

        for case in CASES:
            folder = ROOT / "Outputs" / case / f"{rating:g}kVA"

            try:
                run_status = read_run_status(folder)

                if run_status == "non_convergent":
                    results.append(
                        unavailable_case(
                            rating, case, "Non-convergent",
                            "Non-convergence recorded in run_status.txt"
                        )
                    )
                    print(f"  {LABELS[case]}: Non-convergent")
                    continue

                if run_status and run_status != "success":
                    results.append(
                        unavailable_case(
                            rating, case, "Unverified",
                            f"Run status: {run_status}"
                        )
                    )
                    print(f"  {LABELS[case]}: Unverified")
                    continue

                summary, data = analyze_case(rating, case, reference)

                results.append(summary)
                curves[(rating, case)] = data

                print(
                    f"  {LABELS[case]}: "
                    f"{summary['status']} | "
                    f"Loading = {summary['peak_transformer_loading_percent']:.3f}% | "
                    f"Min V = {summary['minimum_service_voltage_pu']:.6f} p.u."
                )

            except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
                results.append(
                    unavailable_case(
                        rating, case, "Missing or incomplete", str(exc)
                    )
                )
                print(f"  {LABELS[case]}: {exc}")

    # ========================================================
    # 14. SAVE NUMERICAL RESULTS
    # ========================================================
    comparison = pd.DataFrame(results)

    required_columns = [
        "peak_transformer_loading_percent",
        "peak_transformer_input_kva",
        "minimum_service_voltage_pu",
        "maximum_service_voltage_pu",
        "overload_duration_minutes",
        "voltage_violation_minutes",
        "first_violation_time",
        "first_violation_type",
        "first_violation_location",
        "remaining_capacity_kva"
    ]

    for col in required_columns:
        if col not in comparison.columns:
            comparison[col] = np.nan

    comparison.to_csv(
        OUTPUT / "candidate_comparison.csv", index=False
    )

    candidates = summarize_candidates(comparison, ratings)
    candidates.to_csv(
        OUTPUT / "candidate_summary.csv", index=False
    )

    limiting = comparison[comparison["status"] == "Fail"].copy()
    limiting = limiting.sort_values(
        ["transformer_rating_kva", "first_violation_time"]
    )

    limiting_columns = [
        "transformer_rating_kva",
        "case",
        "first_violation_time",
        "first_violation_type",
        "first_violation_location",
        "peak_transformer_loading_percent",
        "minimum_service_voltage_pu",
        "maximum_service_voltage_pu",
        "overload_duration_minutes"
    ]

    limiting[limiting_columns].to_csv(
        OUTPUT / "limiting_conditions.csv", index=False
    )

    # ========================================================
    # 15. SELECT SMALLEST VERIFIED PASSING CANDIDATE
    # ========================================================
    passing = candidates[
        candidates["candidate_status"] == "Pass"
    ]

    selected = None
    next_smaller = None
    plot_ratings = ratings
    recommendation = []

    if not passing.empty:
        selected = float(passing["transformer_rating_kva"].min())
        smaller = [r for r in ratings if r < selected]

        recommendation.append(
            f"Smallest verified passing candidate: {selected:g} kVA"
        )

        selected_row = candidates[
            candidates["transformer_rating_kva"] == selected
        ].iloc[0]

        recommendation.append(
            f"Maximum loading: "
            f"{selected_row['maximum_loading_percent']:.6f}%"
        )

        recommendation.append(
            f"Minimum remaining capacity: "
            f"{selected_row['minimum_remaining_capacity_kva']:.6f} kVA"
        )

        recommendation.append(
            f"Minimum service voltage: "
            f"{selected_row['minimum_service_voltage_pu']:.6f} p.u."
        )

        recommendation.append(
            f"Maximum service voltage: "
            f"{selected_row['maximum_service_voltage_pu']:.6f} p.u."
        )

        plot_ratings = [selected]

        if smaller:
            next_smaller = max(smaller)
            plot_ratings.append(next_smaller)

            smaller_row = candidates[
                candidates["transformer_rating_kva"] == next_smaller
            ].iloc[0]

            smaller_status = smaller_row["candidate_status"]

            recommendation.append(
                f"Next smaller listed candidate: {next_smaller:g} kVA"
            )

            recommendation.append(
                f"Next smaller candidate status: {smaller_status}"
            )

            smaller_failures = limiting[
                limiting["transformer_rating_kva"] == next_smaller
            ]

            if not smaller_failures.empty:
                first = smaller_failures.sort_values(
                    "first_violation_time"
                ).iloc[0]

                recommendation.append(
                    f"First limiting ZIP case: {first['case']}"
                )

                recommendation.append(
                    f"First limiting time: {first['first_violation_time']}"
                )

                recommendation.append(
                    f"First limiting condition: {first['first_violation_type']}"
                )

        else:
            recommendation.append(
                "No smaller candidate was included. "
                "Verify whether a smaller supplied candidate exists."
            )

        smaller_unverified = candidates[
            (candidates["transformer_rating_kva"] < selected)
            & (candidates["candidate_status"] == "Unverified")
        ]

        if not smaller_unverified.empty:
            recommendation.append(
                "WARNING: Smaller candidates remain unverified. "
                "Minimum acceptable rating is not established."
            )

    else:
        recommendation.append(
            "No candidate has been verified to pass all four ZIP cases."
        )

        recommendation.append(
            "Review confirmed violations and unavailable cases separately."
        )

    recommendation.extend([
        "",
        "Selection applies only to the supplied ratings analyzed.",
        "Verify that all required smaller candidates have been considered.",
        "Loading is based on transformer-input apparent power.",
        "Voltage limits: 0.95 to 1.05 p.u.",
        "Loading limit: 100 percent.",
        "Each sample represents the following one-minute interval.",
        "Nameplate exceedance is not a thermal-damage calculation.",
        "Results apply to the simulated day and stated assumptions."
    ])

    recommendation_text = "\n".join(recommendation)

    (OUTPUT / "sizing_recommendation.txt").write_text(
        recommendation_text, encoding="utf-8"
    )

    # ========================================================
    # 16. GENERATE COMPARISON FIGURES
    # ========================================================
    plot_loading(curves, plot_ratings, args.show)
    plot_voltage(curves, plot_ratings, args.show)

    # ========================================================
    # 17. PRINT FINAL RESULTS
    # ========================================================
    display_columns = [
        "transformer_rating_kva",
        "case",
        "peak_transformer_loading_percent",
        "minimum_service_voltage_pu",
        "maximum_service_voltage_pu",
        "overload_duration_minutes",
        "status"
    ]

    print("\n" + "=" * 75)
    print("CANDIDATE COMPARISON")
    print("=" * 75)

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 75)
    print("CANDIDATE SUMMARY")
    print("=" * 75)
    print(candidates.to_string(index=False))

    print("\n" + "=" * 75)
    print("SIZING RECOMMENDATION")
    print("=" * 75)
    print(recommendation_text)

    print(f"\nOutput directory: {OUTPUT}")

    if args.show:
        plt.show()

# ============================================================
# 18. EXECUTE SCRIPT
# ============================================================
if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"Analysis failed: {exc}") from exc