"""
EE 5/430 - Analytical Methods for Power Systems
GridLAB-D Term Project

Task 2: Measure Demand and Compare Load Models
Task 3: Transformer Rating Verification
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

LINESTYLES = {
    "constant_power": "-",
    "constant_current": "--",
    "constant_impedance": "-.",
    "mixed_zip": ":"
}
COLORS = {
    "constant_power": "#1f77b4",
    "constant_current": "#ff7f0e",
    "constant_impedance": "#2ca02c",
    "mixed_zip": "#d62728"
}

EXPECTED = pd.date_range(
    "2025-09-01",
    periods=1440,
    freq="min"
)

# Simulation interval in hours
DT = 1 / 60

MIN_VOLTAGE = 0.95
MAX_VOLTAGE = 1.05
MAX_LOADING = 100.0


# ============================================================
# 2. CSV LOADING AND VALIDATION
# ============================================================

def read_csv(path, columns, timed=False):

    if not path.is_file():
        raise ValueError(
            f"Missing file: {path}\n"
            "Run GridLAB-D and generate_plots.py for this case."
        )

    df = pd.read_csv(path)

    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{path}: Missing columns {sorted(missing)}"
        )

    for col in columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

        if not np.isfinite(df[col]).all():
            raise ValueError(
                f"{path}: Invalid values in {col}"
            )

    if timed:

        if "timestamp" not in df.columns:
            raise ValueError(
                f"{path}: Missing timestamp column."
            )

        df.index = pd.DatetimeIndex(
            pd.to_datetime(
                df["timestamp"],
                errors="raise"
            )
        )

        if not df.index.equals(EXPECTED):
            raise ValueError(
                f"{path}: Expected 1440 aligned "
                "local minute timestamps."
            )

    return df


# ============================================================
# 3. ENERGY CALCULATION
# ============================================================

def energy(power_w):

    """
    Calculate daily energy in kWh from one-minute
    real-power measurements in watts.
    """

    return float(
        np.sum(power_w) * DT / 1000
    )


# ============================================================
# 4. PLOT FORMATTING
# ============================================================

def format_time_axis(ax):

    ax.xaxis.set_major_locator(
        mdates.HourLocator(interval=3)
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M")
    )

    ax.set_xlim(
        EXPECTED[0],
        EXPECTED[0] + pd.Timedelta(days=1)
    )

    ax.grid(alpha=0.25)


def save_figure(fig, folder, name, show):

    fig.tight_layout()

    fig.savefig(
        folder / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Saved: {name}.png")

    if not show:
        plt.close(fig)


# ============================================================
# 5. MAIN ANALYSIS
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Compare GridLAB-D ZIP simulation cases."
    )

    parser.add_argument(
        "--rating",
        type=float,
        default=400,
        help="Transformer rating in kVA"
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display generated plots"
    )

    args = parser.parse_args()

    if not np.isfinite(args.rating) or args.rating <= 0:
        parser.error(
            "Transformer rating must be positive and finite."
        )

    rating = f"{args.rating:g}kVA"

    out = ROOT / "Outputs" / "Task2_Comparison"

    if args.rating != 400:
        out = out / rating

    plots = out / "Plots"

    results = []
    houses = []
    checks = []
    zipchecks = []

    curves = {}
    reference = {}

    print("=" * 65)
    print("GRIDLAB-D ZIP CASE COMPARISON")
    print(f"Transformer rating: {rating}")
    print("=" * 65)


    # ========================================================
    # 6. PROCESS EACH ZIP CASE
    # ========================================================

    for case, (z, i, p) in CASES.items():

        print(f"\nProcessing case: {case}")

        folder = ROOT / "Outputs" / case / rating


        # ----------------------------------------------------
        # Verify simulation metadata
        # ----------------------------------------------------

        meta = read_csv(
            folder / "transformer_summary.csv",
            [
                "ZIP_Z",
                "ZIP_I",
                "ZIP_P",
                "transformer_rating_kva"
            ]
        )

        if len(meta) != 1:
            raise ValueError(
                f"{folder}: Invalid transformer summary."
            )

        recorded_metadata = meta.iloc[0][
            [
                "ZIP_Z",
                "ZIP_I",
                "ZIP_P",
                "transformer_rating_kva"
            ]
        ].astype(float)

        expected_metadata = [
            z,
            i,
            p,
            args.rating
        ]

        if (
            meta.iloc[0]["case"] != case
            or not np.allclose(
                recorded_metadata,
                expected_metadata
            )
        ):
            raise ValueError(
                f"{folder}: Summary metadata does not "
                "match the selected ZIP case or rating."
            )


        # ----------------------------------------------------
        # Load transformer measurements
        # ----------------------------------------------------

        t = read_csv(
            folder / "transformer_processed.csv",
            [
                "input_real_power_w",
                "input_reactive_power_var",
                "output_real_power_w"
            ],
            timed=True
        )


        # ----------------------------------------------------
        # Load combined service measurements
        # ----------------------------------------------------

        c = read_csv(
            folder / "combined_service_processed.csv",
            [
                "combined_service_real_power_w",
                "combined_service_reactive_power_var",
                "combined_service_apparent_power_kva",
                "transformer_service_difference_w"
            ],
            timed=True
        )

        ps = []
        qs = []
        hs = []
        ws = []

        voltages = []
        peaks = []


        # ====================================================
        # 7. PROCESS INDIVIDUAL HOUSES
        # ====================================================

        for n in range(1, 4):

            print(f"  Processing House {n}")

            h = read_csv(
                folder / f"house{n}_processed.csv",
                [
                    "nominal_household_power_w",
                    "actual_household_power_w",
                    "waterheater_power_w",
                    "service_real_power_w",
                    "service_reactive_power_var",
                    "voltage_1_pu",
                    "voltage_2_pu",
                    "voltage_12_pu",
                    "water_demand_gpm",
                    "tank_temperature_f"
                ],
                timed=True
            )


            # ------------------------------------------------
            # Verify identical input profiles across cases
            # ------------------------------------------------

            for col in [
                "nominal_household_power_w",
                "water_demand_gpm"
            ]:

                key = (n, col)

                if key not in reference:

                    reference[key] = (
                        h[col].to_numpy().copy()
                    )

                elif not np.allclose(
                    reference[key],
                    h[col],
                    rtol=0,
                    atol=1e-8
                ):

                    raise ValueError(
                        f"{case}: House {n} input "
                        f"{col} differs across ZIP cases."
                    )


            # ------------------------------------------------
            # Theoretical ZIP model validation
            # ------------------------------------------------

            nominal = h["nominal_household_power_w"]

            actual = h["actual_household_power_w"]

            v = h["voltage_12_pu"]

            expected = nominal * (
                z * v**2
                + i * v
                + p
            )

            error = actual - expected


            # ------------------------------------------------
            # House voltage and demand calculations
            # ------------------------------------------------

            hv = h[
                [
                    "voltage_1_pu",
                    "voltage_2_pu",
                    "voltage_12_pu"
                ]
            ]

            peak = (
                h["service_real_power_w"].max() / 1000
            )

            peaks.append(peak)

            service_apparent = np.hypot(
                h["service_real_power_w"],
                h["service_reactive_power_var"]
            ) / 1000

            house_voltage_violation = (
                (hv.min(axis=1) < MIN_VOLTAGE)
                | (hv.max(axis=1) > MAX_VOLTAGE)
            )


            # ------------------------------------------------
            # Individual house summary
            # ------------------------------------------------

            houses.append({

                "case": case,

                "house": n,

                "peak_service_kw": peak,

                "peak_service_time":
                    h["service_real_power_w"].idxmax(),

                "peak_service_kva":
                    service_apparent.max(),

                "minimum_voltage_pu":
                    hv.min().min(),

                "maximum_voltage_pu":
                    hv.max().max(),

                "voltage_violation_minutes":
                    int(house_voltage_violation.sum()),

                "nominal_household_kwh":
                    energy(nominal),

                "actual_household_kwh":
                    energy(actual),

                "waterheater_kwh":
                    energy(h["waterheater_power_w"]),

                "service_kwh":
                    energy(h["service_real_power_w"])

            })


            # ------------------------------------------------
            # ZIP validation results
            # ------------------------------------------------

            zipchecks.append({

                "case": case,

                "house": n,

                "expected_household_kwh":
                    energy(expected),

                "actual_household_kwh":
                    energy(actual),

                "energy_error_kwh":
                    energy(error),

                "mean_absolute_error_w":
                    error.abs().mean(),

                "rmse_w":
                    np.sqrt(np.mean(error**2)),

                "maximum_absolute_error_w":
                    error.abs().max(),

                "maximum_error_time":
                    error.abs().idxmax()

            })


            # ------------------------------------------------
            # Store individual house measurements
            # ------------------------------------------------

            ps.append(
                h["service_real_power_w"]
            )

            qs.append(
                h["service_reactive_power_var"]
            )

            hs.append(actual)

            ws.append(
                h["waterheater_power_w"]
            )

            voltages.append(hv)


        # ====================================================
        # 8. COMBINED RESIDENTIAL DEMAND
        # ====================================================

        service = sum(ps)

        reactive = sum(qs)

        household = sum(hs)

        water = sum(ws)


        # Coincident service apparent power in kVA

        apparent = np.hypot(
            service,
            reactive
        ) / 1000


        # Transformer input apparent power in kVA

        transformer = np.hypot(
            t["input_real_power_w"],
            t["input_reactive_power_var"]
        ) / 1000


        # ====================================================
        # 9. PEAK DEMAND AND DIVERSITY
        # ====================================================

        sum_individual_peaks = sum(peaks)

        coincident_peak = (
            service.max() / 1000
        )

        if coincident_peak > 0:

            diversity_factor = (
                sum_individual_peaks
                / coincident_peak
            )

        else:

            diversity_factor = np.nan

        if sum_individual_peaks > 0:

            peak_reduction = (
                (
                    sum_individual_peaks
                    - coincident_peak
                )
                / sum_individual_peaks
                * 100
            )

        else:

            peak_reduction = np.nan


        # ====================================================
        # 10. POWER BALANCE AND LOSSES
        # ====================================================

        diff = (
            t["input_real_power_w"]
            - service
        )

        txloss = (
            t["input_real_power_w"]
            - t["output_real_power_w"]
        )

        lineloss = (
            t["output_real_power_w"]
            - service
        )


        # ====================================================
        # 11. VOLTAGE AND TRANSFORMER LOADING
        # ====================================================

        voltage = pd.concat(
            voltages,
            axis=1
        )

        minimum = voltage.min(axis=1)

        maximum = voltage.max(axis=1)

        loading = (
            transformer / args.rating * 100
        )

        overload = (
            loading > MAX_LOADING
        )

        voltage_violation = (
            (minimum < MIN_VOLTAGE)
            | (maximum > MAX_VOLTAGE)
        )

        violation = (
            overload | voltage_violation
        )

        if violation.any():

            first_violation = (
                violation[violation].index[0]
            )

            overload_first = bool(
                overload.loc[first_violation]
            )

            voltage_first = bool(
                voltage_violation.loc[first_violation]
            )

            if overload_first and voltage_first:

                first_violation_type = (
                    "Loading and voltage"
                )

            elif overload_first:

                first_violation_type = "Loading"

            else:

                first_violation_type = "Voltage"

        else:

            first_violation = ""

            first_violation_type = "None"


        # ====================================================
        # 12. ZIP CASE SUMMARY
        # ====================================================

        results.append({

            "case": case,

            "ZIP_Z": z,

            "ZIP_I": i,

            "ZIP_P": p,

            "transformer_rating_kva":
                args.rating,

            "peak_house1_kw":
                peaks[0],

            "peak_house2_kw":
                peaks[1],

            "peak_house3_kw":
                peaks[2],

            "sum_individual_peaks_kw":
                sum_individual_peaks,

            "peak_coincident_service_kw":
                coincident_peak,

            "peak_coincident_service_time":
                service.idxmax(),

            "peak_coincident_service_kva":
                apparent.max(),

            "peak_coincident_apparent_time":
                apparent.idxmax(),

            "diversity_factor":
                diversity_factor,

            "peak_reduction_percent":
                peak_reduction,

            "peak_transformer_input_kw":
                t["input_real_power_w"].max() / 1000,

            "peak_transformer_input_kva":
                transformer.max(),

            "peak_transformer_time":
                transformer.idxmax(),

            "peak_transformer_loading_percent":
                loading.max(),

            "minimum_service_voltage_pu":
                minimum.min(),

            "maximum_service_voltage_pu":
                maximum.max(),

            "household_energy_kwh":
                energy(household),

            "waterheater_energy_kwh":
                energy(water),

            "service_energy_kwh":
                energy(service),

            "transformer_input_energy_kwh":
                energy(t["input_real_power_w"]),

            "transformer_to_service_energy_difference_kwh":
                energy(diff),

            "overload_duration_minutes":
                int(overload.sum()),

            "voltage_violation_minutes":
                int(voltage_violation.sum()),

            "first_violation_time":
                first_violation,

            "first_violation_type":
                first_violation_type,

            "loading_pass":
                not overload.any(),

            "voltage_pass":
                not voltage_violation.any(),

            "overall_pass":
                not violation.any()

        })


        # ====================================================
        # 13. NUMERICAL POWER AND ENERGY VALIDATION
        # ====================================================

        checks.append({

            "case": case,

            "max_service_real_power_residual_w":
                (
                    service
                    - c["combined_service_real_power_w"]
                ).abs().max(),

            "max_service_reactive_power_residual_var":
                (
                    reactive
                    - c["combined_service_reactive_power_var"]
                ).abs().max(),

            "max_coincident_apparent_power_residual_kva":
                (
                    apparent
                    - c["combined_service_apparent_power_kva"]
                ).abs().max(),

            "max_recorded_difference_residual_w":
                (
                    diff
                    - c["transformer_service_difference_w"]
                ).abs().max(),

            "max_household_plus_waterheater_residual_w":
                (
                    service
                    - household
                    - water
                ).abs().max(),

            "transformer_input_energy_kwh":
                energy(t["input_real_power_w"]),

            "transformer_output_energy_kwh":
                energy(t["output_real_power_w"]),

            "service_energy_kwh":
                energy(service),

            "transformer_loss_energy_kwh":
                energy(txloss),

            "service_line_loss_energy_kwh":
                energy(lineloss),

            "total_boundary_energy_difference_kwh":
                energy(diff),

            "transformer_loss_energy_wh":
                energy(txloss) * 1000,

            "service_line_loss_energy_wh":
                energy(lineloss) * 1000,

            "total_boundary_energy_difference_wh":
                energy(diff) * 1000,

            "energy_balance_residual_kwh":
                (
                    energy(diff)
                    - energy(txloss)
                    - energy(lineloss)
                ),

            "minimum_boundary_power_difference_w":
                diff.min(),

            "maximum_boundary_power_difference_w":
                diff.max()

        })


        # ====================================================
        # 14. STORE DATA FOR COMPARISON FIGURES
        # ====================================================

        curves[case] = {

            "household_kw":
                household / 1000,

            "waterheater_kw":
                water / 1000,

            "service_kw":
                service / 1000,

            "transformer_kw":
                t["input_real_power_w"] / 1000,

            "transformer_kva":
                transformer,

            "minimum_voltage":
                minimum,

            "maximum_voltage":
                maximum,

            "power_difference_w":
                diff

        }

        print(f"  Completed: {case}")


    # ========================================================
    # 15. CREATE OUTPUT DIRECTORIES
    # ========================================================

    plots.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = pd.DataFrame(results)


    # ========================================================
    # 16. DIFFERENCES RELATIVE TO CONSTANT POWER
    # ========================================================

    baseline = summary.loc[
        summary["case"] == "constant_power"
    ].iloc[0]

    energy_columns = [
        "household_energy_kwh",
        "waterheater_energy_kwh",
        "service_energy_kwh",
        "transformer_input_energy_kwh"
    ]

    for col in energy_columns:

        new_col = col.replace(
            "_kwh",
            "_difference_wh"
        )

        summary[new_col] = (
            summary[col] - baseline[col]
        ) * 1000

    summary["peak_coincident_difference_va"] = (
        summary["peak_coincident_service_kva"]
        - baseline["peak_coincident_service_kva"]
    ) * 1000

    summary["peak_transformer_difference_va"] = (
        summary["peak_transformer_input_kva"]
        - baseline["peak_transformer_input_kva"]
    ) * 1000

    summary["household_energy_difference_percent"] = (
        (
            summary["household_energy_kwh"]
            - baseline["household_energy_kwh"]
        )
        / baseline["household_energy_kwh"]
        * 100
    )


    # ========================================================
    # 17. SAVE COMPARISON CSV FILES
    # ========================================================

    output_tables = {

        "zip_comparison":
            summary,

        "house_comparison":
            pd.DataFrame(houses),

        "power_energy_validation":
            pd.DataFrame(checks),

        "zip_model_validation":
            pd.DataFrame(zipchecks)

    }

    for name, data in output_tables.items():

        data.to_csv(
            out / f"{name}.csv",
            index=False
        )

        print(f"Saved: {name}.csv")


    # ========================================================
    # 18. FIGURE 1 - DAILY DEMAND COMPARISON
    # ========================================================
    fig, axes = plt.subplots(4, 2, figsize=(15, 11), sharex=True)
    fig.suptitle(f"Daily Demand Comparison - {rating}", fontsize=16)

    demand_plots = [
        ("household_kw", "Household Demand", "kW", "W"),
        ("waterheater_kw", "Water Heater Demand", "kW", "W"),
        ("service_kw", "Combined Service Demand", "kW", "W"),
        ("transformer_kva", "Transformer Apparent Power", "kVA", "VA")
    ]

    for row, (key, title, unit, diff_unit) in enumerate(demand_plots):
        ax_abs = axes[row, 0]
        ax_diff = axes[row, 1]
        baseline_curve = curves["constant_power"][key]

        for case in CASES:
            values = curves[case][key]

            # Absolute demand
            ax_abs.plot(
                EXPECTED, values,
                label=LABELS[case],
                linestyle=LINESTYLES[case],
                color=COLORS[case],
                linewidth=1.1
            )

            # Difference relative to constant power
            if case != "constant_power":
                difference = (values - baseline_curve) * 1000

                ax_diff.plot(
                    EXPECTED, difference,
                    label=LABELS[case],
                    linestyle=LINESTYLES[case],
                    color=COLORS[case],
                    linewidth=1.1
                )

        ax_abs.set_title(title)
        ax_abs.set_ylabel(f"Power ({unit})")
        ax_abs.set_ylim(bottom=0)

        ax_diff.set_title(f"{title} Difference")
        ax_diff.set_ylabel(f"Difference ({diff_unit})")
        ax_diff.axhline(0, color="black", linestyle="--", linewidth=0.8)

        ax_diff.ticklabel_format(
            axis="y", style="plain", useOffset=False
        )

        format_time_axis(ax_abs)
        format_time_axis(ax_diff)

    axes[0, 0].legend(loc="best", fontsize=9, ncol=2)
    axes[0, 1].legend(loc="best", fontsize=9)
    axes[-1, 0].set_xlabel("Local Time (PDT)")
    axes[-1, 1].set_xlabel("Local Time (PDT)")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(
        plots / "daily_demand_comparison.png",
        dpi=600, bbox_inches="tight"
    )
    print("Saved: daily_demand_comparison.png")

    if not args.show:
        plt.close(fig)

    # ========================================================
    # 19. FIGURE 2 - SOURCE-TO-SERVICE POWER COMPARISON
    # ========================================================
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.suptitle(f"Source-to-Service Power Comparison - {rating}", fontsize=16)

    # Absolute real power comparison
    axes[0].plot(
        EXPECTED,
        curves["constant_power"]["transformer_kw"],
        label="Transformer Input",
        linewidth=1.8
    )

    axes[0].plot(
        EXPECTED,
        curves["constant_power"]["service_kw"],
        label="Combined Residential Services",
        linestyle="--",
        linewidth=1.2
    )

    axes[0].set_title("Transformer Input and Service Real Power (Constant Power)")
    axes[0].set_ylabel("Real Power (kW)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="best")
    format_time_axis(axes[0])

    # Power difference for all ZIP cases
    for case in CASES:
        axes[1].plot(
            EXPECTED,
            curves[case]["power_difference_w"],
            label=LABELS[case],
            linestyle=LINESTYLES[case],
            color=COLORS[case],
            linewidth=1.1
        )

    axes[1].set_title("Transformer Input Minus Combined Service Power")
    axes[1].set_ylabel("Power Difference (W)")
    axes[1].set_xlabel("Local Time (PDT)")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[1].legend(loc="best", ncol=2)
    axes[1].ticklabel_format(axis="y", style="plain", useOffset=False)
    format_time_axis(axes[1])

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(
        plots / "source_service_comparison.png",
        dpi=600, bbox_inches="tight"
    )
    print("Saved: source_service_comparison.png")

    if not args.show:
        plt.close(fig)

    # ========================================================
    # 20. FIGURE 3 - SERVICE VOLTAGE COMPARISON
    # ========================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 7), sharex=True)
    fig.suptitle(f"Residential Service Voltage Comparison - {rating}", fontsize=16)

    voltage_plots = [
        ("minimum_voltage", "Minimum Service Voltage"),
        ("maximum_voltage", "Maximum Service Voltage")
    ]

    for row, (key, title) in enumerate(voltage_plots):
        ax_abs = axes[row, 0]
        ax_diff = axes[row, 1]
        baseline_curve = curves["constant_power"][key]

        for case in CASES:
            values = curves[case][key]

            # Absolute service voltage
            ax_abs.plot(
                EXPECTED, values,
                label=LABELS[case],
                linestyle=LINESTYLES[case],
                color=COLORS[case],
                linewidth=1.1
            )

            # Voltage difference in micro-per-unit
            if case != "constant_power":
                difference = (values - baseline_curve) * 1e6

                ax_diff.plot(
                    EXPECTED, difference,
                    label=LABELS[case],
                    linestyle=LINESTYLES[case],
                    color=COLORS[case],
                    linewidth=1.1
                )

        ax_abs.set_title(title)
        ax_abs.set_ylabel("Voltage (p.u.)")
        ax_abs.ticklabel_format(
            axis="y", style="plain", useOffset=False
        )

        ax_diff.set_title(f"{title} Difference")
        ax_diff.set_ylabel("Difference (micro-p.u.)")
        ax_diff.ticklabel_format(
            axis="y", style="plain", useOffset=False
        )
        ax_diff.axhline(0, color="black", linestyle="--", linewidth=0.8)

        # Display voltage limits when exceeded
        lowest = min(curves[case][key].min() for case in CASES)
        highest = max(curves[case][key].max() for case in CASES)

        if lowest < MIN_VOLTAGE:
            ax_abs.axhline(
                MIN_VOLTAGE, color="red",
                linestyle="--", label="Lower Voltage Limit"
            )

        if highest > MAX_VOLTAGE:
            ax_abs.axhline(
                MAX_VOLTAGE, color="red",
                linestyle="--", label="Upper Voltage Limit"
            )

        format_time_axis(ax_abs)
        format_time_axis(ax_diff)

    axes[0, 0].legend(loc="best", fontsize=9, ncol=2)
    axes[0, 1].legend(loc="best", fontsize=9)
    axes[-1, 0].set_xlabel("Local Time (PDT)")
    axes[-1, 1].set_xlabel("Local Time (PDT)")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(
        plots / "zip_voltage_comparison.png",
        dpi=600, bbox_inches="tight"
    )
    print("Saved: zip_voltage_comparison.png")

    if not args.show:
        plt.close(fig)

    # ========================================================
    # 21. PRINT ZIP COMPARISON RESULTS
    # ========================================================

    print("\n" + "=" * 65)
    print("ZIP CASE COMPARISON")
    print("=" * 65)

    display_columns = [

        "case",

        "peak_coincident_service_kva",

        "peak_transformer_input_kva",

        "peak_transformer_loading_percent",

        "minimum_service_voltage_pu",

        "maximum_service_voltage_pu",

        "service_energy_kwh",

        "overall_pass"

    ]

    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )


    # ========================================================
    # 22. PRINT DIFFERENCES RELATIVE TO CONSTANT POWER
    # ========================================================

    print("\n" + "=" * 65)
    print("DIFFERENCES RELATIVE TO CONSTANT POWER")
    print("=" * 65)

    difference_columns = [

        "case",

        "household_energy_difference_wh",

        "service_energy_difference_wh",

        "peak_coincident_difference_va",

        "peak_transformer_difference_va"

    ]

    print(
        summary[difference_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )


    # ========================================================
    # 23. PRINT DIVERSITY RESULTS
    # ========================================================

    print("\n" + "=" * 65)
    print("INDIVIDUAL AND COINCIDENT PEAK DEMAND")
    print("=" * 65)

    diversity_columns = [

        "case",

        "sum_individual_peaks_kw",

        "peak_coincident_service_kw",

        "diversity_factor",

        "peak_reduction_percent"

    ]

    print(
        summary[diversity_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )


    # ========================================================
    # 24. PRINT POWER AND ENERGY CHECKS
    # ========================================================

    print("\n" + "=" * 65)
    print("POWER AND ENERGY VALIDATION")
    print("=" * 65)

    validation = pd.DataFrame(checks)

    validation_columns = [

        "case",

        "transformer_loss_energy_wh",

        "service_line_loss_energy_wh",

        "total_boundary_energy_difference_wh",

        "energy_balance_residual_kwh"

    ]

    print(
        validation[validation_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6g}"
        )
    )


    # ========================================================
    # 25. PRINT TRANSFORMER VERIFICATION
    # ========================================================

    print("\n" + "=" * 65)
    print("TRANSFORMER OPERATING LIMITS")
    print("=" * 65)

    verification_columns = [

        "case",

        "overload_duration_minutes",

        "voltage_violation_minutes",

        "first_violation_time",

        "first_violation_type",

        "overall_pass"

    ]

    print(
        summary[verification_columns].to_string(
            index=False
        )
    )

    all_cases_pass = bool(
        summary["overall_pass"].all()
    )

    print(
        f"\nAll four ZIP cases pass: {all_cases_pass}"
    )


    # ========================================================
    # 26. FINAL OUTPUT SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETE")
    print("=" * 65)

    print(f"Transformer rating: {rating}")

    print("ZIP cases analyzed: 4")

    print("Comparison CSV files generated: 4")

    print("Comparison figures generated: 3")

    print(f"\nOutput directory:\n{out}")

    print(
        "\nNumerical validation residuals are retained "
        "in the comparison CSV files."
    )

    if args.show:
        plt.show()


# ============================================================
# 27. EXECUTE SCRIPT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except (ValueError, KeyError, OSError) as exc:

        raise SystemExit(
            f"Analysis failed: {exc}"
        ) from exc