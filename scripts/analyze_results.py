"""
EE 5/430 - Analytical Methods for Power Systems
GridLAB-D Term Project

Task 2: Measure Demand and Compare Load Models
Compare four ZIP cases at a common transformer rating.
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

LABELS = [
    "Constant Power",
    "Constant Current",
    "Constant Impedance",
    "Mixed ZIP"
]

EXPECTED = pd.date_range(
    "2025-09-01",
    periods=1440,
    freq="min"
)

# Simulation interval in hours
DT = 1 / 60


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
# 4. MAIN ANALYSIS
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
    curves = []

    reference = {}

    print("=" * 65)
    print("GRIDLAB-D ZIP CASE COMPARISON")
    print(f"Transformer rating: {rating}")
    print("=" * 65)


    # ========================================================
    # 5. PROCESS EACH ZIP CASE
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
        errors = []
        peaks = []


        # ====================================================
        # 6. PROCESS INDIVIDUAL HOUSES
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


            # ------------------------------------------------
            # Save individual house summary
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
            # Save ZIP validation results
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
                    error.abs().max()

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

            errors.append(error)


        # ====================================================
        # 7. COMBINED RESIDENTIAL DEMAND
        # ====================================================

        service = sum(ps)

        reactive = sum(qs)

        household = sum(hs)

        water = sum(ws)


        # Coincident apparent power in kVA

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
        # 8. POWER BALANCE AND LOSSES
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
        # 9. VOLTAGE AND TRANSFORMER LOADING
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

        overload = loading > 100

        voltage_violation = (
            (minimum < 0.95)
            | (maximum > 1.05)
        )

        violation = (
            overload | voltage_violation
        )

        if violation.any():

            first_violation = (
                violation[violation].index[0]
            )

        else:

            first_violation = ""


        # ====================================================
        # 10. ZIP CASE SUMMARY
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

            "peak_coincident_service_kw":
                service.max() / 1000,

            "peak_coincident_service_kva":
                apparent.max(),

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

            "overall_pass":
                not violation.any()

        })


        # ====================================================
        # 11. NUMERICAL POWER AND ENERGY VALIDATION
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

            "service_energy_kwh":
                energy(service),

            "transformer_loss_energy_kwh":
                energy(txloss),

            "service_line_loss_energy_kwh":
                energy(lineloss),

            "total_boundary_energy_difference_kwh":
                energy(diff),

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


        # ----------------------------------------------------
        # Store data for comparison plots
        # ----------------------------------------------------

        curves.append({

            "household":
                household / 1000,

            "transformer":
                transformer,

            "voltage":
                minimum,

            "error":
                pd.concat(
                    errors,
                    axis=1
                ).abs().max(axis=1)

        })

        print(f"  Completed: {case}")


    # ========================================================
    # 12. CREATE OUTPUT DIRECTORIES
    # ========================================================

    plots.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = pd.DataFrame(results)


    # ========================================================
    # 13. SAVE COMPARISON CSV FILES
    # ========================================================

    for name, data in [

        ("zip_comparison", results),

        ("house_comparison", houses),

        ("power_energy_validation", checks),

        ("zip_model_validation", zipchecks)

    ]:

        pd.DataFrame(data).to_csv(
            out / f"{name}.csv",
            index=False
        )

        print(f"Saved: {name}.csv")


    # ========================================================
    # 14. FIGURE SAVING FUNCTION
    # ========================================================

    def save(fig, name):

        fig.tight_layout()

        fig.savefig(
            plots / f"{name}.png",
            dpi=300,
            bbox_inches="tight"
        )

        print(f"Saved: {name}.png")

        if not args.show:
            plt.close(fig)


    # ========================================================
    # 15. TIME-SERIES COMPARISON PLOTS
    # ========================================================

    time_series_plots = [

        (
            "household",
            "zip_household_comparison",
            "Household Demand (kW)",
            "Combined Household Demand "
            "(Excluding Water Heaters)"
        ),

        (
            "transformer",
            "zip_transformer_comparison",
            "Transformer Input (kVA)",
            "Transformer Apparent Power"
        ),

        (
            "voltage",
            "zip_voltage_comparison",
            "Minimum Service Voltage (p.u.)",
            "Minimum Residential Service Voltage"
        ),

        (
            "error",
            "zip_model_validation",
            "Maximum Absolute Error (W)",
            "ZIP Model Validation"
        )

    ]

    for key, name, ylabel, title in time_series_plots:

        fig, ax = plt.subplots(
            figsize=(11, 5)
        )

        for label, curve in zip(LABELS, curves):

            ax.plot(
                EXPECTED,
                curve[key],
                label=label,
                linewidth=1
            )

        ax.set_title(
            f"{title} - {rating}"
        )

        ax.set_xlabel(
            "Local Time (PDT)"
        )

        ax.set_ylabel(ylabel)

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%H:%M")
        )

        ax.grid(
            alpha=0.25
        )

        ax.legend()

        if key == "voltage":

            ax.ticklabel_format(
                axis="y",
                style="plain",
                useOffset=False
            )

        save(fig, name)


    # ========================================================
    # 16. ENERGY AND PEAK DEMAND COMPARISON PLOTS
    # ========================================================

    bar_plots = [

        (
            "zip_energy_comparison",

            [
                "household_energy_kwh",
                "waterheater_energy_kwh",
                "service_energy_kwh",
                "transformer_input_energy_kwh"
            ],

            [
                "Household",
                "Water Heater",
                "Total Service",
                "Transformer Input"
            ],

            "Energy (kWh)",

            "Daily Energy Comparison"
        ),

        (
            "zip_peak_demand_comparison",

            [
                "peak_coincident_service_kva",
                "peak_transformer_input_kva"
            ],

            [
                "Coincident Service",
                "Transformer Input"
            ],

            "Apparent Power (kVA)",

            "Peak Apparent Demand"
        )

    ]

    for name, cols, labels, ylabel, title in bar_plots:

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        x = np.arange(len(CASES))

        width = 0.8 / len(cols)

        for j, (col, label) in enumerate(
            zip(cols, labels)
        ):

            position = (
                x
                + (j - (len(cols) - 1) / 2)
                * width
            )

            ax.bar(
                position,
                summary[col],
                width,
                label=label
            )

        ax.set_xticks(x)

        ax.set_xticklabels(LABELS)

        ax.set_ylabel(ylabel)

        ax.set_title(
            f"{title} - {rating}"
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.25
        )

        save(fig, name)


    # ========================================================
    # 17. PRINT FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 65)

    print("ZIP COMPARISON RESULTS")

    print("=" * 65)

    display_columns = [

        "case",

        "peak_coincident_service_kva",

        "peak_transformer_input_kva",

        "minimum_service_voltage_pu",

        "service_energy_kwh",

        "overall_pass"

    ]

    print(
        summary[display_columns].to_string(
            index=False
        )
    )

    print("\n" + "=" * 65)

    print("ANALYSIS COMPLETE")

    print("=" * 65)

    print(f"Transformer rating: {rating}")

    print("ZIP cases analyzed: 4")

    print("Comparison CSV files generated: 4")

    print("Comparison plots generated: 6")

    print(f"\nOutput directory:\n{out}")

    print(
        "\nValidation residuals are reported numerically."
    )

    print(
        "Review the residuals before drawing conclusions."
    )

    if args.show:
        plt.show()


# ============================================================
# 18. EXECUTE SCRIPT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except (ValueError, KeyError, OSError) as exc:

        raise SystemExit(
            f"Analysis failed: {exc}"
        ) from exc