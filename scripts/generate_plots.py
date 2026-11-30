# ============================================================
# EE 5/430 - Analytical Methods for Power Systems
# Term Project: Load Modeling Using GridLAB-D
#
# File: generate_plots.py
#
# Purpose:
#   Read GridLAB-D recorder output.
#   Validate and align simulation timestamps.
#   Generate residential and transformer plots.
#   Calculate demand, energy and voltage summaries.
# ============================================================

import argparse
import csv
import re
import cmath
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ============================================================
# 1. PROJECT DIRECTORY CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "Outputs"
PLAYER_DIR = PROJECT_ROOT / "Inputs" / "players"

PLOT_DIR = OUTPUT_DIR / "Plots"


# ============================================================
# 2. SIMULATION PARAMETERS
# ============================================================

START_TIME = pd.Timestamp("2025-09-01 00:00:00")
STOP_TIME = pd.Timestamp("2025-09-02 00:00:00")

SAMPLE_INTERVAL = 60

EXPECTED_TIMESTAMPS = pd.date_range(
    start=START_TIME,
    end=STOP_TIME,
    freq=f"{SAMPLE_INTERVAL}s",
    inclusive="left"
)

EXPECTED_ROWS = len(EXPECTED_TIMESTAMPS)

HOUSE_NUMBERS = [1, 2, 3]

POWER_FACTOR = 0.95

NOMINAL_VOLTAGE_LN = 120.0
NOMINAL_VOLTAGE_LL = 240.0

VOLTAGE_MIN_PU = 0.95
VOLTAGE_MAX_PU = 1.05


# ============================================================
# 3. READ PROJECT CONSTANTS
# ============================================================

def read_constant(name):

    constants_path = PROJECT_ROOT / "constants.glm"

    pattern = (
        rf"^\s*#define\s+{re.escape(name)}"
        rf"\s*=\s*([+-]?\d+(?:\.\d+)?)"
    )

    with constants_path.open("r", encoding="utf-8") as file:

        for line in file:

            match = re.match(pattern, line)

            if match:
                return float(match.group(1))

    raise ValueError(
        f"Constant {name} not found in constants.glm"
    )


# ============================================================
# 4. CONVERT GRIDLAB-D COMPLEX NUMBERS
# ============================================================

def parse_complex(value):

    text = str(value).strip().lower()
    text = text.replace(" ", "")
    text = text.replace("i", "j")

    # GridLAB-D may represent complex numbers in polar form.
    # d = angle in degrees
    # r = angle in radians

    if text.endswith(("d", "r")):

        polar_pattern = (
            r"([+-]?(?:\d+\.?\d*|\.\d+)"
            r"(?:e[+-]?\d+)?)"
            r"([+-](?:\d+\.?\d*|\.\d+)"
            r"(?:e[+-]?\d+)?)([dr])"
        )

        match = re.fullmatch(polar_pattern, text)

        if match is None:
            raise ValueError(
                f"Invalid polar complex value: {value}"
            )

        magnitude = float(match.group(1))
        angle = float(match.group(2))

        if match.group(3) == "d":
            angle = math.radians(angle)

        result = cmath.rect(magnitude, angle)

    else:

        try:
            result = complex(text)

        except ValueError:
            raise ValueError(
                f"Invalid complex value: {value}"
            )

    if not (
        math.isfinite(result.real)
        and math.isfinite(result.imag)
    ):
        raise ValueError(
            f"Non-finite electrical value: {value}"
        )

    return result


def real_values(series):

    return series.map(
        lambda value: parse_complex(value).real
    )


def imaginary_values(series):

    return series.map(
        lambda value: parse_complex(value).imag
    )


def magnitude_values(series):

    return series.map(
        lambda value: abs(parse_complex(value))
    )


# ============================================================
# 5. TIMESTAMP PROCESSING
# ============================================================

def parse_timestamp(value):

    text = str(value).strip()

    # Explicit timezone conversion when a timezone is supplied.
    timezone_offsets = {
        "PDT": "-07:00",
        "PST": "-08:00",
        "UTC": "+00:00",
        "GMT": "+00:00"
    }

    for abbreviation, offset in timezone_offsets.items():

        if text.endswith(" " + abbreviation):

            text = (
                text[:-(len(abbreviation) + 1)]
                + offset
            )

            break

    timestamp = pd.Timestamp(text)

    if timestamp.tzinfo is not None:

        timestamp = (
            timestamp
            .tz_convert("America/Los_Angeles")
            .tz_localize(None)
        )

    # Timestamps without a timezone are interpreted
    # as local simulation time.

    return timestamp


# ============================================================
# 6. READ GRIDLAB-D RECORDER FILES
# ============================================================

def read_recorder(file_path):

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Missing recorder file: {file_path}"
        )

    columns = None
    rows = []

    with file_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.reader(file)

        for row in reader:

            if not row:
                continue

            first_column = row[0].strip()

            # Identify GridLAB-D column header.
            if first_column.lower().startswith(
                "# timestamp"
            ):

                columns = [
                    "timestamp",
                    *[item.strip() for item in row[1:]]
                ]

                continue

            # Skip recorder metadata and end-of-file comments.
            if first_column.startswith("#"):
                continue

            # Also support a header without the # character.
            if first_column.lower() == "timestamp":

                columns = [
                    "timestamp",
                    *[item.strip() for item in row[1:]]
                ]

                continue

            if columns is None:

                raise ValueError(
                    f"No recorder header found in {file_path.name}"
                )

            if len(row) != len(columns):

                raise ValueError(
                    f"{file_path.name}: Incorrect number "
                    f"of columns at row {reader.line_num}"
                )

            rows.append(row)

    if columns is None or not rows:

        raise ValueError(
            f"No recorder data found in {file_path.name}"
        )

    dataframe = pd.DataFrame(
        rows,
        columns=columns
    )

    dataframe["timestamp"] = dataframe[
        "timestamp"
    ].map(parse_timestamp)

    dataframe = dataframe.set_index("timestamp")

    # Reject duplicate timestamps.
    if dataframe.index.has_duplicates:

        duplicates = dataframe.index[
            dataframe.index.duplicated()
        ]

        raise ValueError(
            f"{file_path.name}: Duplicate timestamps "
            f"detected: {duplicates[:5].tolist()}"
        )

    # Reject out-of-order timestamps.
    if not dataframe.index.is_monotonic_increasing:

        raise ValueError(
            f"{file_path.name}: Timestamps are not ordered."
        )

    # GridLAB-D may record an additional point at midnight.
    # Exclude this endpoint from daily energy calculations.
    dataframe = dataframe.drop(
        index=STOP_TIME,
        errors="ignore"
    )

    missing = EXPECTED_TIMESTAMPS.difference(
        dataframe.index
    )

    unexpected = dataframe.index.difference(
        EXPECTED_TIMESTAMPS
    )

    if len(missing) or len(unexpected):

        raise ValueError(
            f"{file_path.name}: Invalid time coverage.\n"
            f"Missing timestamps: {len(missing)}\n"
            f"Unexpected timestamps: {len(unexpected)}\n"
            f"First missing: {missing[:5].tolist()}\n"
            f"First unexpected: {unexpected[:5].tolist()}"
        )

    if len(dataframe) != EXPECTED_ROWS:

        raise ValueError(
            f"{file_path.name}: Expected "
            f"{EXPECTED_ROWS} rows, found {len(dataframe)}"
        )

    # Reject missing recorder values.
    for column in dataframe.columns:

        if dataframe[column].isna().any():

            raise ValueError(
                f"{file_path.name}: Missing values in {column}"
            )

        if dataframe[column].str.strip().eq("").any():

            raise ValueError(
                f"{file_path.name}: Empty values in {column}"
            )

    print(
        f"Validated {file_path.name}: "
        f"{len(dataframe)} samples"
    )

    return dataframe


# ============================================================
# 7. READ HOUSEHOLD NOMINAL INPUT PROFILE
# ============================================================

def read_house_input(house_number):

    file_path = (
        PLAYER_DIR
        / f"house{house_number}_power.csv"
    )

    dataframe = pd.read_csv(
        file_path,
        header=None,
        names=["timestamp", "base_power_va"]
    )

    dataframe["timestamp"] = dataframe[
        "timestamp"
    ].map(parse_timestamp)

    dataframe = dataframe.set_index("timestamp")

    if not dataframe.index.equals(EXPECTED_TIMESTAMPS):

        raise ValueError(
            f"{file_path.name}: Invalid input timestamps."
        )

    values = pd.to_numeric(
        dataframe["base_power_va"],
        errors="raise"
    )

    if not np.isfinite(values).all():

        raise ValueError(
            f"{file_path.name}: Invalid power values."
        )

    # Reverse the conversion used by prepare_players.py.
    # Nominal apparent power (VA) to nominal real power (W).

    return values * POWER_FACTOR


# ============================================================
# 8. READ AND PROCESS HOUSE DATA
# ============================================================

def process_house(house_number):

    load = read_recorder(
        OUTPUT_DIR / f"house{house_number}_load.csv"
    )

    meter = read_recorder(
        OUTPUT_DIR / f"house{house_number}_meter.csv"
    )

    waterheater = read_recorder(
        OUTPUT_DIR / f"house{house_number}_waterheater.csv"
    )

    house = pd.DataFrame(
        index=EXPECTED_TIMESTAMPS
    )

    # Nominal household demand from the input profile.
    house["nominal_house_power_w"] = read_house_input(
        house_number
    )

    # Recorded ZIP base power.
    house["base_power_va"] = real_values(
        load["base_power_12"]
    )

    # Record the power_12 property separately.
    # This property should not automatically be interpreted
    # as total ZIP demand for every ZIP configuration.
    house["recorded_power_12_w"] = real_values(
        load["power_12"]
    )

    # Water demand in gallons per minute.
    house["water_draw_gpm"] = real_values(
        waterheater["water_demand"]
    )

    # Tank temperature in degrees Fahrenheit.
    house["tank_temperature_f"] = real_values(
        waterheater["temperature"]
    )

    # Water heater actual electrical load.
    # Real component is interpreted as kW.
    house["waterheater_power_kw"] = real_values(
        waterheater["actual_load"]
    )

    house["waterheater_power_w"] = (
        house["waterheater_power_kw"] * 1000.0
    )

    # Line-to-neutral voltage magnitudes.
    house["voltage_1_v"] = magnitude_values(
        meter["voltage_1"]
    )

    house["voltage_2_v"] = magnitude_values(
        meter["voltage_2"]
    )

    # Line-to-line voltage magnitude.
    house["voltage_12_v"] = magnitude_values(
        meter["voltage_12"]
    )

    # Service conductor current magnitudes.
    house["current_1_a"] = magnitude_values(
        meter["measured_current_1"]
    )

    house["current_2_a"] = magnitude_values(
        meter["measured_current_2"]
    )

    # Combined service real and reactive power.
    house["meter_real_power_w"] = real_values(
        meter["measured_real_power"]
    )

    house["meter_reactive_power_var"] = real_values(
        meter["measured_reactive_power"]
    )

    # Apparent power from coincident P and Q.
    house["meter_apparent_power_va"] = np.hypot(
        house["meter_real_power_w"],
        house["meter_reactive_power_var"]
    )

    # Estimate actual household real power from the service
    # power minus the explicit water heater consumption.
    #
    # Assumes no additional electrical consumption or
    # meter losses downstream of the service meter.

    house["actual_house_power_w"] = (
        house["meter_real_power_w"]
        - house["waterheater_power_w"]
    )

    # Per-unit voltage calculations.
    house["voltage_1_pu"] = (
        house["voltage_1_v"] / NOMINAL_VOLTAGE_LN
    )

    house["voltage_2_pu"] = (
        house["voltage_2_v"] / NOMINAL_VOLTAGE_LN
    )

    house["voltage_12_pu"] = (
        house["voltage_12_v"] / NOMINAL_VOLTAGE_LL
    )

    return house


# ============================================================
# 9. READ AND PROCESS TRANSFORMER DATA
# ============================================================

def process_transformer(transformer_kva):

    raw = read_recorder(
        OUTPUT_DIR / "distribution_transformer.csv"
    )

    transformer = pd.DataFrame(
        index=EXPECTED_TIMESTAMPS
    )

    transformer["input_real_power_w"] = real_values(
        raw["power_in"]
    )

    transformer["input_reactive_power_var"] = (
        imaginary_values(raw["power_in"])
    )

    transformer["output_real_power_w"] = real_values(
        raw["power_out"]
    )

    transformer["output_reactive_power_var"] = (
        imaginary_values(raw["power_out"])
    )

    # Calculate apparent power using simultaneous P and Q.
    transformer["input_apparent_power_kva"] = (
        np.hypot(
            transformer["input_real_power_w"],
            transformer["input_reactive_power_var"]
        ) / 1000.0
    )

    transformer["output_apparent_power_kva"] = (
        np.hypot(
            transformer["output_real_power_w"],
            transformer["output_reactive_power_var"]
        ) / 1000.0
    )

    transformer["input_current_a"] = magnitude_values(
        raw["current_in_C"]
    )

    transformer["output_current_a"] = magnitude_values(
        raw["current_out_C"]
    )

    # Transformer loading based on input apparent power.
    transformer["loading_percent"] = (
        transformer["input_apparent_power_kva"]
        / transformer_kva
        * 100.0
    )

    transformer["real_power_loss_w"] = (
        transformer["input_real_power_w"]
        - transformer["output_real_power_w"]
    )

    return transformer


# ============================================================
# 10. COMMON GRAPH FORMATTING
# ============================================================

def format_axis(axis, title, ylabel):

    axis.set_title(
        title,
        fontsize=11
    )

    axis.set_ylabel(
        ylabel,
        fontsize=10
    )

    axis.grid(
        True,
        alpha=0.45
    )

    axis.set_xlim(
        START_TIME,
        STOP_TIME
    )


def format_time_axis(axis):

    axis.xaxis.set_major_locator(
        mdates.HourLocator(interval=3)
    )

    axis.xaxis.set_major_formatter(
        mdates.DateFormatter("%m-%d %H:%M")
    )

    axis.set_xlabel("Time (PDT)")


def save_figure(figure, filename):

    figure.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    output_path = PLOT_DIR / filename

    figure.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Saved: {output_path.name}")


# ============================================================
# 11. GENERATE INDIVIDUAL HOUSE GRAPHS
# ============================================================

def plot_house(house_number, house, case_name):

    figure, axes = plt.subplots(
        8,
        1,
        figsize=(16, 18),
        sharex=True
    )

    time = house.index

    figure.suptitle(
        f"House {house_number} - "
        f"Residential Load Analysis\n"
        f"ZIP Case: {case_name}",
        fontsize=16
    )


    # --------------------------------------------------------
    # Plot 1: Household electrical demand
    # --------------------------------------------------------

    axes[0].plot(
        time,
        house["nominal_house_power_w"],
        label="Nominal input demand",
        linestyle="--",
        linewidth=1.2
    )

    axes[0].plot(
        time,
        house["actual_house_power_w"],
        label="Estimated actual household demand",
        linewidth=1.2
    )

    format_axis(
        axes[0],
        "Household Electrical Demand",
        "Power (W)"
    )

    axes[0].legend(loc="upper left")


    # --------------------------------------------------------
    # Plot 2: Water draw
    # --------------------------------------------------------

    axes[1].step(
        time,
        house["water_draw_gpm"],
        where="post"
    )

    format_axis(
        axes[1],
        "Water Draw",
        "Demand (gpm)"
    )


    # --------------------------------------------------------
    # Plot 3: Service voltage
    # --------------------------------------------------------

    axes[2].plot(
        time,
        house["voltage_1_v"],
        label="L1-N"
    )

    axes[2].plot(
        time,
        house["voltage_2_v"],
        label="L2-N",
        linestyle="--"
    )

    format_axis(
        axes[2],
        "Service Meter Line-to-Neutral Voltage",
        "Voltage (V)"
    )

    axes[2].legend(loc="upper left")


    # --------------------------------------------------------
    # Plot 4: Service current
    # --------------------------------------------------------

    axes[3].plot(
        time,
        house["current_1_a"],
        label="L1 current"
    )

    axes[3].plot(
        time,
        house["current_2_a"],
        label="L2 current",
        linestyle="--"
    )

    format_axis(
        axes[3],
        "Service Meter Current",
        "Current (A)"
    )

    axes[3].legend(loc="upper left")


    # --------------------------------------------------------
    # Plot 5: Combined service real power
    # --------------------------------------------------------

    axes[4].plot(
        time,
        house["meter_real_power_w"]
    )

    format_axis(
        axes[4],
        "Combined Service Meter Real Power",
        "Power (W)"
    )


    # --------------------------------------------------------
    # Plot 6: Combined service reactive power
    # --------------------------------------------------------

    axes[5].plot(
        time,
        house["meter_reactive_power_var"]
    )

    format_axis(
        axes[5],
        "Combined Service Meter Reactive Power",
        "Power (var)"
    )


    # --------------------------------------------------------
    # Plot 7: Water heater real power
    # --------------------------------------------------------

    axes[6].step(
        time,
        house["waterheater_power_kw"],
        where="post"
    )

    format_axis(
        axes[6],
        "Water Heater Electrical Real Power",
        "Power (kW)"
    )


    # --------------------------------------------------------
    # Plot 8: Water heater tank temperature
    # --------------------------------------------------------

    axes[7].plot(
        time,
        house["tank_temperature_f"],
        label="Tank temperature"
    )

    axes[7].axhline(
        read_constant("WH_SETPOINT"),
        linestyle="--",
        label="Temperature setpoint"
    )

    format_axis(
        axes[7],
        "Water Heater Tank Temperature",
        "Temperature (F)"
    )

    axes[7].legend(loc="upper left")

    format_time_axis(axes[7])

    figure.autofmt_xdate(
        rotation=30
    )

    save_figure(
        figure,
        f"house{house_number}_results.png"
    )


# ============================================================
# 12. GENERATE TRANSFORMER GRAPHS
# ============================================================

def plot_transformer(
    transformer,
    transformer_kva,
    case_name
):

    figure, axes = plt.subplots(
        5,
        1,
        figsize=(16, 12),
        sharex=True
    )

    time = transformer.index

    figure.suptitle(
        f"Shared Distribution Transformer\n"
        f"{transformer_kva:g} kVA - {case_name}",
        fontsize=16
    )

    # Real power.
    axes[0].plot(
        time,
        transformer["input_real_power_w"] / 1000,
        label="Transformer input"
    )

    axes[0].plot(
        time,
        transformer["output_real_power_w"] / 1000,
        label="Transformer output",
        linestyle="--"
    )

    format_axis(
        axes[0],
        "Transformer Real Power",
        "Power (kW)"
    )

    axes[0].legend()


    # Reactive power.
    axes[1].plot(
        time,
        transformer["input_reactive_power_var"] / 1000
    )

    format_axis(
        axes[1],
        "Transformer Input Reactive Power",
        "Power (kvar)"
    )


    # Apparent power.
    axes[2].plot(
        time,
        transformer["input_apparent_power_kva"]
    )

    format_axis(
        axes[2],
        "Transformer Input Apparent Power",
        "Power (kVA)"
    )


    # Current.
    axes[3].plot(
        time,
        transformer["input_current_a"],
        label="Primary current"
    )

    axes[3].plot(
        time,
        transformer["output_current_a"],
        label="Recorded secondary current"
    )

    format_axis(
        axes[3],
        "Transformer Current",
        "Current (A)"
    )

    axes[3].legend()


    # Percentage loading.
    axes[4].plot(
        time,
        transformer["loading_percent"],
        label="Transformer loading"
    )

    axes[4].axhline(
        100,
        linestyle="--",
        label="Nameplate limit"
    )

    format_axis(
        axes[4],
        "Transformer Percentage Loading",
        "Loading (%)"
    )

    axes[4].legend()

    format_time_axis(axes[4])

    figure.autofmt_xdate(
        rotation=30
    )

    save_figure(
        figure,
        "transformer_results.png"
    )


# ============================================================
# 13. TRANSFORMER-TO-SERVICE POWER COMPARISON
# ============================================================

def plot_power_comparison(
    houses,
    transformer,
    case_name
):

    combined = pd.DataFrame(
        index=EXPECTED_TIMESTAMPS
    )

    # Sum all three houses at matching timestamps.
    combined["service_real_power_w"] = sum(
        house["meter_real_power_w"]
        for house in houses.values()
    )

    combined["service_reactive_power_var"] = sum(
        house["meter_reactive_power_var"]
        for house in houses.values()
    )

    # Coincident apparent demand.
    combined["service_apparent_power_kva"] = (
        np.hypot(
            combined["service_real_power_w"],
            combined["service_reactive_power_var"]
        ) / 1000
    )

    combined["power_difference_w"] = (
        transformer["input_real_power_w"]
        - combined["service_real_power_w"]
    )

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(16, 9),
        sharex=True
    )

    time = combined.index

    figure.suptitle(
        f"Transformer and Residential Demand Comparison\n"
        f"ZIP Case: {case_name}",
        fontsize=16
    )


    # Transformer input versus combined service demand.
    axes[0].plot(
        time,
        transformer["input_real_power_w"] / 1000,
        label="Transformer input real power"
    )

    axes[0].plot(
        time,
        combined["service_real_power_w"] / 1000,
        linestyle="--",
        label="Sum of three service meters"
    )

    format_axis(
        axes[0],
        "Transformer Input vs. Combined Residential Demand",
        "Power (kW)"
    )

    axes[0].legend()


    # Power difference between measurement boundaries.
    axes[1].plot(
        time,
        combined["power_difference_w"]
    )

    axes[1].axhline(
        0,
        linestyle="--",
        linewidth=0.8
    )

    format_axis(
        axes[1],
        "Transformer-to-Service Real Power Difference",
        "Power (W)"
    )


    # Coincident apparent demand.
    axes[2].plot(
        time,
        transformer["input_apparent_power_kva"],
        label="Transformer input"
    )

    axes[2].plot(
        time,
        combined["service_apparent_power_kva"],
        linestyle="--",
        label="Combined residential services"
    )

    format_axis(
        axes[2],
        "Coincident Apparent Power Demand",
        "Power (kVA)"
    )

    axes[2].legend()

    format_time_axis(axes[2])

    figure.autofmt_xdate(
        rotation=30
    )

    save_figure(
        figure,
        "power_comparison.png"
    )

    return combined


# ============================================================
# 14. DAILY ENERGY CALCULATION
# ============================================================

def calculate_energy_kwh(power_w):

    interval_hours = SAMPLE_INTERVAL / 3600.0

    return (
        power_w.sum()
        * interval_hours
        / 1000.0
    )


# ============================================================
# 15. PRINT AND SAVE NUMERICAL RESULTS
# ============================================================

def summarize_results(
    houses,
    transformer,
    combined,
    transformer_kva,
    case_name
):

    summary_rows = []

    print("\n" + "=" * 60)
    print("RESIDENTIAL LOAD SUMMARY")
    print("=" * 60)

    for number, house in houses.items():

        voltage_pu = house[
            [
                "voltage_1_pu",
                "voltage_2_pu",
                "voltage_12_pu"
            ]
        ]

        minimum_voltage = voltage_pu.min().min()
        maximum_voltage = voltage_pu.max().max()

        voltage_pass = (
            minimum_voltage >= VOLTAGE_MIN_PU
            and maximum_voltage <= VOLTAGE_MAX_PU
        )

        peak_power = (
            house["meter_real_power_w"].max() / 1000
        )

        peak_time = (
            house["meter_real_power_w"].idxmax()
        )

        nominal_energy = calculate_energy_kwh(
            house["nominal_house_power_w"]
        )

        household_energy = calculate_energy_kwh(
            house["actual_house_power_w"]
        )

        waterheater_energy = calculate_energy_kwh(
            house["waterheater_power_w"]
        )

        service_energy = calculate_energy_kwh(
            house["meter_real_power_w"]
        )

        water_volume = (
            house["water_draw_gpm"].sum()
            * SAMPLE_INTERVAL / 60.0
        )

        print(f"\nHouse {number}")
        print(f"  Peak service power: {peak_power:.4f} kW")
        print(f"  Peak time: {peak_time}")
        print(f"  Minimum voltage: {minimum_voltage:.5f} pu")
        print(f"  Maximum voltage: {maximum_voltage:.5f} pu")
        print(f"  Voltage pass: {voltage_pass}")
        print(f"  Nominal household energy: {nominal_energy:.4f} kWh")
        print(f"  Estimated household energy: {household_energy:.4f} kWh")
        print(f"  Water heater energy: {waterheater_energy:.4f} kWh")
        print(f"  Total service energy: {service_energy:.4f} kWh")
        print(f"  Total water consumption: {water_volume:.4f} gal")

        summary_rows.append({

            "case": case_name,
            "house": number,
            "peak_service_kw": peak_power,
            "peak_time": peak_time,
            "minimum_voltage_pu": minimum_voltage,
            "maximum_voltage_pu": maximum_voltage,
            "voltage_pass": voltage_pass,
            "nominal_house_energy_kwh": nominal_energy,
            "estimated_house_energy_kwh": household_energy,
            "waterheater_energy_kwh": waterheater_energy,
            "service_energy_kwh": service_energy,
            "water_consumption_gal": water_volume

        })


    # --------------------------------------------------------
    # Transformer summary
    # --------------------------------------------------------

    peak_kva = (
        transformer["input_apparent_power_kva"].max()
    )

    peak_loading = (
        transformer["loading_percent"].max()
    )

    peak_time = (
        transformer["input_apparent_power_kva"].idxmax()
    )

    overload_samples = (
        transformer["loading_percent"] > 100.0
    ).sum()

    overload_minutes = (
        overload_samples * SAMPLE_INTERVAL / 60.0
    )

    input_energy = calculate_energy_kwh(
        transformer["input_real_power_w"]
    )

    service_energy = calculate_energy_kwh(
        combined["service_real_power_w"]
    )

    energy_difference = input_energy - service_energy

    all_minimum_voltage = min(
        row["minimum_voltage_pu"]
        for row in summary_rows
    )

    all_maximum_voltage = max(
        row["maximum_voltage_pu"]
        for row in summary_rows
    )

    voltage_pass = all(
        row["voltage_pass"]
        for row in summary_rows
    )

    loading_pass = peak_loading <= 100.0

    overall_pass = voltage_pass and loading_pass

    print("\n" + "=" * 60)
    print("TRANSFORMER SUMMARY")
    print("=" * 60)

    print(f"Transformer rating: {transformer_kva:g} kVA")
    print(f"Peak input demand: {peak_kva:.4f} kVA")
    print(f"Peak loading: {peak_loading:.4f} %")
    print(f"Peak demand time: {peak_time}")
    print(f"Overload duration: {overload_minutes:.2f} min")
    print(f"Minimum service voltage: {all_minimum_voltage:.5f} pu")
    print(f"Maximum service voltage: {all_maximum_voltage:.5f} pu")
    print(f"Transformer input energy: {input_energy:.4f} kWh")
    print(f"Combined service energy: {service_energy:.4f} kWh")
    print(f"Energy difference: {energy_difference:.4f} kWh")
    print(f"Loading pass: {loading_pass}")
    print(f"Voltage pass: {voltage_pass}")
    print(f"Overall case pass: {overall_pass}")

    # Identify first limiting condition.

    violation = (
        transformer["loading_percent"] > 100.0
    )

    for house in houses.values():

        for column in [
            "voltage_1_pu",
            "voltage_2_pu",
            "voltage_12_pu"
        ]:

            violation = violation | (
                house[column] < VOLTAGE_MIN_PU
            ) | (
                house[column] > VOLTAGE_MAX_PU
            )

    first_violation = (
        violation[violation].index[0]
        if violation.any()
        else None
    )

    print(f"First limiting condition: {first_violation}")


    # --------------------------------------------------------
    # Save numerical summaries
    # --------------------------------------------------------

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_DIR / "house_summary.csv",
        index=False
    )

    transformer_summary = pd.DataFrame([{

        "case": case_name,
        "transformer_rating_kva": transformer_kva,
        "peak_input_kva": peak_kva,
        "peak_loading_percent": peak_loading,
        "peak_time": peak_time,
        "overload_duration_minutes": overload_minutes,
        "minimum_service_voltage_pu": all_minimum_voltage,
        "maximum_service_voltage_pu": all_maximum_voltage,
        "input_energy_kwh": input_energy,
        "service_energy_kwh": service_energy,
        "energy_difference_kwh": energy_difference,
        "loading_pass": loading_pass,
        "voltage_pass": voltage_pass,
        "overall_pass": overall_pass,
        "first_violation_time": first_violation

    }])

    transformer_summary.to_csv(
        OUTPUT_DIR / "transformer_summary.csv",
        index=False
    )


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Generate GridLAB-D simulation plots."
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display graphs after saving."
    )

    args = parser.parse_args()

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    transformer_kva = read_constant(
        "TRANSFORMER_KVA"
    )

    zip_z = read_constant("ZIP_Z")
    zip_i = read_constant("ZIP_I")
    zip_p = read_constant("ZIP_P")

    case_name = (
        f"Z={zip_z:g}, "
        f"I={zip_i:g}, "
        f"P={zip_p:g}"
    )

    print("=" * 60)
    print("GRIDLAB-D RESULTS PROCESSING")
    print("=" * 60)

    print(f"ZIP case: {case_name}")
    print(f"Transformer rating: {transformer_kva:g} kVA")

    houses = {}

    # Read and validate all simulation results.

    for number in HOUSE_NUMBERS:

        houses[number] = process_house(number)

    transformer = process_transformer(
        transformer_kva
    )

    # Generate residential figures.

    for number, house in houses.items():

        plot_house(
            number,
            house,
            case_name
        )

        house.to_csv(
            OUTPUT_DIR / f"house{number}_processed.csv"
        )

    # Generate transformer figure.

    plot_transformer(
        transformer,
        transformer_kva,
        case_name
    )

    # Generate power comparison figure.

    combined = plot_power_comparison(
        houses,
        transformer,
        case_name
    )

    # Save processed electrical measurements.

    transformer.to_csv(
        OUTPUT_DIR / "transformer_processed.csv"
    )

    combined.to_csv(
        OUTPUT_DIR / "combined_service_processed.csv"
    )

    # Calculate numerical summaries.

    summarize_results(
        houses,
        transformer,
        combined,
        transformer_kva,
        case_name
    )

    print("\nAll plots and summaries generated successfully.")

    if args.show:
        plt.show()
    else:
        plt.close("all")


# ============================================================
# 17. RUN SCRIPT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except (
        ValueError,
        OSError,
        KeyError,
        csv.Error
    ) as error:

        print("\nRESULTS PROCESSING FAILED")
        print(error)

        raise SystemExit(1)


# ============================================================
# END OF GENERATE_PLOTS.PY
# ============================================================