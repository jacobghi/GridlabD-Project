
# ============================================================
# EE 5/430 - Analytical Methods for Power Systems
# Term Project: Load Modeling Using GridLAB-D
#
# File: generate_plots.py
#
# Purpose:
#   1. Read GridLAB-D recorder CSV files.
#   2. Validate simulation timestamps and data.
#   3. Generate individual residential load graphs.
#   4. Generate transformer loading and current graphs.
#   5. Compare transformer and residential demand.
#   6. Calculate daily energy and peak demand.
#   7. Export processed data and summary tables.
#   8. Separate results by ZIP case and transformer rating.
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
# 1. PROJECT DIRECTORIES AND CONSTANTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONSTANTS_FILE = PROJECT_ROOT / "constants.glm"

PLAYERS_DIR = PROJECT_ROOT / "Inputs" / "players"


def read_glm_define(name):
    """Read a macro value from constants.glm."""

    content = CONSTANTS_FILE.read_text(encoding="utf-8")

    pattern = (
        rf"^\s*#define\s+{re.escape(name)}"
        rf"\s*=\s*([^\s;]+)"
    )

    match = re.search(pattern, content, re.MULTILINE)

    if match is None:
        raise ValueError(
            f"Missing constant in constants.glm: {name}"
        )

    return match.group(1).strip('"')


# Active ZIP configuration

ZIP_Z = float(read_glm_define("ZIP_Z"))
ZIP_I = float(read_glm_define("ZIP_I"))
ZIP_P = float(read_glm_define("ZIP_P"))

LOAD_PF = float(read_glm_define("LOAD_PF"))

CASE_NAME = read_glm_define("CASE_NAME")

TRANSFORMER_KVA = float(
    read_glm_define("TRANSFORMER_KVA")
)

SERVICE_VOLTAGE = float(
    read_glm_define("SERVICE_VOLTAGE")
)

WH_SETPOINT = float(
    read_glm_define("WH_SETPOINT")
)

RECORD_INTERVAL = int(
    float(read_glm_define("RECORD_INTERVAL"))
)


# Output directories

OUTPUT_DIR = PROJECT_ROOT / read_glm_define("OUTPUT_DIR")

PLOTS_DIR = OUTPUT_DIR / "Plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ZIP case label

ZIP_LABEL = (
    f"Z={ZIP_Z:g}, "
    f"I={ZIP_I:g}, "
    f"P={ZIP_P:g}"
)


# Voltage limits

VOLTAGE_MIN_PU = 0.95
VOLTAGE_MAX_PU = 1.05


# Simulation time settings

SIM_START = pd.Timestamp("2025-09-01 00:00:00")

SIM_STOP = pd.Timestamp("2025-09-02 00:00:00")

TIMEZONE = "America/Los_Angeles"

DT_HOURS = RECORD_INTERVAL / 3600.0

DT_MINUTES = RECORD_INTERVAL / 60.0

EXPECTED_INDEX = pd.date_range(
    start=SIM_START,
    end=SIM_STOP,
    freq=f"{RECORD_INTERVAL}s",
    inclusive="left"
)

EXPECTED_SAMPLES = len(EXPECTED_INDEX)


# Validate configuration

if not np.isclose(ZIP_Z + ZIP_I + ZIP_P, 1.0):
    raise ValueError("ZIP fractions must sum to 1.")

if min(ZIP_Z, ZIP_I, ZIP_P) < 0:
    raise ValueError("ZIP fractions cannot be negative.")

if not 0 < LOAD_PF <= 1:
    raise ValueError("Invalid household power factor.")

if TRANSFORMER_KVA <= 0:
    raise ValueError("Transformer rating must be positive.")

if SERVICE_VOLTAGE <= 0:
    raise ValueError("Service voltage must be positive.")

if RECORD_INTERVAL != 60:
    raise ValueError(
        "The project requires one-minute recorder data."
    )


# ============================================================
# 2. COMPLEX NUMBER PARSER
# ============================================================

def parse_complex(value):
    """
    Convert GridLAB-D complex numbers to Python complex numbers.

    Supported formats include:
        120+0j
        120+0i
        120+30d
        120+0.5236r
        120
    """

    if isinstance(value, (int, float, complex, np.number)):

        result = complex(value)

    else:

        value = str(value).strip().lower()

        value = value.replace(" ", "")
        value = value.replace("i", "j")

        if value.endswith(("d", "r")):

            number = (
                r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
                r"(?:[eE][+-]?\d+)?"
            )

            pattern = (
                rf"^({number})"
                rf"([+-](?:\d+(?:\.\d*)?|\.\d+)"
                rf"(?:[eE][+-]?\d+)?)"
                rf"([dr])$"
            )

            match = re.fullmatch(pattern, value)

            if match is None:
                raise ValueError(
                    f"Invalid polar complex number: {value}"
                )

            magnitude = float(match.group(1))
            angle = float(match.group(2))

            if match.group(3) == "d":
                angle = math.radians(angle)

            result = cmath.rect(magnitude, angle)

        else:

            result = complex(value)

    if not (
        math.isfinite(result.real)
        and math.isfinite(result.imag)
    ):
        raise ValueError(
            f"Non-finite electrical value: {value}"
        )

    return result


def complex_series(series):
    """Convert a Pandas Series to complex electrical values."""

    return series.map(parse_complex)


def real_series(series):
    """Extract real components."""

    return complex_series(series).map(lambda x: x.real)


def magnitude_series(series):
    """Extract complex magnitudes."""

    return complex_series(series).abs()


# ============================================================
# 3. TIMESTAMP PROCESSING
# ============================================================

def parse_timestamp(value):
    """Convert GridLAB-D timestamps to local simulation time."""

    value = str(value).strip()

    timezone_offsets = {
        "PDT": "-07:00",
        "PST": "-08:00",
        "UTC": "+00:00",
        "GMT": "+00:00"
    }

    for abbreviation, offset in timezone_offsets.items():

        if value.endswith(f" {abbreviation}"):

            value = (
                value[:-(len(abbreviation) + 1)]
                + offset
            )

            break

    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is not None:

        timestamp = (
            timestamp
            .tz_convert(TIMEZONE)
            .tz_localize(None)
        )

    return timestamp


# ============================================================
# 4. DATA VALIDATION
# ============================================================

def validate_time_index(df, filename):
    """Verify complete and correctly aligned simulation data."""

    if df.index.has_duplicates:

        duplicates = df.index[df.index.duplicated()]

        raise ValueError(
            f"{filename}: duplicate timestamps found: "
            f"{duplicates[:5].tolist()}"
        )

    if not df.index.is_monotonic_increasing:

        raise ValueError(
            f"{filename}: timestamps are not chronological."
        )

    # Remove optional final endpoint at midnight.
    # Energy integration uses the 1440 one-minute intervals.

    if SIM_STOP in df.index:
        df = df.drop(index=SIM_STOP)

    missing = EXPECTED_INDEX.difference(df.index)

    extra = df.index.difference(EXPECTED_INDEX)

    if len(missing) > 0:

        raise ValueError(
            f"{filename}: {len(missing)} missing timestamps. "
            f"First missing values: {missing[:5].tolist()}"
        )

    if len(extra) > 0:

        raise ValueError(
            f"{filename}: unexpected timestamps found."
        )

    if len(df) != EXPECTED_SAMPLES:

        raise ValueError(
            f"{filename}: expected {EXPECTED_SAMPLES} "
            f"samples, received {len(df)}."
        )

    return df.reindex(EXPECTED_INDEX)


def require_columns(df, columns, filename):
    """Check that all required recorder properties exist."""

    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{filename}: missing columns: {missing}"
        )


# ============================================================
# 5. READ GRIDLAB-D RECORDER CSV FILES
# ============================================================

def read_recorder(filename):
    """Read a GridLAB-D recorder CSV file."""

    filepath = OUTPUT_DIR / filename

    if not filepath.exists():

        raise FileNotFoundError(
            f"Recorder file not found: {filepath}"
        )

    header = None
    rows = []

    with filepath.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            if line.lower().startswith("# timestamp"):

                header = next(
                    csv.reader([line.lstrip("#").strip()])
                )

                continue

            if line.lower().startswith("#timestamp"):

                header = next(
                    csv.reader([line.lstrip("#").strip()])
                )

                continue

            if line.lower().startswith("timestamp,"):

                header = next(csv.reader([line]))

                continue

            if line.startswith("#"):
                continue

            if header is not None:

                row = next(csv.reader([line]))

                if len(row) != len(header):

                    raise ValueError(
                        f"{filename}: incorrect CSV row length."
                    )

                rows.append(row)

    if header is None:

        raise ValueError(
            f"No recorder header found in {filename}"
        )

    if not rows:

        raise ValueError(
            f"No simulation data found in {filename}"
        )

    header = [column.strip() for column in header]

    df = pd.DataFrame(rows, columns=header)

    timestamp_column = header[0]

    df[timestamp_column] = df[
        timestamp_column
    ].map(parse_timestamp)

    df = df.set_index(timestamp_column)

    df.index.name = "timestamp"

    df = validate_time_index(df, filename)

    print(
        f"Loaded {filename}: "
        f"{len(df)} samples"
    )

    return df


# ============================================================
# 6. READ ORIGINAL HOUSEHOLD PLAYER DATA
# ============================================================

def read_household_player(house_number):
    """
    Read nominal household apparent power from player file.

    Player values are VA.
    Convert back to nominal real power using the specified PF.
    """

    filename = f"house{house_number}_power.csv"

    filepath = PLAYERS_DIR / filename

    if not filepath.exists():

        raise FileNotFoundError(
            f"Player file not found: {filepath}"
        )

    df = pd.read_csv(
        filepath,
        header=None,
        names=["timestamp", "nominal_power_va"],
        comment="#"
    )

    df["timestamp"] = df[
        "timestamp"
    ].map(parse_timestamp)

    df = df.set_index("timestamp")

    df = validate_time_index(df, filename)

    df["nominal_power_va"] = real_series(
        df["nominal_power_va"]
    )

    df["nominal_power_w"] = (
        df["nominal_power_va"] * LOAD_PF
    )

    return df["nominal_power_w"]


# ============================================================
# 7. PROCESS INDIVIDUAL HOUSE DATA
# ============================================================

def process_house(house_number):
    """Process all electrical and thermal data for one house."""

    load = read_recorder(
        f"house{house_number}_load.csv"
    )

    meter = read_recorder(
        f"house{house_number}_meter.csv"
    )

    waterheater = read_recorder(
        f"house{house_number}_waterheater.csv"
    )

    nominal_power = read_household_player(
        house_number
    )

    require_columns(
        load,
        [
            "base_power_12",
            "power_12"
        ],
        f"house{house_number}_load.csv"
    )

    require_columns(
        meter,
        [
            "voltage_1",
            "voltage_2",
            "voltage_12",
            "measured_current_1",
            "measured_current_2",
            "measured_real_power",
            "measured_reactive_power"
        ],
        f"house{house_number}_meter.csv"
    )

    require_columns(
        waterheater,
        [
            "water_demand",
            "temperature",
            "actual_load"
        ],
        f"house{house_number}_waterheater.csv"
    )

    df = pd.DataFrame(index=EXPECTED_INDEX)

    df.index.name = "timestamp"


    # --------------------------------------------------------
    # Household electrical demand
    # --------------------------------------------------------

    df["nominal_household_power_w"] = nominal_power

    df["base_power_va"] = real_series(
        load["base_power_12"]
    )

    # power_12 represents the recorded constant-power property.
    # It is not assumed to represent the complete ZIP load.

    load_power = complex_series(load["power_12"])

    df["recorded_power_12_real_w"] = load_power.map(
        lambda x: x.real
    )

    df["recorded_power_12_reactive_var"] = load_power.map(
        lambda x: x.imag
    )


    # --------------------------------------------------------
    # Service meter voltage
    # --------------------------------------------------------

    df["voltage_1_v"] = magnitude_series(
        meter["voltage_1"]
    )

    df["voltage_2_v"] = magnitude_series(
        meter["voltage_2"]
    )

    df["voltage_12_v"] = magnitude_series(
        meter["voltage_12"]
    )

    df["voltage_1_pu"] = (
        df["voltage_1_v"] / SERVICE_VOLTAGE
    )

    df["voltage_2_pu"] = (
        df["voltage_2_v"] / SERVICE_VOLTAGE
    )

    df["voltage_12_pu"] = (
        df["voltage_12_v"] / (2 * SERVICE_VOLTAGE)
    )


    # --------------------------------------------------------
    # Service meter current
    # --------------------------------------------------------

    current_1 = complex_series(
        meter["measured_current_1"]
    )

    current_2 = complex_series(
        meter["measured_current_2"]
    )

    df["current_1_a"] = current_1.abs()

    df["current_2_a"] = current_2.abs()

    # Preserve current phasors for the transformer
    # secondary current cross-check.

    df["current_1_real_a"] = current_1.map(
        lambda x: x.real
    )

    df["current_1_imag_a"] = current_1.map(
        lambda x: x.imag
    )

    df["current_2_real_a"] = current_2.map(
        lambda x: x.real
    )

    df["current_2_imag_a"] = current_2.map(
        lambda x: x.imag
    )


    # --------------------------------------------------------
    # Combined service meter power
    # --------------------------------------------------------

    df["service_real_power_w"] = real_series(
        meter["measured_real_power"]
    )

    df["service_reactive_power_var"] = real_series(
        meter["measured_reactive_power"]
    )

    df["service_apparent_power_va"] = np.hypot(
        df["service_real_power_w"],
        df["service_reactive_power_var"]
    )


    # --------------------------------------------------------
    # Water heater measurements
    # --------------------------------------------------------

    df["water_demand_gpm"] = real_series(
        waterheater["water_demand"]
    )

    df["tank_temperature_f"] = real_series(
        waterheater["temperature"]
    )

    # actual_load is interpreted as complex kVA.
    # Its real component is the electrical power in kW.

    df["waterheater_power_kw"] = real_series(
        waterheater["actual_load"]
    )

    df["waterheater_power_w"] = (
        df["waterheater_power_kw"] * 1000.0
    )


    # --------------------------------------------------------
    # Actual household electrical consumption
    # --------------------------------------------------------

    # Estimated by subtracting water-heater power from
    # total service-meter real power.
    #
    # Assumes no additional downstream loads or meter losses.

    df["actual_household_power_w"] = (
        df["service_real_power_w"]
        - df["waterheater_power_w"]
    )

    df["household_power_difference_w"] = (
        df["actual_household_power_w"]
        - df["nominal_household_power_w"]
    )


    # --------------------------------------------------------
    # Energy calculations
    # --------------------------------------------------------

    df["household_energy_kwh"] = (
        df["actual_household_power_w"]
        * DT_HOURS / 1000.0
    )

    df["waterheater_energy_kwh"] = (
        df["waterheater_power_kw"] * DT_HOURS
    )

    df["service_energy_kwh"] = (
        df["service_real_power_w"]
        * DT_HOURS / 1000.0
    )

    df["water_volume_gal"] = (
        df["water_demand_gpm"] * DT_MINUTES
    )


    # --------------------------------------------------------
    # Export processed data
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_DIR
        / f"house{house_number}_processed.csv"
    )

    return df


# ============================================================
# 8. PROCESS SHARED TRANSFORMER DATA
# ============================================================

def process_transformer(houses):
    """Process transformer power, current, and loading."""

    raw = read_recorder(
        "distribution_transformer.csv"
    )

    require_columns(
        raw,
        [
            "power_in",
            "power_out",
            "current_in_C",
            "current_out_A",
            "current_out_B"
        ],
        "distribution_transformer.csv"
    )

    df = pd.DataFrame(index=EXPECTED_INDEX)

    df.index.name = "timestamp"


    # --------------------------------------------------------
    # Transformer complex power
    # --------------------------------------------------------

    power_in = complex_series(
        raw["power_in"]
    )

    power_out = complex_series(
        raw["power_out"]
    )

    df["input_real_power_w"] = power_in.map(
        lambda x: x.real
    )

    df["input_reactive_power_var"] = power_in.map(
        lambda x: x.imag
    )

    df["output_real_power_w"] = power_out.map(
        lambda x: x.real
    )

    df["output_reactive_power_var"] = power_out.map(
        lambda x: x.imag
    )

    df["input_apparent_power_kva"] = (
        power_in.abs() / 1000.0
    )

    df["output_apparent_power_kva"] = (
        power_out.abs() / 1000.0
    )


    # --------------------------------------------------------
    # Transformer primary current
    # --------------------------------------------------------

    df["primary_current_a"] = magnitude_series(
        raw["current_in_C"]
    )


    # --------------------------------------------------------
    # Recorded transformer secondary currents
    # --------------------------------------------------------

    df["recorded_secondary_A_a"] = magnitude_series(
        raw["current_out_A"]
    )

    df["recorded_secondary_B_a"] = magnitude_series(
        raw["current_out_B"]
    )


    # --------------------------------------------------------
    # Independent secondary current calculation
    # --------------------------------------------------------

    # Kirchhoff's Current Law:
    #
    # Secondary current equals the phasor sum of the
    # three residential service currents on each leg.
    #
    # Sum complex currents before taking their magnitudes.

    total_current_1 = pd.Series(
        0j,
        index=EXPECTED_INDEX
    )

    total_current_2 = pd.Series(
        0j,
        index=EXPECTED_INDEX
    )

    for house in houses.values():

        current_1 = (
            house["current_1_real_a"]
            + 1j * house["current_1_imag_a"]
        )

        current_2 = (
            house["current_2_real_a"]
            + 1j * house["current_2_imag_a"]
        )

        total_current_1 += current_1

        total_current_2 += current_2

    df["calculated_secondary_L1_a"] = (
        total_current_1.abs()
    )

    df["calculated_secondary_L2_a"] = (
        total_current_2.abs()
    )


    # --------------------------------------------------------
    # Validate recorded secondary current channels
    # --------------------------------------------------------

    recorded_a = df["recorded_secondary_A_a"]

    recorded_b = df["recorded_secondary_B_a"]

    calculated_1 = df["calculated_secondary_L1_a"]

    calculated_2 = df["calculated_secondary_L2_a"]

    # Numerical comparison tolerance:
    # 1% relative tolerance and 0.05 A absolute tolerance.

    direct_match = (
        np.allclose(
            recorded_a,
            calculated_1,
            rtol=0.01,
            atol=0.05
        )
        and np.allclose(
            recorded_b,
            calculated_2,
            rtol=0.01,
            atol=0.05
        )
    )

    swapped_match = (
        np.allclose(
            recorded_a,
            calculated_2,
            rtol=0.01,
            atol=0.05
        )
        and np.allclose(
            recorded_b,
            calculated_1,
            rtol=0.01,
            atol=0.05
        )
    )

    if direct_match:

        df["secondary_current_1_a"] = recorded_a

        df["secondary_current_2_a"] = recorded_b

        current_source = "Recorded transformer channels"

    elif swapped_match:

        df["secondary_current_1_a"] = recorded_b

        df["secondary_current_2_a"] = recorded_a

        current_source = "Recorded channels, swapped mapping"

    else:

        print(
            "\nWARNING: Transformer secondary current "
            "channels do not agree with the service "
            "current phasor sums."
        )

        print(
            "Using calculated secondary currents "
            "from Kirchhoff's Current Law."
        )

        df["secondary_current_1_a"] = calculated_1

        df["secondary_current_2_a"] = calculated_2

        current_source = "Calculated service current phasor sum"

    df["secondary_current_source"] = current_source


    # --------------------------------------------------------
    # Transformer percentage loading
    # --------------------------------------------------------

    df["loading_percent"] = (
        df["input_apparent_power_kva"]
        / TRANSFORMER_KVA
        * 100.0
    )

    df["overloaded"] = (
        df["loading_percent"] > 100.0
    )


    # --------------------------------------------------------
    # Transformer real power losses
    # --------------------------------------------------------

    df["transformer_real_loss_w"] = (
        df["input_real_power_w"]
        - df["output_real_power_w"]
    )


    # --------------------------------------------------------
    # Transformer energy
    # --------------------------------------------------------

    df["input_energy_kwh"] = (
        df["input_real_power_w"]
        * DT_HOURS / 1000.0
    )

    df["output_energy_kwh"] = (
        df["output_real_power_w"]
        * DT_HOURS / 1000.0
    )

    df["transformer_loss_energy_kwh"] = (
        df["transformer_real_loss_w"]
        * DT_HOURS / 1000.0
    )


    # --------------------------------------------------------
    # Export processed transformer data
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_DIR / "transformer_processed.csv"
    )

    return df


# ============================================================
# 9. COMBINE ALL RESIDENTIAL SERVICE DEMAND
# ============================================================

def combine_service_data(houses, transformer):
    """Calculate coincident residential demand and losses."""

    df = pd.DataFrame(index=EXPECTED_INDEX)

    df.index.name = "timestamp"

    df["combined_household_power_w"] = 0.0

    df["combined_waterheater_power_w"] = 0.0

    df["combined_service_real_power_w"] = 0.0

    df["combined_service_reactive_power_var"] = 0.0

    for number, house in houses.items():

        df[f"house{number}_service_power_w"] = (
            house["service_real_power_w"]
        )

        df["combined_household_power_w"] += (
            house["actual_household_power_w"]
        )

        df["combined_waterheater_power_w"] += (
            house["waterheater_power_w"]
        )

        df["combined_service_real_power_w"] += (
            house["service_real_power_w"]
        )

        df["combined_service_reactive_power_var"] += (
            house["service_reactive_power_var"]
        )


    # --------------------------------------------------------
    # Coincident apparent power
    # --------------------------------------------------------

    # Sum P and Q at each timestamp before calculating S.

    df["combined_service_apparent_power_kva"] = (
        np.hypot(
            df["combined_service_real_power_w"],
            df["combined_service_reactive_power_var"]
        )
        / 1000.0
    )


    # --------------------------------------------------------
    # Transformer comparison
    # --------------------------------------------------------

    df["transformer_input_power_w"] = (
        transformer["input_real_power_w"]
    )

    df["transformer_input_apparent_power_kva"] = (
        transformer["input_apparent_power_kva"]
    )

    df["transformer_service_difference_w"] = (
        df["transformer_input_power_w"]
        - df["combined_service_real_power_w"]
    )

    df["service_line_loss_w"] = (
        transformer["output_real_power_w"]
        - df["combined_service_real_power_w"]
    )


    # --------------------------------------------------------
    # Energy comparison
    # --------------------------------------------------------

    df["combined_service_energy_kwh"] = (
        df["combined_service_real_power_w"]
        * DT_HOURS / 1000.0
    )

    df["transformer_input_energy_kwh"] = (
        df["transformer_input_power_w"]
        * DT_HOURS / 1000.0
    )

    df["energy_difference_kwh"] = (
        df["transformer_service_difference_w"]
        * DT_HOURS / 1000.0
    )

    df.to_csv(
        OUTPUT_DIR / "combined_service_processed.csv"
    )

    return df


# ============================================================
# 10. COMMON GRAPH FORMATTING
# ============================================================

def format_time_axis(ax):
    """Apply consistent 24-hour time-axis formatting."""

    ax.set_xlim(
        SIM_START.to_pydatetime(),
        SIM_STOP.to_pydatetime()
    )

    ax.xaxis.set_major_locator(
        mdates.HourLocator(interval=3)
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%m-%d %H:%M")
    )

    ax.grid(
        True,
        alpha=0.35
    )


def save_figure(fig, filename):
    """Save a high-resolution graph."""

    filepath = PLOTS_DIR / filename

    fig.savefig(
        filepath,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Saved graph: {filepath}")


# ============================================================
# 11. INDIVIDUAL HOUSE GRAPHS
# ============================================================

def plot_house(house_number, df):

    fig, axes = plt.subplots(
        8,
        1,
        figsize=(18, 15),
        sharex=True
    )

    fig.suptitle(
        f"House {house_number} - Residential Load Analysis\n"
        f"ZIP Case: {ZIP_LABEL}",
        fontsize=17
    )


    # --------------------------------------------------------
    # Graph 1: Household electrical demand
    # --------------------------------------------------------

    axes[0].plot(
        df.index,
        df["nominal_household_power_w"],
        linestyle="--",
        label="Nominal input demand"
    )

    axes[0].plot(
        df.index,
        df["actual_household_power_w"],
        label="Estimated actual household demand"
    )

    axes[0].set_title(
        "Household Electrical Demand"
    )

    axes[0].set_ylabel("Power (W)")

    axes[0].legend(loc="upper left")


    # --------------------------------------------------------
    # Graph 2: Water draw
    # --------------------------------------------------------

    axes[1].plot(
        df.index,
        df["water_demand_gpm"]
    )

    axes[1].set_title("Water Draw")

    axes[1].set_ylabel("Demand (gpm)")


    # --------------------------------------------------------
    # Graph 3: Service voltage
    # --------------------------------------------------------

    axes[2].plot(
        df.index,
        df["voltage_1_v"],
        label="L1-N"
    )

    axes[2].plot(
        df.index,
        df["voltage_2_v"],
        linestyle="--",
        label="L2-N"
    )

    axes[2].set_title(
        "Service Meter Line-to-Neutral Voltage"
    )

    axes[2].set_ylabel("Voltage (V)")

    axes[2].legend(loc="upper left")

    # Disable scientific offset notation.

    axes[2].ticklabel_format(
        axis="y",
        style="plain",
        useOffset=False
    )


    # --------------------------------------------------------
    # Graph 4: Service current
    # --------------------------------------------------------

    axes[3].plot(
        df.index,
        df["current_1_a"],
        label="L1 current"
    )

    axes[3].plot(
        df.index,
        df["current_2_a"],
        linestyle="--",
        label="L2 current"
    )

    axes[3].set_title("Service Meter Current")

    axes[3].set_ylabel("Current (A)")

    axes[3].legend(loc="upper left")


    # --------------------------------------------------------
    # Graph 5: Combined service real power
    # --------------------------------------------------------

    axes[4].plot(
        df.index,
        df["service_real_power_w"]
    )

    axes[4].set_title(
        "Combined Service Meter Real Power"
    )

    axes[4].set_ylabel("Power (W)")


    # --------------------------------------------------------
    # Graph 6: Combined service reactive power
    # --------------------------------------------------------

    axes[5].plot(
        df.index,
        df["service_reactive_power_var"]
    )

    axes[5].set_title(
        "Combined Service Meter Reactive Power"
    )

    axes[5].set_ylabel("Power (var)")


    # --------------------------------------------------------
    # Graph 7: Water heater electrical power
    # --------------------------------------------------------

    axes[6].plot(
        df.index,
        df["waterheater_power_kw"]
    )

    axes[6].set_title(
        "Water Heater Electrical Real Power"
    )

    axes[6].set_ylabel("Power (kW)")


    # --------------------------------------------------------
    # Graph 8: Water heater tank temperature
    # --------------------------------------------------------

    axes[7].plot(
        df.index,
        df["tank_temperature_f"],
        label="Tank temperature"
    )

    axes[7].axhline(
        WH_SETPOINT,
        linestyle="--",
        label="Temperature setpoint"
    )

    axes[7].set_title(
        "Water Heater Tank Temperature"
    )

    axes[7].set_ylabel("Temperature (F)")

    axes[7].set_xlabel("Time (PDT)")

    axes[7].legend(loc="upper left")


    # --------------------------------------------------------
    # Final formatting
    # --------------------------------------------------------

    for ax in axes:
        format_time_axis(ax)

    fig.autofmt_xdate()

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    save_figure(
        fig,
        f"house{house_number}_results.png"
    )

    return fig


# ============================================================
# 12. TRANSFORMER GRAPHS
# ============================================================

def plot_transformer(df):

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(18, 12),
        sharex=True
    )

    fig.suptitle(
        "Shared Distribution Transformer\n"
        f"{TRANSFORMER_KVA:g} kVA - {ZIP_LABEL}",
        fontsize=17
    )


    # --------------------------------------------------------
    # Graph 1: Transformer real power
    # --------------------------------------------------------

    axes[0].plot(
        df.index,
        df["input_real_power_w"] / 1000.0,
        label="Transformer input"
    )

    axes[0].plot(
        df.index,
        df["output_real_power_w"] / 1000.0,
        linestyle="--",
        label="Transformer output"
    )

    axes[0].set_title("Transformer Real Power")

    axes[0].set_ylabel("Power (kW)")

    axes[0].legend()


    # --------------------------------------------------------
    # Graph 2: Transformer reactive power
    # --------------------------------------------------------

    axes[1].plot(
        df.index,
        df["input_reactive_power_var"] / 1000.0
    )

    axes[1].set_title(
        "Transformer Input Reactive Power"
    )

    axes[1].set_ylabel("Power (kvar)")


    # --------------------------------------------------------
    # Graph 3: Transformer apparent power
    # --------------------------------------------------------

    axes[2].plot(
        df.index,
        df["input_apparent_power_kva"]
    )

    axes[2].set_title(
        "Transformer Input Apparent Power"
    )

    axes[2].set_ylabel("Power (kVA)")


    # --------------------------------------------------------
    # Graph 4: Transformer current
    # --------------------------------------------------------

    axes[3].plot(
        df.index,
        df["primary_current_a"],
        label="Primary current"
    )

    axes[3].plot(
        df.index,
        df["secondary_current_1_a"],
        label="Secondary L1 current"
    )

    axes[3].plot(
        df.index,
        df["secondary_current_2_a"],
        linestyle="--",
        label="Secondary L2 current"
    )

    current_source = df[
        "secondary_current_source"
    ].iloc[0]

    axes[3].set_title(
        f"Transformer Current\n{current_source}",
        fontsize=11
    )

    axes[3].set_ylabel("Current (A)")

    axes[3].legend()


    # --------------------------------------------------------
    # Graph 5: Transformer loading
    # --------------------------------------------------------

    axes[4].plot(
        df.index,
        df["loading_percent"],
        label="Transformer loading"
    )

    axes[4].axhline(
        100.0,
        linestyle="--",
        label="Nameplate limit"
    )

    axes[4].set_title(
        "Transformer Percentage Loading"
    )

    axes[4].set_ylabel("Loading (%)")

    axes[4].set_xlabel("Time (PDT)")

    axes[4].set_ylim(
        0,
        max(
            105,
            df["loading_percent"].max() * 1.10
        )
    )

    axes[4].legend()


    # --------------------------------------------------------
    # Final formatting
    # --------------------------------------------------------

    for ax in axes:
        format_time_axis(ax)

    fig.autofmt_xdate()

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    save_figure(
        fig,
        "transformer_results.png"
    )

    return fig


# ============================================================
# 13. TRANSFORMER AND RESIDENTIAL POWER COMPARISON
# ============================================================

def plot_power_comparison(df):

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(18, 10),
        sharex=True
    )

    fig.suptitle(
        "Transformer and Residential Demand Comparison\n"
        f"ZIP Case: {ZIP_LABEL}",
        fontsize=17
    )


    # --------------------------------------------------------
    # Graph 1: Transformer versus service real power
    # --------------------------------------------------------

    axes[0].plot(
        df.index,
        df["transformer_input_power_w"] / 1000.0,
        label="Transformer input real power"
    )

    axes[0].plot(
        df.index,
        df["combined_service_real_power_w"] / 1000.0,
        linestyle="--",
        label="Sum of three service meters"
    )

    axes[0].set_title(
        "Transformer Input vs. Combined Residential Demand"
    )

    axes[0].set_ylabel("Power (kW)")

    axes[0].legend()


    # --------------------------------------------------------
    # Graph 2: Transformer-to-service power difference
    # --------------------------------------------------------

    axes[1].plot(
        df.index,
        df["transformer_service_difference_w"]
    )

    axes[1].axhline(
        0,
        linestyle="--",
        linewidth=0.8
    )

    axes[1].set_title(
        "Transformer-to-Service Real Power Difference"
    )

    axes[1].set_ylabel("Power (W)")


    # --------------------------------------------------------
    # Graph 3: Coincident apparent power
    # --------------------------------------------------------

    axes[2].plot(
        df.index,
        df["transformer_input_apparent_power_kva"],
        label="Transformer input"
    )

    axes[2].plot(
        df.index,
        df["combined_service_apparent_power_kva"],
        linestyle="--",
        label="Combined residential services"
    )

    axes[2].set_title(
        "Coincident Apparent Power Demand"
    )

    axes[2].set_ylabel("Power (kVA)")

    axes[2].set_xlabel("Time (PDT)")

    axes[2].legend()


    # --------------------------------------------------------
    # Final formatting
    # --------------------------------------------------------

    for ax in axes:
        format_time_axis(ax)

    fig.autofmt_xdate()

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    save_figure(
        fig,
        "power_comparison.png"
    )

    return fig


# ============================================================
# 14. HOUSE SUMMARY TABLE
# ============================================================

def create_house_summary(houses):

    summary = []

    for number, df in houses.items():

        voltage_columns = [
            "voltage_1_pu",
            "voltage_2_pu",
            "voltage_12_pu"
        ]

        minimum_voltage = (
            df[voltage_columns].min().min()
        )

        maximum_voltage = (
            df[voltage_columns].max().max()
        )

        voltage_violation = (
            (df[voltage_columns] < VOLTAGE_MIN_PU)
            | (df[voltage_columns] > VOLTAGE_MAX_PU)
        ).any(axis=1)

        voltage_pass = not voltage_violation.any()

        peak_time = df[
            "service_real_power_w"
        ].idxmax()

        nominal_energy = (
            df["nominal_household_power_w"].sum()
            * DT_HOURS / 1000.0
        )

        actual_energy = df[
            "household_energy_kwh"
        ].sum()

        summary.append({

            "case": CASE_NAME,

            "transformer_rating_kva": TRANSFORMER_KVA,

            "house": number,

            "peak_nominal_household_power_w":
                df["nominal_household_power_w"].max(),

            "peak_actual_household_power_w":
                df["actual_household_power_w"].max(),

            "peak_service_real_power_kw":
                df["service_real_power_w"].max() / 1000.0,

            "peak_service_apparent_power_kva":
                df["service_apparent_power_va"].max()
                / 1000.0,

            "peak_service_time":
                peak_time,

            "peak_service_current_a":
                df[
                    ["current_1_a", "current_2_a"]
                ].max().max(),

            "minimum_voltage_pu":
                minimum_voltage,

            "maximum_voltage_pu":
                maximum_voltage,

            "minimum_L1_voltage_v":
                df["voltage_1_v"].min(),

            "minimum_L2_voltage_v":
                df["voltage_2_v"].min(),

            "minimum_LL_voltage_v":
                df["voltage_12_v"].min(),

            "voltage_violation_minutes":
                voltage_violation.sum() * DT_MINUTES,

            "voltage_pass":
                voltage_pass,

            "nominal_household_energy_kwh":
                nominal_energy,

            "household_energy_kwh":
                actual_energy,

            "household_energy_difference_kwh":
                actual_energy - nominal_energy,

            "waterheater_energy_kwh":
                df["waterheater_energy_kwh"].sum(),

            "total_service_energy_kwh":
                df["service_energy_kwh"].sum(),

            "total_water_draw_gal":
                df["water_volume_gal"].sum(),

            "minimum_tank_temperature_f":
                df["tank_temperature_f"].min(),

            "maximum_tank_temperature_f":
                df["tank_temperature_f"].max()
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        OUTPUT_DIR / "house_summary.csv",
        index=False
    )

    return summary_df


# ============================================================
# 15. TRANSFORMER SUMMARY TABLE
# ============================================================

def create_transformer_summary(
    transformer,
    combined,
    houses,
    house_summary
):

    peak_time = transformer[
        "input_apparent_power_kva"
    ].idxmax()

    overloaded = transformer["overloaded"]

    overload_minutes = (
        overloaded.sum() * DT_MINUTES
    )

    minimum_voltage = house_summary[
        "minimum_voltage_pu"
    ].min()

    maximum_voltage = house_summary[
        "maximum_voltage_pu"
    ].max()

    voltage_pass = bool(
        house_summary["voltage_pass"].all()
    )

    loading_pass = not bool(overloaded.any())

    # Determine the first loading or voltage violation.

    any_violation = overloaded.copy()

    for house in houses.values():

        voltage_columns = [
            "voltage_1_pu",
            "voltage_2_pu",
            "voltage_12_pu"
        ]

        voltage_violation = (
            (house[voltage_columns] < VOLTAGE_MIN_PU)
            | (house[voltage_columns] > VOLTAGE_MAX_PU)
        ).any(axis=1)

        any_violation = (
            any_violation | voltage_violation
        )

    if any_violation.any():

        first_violation_time = (
            any_violation[any_violation].index[0]
        )

    else:

        first_violation_time = "None"


    # Sum individual noncoincident peak demands.

    sum_individual_peaks_kw = sum(
        house["service_real_power_w"].max() / 1000.0
        for house in houses.values()
    )

    coincident_peak_kw = (
        combined["combined_service_real_power_w"].max()
        / 1000.0
    )

    diversity_factor = (
        sum_individual_peaks_kw / coincident_peak_kw
        if coincident_peak_kw > 0
        else np.nan
    )

    summary = {

        "case": CASE_NAME,

        "ZIP_Z": ZIP_Z,

        "ZIP_I": ZIP_I,

        "ZIP_P": ZIP_P,

        "transformer_rating_kva":
            TRANSFORMER_KVA,

        "peak_transformer_input_kva":
            transformer["input_apparent_power_kva"].max(),

        "peak_transformer_input_kw":
            transformer["input_real_power_w"].max()
            / 1000.0,

        "peak_transformer_loading_percent":
            transformer["loading_percent"].max(),

        "peak_transformer_time":
            peak_time,

        "peak_primary_current_a":
            transformer["primary_current_a"].max(),

        "peak_secondary_L1_current_a":
            transformer["secondary_current_1_a"].max(),

        "peak_secondary_L2_current_a":
            transformer["secondary_current_2_a"].max(),

        "secondary_current_source":
            transformer["secondary_current_source"].iloc[0],

        "peak_coincident_service_kva":
            combined[
                "combined_service_apparent_power_kva"
            ].max(),

        "peak_coincident_service_kw":
            coincident_peak_kw,

        "sum_individual_service_peaks_kw":
            sum_individual_peaks_kw,

        "real_power_diversity_factor":
            diversity_factor,

        "minimum_service_voltage_pu":
            minimum_voltage,

        "maximum_service_voltage_pu":
            maximum_voltage,

        "overload_duration_minutes":
            overload_minutes,

        "first_violation_time":
            first_violation_time,

        "transformer_input_energy_kwh":
            transformer["input_energy_kwh"].sum(),

        "transformer_output_energy_kwh":
            transformer["output_energy_kwh"].sum(),

        "combined_household_energy_kwh":
            house_summary["household_energy_kwh"].sum(),

        "combined_waterheater_energy_kwh":
            house_summary["waterheater_energy_kwh"].sum(),

        "combined_service_energy_kwh":
            combined["combined_service_energy_kwh"].sum(),

        "transformer_loss_energy_kwh":
            transformer[
                "transformer_loss_energy_kwh"
            ].sum(),

        "transformer_to_service_energy_difference_kwh":
            combined["energy_difference_kwh"].sum(),

        "maximum_transformer_service_difference_w":
            combined[
                "transformer_service_difference_w"
            ].max(),

        "loading_pass":
            loading_pass,

        "voltage_pass":
            voltage_pass,

        "overall_pass":
            loading_pass and voltage_pass
    }

    summary_df = pd.DataFrame([summary])

    summary_df.to_csv(
        OUTPUT_DIR / "transformer_summary.csv",
        index=False
    )

    return summary_df


# ============================================================
# 16. PRINT SIMULATION SUMMARY
# ============================================================

def print_summary(house_summary, transformer_summary):

    transformer = transformer_summary.iloc[0]

    print("\n" + "=" * 65)

    print("GRIDLAB-D SIMULATION RESULTS")

    print("=" * 65)

    print(f"ZIP case: {CASE_NAME}")

    print(f"ZIP fractions: {ZIP_LABEL}")

    print(
        f"Transformer rating: "
        f"{TRANSFORMER_KVA:g} kVA"
    )

    print(
        f"Simulation samples: "
        f"{EXPECTED_SAMPLES}"
    )

    print(
        f"Recording interval: "
        f"{RECORD_INTERVAL} seconds"
    )

    print(f"Output directory: {OUTPUT_DIR}")


    # --------------------------------------------------------
    # Individual residential results
    # --------------------------------------------------------

    for _, house in house_summary.iterrows():

        print("\n" + "-" * 65)

        print(f"HOUSE {int(house['house'])}")

        print("-" * 65)

        print(
            f"Peak household demand: "
            f"{house['peak_actual_household_power_w']:.2f} W"
        )

        print(
            f"Peak service demand: "
            f"{house['peak_service_real_power_kw']:.3f} kW"
        )

        print(
            f"Peak apparent power: "
            f"{house['peak_service_apparent_power_kva']:.3f} kVA"
        )

        print(
            f"Minimum service voltage: "
            f"{house['minimum_voltage_pu']:.6f} pu"
        )

        print(
            f"Maximum service voltage: "
            f"{house['maximum_voltage_pu']:.6f} pu"
        )

        print(
            f"Household energy: "
            f"{house['household_energy_kwh']:.3f} kWh"
        )

        print(
            f"Water heater energy: "
            f"{house['waterheater_energy_kwh']:.3f} kWh"
        )

        print(
            f"Total service energy: "
            f"{house['total_service_energy_kwh']:.3f} kWh"
        )

        print(
            f"Total water draw: "
            f"{house['total_water_draw_gal']:.3f} gal"
        )

        print(
            "Voltage requirement: "
            + (
                "PASS"
                if house["voltage_pass"]
                else "FAIL"
            )
        )


    # --------------------------------------------------------
    # Shared transformer results
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("SHARED DISTRIBUTION TRANSFORMER")

    print("=" * 65)

    print(
        f"Peak transformer demand: "
        f"{transformer['peak_transformer_input_kva']:.3f} kVA"
    )

    print(
        f"Peak transformer loading: "
        f"{transformer['peak_transformer_loading_percent']:.3f}%"
    )

    print(
        f"Peak demand time: "
        f"{transformer['peak_transformer_time']}"
    )

    print(
        f"Peak primary current: "
        f"{transformer['peak_primary_current_a']:.3f} A"
    )

    print(
        f"Peak secondary L1 current: "
        f"{transformer['peak_secondary_L1_current_a']:.3f} A"
    )

    print(
        f"Peak secondary L2 current: "
        f"{transformer['peak_secondary_L2_current_a']:.3f} A"
    )

    print(
        f"Secondary current source: "
        f"{transformer['secondary_current_source']}"
    )

    print(
        f"Minimum service voltage: "
        f"{transformer['minimum_service_voltage_pu']:.6f} pu"
    )

    print(
        f"Maximum service voltage: "
        f"{transformer['maximum_service_voltage_pu']:.6f} pu"
    )

    print(
        f"Overload duration: "
        f"{transformer['overload_duration_minutes']:.1f} minutes"
    )

    print(
        f"First violation: "
        f"{transformer['first_violation_time']}"
    )

    print(
        f"Transformer input energy: "
        f"{transformer['transformer_input_energy_kwh']:.3f} kWh"
    )

    print(
        f"Combined residential energy: "
        f"{transformer['combined_service_energy_kwh']:.3f} kWh"
    )

    print(
        f"Energy difference: "
        f"{transformer['transformer_to_service_energy_difference_kwh']:.6f} kWh"
    )

    print(
        f"Maximum power difference: "
        f"{transformer['maximum_transformer_service_difference_w']:.3f} W"
    )

    print(
        f"Real-power diversity factor: "
        f"{transformer['real_power_diversity_factor']:.4f}"
    )

    print(
        "\nTransformer loading requirement: "
        + (
            "PASS"
            if transformer["loading_pass"]
            else "FAIL"
        )
    )

    print(
        "Service voltage requirement: "
        + (
            "PASS"
            if transformer["voltage_pass"]
            else "FAIL"
        )
    )

    print(
        "Overall simulation result: "
        + (
            "PASS"
            if transformer["overall_pass"]
            else "FAIL"
        )
    )

    print("=" * 65)


# ============================================================
# 17. MAIN PROGRAM
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Process GridLAB-D residential and "
            "transformer simulation results."
        )
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display generated graphs."
    )

    args = parser.parse_args()

    print("\nProcessing GridLAB-D simulation results...")

    print(f"ZIP case: {CASE_NAME}")

    print(f"ZIP fractions: {ZIP_LABEL}")

    print(
        f"Transformer rating: "
        f"{TRANSFORMER_KVA:g} kVA"
    )

    print(f"Reading results from: {OUTPUT_DIR}")


    # --------------------------------------------------------
    # Process individual houses
    # --------------------------------------------------------

    houses = {}

    for house_number in [1, 2, 3]:

        houses[house_number] = process_house(
            house_number
        )


    # --------------------------------------------------------
    # Process transformer and coincident demand
    # --------------------------------------------------------

    transformer = process_transformer(houses)

    combined = combine_service_data(
        houses,
        transformer
    )


    # --------------------------------------------------------
    # Generate individual house graphs
    # --------------------------------------------------------

    for house_number, house_data in houses.items():

        plot_house(
            house_number,
            house_data
        )


    # --------------------------------------------------------
    # Generate transformer and comparison graphs
    # --------------------------------------------------------

    plot_transformer(transformer)

    plot_power_comparison(combined)


    # --------------------------------------------------------
    # Generate summary tables
    # --------------------------------------------------------

    house_summary = create_house_summary(
        houses
    )

    transformer_summary = create_transformer_summary(
        transformer,
        combined,
        houses,
        house_summary
    )


    # --------------------------------------------------------
    # Display numerical results
    # --------------------------------------------------------

    print_summary(
        house_summary,
        transformer_summary
    )

    print("\nAll graphs and summary tables generated.")

    print(f"Graphs saved to: {PLOTS_DIR}")

    print(f"CSV files saved to: {OUTPUT_DIR}")


    # --------------------------------------------------------
    # Display or close graphs
    # --------------------------------------------------------

    if args.show:

        plt.show()

    else:

        plt.close("all")


# ============================================================
# 18. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
