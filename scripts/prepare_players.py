# ============================================================
# EE 5/430 - Analytical Methods for Power Systems
# Term Project: Load Modeling Using GridLAB-D
#
# File: prepare_players.py
#
# Purpose:
#   Validate raw household and water demand datasets.
#   Convert household real power from kW to VA.
#   Preserve water demand in gallons per minute.
#   Generate GridLAB-D-compatible player files.
# ============================================================

import csv
import math
from pathlib import Path
from datetime import datetime, timedelta
from itertools import combinations


# ============================================================
# 1. PROJECT DIRECTORY CONFIGURATION
# ============================================================

# Locate the project root relative to this Python script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "Inputs" / "Raw"
PLAYER_DIR = PROJECT_ROOT / "Inputs" / "players"


# ============================================================
# 2. SIMULATION PARAMETERS
# ============================================================

# Must match LOAD_PF in constants.glm
POWER_FACTOR = 0.95

# Must match the simulation clock in main.glm
START_TIME = datetime(2025, 9, 1, 0, 0, 0)
STOP_TIME = datetime(2025, 9, 2, 0, 0, 0)

# September 1 is within Pacific Daylight Time.
TIMEZONE = "PDT"

SAMPLE_INTERVAL = timedelta(minutes=1)

EXPECTED_ROWS = int(
    (STOP_TIME - START_TIME) / SAMPLE_INTERVAL
)

EXPECTED_TIMESTAMPS = [
    START_TIME + i * SAMPLE_INTERVAL
    for i in range(EXPECTED_ROWS)
]


# ============================================================
# 3. DATASET ASSIGNMENTS
# ============================================================

# House number: original dataset number
HOUSE_PROFILES = {
    1: 1,
    2: 10,
    3: 20
}


# ============================================================
# 4. READ AND VALIDATE RAW CSV FILES
# ============================================================

def read_and_validate_csv(file_path, data_type):

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required input file not found: {file_path}"
        )

    timestamps = []
    values = []
    seen_timestamps = {}

    with file_path.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as csv_file:

        reader = csv.reader(csv_file)

        # Household power datasets contain a header.
        # Water demand datasets do not contain a header.

        if data_type == "power":

            header = next(reader, None)

            expected_header = [
                "Time",
                "house power (kW)"
            ]

            if header is None or [
                item.strip() for item in header
            ] != expected_header:

                raise ValueError(
                    f"{file_path.name}: "
                    f"Unexpected CSV header: {header}"
                )

        for row in reader:

            row_number = reader.line_num

            # Reject missing or extra columns.
            if len(row) != 2:
                raise ValueError(
                    f"{file_path.name}, row {row_number}: "
                    "Expected exactly two columns."
                )

            timestamp_text = row[0].strip()
            value_text = row[1].strip()

            # Reject empty timestamps or values.
            if not timestamp_text or not value_text:
                raise ValueError(
                    f"{file_path.name}, row {row_number}: "
                    "Missing timestamp or demand value."
                )

            # Convert the timestamp to a datetime object.
            try:
                timestamp = datetime.strptime(
                    timestamp_text,
                    "%Y-%m-%d %H:%M:%S"
                )

            except ValueError:
                raise ValueError(
                    f"{file_path.name}, row {row_number}: "
                    f"Invalid timestamp: {timestamp_text}"
                )

            # Convert the demand value to a number.
            try:
                value = float(value_text)

            except ValueError:
                raise ValueError(
                    f"{file_path.name}, row {row_number}: "
                    f"Invalid numerical value: {value_text}"
                )

            # Reject NaN and infinite values.
            if not math.isfinite(value):
                raise ValueError(
                    f"{file_path.name}, row {row_number}: "
                    "Non-finite demand value."
                )

            # Negative demand is not expected in these datasets.
            if value < 0:
                raise ValueError(
                    f"{file_path.name}, row {row_number}: "
                    f"Negative demand value: {value}"
                )

            # Check for duplicate timestamps.
            if timestamp in seen_timestamps:

                previous_value = seen_timestamps[timestamp]

                if value == previous_value:
                    duplicate_type = "Identical duplicate"
                else:
                    duplicate_type = "Conflicting duplicate"

                raise ValueError(
                    f"{file_path.name}, row {row_number}: "
                    f"{duplicate_type} timestamp: {timestamp}. "
                    f"Previous value: {previous_value}, "
                    f"Current value: {value}"
                )

            # Store the validated information.
            seen_timestamps[timestamp] = value

            timestamps.append(timestamp)
            values.append(value)


    # ========================================================
    # 5. VALIDATE SIMULATION PERIOD
    # ========================================================

    expected_set = set(EXPECTED_TIMESTAMPS)
    actual_set = set(timestamps)

    missing_timestamps = sorted(
        expected_set - actual_set
    )

    unexpected_timestamps = sorted(
        actual_set - expected_set
    )

    # Check for missing or unexpected timestamps.
    if missing_timestamps or unexpected_timestamps:

        raise ValueError(
            f"{file_path.name}: Incorrect time coverage.\n"
            f"Missing timestamps: "
            f"{len(missing_timestamps)}\n"
            f"Unexpected timestamps: "
            f"{len(unexpected_timestamps)}\n"
            f"First missing timestamps: "
            f"{missing_timestamps[:5]}\n"
            f"First unexpected timestamps: "
            f"{unexpected_timestamps[:5]}"
        )

    # Check total number of samples.
    if len(timestamps) != EXPECTED_ROWS:

        raise ValueError(
            f"{file_path.name}: "
            f"Expected {EXPECTED_ROWS} data rows, "
            f"found {len(timestamps)}."
        )

    # Check chronological order and one-minute spacing.
    if timestamps != EXPECTED_TIMESTAMPS:

        raise ValueError(
            f"{file_path.name}: "
            "Timestamps are not in the correct chronological order "
            "or do not have one-minute spacing."
        )


    # ========================================================
    # 6. PRINT VALIDATION RESULTS
    # ========================================================

    units = "kW" if data_type == "power" else "gpm"

    repeated_values = sum(
        values[i] == values[i - 1]
        for i in range(1, len(values))
    )

    print(f"\nValidated: {file_path.name}")
    print(f"  Data rows: {len(values)}")
    print(f"  Start time: {timestamps[0]}")
    print(f"  End time: {timestamps[-1]}")
    print(f"  Duplicate timestamps: 0")
    print(f"  Missing timestamps: 0")
    print(f"  Invalid values: 0")
    print(f"  Minimum: {min(values):.6f} {units}")
    print(f"  Maximum: {max(values):.6f} {units}")

    print(
        f"  Consecutive repeated values: "
        f"{repeated_values} (preserved)"
    )

    return timestamps, values


# ============================================================
# 7. CHECK FOR IDENTICAL DATASETS BETWEEN HOUSES
# ============================================================

def check_duplicate_profiles(profiles, profile_type):

    for house_a, house_b in combinations(profiles, 2):

        timestamps_a, values_a = profiles[house_a]
        timestamps_b, values_b = profiles[house_b]

        if (
            timestamps_a == timestamps_b
            and values_a == values_b
        ):

            raise ValueError(
                f"Identical {profile_type} datasets detected "
                f"for House {house_a} and House {house_b}. "
                "Verify that the correct datasets were provided."
            )

    print(
        f"\n{profile_type.capitalize()} profile comparison:"
    )

    print("  No identical full-day datasets detected.")


# ============================================================
# 8. ELECTRICAL POWER UNIT CONVERSION
# ============================================================

def convert_power_to_va(power_kw):

    # Real power (kW) converted to real power (W).
    power_w = power_kw * 1000.0

    # Real power (W) converted to apparent power (VA).
    power_va = power_w / POWER_FACTOR

    if not math.isfinite(power_va):
        raise ValueError("Power conversion produced an invalid value.")

    return power_va


# ============================================================
# 9. WRITE GRIDLAB-D PLAYER FILES
# ============================================================

def write_player_file(
    output_path,
    timestamps,
    values
):

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(
            csv_file,
            lineterminator="\n"
        )

        for timestamp, value in zip(timestamps, values):

            # Explicit timezone prevents unintended UTC conversion.
            formatted_time = (
                timestamp.strftime("%Y-%m-%d %H:%M:%S")
                + f" {TIMEZONE}"
            )

            # GridLAB-D player format:
            # timestamp,value
            # No column headers.

            writer.writerow([
                formatted_time,
                format(value, ".17g")
            ])

    print(
        f"Generated: "
        f"{output_path.relative_to(PROJECT_ROOT)}"
    )


# ============================================================
# 10. CALCULATE DAILY ENERGY AND WATER CONSUMPTION
# ============================================================

def calculate_daily_energy(power_kw):

    # Each data point represents a one-minute interval.
    # Energy is calculated using a rectangular summation.

    interval_hours = (
        SAMPLE_INTERVAL.total_seconds() / 3600.0
    )

    return math.fsum(power_kw) * interval_hours


def calculate_daily_water_volume(water_gpm):

    # Convert flow rate in gpm to total gallons
    # over the simulated day.

    interval_minutes = (
        SAMPLE_INTERVAL.total_seconds() / 60.0
    )

    return math.fsum(water_gpm) * interval_minutes


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 60)
    print("GRIDLAB-D PLAYER FILE PREPARATION")
    print("=" * 60)

    print(f"Project directory: {PROJECT_ROOT}")
    print(f"Simulation start: {START_TIME} {TIMEZONE}")
    print(f"Simulation stop:  {STOP_TIME} {TIMEZONE}")
    print(f"Expected samples: {EXPECTED_ROWS}")
    print(f"Power factor: {POWER_FACTOR}")

    if not 0 < POWER_FACTOR <= 1:
        raise ValueError("Invalid power factor.")

    power_profiles = {}
    water_profiles = {}
    converted_power = {}


    # --------------------------------------------------------
    # Validate all six raw datasets before writing any files.
    # --------------------------------------------------------

    for house_number, profile_number in HOUSE_PROFILES.items():

        power_input = (
            RAW_DIR / f"house_profile_{profile_number}.csv"
        )

        water_input = (
            RAW_DIR / f"water_draw_{profile_number}.csv"
        )

        print(f"\n--- HOUSE {house_number} ---")

        power_profiles[house_number] = read_and_validate_csv(
            power_input,
            "power"
        )

        water_profiles[house_number] = read_and_validate_csv(
            water_input,
            "water"
        )


    # --------------------------------------------------------
    # Check for accidentally duplicated datasets.
    # --------------------------------------------------------

    check_duplicate_profiles(
        power_profiles,
        "household power"
    )

    check_duplicate_profiles(
        water_profiles,
        "water demand"
    )


    # --------------------------------------------------------
    # Convert all electrical demand profiles from kW to VA.
    # --------------------------------------------------------

    for house_number in HOUSE_PROFILES:

        power_timestamps, power_kw = (
            power_profiles[house_number]
        )

        converted_power[house_number] = [
            convert_power_to_va(value)
            for value in power_kw
        ]


    # --------------------------------------------------------
    # Create the player directory if it does not exist.
    # --------------------------------------------------------

    PLAYER_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)
    print("GENERATING PLAYER FILES")
    print("=" * 60)


    # --------------------------------------------------------
    # Generate the six GridLAB-D player CSV files.
    # --------------------------------------------------------

    for house_number in HOUSE_PROFILES:

        power_timestamps, power_kw = (
            power_profiles[house_number]
        )

        water_timestamps, water_gpm = (
            water_profiles[house_number]
        )

        power_output = (
            PLAYER_DIR / f"house{house_number}_power.csv"
        )

        water_output = (
            PLAYER_DIR / f"house{house_number}_water.csv"
        )

        # Write electrical demand in VA.
        write_player_file(
            power_output,
            power_timestamps,
            converted_power[house_number]
        )

        # Write water demand in gpm without unit conversion.
        write_player_file(
            water_output,
            water_timestamps,
            water_gpm
        )


    # --------------------------------------------------------
    # Print daily demand summary.
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("DAILY INPUT DATA SUMMARY")
    print("=" * 60)

    for house_number in HOUSE_PROFILES:

        _, power_kw = power_profiles[house_number]
        _, water_gpm = water_profiles[house_number]

        daily_energy = calculate_daily_energy(power_kw)

        daily_water = calculate_daily_water_volume(
            water_gpm
        )

        print(f"\nHouse {house_number}:")
        print(f"  Peak household demand: "
              f"{max(power_kw):.6f} kW")

        print(f"  Peak nominal apparent demand: "
              f"{max(converted_power[house_number]):.6f} VA")

        print(f"  Daily household energy: "
              f"{daily_energy:.6f} kWh")

        print(f"  Peak water demand: "
              f"{max(water_gpm):.6f} gpm")

        print(f"  Daily water consumption: "
              f"{daily_water:.6f} gallons")


    # --------------------------------------------------------
    # Completion message
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PLAYER FILE PREPARATION COMPLETE")
    print("All six datasets passed validation.")
    print("All six GridLAB-D player files were generated.")
    print("=" * 60)


# ============================================================
# 12. RUN SCRIPT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except (ValueError, OSError, csv.Error) as error:

        print("\n" + "=" * 60)
        print("DATA PREPARATION FAILED")
        print(error)
        print("=" * 60)

        raise SystemExit(1)


# ============================================================
# END OF PREPARE_PLAYERS.PY
# ============================================================