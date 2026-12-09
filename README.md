# GridLAB-D Residential Load Modeling

**EE 5/430 – Analytical Methods for Power Systems**  
Portland State University | Jacob Ghitea

This project models three residential services with household ZIP loads and electric water heaters over a 24-hour period. It compares four ZIP configurations and evaluates distribution transformer sizing.

## 1\. Setup

Install GridLAB-D (version 5.3.0 used in this project), Python 3 (3.13 used), and Git. Ensure `gridlabd` and `python` are available from the terminal.

```sh
git clone https://github.com/jacobghi/GridlabD-Project.git
cd GridlabD-Project
python -m pip install numpy pandas matplotlib
gridlabd --version
```

Run all commands below from the repository root.

## 2\. Project Files

|File or directory|Purpose|
|-|-|
|`main.glm`|Simulation clock, modules, solver and model includes|
|`constants.glm`|ZIP fractions, transformer rating, output directory and shared parameters|
|`house1.glm`–`house3.glm`|Residential loads, meters and water heaters|
|`primary\_topology.glm`|Primary feeder topology|
|`line\_configs.glm`|Line configurations|
|`substation\_transformer.glm`|Upstream transformer|
|`shared\_transformer.glm`|Shared residential transformer|
|`recorders.glm`|Recorded measurements|
|`Inputs/Raw/`|Original demand datasets|
|`Inputs/players/`|GridLAB-D player files|
|`Outputs/`|Simulation results, tables and figures|
|`scripts/`|Input preparation and results analysis|

## 3\. Prepare Input Data

```sh
python scripts/prepare\_players.py
```

This script validates the six input datasets, converts household power from kW to W and then VA using a 0.95 lagging power factor, and formats timestamps for GridLAB-D. Water demand remains in gallons per minute. The simulation covers September 1, 2025, with 1,440 one-minute samples.

Run this step once unless the input profiles or relevant input parameters change.

## 4\. Configure and Run a Simulation

Edit the following six definitions in `constants.glm`. For example, the baseline constant-power case uses:

```cpp
#define ZIP\_Z=0.0
#define ZIP\_I=0.0
#define ZIP\_P=1.0
#define CASE\_NAME=constant\_power
#define OUTPUT\_DIR=Outputs/constant\_power/400kVA
#define TRANSFORMER\_KVA=400
```

Use the following ZIP settings:

|CASE\_NAME|ZIP\_Z|ZIP\_I|ZIP\_P|
|-|-:|-:|-:|
|`constant\_power`|0.0|0.0|1.0|
|`constant\_current`|0.0|1.0|0.0|
|`constant\_impedance`|1.0|0.0|0.0|
|`mixed\_zip`|0.4|0.3|0.3|

The ZIP fractions must sum to 1. Keep `CASE\_NAME`, `OUTPUT\_DIR`, and `TRANSFORMER\_KVA` consistent. The output directory follows `Outputs/<case>/<rating>kVA/`.

Create the output directories before running GridLAB-D. In Windows PowerShell:

```powershell
$cases = @("constant\_power", "constant\_current", "constant\_impedance", "mixed\_zip")
foreach ($case in $cases) {
    foreach ($rating in @(400, 10, 15)) {
        New-Item -ItemType Directory -Force -Path "Outputs/$case/${rating}kVA" | Out-Null
    }
}
```

On Linux/macOS (bash):

```bash
for case in constant\_power constant\_current constant\_impedance mixed\_zip; do
    for rating in 400 10 15; do
        mkdir -p "Outputs/$case/${rating}kVA"
    done
done
```

Run the simulation and process its results:

```sh
gridlabd main.glm
python scripts/generate\_plots.py
```

Only run postprocessing after a successful simulation. Do not change `constants.glm` between these two commands. Results are saved in the configured output directory. Back up existing results if you want to preserve earlier runs of the same case.

## 5\. Compare ZIP Loads 

1. Set the transformer rating to 400 kVA.
2. Run all four ZIP cases using the procedure in Section 4, updating the ZIP fractions, case name and output directory for each run.
3. After all four cases have been simulated and processed, run:

```sh
python scripts/analyze\_results.py
```

Comparison results are saved in `Outputs/Task2\_Comparison/`, including `zip\_comparison.csv` and plots of daily demand, source-to-service power and service voltage.

## 6\. Compare Transformer Ratings 

Complete Task 2 first, since the sizing script uses the 400 kVA baseline results.

1. Set `TRANSFORMER\_KVA=10` in `constants.glm` and run all four ZIP cases.
2. Repeat with `TRANSFORMER\_KVA=15`.
3. For every run, update `OUTPUT\_DIR` to match the ZIP case and transformer rating. For example:

```cpp
#define ZIP\_Z=0.0
#define ZIP\_I=0.0
#define ZIP\_P=1.0
#define CASE\_NAME=constant\_power
#define OUTPUT\_DIR=Outputs/constant\_power/15kVA
#define TRANSFORMER\_KVA=15
```

4. Run `gridlabd main.glm` and `python scripts/generate\_plots.py` for each of the eight cases. Keep the other model parameters and demand profiles unchanged.
5. Once all eight cases are complete, run:

```sh
python scripts/transformer\_sizing.py --ratings 10 15
```

Use `--show` to display the comparison figures interactively. To evaluate additional ratings, simulate and process all four ZIP cases for each rating, then include those ratings in the command.

The script checks that transformer-input apparent power does not exceed 100% of nameplate capacity and that all nine monitored service voltages remain within 0.95–1.05 p.u. A candidate must pass all four ZIP cases. Missing or non-convergent runs do not establish a passing result.

Results are saved in `Outputs/Task3\_Transformer\_Sizing/`:

|Output|Description|
|-|-|
|`initial\_sizing\_estimate.csv`|Baseline demand and estimated loading|
|`candidate\_comparison.csv`|Individual ZIP case results|
|`candidate\_summary.csv`|Overall results for each rating|
|`limiting\_conditions.csv`|First operating limit violations|
|`sizing\_recommendation.txt`|Recommended transformer|
|`Plots/`|Loading and service voltage comparisons|

## 7\. Expected Results

|Transformer|Peak loading|Minimum service voltage|Result|
|-|-:|-:|-|
|400 kVA (baseline)|2.768%|0.999508 p.u.|Pass|
|10 kVA|109.553%|0.982567 p.u.|Fail|
|15 kVA|73.322%|0.988792 p.u.|Pass|

The 15 kVA transformer is the smallest verified passing candidate among the evaluated ratings. This recommendation applies to the supplied 24-hour profiles and modeled network conditions.

## 8\. Custom Transformer Ratings and Network Configurations

The sizing workflow is not limited to the 10 kVA and 15 kVA transformers. Any set of supported transformer ratings can be evaluated using the same procedure.

### Custom transformer ratings

1. Select the candidate ratings (for example, 10, 15, 25 and 50 kVA).
2. Create the corresponding output directories for all four ZIP cases.
3. Update `TRANSFORMER\_KVA`, `CASE\_NAME`, `OUTPUT\_DIR` and the ZIP fractions in `constants.glm` for each run.
4. Run GridLAB-D and `generate\_plots.py` for every rating and ZIP combination.
5. Compare the completed cases using:

```sh
python scripts/transformer\_sizing.py --ratings 10 15 25 50
```

The script identifies the smallest verified passing rating among the supplied candidates. Include the next smaller available rating to establish the limiting condition.

### Modify transformer and feeder parameters

|File|Parameters or configuration to modify|
|-|-|
|`constants.glm`|Transformer rating and any shared parameter definitions|
|`shared\_transformer.glm`|Residential transformer connection type, phases, primary and secondary voltages, per-unit resistance and reactance, and connected nodes|
|`substation\_transformer.glm`|Upstream transformer rating, voltage ratio, connection type and impedance|
|`primary\_topology.glm`|Feeder nodes, line connections, phases and network topology|
|`line\_configs.glm`|Conductor and line impedance configurations|
|`house1.glm`–`house3.glm`|Residential service connections, loads and water heater parameters|
|`recorders.glm`|Measurement locations and recorded properties|

The original shared transformer is single-phase center-tapped, connected to Phase C, with a 2,400 V primary, a 120/240 V secondary, and a per-unit impedance of `0.01 + j0.06`. These parameters can be changed in the transformer configuration or in the corresponding definitions in `constants.glm` where applicable. Use impedance values on the appropriate transformer rating and voltage bases.

When changing transformer connections or topology, ensure that node phases, nominal voltages, transformer configuration, and service connections remain compatible. The existing analysis scripts assume three split-phase residential services with 120 V line-to-neutral and 240 V line-to-line voltage bases. Changes to these assumptions may require corresponding updates to the recorders and Python analysis scripts.

Keep topology and other model parameters consistent across candidate runs unless intentionally comparing different designs. Back up the original outputs and rerun the 400 kVA baseline and Task 2 analysis after changing the network or input profiles. Then rerun the candidate simulations and sizing comparison. Do not mix results from different network configurations in the same comparison.

## 9\. Troubleshooting

* **Command not found:** Check the GridLAB-D and Python PATH settings.
* **Missing output files:** Confirm the output directory exists and the simulation completed successfully.
* **Metadata mismatch:** Check the ZIP fractions, case name, transformer rating and output directory, then rerun the affected case and postprocessing.
* **Missing baseline results:** Complete all four 400 kVA cases and run `analyze\_results.py` before transformer sizing.
* **Non-convergence:** Investigate the solver error before processing results. Do not use stale output files from a previous run. For a confirmed non-convergent candidate, record `non\_convergent` in `run\_status.txt` in its output directory; remove or update this marker after a successful rerun.

## Acknowledgements

The project is based on the supplied [IEEE four-node feeder starter model](https://github.com/MidrarAdham/IEEE_4_Node_Feeder_Exercise) and course-provided demand datasets.



