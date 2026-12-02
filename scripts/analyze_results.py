"""Compare four GridLAB-D ZIP cases at a common transformer rating."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parent.parent
CASES = {'constant_power': (0,0,1), 'constant_current': (0,1,0),
         'constant_impedance': (1,0,0), 'mixed_zip': (.4,.3,.3)}
LABELS = ['Constant power', 'Constant current', 'Constant impedance', 'Mixed ZIP']
EXPECTED = pd.date_range('2025-09-01', periods=1440, freq='min')
DT = 1/60  # hours per sample; left endpoint convention


def read_csv(path, columns, timed=False):
    if not path.is_file():
        raise ValueError(f'Missing {path}. Run GridLAB-D and generate_plots.py for this case.')
    df = pd.read_csv(path)
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(df[col]).all():
            raise ValueError(f'{path}: invalid values in {col}')
    if timed:
        df.index = pd.DatetimeIndex(pd.to_datetime(df['timestamp'], errors='raise'))
        if not df.index.equals(EXPECTED):
            raise ValueError(f'{path}: expected 1440 aligned local minute timestamps')
    return df


def energy(w):
    return float(np.sum(w) * DT / 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rating', type=float, default=400)
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    if not np.isfinite(args.rating) or args.rating <= 0:
        parser.error('Rating must be positive and finite')
    rating = f'{args.rating:g}kVA'
    out = ROOT / 'Outputs' / 'Task2_Comparison'
    if args.rating != 400:
        out = out / rating
    plots = out / 'Plots'
    results, houses, checks, zipchecks, curves = [], [], [], [], []
    reference = {}
    for case, (z,i,p) in CASES.items():
        folder = ROOT / 'Outputs' / case / rating
        meta = read_csv(folder/'transformer_summary.csv', ['ZIP_Z','ZIP_I','ZIP_P','transformer_rating_kva'])
        if len(meta) != 1 or meta.iloc[0]['case'] != case or not np.allclose(meta.iloc[0][['ZIP_Z','ZIP_I','ZIP_P','transformer_rating_kva']].astype(float), [z,i,p,args.rating]):
            raise ValueError(f'{folder}: summary metadata does not match case/rating')
        t = read_csv(folder/'transformer_processed.csv', ['input_real_power_w','input_reactive_power_var','output_real_power_w'], True)
        c = read_csv(folder/'combined_service_processed.csv', ['combined_service_real_power_w','combined_service_reactive_power_var','combined_service_apparent_power_kva','transformer_service_difference_w'], True)
        ps, qs, hs, ws, voltages, errors, peaks = [], [], [], [], [], [], []
        for n in range(1,4):
            h = read_csv(folder/f'house{n}_processed.csv', ['nominal_household_power_w','actual_household_power_w','waterheater_power_w','service_real_power_w','service_reactive_power_var','voltage_1_pu','voltage_2_pu','voltage_12_pu','water_demand_gpm','tank_temperature_f'], True)
            for col in ['nominal_household_power_w','water_demand_gpm']:
                key = (n,col)
                if key not in reference:
                    reference[key] = h[col].to_numpy().copy()
                elif not np.allclose(reference[key], h[col], rtol=0, atol=1e-8):
                    raise ValueError(f'{case}: House {n} input {col} differs across cases')
            nominal = h.nominal_household_power_w
            actual = h.actual_household_power_w
            v = h.voltage_12_pu
            expected = nominal * (z*v**2 + i*v + p)
            error = actual - expected
            hv = h[['voltage_1_pu','voltage_2_pu','voltage_12_pu']]
            peak = h.service_real_power_w.max()/1000
            peaks.append(peak)
            houses.append(dict(case=case, house=n, peak_service_kw=peak, peak_service_time=h.service_real_power_w.idxmax(), peak_service_kva=np.hypot(h.service_real_power_w,h.service_reactive_power_var).max()/1000, minimum_voltage_pu=hv.min().min(), maximum_voltage_pu=hv.max().max(), nominal_household_kwh=energy(nominal), actual_household_kwh=energy(actual), waterheater_kwh=energy(h.waterheater_power_w), service_kwh=energy(h.service_real_power_w)))
            zipchecks.append(dict(case=case, house=n, expected_household_kwh=energy(expected), actual_household_kwh=energy(actual), energy_error_kwh=energy(error), mean_absolute_error_w=error.abs().mean(), rmse_w=np.sqrt(np.mean(error**2)), maximum_absolute_error_w=error.abs().max()))
            ps.append(h.service_real_power_w); qs.append(h.service_reactive_power_var)
            hs.append(actual); ws.append(h.waterheater_power_w); voltages.append(hv); errors.append(error)
        service = sum(ps); reactive = sum(qs); household = sum(hs); water = sum(ws)
        apparent = np.hypot(service, reactive)/1000
        transformer = np.hypot(t.input_real_power_w,t.input_reactive_power_var)/1000
        diff = t.input_real_power_w-service
        txloss = t.input_real_power_w-t.output_real_power_w
        lineloss = t.output_real_power_w-service
        voltage = pd.concat(voltages,axis=1)
        minimum = voltage.min(axis=1); maximum = voltage.max(axis=1)
        loading = transformer/args.rating*100
        violation = (loading>100)|(minimum<.95)|(maximum>1.05)
        results.append(dict(case=case, ZIP_Z=z, ZIP_I=i, ZIP_P=p, transformer_rating_kva=args.rating, peak_house1_kw=peaks[0], peak_house2_kw=peaks[1], peak_house3_kw=peaks[2], peak_coincident_service_kw=service.max()/1000, peak_coincident_service_kva=apparent.max(), peak_transformer_input_kva=transformer.max(), peak_transformer_time=transformer.idxmax(), peak_transformer_loading_percent=loading.max(), minimum_service_voltage_pu=minimum.min(), maximum_service_voltage_pu=maximum.max(), household_energy_kwh=energy(household), waterheater_energy_kwh=energy(water), service_energy_kwh=energy(service), transformer_input_energy_kwh=energy(t.input_real_power_w), transformer_to_service_energy_difference_kwh=energy(diff), overload_duration_minutes=int((loading>100).sum()), voltage_violation_minutes=int(((minimum<.95)|(maximum>1.05)).sum()), first_violation_time=violation[violation].index[0] if violation.any() else '', overall_pass=not violation.any()))
        checks.append(dict(case=case, max_service_real_power_residual_w=(service-c.combined_service_real_power_w).abs().max(), max_service_reactive_power_residual_var=(reactive-c.combined_service_reactive_power_var).abs().max(), max_coincident_apparent_power_residual_kva=(apparent-c.combined_service_apparent_power_kva).abs().max(), max_recorded_difference_residual_w=(diff-c.transformer_service_difference_w).abs().max(), max_household_plus_waterheater_residual_w=(service-household-water).abs().max(), transformer_input_energy_kwh=energy(t.input_real_power_w), service_energy_kwh=energy(service), transformer_loss_energy_kwh=energy(txloss), service_line_loss_energy_kwh=energy(lineloss), total_boundary_energy_difference_kwh=energy(diff), energy_balance_residual_kwh=energy(diff)-energy(txloss)-energy(lineloss), minimum_boundary_power_difference_w=diff.min(), maximum_boundary_power_difference_w=diff.max()))
        curves.append(dict(household=household/1000, transformer=transformer, voltage=minimum, error=pd.concat(errors,axis=1).abs().max(axis=1)))
    plots.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(results)
    for name, data in [('zip_comparison',results),('house_comparison',houses),('power_energy_validation',checks),('zip_model_validation',zipchecks)]: