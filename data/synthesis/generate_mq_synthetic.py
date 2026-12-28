"""Conditional MQ simulation on archived A-03 timestamps; no occupant field labels.

Run from the repository root: python data/synthesis/generate_mq_synthetic.py --no-zip
Source archives are opened read-only.
The output directory must not exist. See the generated README for interpretation.
"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import math
import shutil
import sys
import zlib

import numpy as np
import pandas as pd
from reportlab.graphics.shapes import Drawing, String, Line
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics import renderPDF
from reportlab.lib.colors import HexColor
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'data/measurements'
CHANNELS = [('N01', 0), ('N01', 1), ('N02', 0), ('N02', 1)]
SEED = 20261028
DT = 30
TZ = 'Asia/Jakarta'


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def statistics(values):
    s = pd.Series(values).dropna()
    if not len(s):
        return {'n': 0}
    return dict(n=len(s), min=float(s.min()), p05=float(s.quantile(.05)),
                median=float(s.median()), p95=float(s.quantile(.95)), max=float(s.max()))


def read_sources():
    sources = {'N01': ARCHIVE / 'N01',
               'N02': ARCHIVE / 'N02'}
    data, manifests, excluded, audits = {}, [], [], {}
    for node, folder in sources.items():
        frames = []
        crc_count = 0
        for path in sorted(folder.glob('*.CSV')):
            manifests.append({'path': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size,
                              'sha256': sha(path)})
            with path.open(encoding='utf-8-sig') as f:
                for line in f:
                    if not line.startswith('2,'):
                        continue
                    body, expected = line.rstrip('\r\n').rsplit(',', 1)
                    actual = zlib.crc32((body + ',').encode('utf-8')) & 0xffffffff
                    if actual != int(expected, 16):
                        raise ValueError(f'CRC mismatch in {path.name}')
                    crc_count += 1
            frame = pd.read_csv(path, comment='#')
            frame['source_file'] = str(path.relative_to(ROOT))
            frames.append(frame)
        d = pd.concat(frames, ignore_index=True)
        assert (d.sv == 2).all() and (d.node == node).all()
        assert len(d) == crc_count
        untimed = d[~((d.epoch > 0) & (d.t_src == 'ntp'))]
        excluded.extend(untimed[['node', 'boot', 'seq', 't_src', 'source_file']].to_dict('records'))
        d = d[(d.epoch > 0) & (d.t_src == 'ntp')].sort_values('epoch').reset_index(drop=True)
        d['epoch'] = d.epoch.astype('int64')
        assert not d.duplicated('epoch').any()
        assert not d.duplicated(['boot', 'seq']).any()
        assert (d.epoch % DT == 0).all()
        d['timestamp_wib'] = pd.to_datetime(d.epoch, unit='s', utc=True).dt.tz_convert(TZ).map(lambda t: t.isoformat())
        d['segment_id'] = ((d.epoch.diff() != DT) | (d.boot.diff() != 0)).cumsum()
        data[node] = d
        audits[node] = {'source_rows_crc_valid': crc_count, 'timed_rows': len(d),
                        'excluded_untimed_rows': len(untimed),
                        'start_wib': d.timestamp_wib.iloc[0], 'end_wib': d.timestamp_wib.iloc[-1],
                        'gaps_over_30s': int((d.epoch.diff() > DT).sum())}
    return data, manifests, excluded, audits


def robust_fit(d, node, ch):
    t, h, y = [d[c].to_numpy(float) for c in (f't{ch}', f'h{ch}', f'mq{ch}_mv')]
    good = ((d[f'q{ch}'] == 0) & (d[f'mq{ch}_q'] == 0) &
            (d.heat_s >= 48 * 3600) & (d[f'mq{ch}_mv'] > 1)).to_numpy(copy=True)
    if node == 'N02':
        good &= (d.mq0_mv > 1).to_numpy()  # exclude paired acquisition state for both fits
    good &= np.isfinite(t) & np.isfinite(h) & np.isfinite(y)
    a = np.stack([t[good], h[good]], axis=1)
    center = np.median(a, axis=0)
    scale = np.std(a, axis=0)
    scale = np.maximum(scale, .1)
    x = np.column_stack([np.ones(len(a)), (a - center) / scale])
    target = y[good]
    weights = np.ones(len(a))
    penalty = np.diag([0., len(a) * .02, len(a) * .02])
    for _ in range(15):
        coef = np.linalg.solve(x.T @ (weights[:, None] * x) + penalty, x.T @ (weights * target))
        residual = target - x @ coef
        res_scale = max(.1, 1.4826 * np.median(np.abs(residual - np.median(residual))))
        weights = np.minimum(1., 1.345 * res_scale / np.maximum(np.abs(residual), 1e-9))
    prediction = coef[0] + ((np.column_stack([t, h]) - center) / scale) @ coef[1:]
    residual_all = y - prediction
    consecutive = good[1:] & good[:-1] & (d.epoch.diff().to_numpy()[1:] == DT)
    noise_scale = max(.05, float(np.median(np.abs(np.diff(residual_all)[consecutive]))) / .953873)
    variability = float(np.quantile(target, .95) - np.quantile(target, .05))
    return {'node': node, 'channel': ch, 'fit_rows': int(good.sum()),
            'method': 'Huber IRLS affine T/RH, standardized ridge penalty n*0.02, 15 iterations',
            'reference_temperature_c': float(center[0]), 'reference_rh_pct': float(center[1]),
            'baseline_at_reference_mv': float(coef[0]),
            'beta_temperature_mv_per_c': float(coef[1] / scale[0]),
            'beta_rh_mv_per_percentage_point': float(coef[2] / scale[1]),
            'residual_robust_scale_mv': float(res_scale),
            'temporal_noise_proxy_mv': noise_scale,
            'observed_p95_minus_p05_mv': variability,
            'gas_amplitude_reference_mv_per_index': max(.2, res_scale, .2 * variability),
            'fit_temperature_range_c': [float(a[:, 0].min()), float(a[:, 0].max())],
            'fit_rh_range_pct': [float(a[:, 1].min()), float(a[:, 1].max())],
            'interpretation': 'Observational signal template; occupancy, gas calibration and causal T/RH effects unidentifiable'}


def iso_epoch(value):
    return int(pd.Timestamp(value, tz=TZ).timestamp())


def events_for_scenario(sid, grid, rng):
    events = []
    start = pd.to_datetime(grid[0], unit='s', utc=True).tz_convert(TZ).normalize()
    end = pd.to_datetime(grid[-1], unit='s', utc=True).tz_convert(TZ).normalize()
    for day in pd.date_range(start, end, freq='D'):
        date = day.strftime('%Y-%m-%d')
        if date == '2026-10-22':
            schedule = [(13.5, 16.5, [.25, .50, .85][(sid - 1) % 3], 'practical_use_confirmed_day', True)]
        elif date == '2026-10-24':
            schedule = [(9., 13.5, [.85, .25, .50][(sid - 1) % 3], 'PLC_morning_midday_confirmed', True)]
        else:
            schedule = []
            # The other days have unknown use; these are hypothetical schedules, including weekends.
            for _ in range(int(rng.integers(0, 3))):
                a = float(rng.uniform(7., 16.))
                schedule.append((a, min(20., a + float(rng.uniform(1., 4.))),
                                 float(rng.choice([.2, .5, .85]) + rng.uniform(-.08, .08)),
                                 'hypothetical_use_unknown_day', False))
            if rng.random() < .20:
                schedule.append((19., 21., .4, 'hypothetical_evening_use', False))
        for a, b, level, context, known in schedule:
            jitter = float(rng.uniform(-.35, .35))
            e0 = int((day + pd.Timedelta(hours=a + jitter)).timestamp() // DT * DT)
            e1 = int((day + pd.Timedelta(hours=b + jitter)).timestamp() // DT * DT)
            events.append({'scenario_id': f'S{sid:02d}', 'event_id': f'S{sid:02d}_E{len(events)+1:02d}',
                           'start_epoch': e0, 'end_epoch': e1,
                           'start_wib': pd.Timestamp(e0, unit='s', tz='UTC').tz_convert(TZ).isoformat(),
                           'end_wib': pd.Timestamp(e1, unit='s', tz='UTC').tz_convert(TZ).isoformat(),
                           'relative_occupancy_assumed': float(np.clip(level, .05, 1.)),
                           'ramp_seconds_assumed': int(rng.integers(10, 31) * 60),
                           'context': context, 'use_confirmed_for_broad_period': known,
                           'timing_and_occupancy_source': 'scenario_assumption'})
    occupancy = np.zeros(len(grid))
    event_id = np.full(len(grid), '', dtype=object)
    for e in events:
        ramp = e['ramp_seconds_assumed']
        shape = np.clip(np.minimum((grid - e['start_epoch']) / ramp,
                                   (e['end_epoch'] - grid) / ramp), 0., 1.)
        value = e['relative_occupancy_assumed'] * shape
        greater = value > occupancy
        occupancy[greater] = value[greater]
        event_id[greater] = e['event_id']
    # Define labels on the exact precision exported to CSV, including threshold crossings.
    occupancy = np.round(occupancy, 8)
    classes = np.where(occupancy < 1/3, 'low', np.where(occupancy < 2/3, 'medium', 'high'))
    return events, occupancy, classes, event_id


def cooling_proxy(data, grid):
    observations = []
    for node, d in data.items():
        for ch in (0, 1):
            s = d.set_index('epoch')[f't{ch}'].where(d.set_index('epoch')[f'q{ch}'] == 0)
            s = s.reindex(grid)
            # Causal medians, no future values and no interpolation across gaps.
            med = s.rolling(11, min_periods=8).median()
            past = med.shift(30)
            valid = s.notna().rolling(41, min_periods=41).sum() >= 35
            proxy = (-(med - past) / 1.5).clip(0., 1.).where(valid)
            observations.append(proxy)
    ensemble = pd.concat(observations, axis=1)
    return ensemble.mean(axis=1).fillna(0.).to_numpy(), ensemble.notna().any(axis=1).to_numpy()


def ar_noise(rng, n, rho, sigma):
    values = np.empty(n)
    values[0] = rng.normal(0., sigma)
    shocks = rng.normal(0., sigma * math.sqrt(1 - rho*rho), n)
    for j in range(1, n):
        values[j] = rho * values[j-1] + shocks[j]
    return values


def simulate_latent(grid, occupancy, proxy, rng, family):
    decay_h = float(rng.uniform(.35, 1.7))
    mixing_h = float(rng.uniform(.2, 1.5))
    if family == 'slow_clearance':
        decay_h = float(rng.uniform(.2, .4))
    local_distribution = rng.uniform(.8, 1.2, 4)
    local_distribution /= local_distribution.mean()
    decay = decay_h * rng.uniform(.85, 1.15, 4) / 3600.
    z = np.zeros((len(grid), 4))
    z[0] = rng.uniform(0., .5, 4)  # unknown initial gas state
    # Nonoccupancy pulses vary independently of occupancy labels.
    source = np.zeros(len(grid))
    for _ in range(8 if family == 'strong_nuisance' else 3):
        onset = int(rng.integers(0, len(grid)))
        length = int(rng.integers(40, 240))
        hi = min(len(grid), onset + length)
        source[onset:hi] += float(rng.uniform(.15, .7)) / 3600.
    # Random effective outdoor exchange, independent of AC cooling proxy.
    daily_exchange = np.repeat(rng.uniform(.65, 1.45, int(np.ceil(len(grid)/2880))), 2880)[:len(grid)]
    for j in range(1, len(grid)):
        previous = z[j-1]
        exchange = decay * daily_exchange[j-1]
        mixing = mixing_h * (1. + proxy[j-1]) / 3600.
        derivative = (occupancy[j-1] * local_distribution / 3600. + source[j-1]
                      - exchange * previous + mixing * (previous.mean() - previous))
        z[j] = previous + DT * derivative
    assert np.isfinite(z).all() and (z >= 0).all()
    return z, source, {'effective_decay_per_hour_assumed': decay_h,
                       'per_compartment_decay_per_hour_assumed': (decay * 3600).tolist(),
                       'mixing_per_hour_assumed': mixing_h,
                       'local_relative_load_weights_assumed': local_distribution.tolist(),
                       'initial_gas_index_assumed': z[0].tolist(),
                       'emission_index_per_unit_relative_occupancy_per_second_assumed': 1/3600,
                       'exchange_multiplier_range_assumed': [.65, 1.45]}


def synthesize_node(d, node, sid, grid, states, occupancy, classes, event_id,
                    proxy, proxy_known, calibration, rng, family):
    pos = np.searchsorted(grid, d.epoch.to_numpy())
    assert np.array_equal(grid[pos], d.epoch.to_numpy())
    result = d[['epoch', 'timestamp_wib', 'node', 'boot', 'seq', 'segment_id']].copy()
    result.insert(0, 'scenario_id', f'S{sid:02d}')
    result['occupancy_relative_assumed'] = occupancy[pos]
    result['occupancy_class_assumed'] = classes[pos]
    result['event_id_assumed'] = event_id[pos]
    result['label_source'] = 'synthetic_scenario'
    result['validation_status'] = 'simulation_only'
    result['environment_source'] = 'measured_replay'
    result['cooling_proxy'] = proxy[pos]
    result['cooling_proxy_available'] = proxy_known[pos].astype(int)
    result['source_heat_s'] = d.heat_s
    parameters = {}
    zero_fault_n02 = (d.mq0_mv <= 1).to_numpy() if node == 'N02' else np.zeros(len(d), dtype=bool)
    joint_shift = 0.
    if node == 'N02':
        normal = (d.mq0_mv > 1) & (d.mq1_q == 0)
        joint_shift = float(d.loc[d.mq0_mv <= 1, 'mq1_mv'].median() - d.loc[normal, 'mq1_mv'].median())
    for ch in (0, 1):
        c = calibration[f'{node}:mq{ch}']
        col = CHANNELS.index((node, ch))
        t, h = d[f't{ch}'].to_numpy(float), d[f'h{ch}'].to_numpy(float)
        valid = ((d[f'q{ch}'] == 0).to_numpy() & np.isfinite(t) & np.isfinite(h))
        environment_scale = float(rng.uniform(.75, 1.15))
        amplitude = c['gas_amplitude_reference_mv_per_index'] * float(rng.uniform(.4, 1.4))
        if family == 'weak_gas_response':
            amplitude *= .25
        tau = float(rng.uniform(60., 600.))
        baseline_offset = float(rng.normal(0., c['residual_robust_scale_mv'] * .3))
        gas_target = amplitude * (states[:, col] - .5)
        gas_response = np.empty(len(grid))
        gas_response[0] = gas_target[0]
        gain = 1. - math.exp(-DT/tau)
        for j in range(1, len(grid)):
            gas_response[j] = gas_response[j-1] + gain * (gas_target[j-1] - gas_response[j-1])
        drift = ar_noise(rng, len(grid), math.exp(-DT/(6*3600)), c['residual_robust_scale_mv'] * .3)
        noise = ar_noise(rng, len(grid), math.exp(-DT/90), c['temporal_noise_proxy_mv'])
        env = environment_scale * (c['beta_temperature_mv_per_c'] * (t - c['reference_temperature_c'])
                                   + c['beta_rh_mv_per_percentage_point'] * (h - c['reference_rh_pct']))
        # Environmental terms use measured current T/RH, since regression used observed sensor output.
        normal_unbounded = c['baseline_at_reference_mv'] + baseline_offset + env + gas_response[pos] + drift[pos] + noise[pos]
        normal = np.maximum(1.01, normal_unbounded)
        normal[~valid] = np.nan
        observed = normal.copy()
        source_q_bad = (d[f'mq{ch}_q'] != 0).to_numpy()
        source_mq = d[f'mq{ch}_mv'].to_numpy(float)
        nearzero = (source_mq <= 1) & np.isfinite(source_mq)
        replay_fault = source_q_bad | nearzero
        # Preserve the timing of observed acquisition anomalies, not an assumed cause.
        observed[nearzero & valid] = source_mq[nearzero & valid]
        observed[source_q_bad] = np.nan
        if node == 'N02' and ch == 1:
            replay_fault |= zero_fault_n02
            observed[zero_fault_n02 & valid] += joint_shift
        outside = ((t < c['fit_temperature_range_c'][0]) | (t > c['fit_temperature_range_c'][1]) |
                   (h < c['fit_rh_range_pct'][0]) | (h > c['fit_rh_range_pct'][1])) & valid
        result[f'temperature{ch}_c'] = t
        result[f'rh{ch}_pct'] = h
        result[f'source_sht{ch}_q'] = d[f'q{ch}']
        result[f'mq{ch}_synthetic_normal_mv'] = normal
        result[f'mq{ch}_synthetic_observed_mv'] = observed
        result[f'mq{ch}_fault_replay'] = replay_fault.astype(int)
        result[f'mq{ch}_normal_input_valid'] = valid.astype(int)
        result[f'mq{ch}_observed_input_valid'] = (valid & ~replay_fault & np.isfinite(observed)).astype(int)
        result[f'mq{ch}_environment_outside_fit_range'] = outside.astype(int)
        result[f'mq{ch}_lower_bound_applied'] = (valid & (normal_unbounded < 1.01)).astype(int)
        parameters[f'{node}:mq{ch}'] = {'gas_sensitivity_mv_per_index_assumed': amplitude,
                                      'gas_response_tau_seconds_assumed': tau,
                                      'environment_coefficient_multiplier_assumed': environment_scale,
                                      'baseline_offset_mv_assumed': baseline_offset,
                                      'drift_stationary_sd_mv_assumed': c['residual_robust_scale_mv'] * .3,
                                      'noise_stationary_sd_mv_observational_proxy': c['temporal_noise_proxy_mv'],
                                      'noise_correlation_seconds_assumed': 90,
                                      'drift_correlation_seconds_assumed': 21600,
                                      'paired_fault_shift_mv_empirical': joint_shift if node == 'N02' and ch == 1 else 0.}
    return result, parameters


def render_chart(path, panels, title, subtitle, min_time, max_time, daily=False):
    width, height = 1100, 100 + len(panels) * 172
    drawing = Drawing(width, height)
    drawing.add(String(70, height-28, title, fontName='Helvetica-Bold', fontSize=16))
    drawing.add(String(70, height-47, subtitle, fontSize=10))
    start = pd.Timestamp(min_time, tz=TZ)
    finish = pd.Timestamp(max_time, tz=TZ)
    scale = 86400 if daily else 3600
    for i, (label, series) in enumerate(panels):
        p = LinePlot()
        p.x, p.y, p.width, p.height = 70, height - 212 - i*172, 970, 120
        datasets, colors = [], []
        for s, color in series:
            s = s.loc[start:finish]
            s = s.resample('5min').median()
            for _, g in s.dropna().groupby((s.dropna().index.to_series().diff().dt.total_seconds() > 450).cumsum()):
                if len(g):
                    datasets.append([((t-start).total_seconds()/scale, float(v)) for t, v in g.items()])
                    colors.append(color)
        assert datasets
        p.data = datasets
        p.joinedLines = 1
        p.xValueAxis.valueMin = 0
        p.xValueAxis.valueMax = (finish-start).total_seconds()/scale
        p.xValueAxis.valueSteps = list(np.arange(0, p.xValueAxis.valueMax + .01, 1. if daily else 2.))
        p.xValueAxis.labelTextFormat = ((lambda x: (start+pd.Timedelta(days=x)).strftime('%d %b')) if daily
                                       else (lambda x: (start+pd.Timedelta(hours=x)).strftime('%H:%M')))
        p.xValueAxis.labels.fontSize = p.yValueAxis.labels.fontSize = 8
        values = [v for points in datasets for _, v in points]
        span = max(values)-min(values) or 1.
        p.yValueAxis.valueMin = min(values)-.08*span
        p.yValueAxis.valueMax = max(values)+.08*span
        p.yValueAxis.visibleGrid = True
        p.yValueAxis.gridStrokeColor = HexColor('#e3e5e8')
        for j, color in enumerate(colors):
            p.lines[j].strokeColor = HexColor(color)
            p.lines[j].strokeWidth = 1.
        drawing.add(p)
        drawing.add(String(70, p.y+136, label, fontName='Helvetica-Bold', fontSize=10))
    drawing.add(String(70, 18, 'Waktu WIB. Grafik median 5 menit; CSV mempertahankan timestamp asli. Label okupansi adalah asumsi simulasi.', fontSize=9))
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(renderPDF.drawToString(drawing))
    pdf[0].render(scale=1.3).to_pil().save(path)


def write_docs(out, config, audits, metrics, calibration):
    rows = '\n'.join(f"| {n} | {a['timed_rows']:,} | {a['start_wib']} | {a['end_wib']} | {a['excluded_untimed_rows']} |" for n, a in audits.items())
    text = f'''# Dataset MQ sintetis A-03 v1

Dibuat 28 Oktober 2026. Status **simulation_only**. Dataset berisi 12 skenario MQ bersyarat pada suhu dan kelembapan rekaman asli. Unit MQ adalah **mV**, suhu °C, RH persen. Model belum dilatih dalam paket ini.

## Waktu pengujian

| Controller | Baris bertimestamp per skenario | Mulai WIB | Selesai WIB | Baris tanpa waktu yang dikecualikan |
|---|---:|---|---|---:|
{rows}

Setiap CSV sintetis mempunyai epoch, boot, seq dan jumlah baris yang sama dengan rekaman NTP controller tersebut. Celah rekaman tetap ada. Timestamp tidak dipindah ke tanggal pembuatan. Baris tanpa epoch tidak diberi waktu rekaan; identitasnya ada di `reference/excluded_untimed_rows.csv`. N02 memakai kampanye hasil pemulihan 19–26 Oktober, bukan 402 baris lama 13–14 Oktober. Isi sumber diverifikasi CRC32 dan SHA-256 sebelum dan sesudah proses.

## Berkas yang digunakan

- `reference/N01_observed.csv` dan `N02_observed.csv`: nilai asli yang dipakai sebagai acuan, beserta asal file dan kualitasnya.
- `scenarios/S01/` sampai `S12/`: CSV N01 dan N02 dengan suhu/RH asli, MQ sintetis, label skenario, dan penanda kualitas.
- `scenario_catalog.csv`, `scenario_events.csv`: keluarga skenario dan jadwal penggunaan hipotetis.
- `parameters/Sxx.json`: seluruh parameter tiap skenario dan seed.
- `latent/Sxx_latent.csv`: okupansi relatif dan indeks gas internal pada gabungan waktu yang benar-benar direkam. Variabel ini untuk audit simulator, **bukan fitur inferensi**.
- `calibration_observational.json`: koefisien deskriptif T/RH dari rekaman, bukan kalibrasi penghuni atau gas.
- `summary_metrics.csv`, `validation_report.json`, `qa/`: pemeriksaan data dan grafik.
- `schema.json`: arti kolom, satuan, dan peran data.

## Label okupansi

`occupancy_relative_assumed` adalah masukan skenario 0–1 dengan kapasitas acuan yang belum ditentukan. Batas kelas: low <1/3, medium 1/3 sampai <2/3, high >=2/3. Low mencakup nol. Besaran ini belum dapat dikonversi ke jumlah orang aktual. Semua label bersumber `synthetic_scenario`.

Penggunaan lab dan AC pada 22 Oktober serta 24 Oktober pagi–siang dikonfirmasi pengguna. Waktu tepat masuk/keluar, jumlah orang, unit AC dan setpoint belum ada. Jendela 22 Oktober sekitar 13:30–16:30 dan 24 Oktober sekitar 09:00–13:30 adalah asumsi pemodelan berdasarkan konteks dan pemeriksaan pendinginan. Tiap skenario menggeser jendela +/-21 menit dan menguji kelas rendah/sedang/tinggi pada kedua kejadian. Hari lain memakai hipotesis jadwal, bukan label bahwa ruangan benar-benar kosong/terisi. Event yang tumpang tindih digabung dengan maksimum okupansi relatif.

## Model yang dijalankan

Empat kompartemen virtual diberi ID kanal N01:0, N01:1, N02:0, N02:1. Pemetaan ke S1–S4 belum dikonfirmasi. Pertukaran semua-ke-semua yang simetris dipakai untuk menghindari asumsi urutan posisi fisik.

```
dz_i/dt = o(t)*w_i/3600 + u(t) - lambda_i(t)*z_i
          + k(t)*(mean(z)-z_i)
tau_i*dr_i/dt = a_i*(z_i-0.5)-r_i
MQ_i = b_i + delta_b_i + s_i*[beta_T_i*(T-Tref)+beta_H_i*(RH-Href)]
       + r_i + drift_i + noise_i
```

z adalah indeks gas laten, tanpa satuan ppm. o adalah okupansi relatif. Offset z=0.5 hanya titik acuan skenario; baseline hasil fit sudah mengandung campuran keadaan hunian asli yang tidak diketahui. Neraca gas diintegrasikan Euler tiap 30 detik, sedangkan respons gas sensor memakai pembaruan eksponensial. Simulasi internal berjalan melintasi celah data, lalu hanya disampling pada epoch asli. Emisi indeks, lambda, k, a dan tau adalah asumsi yang dicatat di JSON.

Suhu dan RH tiap kanal disalin persis dari pengukuran. Hubungan deskriptif T/RH ke tegangan dipasang memakai Huber IRLS dengan ridge pada nilai terstandardisasi. Fit memakai q SHT/MQ=0, MQ>1mV dan heat_s>=48jam; untuk kedua kanal N02, baris MQ0<=1mV juga dikeluarkan. Filter 48jam adalah pilihan analisis sensitivitas, bukan bukti heater stabil atau syarat universal setiap restart. Koefisien T/RH masih bercampur hunian dan faktor lain. Variasi koefisien antar skenario menguji ketidakpastian tersebut.

`cooling_proxy` adalah indeks 0–1 dari penurunan median suhu kausal selama sekitar 15 menit, dirata-rata pada kanal yang tersedia. Indeks ini bukan status/perintah AC. Ia hanya memperkuat pencampuran dalam model. Pertukaran udara luar efektif divariasikan secara independen; AC split tidak diasumsikan otomatis memasok udara segar. Bila proxy tidak tersedia, nilai internal 0 dipakai dengan `cooling_proxy_available=0`.

Sumber nonhunian, drift, noise, keadaan gas awal dan sensitivitas bervariasi independen dari kelas. Normal MQ dibatasi bawah 1.01mV; penerapan batas dicatat per baris. Tidak ada batas atas ADC yang diklaim karena rangkaian aktual belum dipastikan.

Respons gas mendapat lag skenario 60–600 detik. Kontribusi lingkungan memakai T/RH saat ini karena fit deskriptif dilakukan langsung pada output rekaman; lag lingkungan terpisah tidak dapat diidentifikasi dari data ini. Noise temporal ditaksir dari selisih residual 30detik. Kolom mq_sd tidak diperlakukan sebagai simpangan noise rerata agar tidak dihitung ganda.

## Pemakaian kanal normal dan gangguan

`mqX_synthetic_normal_mv` adalah respons tanpa gangguan akuisisi yang diinjeksi. `mqX_synthetic_observed_mv` menambahkan gangguan pada waktu yang terlihat di rekaman: nilai <=1mV, missing karena q MQ bukan nol, serta pergeseran MQ1 saat MQ0 N02 hampir nol. Pergeseran bersama dihitung dari selisih median dua keadaan, sehingga bersifat deskriptif dan masih mungkin terkonfounded. Penyebab hardware/firmware belum ditetapkan.

Mask `fault_replay` tersedia sebagai kebenaran simulator untuk audit. Mask itu belum tentu tersedia langsung saat operasi dan tidak boleh dipakai sebagai fitur oracle untuk mengklaim deteksi gangguan lapangan. `observed_input_valid` menggabungkan ketersediaan lingkungan dan gangguan yang diketahui simulator. SHT invalid atau hilang menghasilkan MQ sintetis kosong. Nilai nol MQ dipertahankan sebagai sinyal gangguan, bukan label ruangan kosong.

## Batas penggunaan untuk AI

12 skenario ini memakai ulang lintasan suhu/RH yang sama. Banyaknya baris tidak menambah pengujian lapangan independen. Jangan mengacak baris berdekatan ke train/test. Kelompokkan per skenario dan keluarga parameter, serta tahan hari/event tersendiri; preprocessing statistik lingkungan untuk evaluasi lapangan harus di-fit ulang hanya pada data train. Fit deskriptif pada paket generasi ini menggunakan seluruh periode sebagai template dan **tidak merupakan validasi temporal yang ditahan**.

Variasi okupansi bersifat kondisional pada lintasan suhu/RH yang sudah terjadi. Paket ini menguji kemungkinan sinyal MQ dan alur klasifikasi dengan kondisi lingkungan tersebut. Perubahan jumlah orang besar dengan konsekuensi panas/uap air yang berbeda memerlukan simulator termal/RH terkopel. Paket tidak mengklaim seluruh kombinasi sebagai kejadian fisik yang sudah terbukti.

Model AI yang kelak dilatih pada label ini wajib dilaporkan sebagai prototipe simulasi. Nilai akurasi dari label sintetis belum menjadi akurasi okupansi lab. Untuk soft sensor suhu, gunakan pasangan suhu asli empat titik; dataset ini belum menghasilkan suhu sintetis.

## Reproduksi

Seed dasar {SEED}. Perintah: `python generate_mq_synthetic.py --out DIREKTORI_BARU`. Dependensi: numpy, pandas, reportlab, pypdfium2. Generator menolak direktori output yang sudah ada. Parameter, versi dependensi, hash script dan hash semua input disimpan. Sumber SD atau arsip tidak ditulis oleh generator.

## Dasar metode

- Manual MQ135 Winsen: https://www.winsen-sensor.com/manual/mq135.html (sensitivitas silang dan ketergantungan lingkungan; varian aktual belum dipastikan).
- LBNL Buildings MixingVolumes: https://simulationresearch.lbl.gov/modelica/releases/latest/help/Buildings_Fluid_MixingVolumes.html (kerangka volume tercampur, bukan parameter lab).
- Fidarliyan dkk. (2022), DOI 10.15294/jte.v14i2.37141: acuan tahap klasifikasi kNN selanjutnya. Dataset ini tetap mV dan belum mengadopsi kalibrasi ppm maupun jumlah orang dari ruang jurnal.
'''
    (out / 'README.md').write_text(text, encoding='utf-8')
    dump(out/'schema.json', {
        'schema_version': 'a03.synthetic_mq.v1',
        'row_unit': 'one controller observation at an original NTP timestamp, within one assumed scenario',
        'keys': ['scenario_id', 'node', 'boot', 'seq'],
        'inference_candidate_features': ['temperature0_c', 'rh0_pct', 'temperature1_c', 'rh1_pct',
                                         'mq0_synthetic_observed_mv', 'mq1_synthetic_observed_mv'],
        'allowed_features_depend_on_retained_sensors': True,
        'supervised_targets_synthetic_only': ['occupancy_relative_assumed', 'occupancy_class_assumed'],
        'exclude_from_inference_features': ['scenario_id', 'event_id_assumed', 'epoch', 'timestamp_wib',
                                            'occupancy_relative_assumed', 'occupancy_class_assumed',
                                            'latent_gas_index', 'mq0_fault_replay', 'mq1_fault_replay',
                                            'mq0_synthetic_normal_mv', 'mq1_synthetic_normal_mv'],
        'columns': {
            'epoch': 'original Unix seconds UTC, not shifted', 'timestamp_wib': 'ISO8601 UTC+07:00',
            'segment_id': 'new segment on source boot change or non-30-second interval',
            'temperatureX_c': 'original local SHT channel X, degC', 'rhX_pct': 'original local SHT channel X, percent',
            'source_shtX_q': 'original q value; bit semantics not reinterpreted',
            'source_heat_s': 'original firmware heat_s counter; not independently measured heater stability',
            'mqX_synthetic_normal_mv': 'synthetic mV without acquisition fault injection',
            'mqX_synthetic_observed_mv': 'synthetic mV with fault timing replay',
            'mqX_fault_replay': '0/1 audit label for injected source-pattern acquisition state',
            'mqX_normal_input_valid': '0/1 valid measured T/RH and SHT q=0',
            'mqX_observed_input_valid': '0/1 oracle quality mask; unsuitable as field detector proof',
            'mqX_environment_outside_fit_range': '0/1 measured environment outside calibration fitting min/max',
            'mqX_lower_bound_applied': '0/1 unbounded normal MQ below 1.01mV',
            'occupancy_relative_assumed': '0..1 scenario control, no known physical capacity or true count',
            'occupancy_class_assumed': 'low <1/3; medium [1/3,2/3); high >=2/3',
            'event_id_assumed': 'hypothetical occupancy event, blank outside scenario events',
            'cooling_proxy': '0..1 descriptive temperature decline; not AC state',
            'cooling_proxy_available': '0/1 whether enough observed temperature history exists',
            'label_source': 'synthetic_scenario', 'validation_status': 'simulation_only',
            'environment_source': 'measured_replay'},
        'missing': 'empty CSV cell, never automatically zero',
        'channel_position_map': 'unconfirmed; N01/N02 are controllers, not sensor S1/S2 IDs'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'data/synthetic')
    parser.add_argument('--no-zip', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}')
    data, manifests, excluded, audits = read_sources()
    out.mkdir(parents=True)
    for folder in ('reference', 'scenarios', 'parameters', 'latent', 'qa'):
        (out/folder).mkdir()
    dump(out/'source_manifest_sha256.json', manifests)
    pd.DataFrame(excluded).to_csv(out/'reference/excluded_untimed_rows.csv', index=False)
    for node, d in data.items():
        columns = ['node', 'epoch', 'timestamp_wib', 'boot', 'seq', 'segment_id', 'cfg', 't_src', 'heat_s',
                   't0', 'h0', 'q0', 't1', 'h1', 'q1', 'mq0_mv', 'mq0_sd', 'mq0_q',
                   'mq1_mv', 'mq1_sd', 'mq1_q', 'mq_gain', 'source_file']
        d[columns].to_csv(out/f'reference/{node}_observed.csv', index=False)
    calibration = {f'{node}:mq{ch}': robust_fit(data[node], node, ch) for node, ch in CHANNELS}
    dump(out/'calibration_observational.json', calibration)
    print('Source CRC and timestamps verified:', json.dumps(audits), flush=True)
    print('Observational calibration:', json.dumps(calibration), flush=True)
    first = min(d.epoch.min() for d in data.values())
    last = max(d.epoch.max() for d in data.values())
    grid = np.arange(first, last+DT, DT, dtype='int64')
    export_epochs = np.unique(np.concatenate([d.epoch.to_numpy() for d in data.values()]))
    exp = np.searchsorted(grid, export_epochs)
    proxy, proxy_known = cooling_proxy(data, grid)
    config = {'dataset_id': 'a03_mq_conditional_v1', 'created_date_wib': '2026-10-28',
              'seed': SEED, 'scenarios': 12, 'time_step_internal_seconds': DT,
              'mode': 'conditional_measured_temperature_RH_replay', 'validation_status': 'simulation_only',
              'units': {'mq': 'mV', 'temperature': 'degC', 'rh': 'percent', 'latent_gas': 'arbitrary_index'},
              'relative_class_thresholds_assumed': [1/3, 2/3], 'physical_capacity': None,
              'occupancy_ground_truth_available': False, 'channel_to_S1_S4_map': None,
              'environment_calibration_uses_full_source_period': True,
              'counterfactual_thermal_consistency_claimed': False,
              'script_sha256': sha(Path(__file__)), 'numpy_version': np.__version__, 'pandas_version': pd.__version__,
              'sources': audits}
    dump(out/'config.json', config)
    all_events, catalog, metrics = [], [], []
    verification = []
    preview = {}
    for sid in range(1, 13):
        name = f'S{sid:02d}'
        family = ('reference_conditional' if sid <= 4 else 'strong_nuisance' if sid <= 8
                  else 'slow_clearance' if sid <= 10 else 'weak_gas_response')
        rng = np.random.default_rng(SEED + sid*1000)
        events, occupancy, classes, event_id = events_for_scenario(sid, grid, rng)
        states, source, p = simulate_latent(grid, occupancy, proxy, rng, family)
        p.update(scenario_id=name, family=family, seed=SEED+sid*1000)
        all_events.extend(events)
        folder = out/'scenarios'/name
        folder.mkdir()
        latent = pd.DataFrame({'scenario_id': name, 'epoch': export_epochs,
                               'occupancy_relative_assumed': occupancy[exp], 'occupancy_class_assumed': classes[exp],
                               'event_id_assumed': event_id[exp], 'nonoccupancy_source_index_per_s': source[exp]})
        for col, (node, ch) in enumerate(CHANNELS):
            latent[f'gas_index_{node}_{ch}'] = states[exp, col]
        latent.to_csv(out/f'latent/{name}_latent.csv', index=False, float_format='%.8f')
        for node, d in data.items():
            result, params = synthesize_node(d, node, sid, grid, states, occupancy, classes, event_id,
                                             proxy, proxy_known, calibration, rng, family)
            p.update(params)
            path = folder/f'{node}_synthetic.csv'
            result.to_csv(path, index=False, float_format='%.8f')
            saved = pd.read_csv(path, keep_default_na=False, na_values=[''])
            assert np.array_equal(saved.epoch, d.epoch)
            assert np.array_equal(saved.boot, d.boot) and np.array_equal(saved.seq, d.seq)
            assert np.array_equal(saved.timestamp_wib, d.timestamp_wib)
            assert saved.epoch.is_monotonic_increasing
            assert not saved.duplicated(['node', 'boot', 'seq']).any()
            assert saved.validation_status.eq('simulation_only').all()
            assert np.allclose(saved.occupancy_relative_assumed, occupancy[np.searchsorted(grid, d.epoch)], atol=1e-8)
            expected_classes = np.where(saved.occupancy_relative_assumed < 1/3, 'low',
                                        np.where(saved.occupancy_relative_assumed < 2/3, 'medium', 'high'))
            assert (saved.occupancy_class_assumed == expected_classes).all()
            for ch in (0, 1):
                assert np.allclose(saved[f'temperature{ch}_c'], d[f't{ch}'], equal_nan=True)
                assert np.allclose(saved[f'rh{ch}_pct'], d[f'h{ch}'], equal_nan=True)
                normal = saved[f'mq{ch}_synthetic_normal_mv']
                valid = saved[f'mq{ch}_normal_input_valid'] == 1
                assert np.isfinite(normal[valid]).all() and (normal[valid] >= 1.01-1e-8).all()
                assert normal[~valid].isna().all()
                clean = saved[f'mq{ch}_observed_input_valid'] == 1
                assert np.isfinite(saved.loc[clean, f'mq{ch}_synthetic_observed_mv']).all()
                nearzero = d[f'mq{ch}_mv'].le(1) & valid & d[f'mq{ch}_q'].eq(0)
                assert np.allclose(saved.loc[nearzero, f'mq{ch}_synthetic_observed_mv'], d.loc[nearzero, f'mq{ch}_mv'])
                item = {'scenario_id': name, 'family': family, 'node': node, 'channel': ch,
                        'rows': len(saved), 'valid_normal_rows': int(valid.sum()),
                        'fault_replay_rows': int(saved[f'mq{ch}_fault_replay'].sum()),
                        'lower_bound_rows': int(saved[f'mq{ch}_lower_bound_applied'].sum()),
                        'environment_outside_fit_range_rows': int(saved[f'mq{ch}_environment_outside_fit_range'].sum())}
                item.update({f'synthetic_normal_{k}': v for k, v in statistics(normal).items()})
                item.update({f'measured_{k}': v for k, v in statistics(d[f'mq{ch}_mv']).items()})
                metrics.append(item)
            verification.append({'scenario_id': name, 'node': node, 'rows': len(saved),
                                 'timestamp_boot_seq_and_measured_T_RH_exact': True,
                                 'quality_nan_bounds_and_labels_verified': True})
            if sid == 1:
                result.index = pd.to_datetime(result.epoch, unit='s', utc=True).dt.tz_convert(TZ)
                preview[node] = result
        catalog.append({'scenario_id': name, 'family': family, 'seed': SEED+sid*1000,
                        'event_count': len(events), **{f'{c}_rows_on_union_timeline': int((classes[exp] == c).sum()) for c in ('low', 'medium', 'high')}})
        dump(out/f'parameters/{name}.json', p)
        print(f'{name}: {family}; original timestamp sampling and T/RH verified', flush=True)
    pd.DataFrame(catalog).to_csv(out/'scenario_catalog.csv', index=False)
    pd.DataFrame(all_events).to_csv(out/'scenario_events.csv', index=False)
    pd.DataFrame(metrics).to_csv(out/'summary_metrics.csv', index=False)
    for record in manifests:
        assert sha(ROOT/record['path']) == record['sha256']
    report = {'status': 'passed', 'source_audits': audits, 'source_archives_unchanged_sha256': True,
              'scenario_count': 12, 'controller_files_verified': len(verification),
              'total_controller_rows_all_scenarios': sum(x['rows'] for x in verification),
              'total_synthetic_channel_values_possible': sum(x['rows']*2 for x in verification),
              'checks': verification,
              'max_lower_bound_rows_in_a_scenario_channel': max(x['lower_bound_rows'] for x in metrics),
              'occupancy_field_validation_performed': False,
              'notes': ['Same measured environmental trajectory is replayed in all scenarios.',
                        'Source clockless rows excluded without inventing timestamps.',
                        'Source gaps and channel quality are preserved.',
                        'No claim of physical headcounts or ppm; no AI model trained.']}
    dump(out/'validation_report.json', report)
    write_docs(out, config, audits, metrics, calibration)
    palette = ['#1565c0', '#dc6025', '#14805e', '#8546a3']
    panels = []
    for j, (node, ch) in enumerate(CHANNELS):
        real = data[node].copy()
        real.index = pd.to_datetime(real.epoch, unit='s', utc=True).dt.tz_convert(TZ)
        panels.append((f'{node}:mq{ch} mV (abu: rekaman asli; warna: S01 normal sintetis)',
                       [(real[f'mq{ch}_mv'], '#9a9a9a'),
                        (preview[node][f'mq{ch}_synthetic_normal_mv'], palette[j])]))
    render_chart(out/'qa/overview_mq_S01.png', panels, 'MQ sintetis S01 pada waktu rekaman asli',
                 'Panel memakai skala mV masing-masing. Suhu/RH dipakai dari pengukuran.',
                 '2026-10-16 00:00', '2026-10-28 00:00', True)
    for day, a, b in [('22', '2026-10-22 11:00', '2026-10-22 20:00'),
                       ('24', '2026-10-24 06:00', '2026-10-24 18:00')]:
        x = preview['N01']
        event_panels = [
            ('Okupansi relatif S01 (asumsi 0-1; bukan jumlah orang)', [(x.occupancy_relative_assumed, '#303846')]),
            ('Suhu asli (C): biru N01:0; hijau N02:0', [(x.temperature0_c, '#1565c0'), (preview['N02'].temperature0_c, '#14805e')]),
            ('RH asli (%): biru N01:0; hijau N02:0', [(x.rh0_pct, '#1565c0'), (preview['N02'].rh0_pct, '#14805e')]),
            ('N01:mq0 mV: abu rekaman asli; biru sintetis normal', panels[0][1]),
            ('N02:mq1 mV: abu rekaman asli; ungu sintetis normal', panels[3][1])]
        render_chart(out/f'qa/event_{day}Oct_S01.png', event_panels,
                     f'Keterkaitan kejadian {day} Oktober 2026 - S01',
                     'AC dan penggunaan ruang dikonfirmasi secara umum; jadwal/jumlah okupansi S01 adalah hipotesis.', a, b)
    files = [{'path': str(p.relative_to(out)), 'bytes': p.stat().st_size, 'sha256': sha(p)}
             for p in sorted(out.rglob('*')) if p.is_file()]
    dump(out/'output_manifest_sha256.json', files)
    if not args.no_zip:
        zip_path = Path(shutil.make_archive(str(out), 'zip', root_dir=out.parent, base_dir=out.name))
        dump(out.parent/(out.name+'_zip_sha256.json'), {'file': zip_path.name, 'bytes': zip_path.stat().st_size, 'sha256': sha(zip_path)})
    print(json.dumps({'output': str(out), 'verified_controller_files': len(verification),
                      'total_rows': report['total_controller_rows_all_scenarios'],
                      'calibration': {k: {'baseline_mv': v['baseline_at_reference_mv'],
                                         'beta_T': v['beta_temperature_mv_per_c'],
                                         'beta_RH': v['beta_rh_mv_per_percentage_point']} for k, v in calibration.items()}}, indent=2), flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
