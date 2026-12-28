"""One causal feature implementation shared by training, tests, CLI and HTTP."""
import math
import numpy as np
import pandas as pd

POINTS = ['N01:0', 'N01:1', 'N02:0', 'N02:1']
CLASSES = ['low', 'medium', 'high']
WINDOW_SAMPLES = 10
INTERVAL_SECONDS = 30
WARMUP_FILTER_SECONDS = 48 * 3600


class InputError(ValueError):
    pass


def col(point, name):
    return f'{point}.{name}'


def numeric(series, reason):
    try:
        a = pd.to_numeric(series, errors='raise').to_numpy(dtype=float)
    except (ValueError, TypeError):
        raise InputError(reason) from None
    if len(a) != WINDOW_SAMPLES or not np.isfinite(a).all():
        raise InputError(reason)
    return a


def values(window, point, task):
    required = ['temperature_c', 'rh_pct', 'sht_q', 'boot']
    if task == 'occupancy':
        required += ['mq_mv', 'mq_q']
    for name in required:
        if col(point, name) not in window:
            raise InputError(f'MISSING_FIELD:{point}:{name}')
    t = numeric(window[col(point, 'temperature_c')], f'INVALID_TEMPERATURE:{point}')
    h = numeric(window[col(point, 'rh_pct')], f'INVALID_RH:{point}')
    q = numeric(window[col(point, 'sht_q')], f'INVALID_SHT_Q:{point}')
    boot = numeric(window[col(point, 'boot')], f'INVALID_BOOT:{point}')
    if (q != 0).any():
        raise InputError(f'SHT_QUALITY:{point}')
    if not ((t >= 0) & (t <= 60)).all() or not ((h >= 1) & (h <= 100)).all():
        raise InputError(f'ENVIRONMENT_RANGE:{point}')
    if (boot != boot[0]).any():
        raise InputError(f'BOOT_CHANGE_IN_WINDOW:{point}')
    if task == 'occupancy':
        m = numeric(window[col(point, 'mq_mv')], f'INVALID_MQ:{point}')
        mq = numeric(window[col(point, 'mq_q')], f'INVALID_MQ_Q:{point}')
        if (mq != 0).any() or (m <= 1).any():
            raise InputError(f'MQ_QUALITY_OR_NEAR_ZERO:{point}')
        heater = col(point, 'heat_s')
        if heater not in window:
            raise InputError(f'MISSING_FIELD:{point}:heat_s')
        heat = numeric(window[heater], f'INVALID_HEATER_COUNTER:{point}')
        if (heat < WARMUP_FILTER_SECONDS).any():
            raise InputError(f'BELOW_TRAINING_HEATER_FILTER:{point}')
        return t, h, m
    return t, h


def moments(a):
    # Sample standard deviation and unbiased Fisher excess kurtosis; constant -> 0.
    s = pd.Series(a)
    return [float(s.mean()), float(s.std(ddof=1)), 0. if np.ptp(a) < 1e-10 else float(s.kurt())]


def feature_names(points, task, mq_only=False):
    names = []
    for p in points:
        if task == 'occupancy':
            for variable in (['mq_mv'] if mq_only else ['mq_mv', 'temperature_c', 'rh_pct']):
                names += [f'{p}.{variable}.{stat}' for stat in ['mean', 'std', 'kurtosis']]
        else:
            names += [f'{p}.{s}' for s in ['t_last', 't_mean', 't_std', 't_first', 't_delta',
                                           'rh_last', 'rh_mean', 'rh_std', 'rh_delta']]
    return names


def extract_window(window, points, task, mq_only=False):
    if len(window) != WINDOW_SAMPLES:
        raise InputError('NEED_10_SAMPLES')
    epochs = np.asarray(window.index, dtype=float)
    if not np.isfinite(epochs).all() or not np.equal(epochs, np.floor(epochs)).all():
        raise InputError('INVALID_EPOCH')
    if not np.equal(np.diff(epochs), INTERVAL_SECONDS).all():
        raise InputError('TIMESTAMP_GAP_OR_DUPLICATE')
    result = []
    for p in points:
        a = values(window, p, task)
        t, h = a[:2]
        if task == 'occupancy':
            m = a[2]
            result += moments(m)
            if not mq_only:
                result += moments(t) + moments(h)
        else:
            result += [float(t[-1]), float(t.mean()), float(t.std(ddof=1)), float(t[0]), float(t[-1]-t[0]),
                       float(h[-1]), float(h.mean()), float(h.std(ddof=1)), float(h[-1]-h[0])]
    x = np.asarray(result, dtype=float)
    if not np.isfinite(x).all():
        raise InputError('NONFINITE_FEATURES')
    return x


def frame_from_records(records):
    if not isinstance(records, list) or not records or len(records) > 10000:
        raise InputError('RECORDS_MUST_BE_NONEMPTY_LIST_MAX_10000')
    rows = []
    for rec in records:
        if not isinstance(rec, dict) or 'epoch' not in rec or not isinstance(rec.get('sensors'), dict):
            raise InputError('RECORD_REQUIRES_EPOCH_AND_SENSORS')
        epoch = rec['epoch']
        if isinstance(epoch, bool) or not isinstance(epoch, (int, float)) or not math.isfinite(epoch) or epoch != int(epoch):
            raise InputError('INVALID_EPOCH')
        row = {'epoch': int(epoch)}
        for p, data in rec['sensors'].items():
            if p not in POINTS or not isinstance(data, dict):
                raise InputError('UNKNOWN_SENSOR_OR_INVALID_SENSOR_DATA')
            for name, value in data.items():
                if isinstance(value, bool):
                    raise InputError(f'BOOLEAN_SENSOR_VALUE:{p}:{name}')
                row[col(p, name)] = value
        rows.append(row)
    d = pd.DataFrame(rows).set_index('epoch')
    if not d.index.is_monotonic_increasing or d.index.has_duplicates:
        raise InputError('TIMESTAMPS_MUST_BE_STRICTLY_INCREASING')
    return d.iloc[-WINDOW_SAMPLES:]


def records_from_frame(window, points, task):
    records = []
    for epoch, row in window.iterrows():
        sensors = {}
        for p in points:
            names = ['temperature_c', 'rh_pct', 'sht_q', 'boot']
            if task == 'occupancy':
                names += ['mq_mv', 'mq_q', 'heat_s']
            sensors[p] = {n: (float(row[col(p, n)]) if pd.notna(row[col(p, n)]) else None) for n in names}
        records.append({'epoch': int(epoch), 'sensors': sensors})
    return records


def rolling_features(frame, point, task, mq_only=False):
    """Vectorized training implementation; parity checked against extract_window."""
    t = frame[col(point, 'temperature_c')]
    h = frame[col(point, 'rh_pct')]
    complete = t.between(0, 60) & h.between(1, 100) & frame[col(point, 'sht_q')].eq(0)
    boot = frame[col(point, 'boot')]
    if task == 'occupancy':
        m = frame[col(point, 'mq_mv')]
        complete &= m.gt(1) & np.isfinite(m) & frame[col(point, 'mq_q')].eq(0)
        complete &= frame[col(point, 'heat_s')].ge(WARMUP_FILTER_SECONDS)
    valid = complete.rolling(10).sum().eq(10) & boot.rolling(10).max().eq(boot.rolling(10).min())
    continuity = pd.Series(frame.index, index=frame.index).diff().eq(30).rolling(9).sum().eq(9)
    valid &= continuity
    features = []
    if task == 'occupancy':
        for s in ([m] if mq_only else [m, t, h]):
            r = s.rolling(10)
            kurtosis = r.kurt().where((r.max()-r.min()) >= 1e-10, 0.)
            features += [r.mean(), r.std(ddof=1), kurtosis]
    else:
        features = [t, t.rolling(10).mean(), t.rolling(10).std(ddof=1), t.shift(9), t-t.shift(9),
                    h, h.rolling(10).mean(), h.rolling(10).std(ddof=1), h-h.shift(9)]
    result = pd.concat(features, axis=1)
    result.columns = feature_names([point], task, mq_only)
    valid &= np.isfinite(result).all(axis=1)
    result = result.where(valid, np.nan)
    return result.loc[frame.index % 300 == 0]
