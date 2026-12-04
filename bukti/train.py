"""Reproducible blocked-day/scenario experiments. Run from VS Code build task."""
from pathlib import Path
from itertools import combinations
from datetime import datetime
import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys

import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             classification_report, confusion_matrix, mean_absolute_error, mean_squared_error)
from xgboost import XGBClassifier, XGBRegressor

from a03.features import (POINTS, CLASSES, col, extract_window, rolling_features,
                          records_from_frame, feature_names)

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SEED = 20261028
TRAIN_DAYS = ['2026-10-19', '2026-10-20', '2026-10-21', '2026-10-23', '2026-10-25']
VAL_DAYS = ['2026-10-22']
TEST_DAYS = ['2026-10-24', '2026-10-26']
TRAIN_SCENARIOS = ['S01', 'S02', 'S04', 'S05', 'S06']
VAL_SCENARIOS = ['S03', 'S07', 'S08']
TEST_SCENARIOS = ['S09', 'S10', 'S11', 'S12']
SOURCE = PROJECT/'Data_Sintetis/2026-10-28_MQ_v1'
MODELS = ROOT/'models'
REPORTS = ROOT/'reports'


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def slug(points):
    return '__'.join(p.replace(':', '_') for p in points)


def wide(node_frames, synthetic):
    parts = []
    for node, d in node_frames.items():
        for ch in (0, 1):
            p = f'{node}:{ch}'
            x = pd.DataFrame(index=d.epoch.to_numpy(dtype='int64'))
            if synthetic:
                mapping = {'temperature_c': f'temperature{ch}_c', 'rh_pct': f'rh{ch}_pct',
                           'mq_mv': f'mq{ch}_synthetic_observed_mv', 'sht_q': f'source_sht{ch}_q',
                           'boot': 'boot', 'heat_s': 'source_heat_s'}
                for k, source in mapping.items():
                    x[col(p, k)] = d[source].to_numpy()
                # Missing synthetic observed values correspond to unavailable acquisition.
                x[col(p, 'mq_q')] = np.where(np.isfinite(d[f'mq{ch}_synthetic_observed_mv']), 0, 1)
            else:
                for k, source in {'temperature_c': f't{ch}', 'rh_pct': f'h{ch}', 'mq_mv': f'mq{ch}_mv',
                                  'sht_q': f'q{ch}', 'mq_q': f'mq{ch}_q', 'boot': 'boot', 'heat_s': 'heat_s'}.items():
                    x[col(p, k)] = d[source].to_numpy()
            parts.append(x)
    result = pd.concat(parts, axis=1).sort_index()
    assert not result.index.has_duplicates
    return result


def day_of(index):
    return pd.to_datetime(index, unit='s', utc=True).tz_convert('Asia/Jakarta').strftime('%Y-%m-%d')


def cls_metrics(y, pred):
    return {'n': len(y), 'accuracy': float(accuracy_score(y, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, labels=[0, 1, 2], average='macro', zero_division=0)),
            'class_counts': {CLASSES[i]: int((np.asarray(y) == i).sum()) for i in range(3)},
            'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
            'classification_report': classification_report(y, pred, labels=[0, 1, 2], target_names=CLASSES,
                                                           output_dict=True, zero_division=0)}


def reg_metrics(y, pred):
    err = np.abs(np.asarray(y)-np.asarray(pred))
    return {'n': len(y), 'mae_c': float(mean_absolute_error(y, pred)),
            'rmse_c': float(np.sqrt(mean_squared_error(y, pred))), 'p95_absolute_error_c': float(np.quantile(err, .95)),
            'max_absolute_error_c': float(err.max())}


def prepare_occupancy():
    pieces, parity, source_files = [], [], []
    for sid in range(1, 13):
        name = f'S{sid:02d}'
        frames = {}
        for node in ('N01', 'N02'):
            path = SOURCE/f'scenarios/{name}/{node}_synthetic.csv'
            frames[node] = pd.read_csv(path, low_memory=False)
            source_files.append({'path_relative_to_dataset': str(path.relative_to(SOURCE)), 'sha256': sha(path)})
        w = wide(frames, True)
        features = pd.concat([rolling_features(w, p, 'occupancy') for p in POINTS], axis=1)
        labels = frames['N01'].set_index('epoch').occupancy_class_assumed.reindex(features.index)
        features['label'] = labels.map(dict(zip(CLASSES, range(3))))
        features['scenario'] = name
        features['day'] = day_of(features.index)
        features['epoch'] = features.index
        # Boundary targets are current-window-end labels, including transitions.
        pieces.append(features.reset_index(drop=True))
        for p in POINTS:
            fs = rolling_features(w, p, 'occupancy').dropna()
            if len(fs):
                end = fs.index[len(fs)//2]
                window = w.loc[end-270:end]
                direct = extract_window(window, [p], 'occupancy')
                np.testing.assert_allclose(direct, fs.loc[end], atol=2e-5, rtol=2e-5)
                parity.append({'scenario': name, 'point': p, 'epoch': int(end), 'passed': True})
        print(f'Features {name} ready', flush=True)
    dataset = pd.concat(pieces, ignore_index=True)
    dataset.to_csv(ROOT/'data/occupancy_windows.csv.gz', index=False, compression='gzip')
    write_json(REPORTS/'feature_parity.json', parity)
    return dataset, source_files


def occupancy_train(dataset, registry):
    variants = [(list(c), False) for n in (1, 2, 4) for c in combinations(POINTS, n)]
    variants += [(list(c), True) for n in (1, 4) for c in combinations(POINTS, n)]
    results, selection_log, scores = [], [], []
    prediction_rows = []
    for points, mq_only in variants:
        names = feature_names(points, 'occupancy', mq_only)
        d = dataset.dropna(subset=names+['label']).copy()
        training = d[d.scenario.isin(TRAIN_SCENARIOS) & d.day.isin(TRAIN_DAYS)]
        validation = d[d.scenario.isin(VAL_SCENARIOS) & d.day.isin(VAL_DAYS)]
        testing = d[d.scenario.isin(TEST_SCENARIOS) & d.day.isin(TEST_DAYS)]
        assert len(training) and len(validation) and len(testing)
        assert set(training.day).isdisjoint(set(validation.day) | set(testing.day))
        assert set(training.scenario).isdisjoint(set(validation.scenario) | set(testing.scenario))
        assert training.label.nunique() == validation.label.nunique() == testing.label.nunique() == 3
        # Equal class counts only on training, no duplicate/SMOTE synthetic feature rows.
        n_per_class = min(1500, int(training.groupby('label').size().min()))
        balanced = pd.concat([g.sample(n_per_class, random_state=SEED) for _, g in training.groupby('label')])
        x = balanced[names].to_numpy(float)
        y = balanced.label.to_numpy(int)
        xv, yv = validation[names].to_numpy(float), validation.label.to_numpy(int)
        xt, yt = testing[names].to_numpy(float), testing.label.to_numpy(int)
        candidates = []
        for k in [3, 5, 11, 21]:
            if k > len(y):
                continue
            model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights='uniform', n_jobs=2))
            model.fit(x, y)
            score = cls_metrics(yv, model.predict(xv))
            candidates.append(('knn', {'k': k}, model, score))
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, random_state=SEED))
        model.fit(x, y)
        candidates.append(('logistic', {}, model, cls_metrics(yv, model.predict(xv))))
        for depth in [2, 4]:
            model = XGBClassifier(n_estimators=140, max_depth=depth, learning_rate=.07, subsample=.9,
                                  colsample_bytree=.9, objective='multi:softprob', eval_metric='mlogloss',
                                  tree_method='hist', n_jobs=2, random_state=SEED)
            model.fit(x, y)
            candidates.append(('xgboost', {'max_depth': depth}, model, cls_metrics(yv, model.predict(xv))))
        for algo in ['knn', 'logistic', 'xgboost']:
            subset = [c for c in candidates if c[0] == algo]
            chosen = max(subset, key=lambda c: (c[3]['balanced_accuracy'], c[3]['macro_f1']))
            _, params, model, vm = chosen
            test_prediction = model.predict(xt)
            tm = cls_metrics(yt, test_prediction)
            model_id = f'occ__{slug(points)}__{algo}' + ('__mq_only' if mq_only else '')
            file = f'{model_id}.json' if algo == 'xgboost' else f'{model_id}.joblib'
            if algo == 'xgboost':
                model.save_model(MODELS/file)
            else:
                joblib.dump(model, MODELS/file, compress=3)
            entry = {'model_id': model_id, 'task': 'occupancy', 'algorithm': algo,
                     'input_points': points, 'feature_names': names, 'feature_min': x.min(axis=0).tolist(),
                     'feature_max': x.max(axis=0).tolist(), 'file': file, 'parameters': params,
                     'validation_status': 'simulation_only', 'mq_only': mq_only,
                     'train_class_counts_after_balancing': dict(zip(CLASSES, [n_per_class]*3)),
                     'training_eligible_rows': len(training), 'validation': vm, 'test': tm}
            registry['models'][model_id] = entry
            results.append({'model_id': model_id, 'points': ','.join(points), 'n_points': len(points), 'algorithm': algo, 'mq_only': mq_only,
                            'training_rows_balanced': len(y), 'validation_balanced_accuracy': vm['balanced_accuracy'],
                            'test_balanced_accuracy': tm['balanced_accuracy'], 'test_accuracy': tm['accuracy'],
                            'test_macro_f1': tm['macro_f1'], 'test_recall_low': tm['classification_report']['low']['recall'],
                            'test_recall_medium': tm['classification_report']['medium']['recall'],
                            'test_recall_high': tm['classification_report']['high']['recall']})
            scores.append((model_id, algo, len(points), vm['balanced_accuracy'], vm['macro_f1']))
            for idx, row in enumerate(testing[['epoch', 'scenario', 'day']].itertuples(index=False)):
                prediction_rows.append({'model_id': model_id, 'epoch': int(row.epoch), 'scenario': row.scenario,
                                        'day': row.day, 'actual_scenario_class': CLASSES[yt[idx]],
                                        'predicted_class': CLASSES[int(test_prediction[idx])]})
        for algo, params, _, score in candidates:
            selection_log.append({'variant': slug(points), 'mq_only': mq_only, 'algorithm': algo, 'parameters': params, 'validation': score})
        print(f'Occupancy {points} mq_only={mq_only}: train/class={n_per_class}, val={len(validation)}, test={len(testing)}', flush=True)
    # Default is journal kNN, chosen on validation only, with fewer inputs as a tie-breaker.
    best = max([s for s in scores if not registry['models'][s[0]]['mq_only']], key=lambda s: (s[3], s[4], -s[2]))
    registry['defaults']['occupancy'] = best[0]
    registry['selection_policy']['occupancy'] = 'algorithm and input variant chosen by validation balanced accuracy, macro F1, then fewer points; journal kNN retained as reference; no test-based selection'
    pd.DataFrame(results).to_csv(REPORTS/'occupancy_comparison.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(REPORTS/'occupancy_test_predictions.csv.gz', index=False, compression='gzip')
    write_json(REPORTS/'occupancy_validation_search.json', selection_log)


def prepare_temperature():
    frames = {node: pd.read_csv(SOURCE/f'reference/{node}_observed.csv') for node in ('N01', 'N02')}
    for node in frames:
        shutil.copyfile(SOURCE/f'reference/{node}_observed.csv', ROOT/f'data/{node}_observed.csv')
    w = wide(frames, False)
    features = pd.concat([rolling_features(w, p, 'temperature') for p in POINTS], axis=1)
    # Fair comparison: all four SHT histories valid, but only retained points enter each model.
    features = features.dropna()
    features['day'] = day_of(features.index)
    features['epoch'] = features.index
    for p in POINTS:
        features[f'target.{p}'] = w[col(p, 'temperature_c')].reindex(features.index)
    features.to_csv(ROOT/'data/temperature_windows.csv.gz', index=False, compression='gzip')
    return features, w


def temperature_train(dataset, registry):
    results, target_metrics, prediction_rows, candidates_log = [], {}, [], []
    for n in [1, 2]:
        for combo in combinations(POINTS, n):
            points = list(combo)
            targets = [p for p in POINTS if p not in points]
            names = feature_names(points, 'temperature')
            train = dataset[dataset.day.isin(TRAIN_DAYS)]
            val = dataset[dataset.day.isin(VAL_DAYS)]
            test = dataset[dataset.day.isin(TEST_DAYS)]
            x, xv, xt = [d[names].to_numpy(float) for d in [train, val, test]]
            target_files, each_validation, each_test, baseline, chosen_params = {}, {}, {}, {}, {}
            for target in targets:
                y, yv, yt = [d[f'target.{target}'].to_numpy(float) for d in [train, val, test]]
                base_train = train[[f'{p}.t_last' for p in points]].mean(axis=1).to_numpy()
                offset = float(np.median(y-base_train))
                base_test = test[[f'{p}.t_last' for p in points]].mean(axis=1).to_numpy() + offset
                baseline[target] = {'offset_fitted_train_c': offset, **reg_metrics(yt, base_test)}
                trials = []
                for depth in [2, 4]:
                    model = XGBRegressor(n_estimators=180, max_depth=depth, learning_rate=.06,
                                         min_child_weight=8, subsample=.9, colsample_bytree=.9,
                                         objective='reg:squarederror', tree_method='hist', n_jobs=2, random_state=SEED)
                    model.fit(x, y)
                    vm = reg_metrics(yv, model.predict(xv))
                    trials.append((vm['mae_c'], depth, model, vm))
                    candidates_log.append({'input_points': points, 'target': target, 'depth': depth, 'validation': vm})
                _, depth, model, vm = min(trials, key=lambda a: a[0])
                pred = model.predict(xt)
                tm = reg_metrics(yt, pred)
                file = f'temp__{slug(points)}__target_{target.replace(":", "_")}.json'
                model.save_model(MODELS/file)
                target_files[target], each_validation[target], each_test[target] = file, vm, tm
                chosen_params[target] = {'max_depth': depth, 'n_estimators': 180}
                for j, row in enumerate(test[['epoch', 'day']].itertuples(index=False)):
                    prediction_rows.append({'variant': slug(points), 'target': target, 'epoch': int(row.epoch), 'day': row.day,
                                            'actual_c': float(yt[j]), 'predicted_c': float(pred[j]),
                                            'baseline_c': float(base_test[j])})
            model_id = f'temp__{slug(points)}__xgboost'
            vm_mean = float(np.mean([v['mae_c'] for v in each_validation.values()]))
            tm_mean = float(np.mean([v['mae_c'] for v in each_test.values()]))
            bm_mean = float(np.mean([v['mae_c'] for v in baseline.values()]))
            registry['models'][model_id] = {'model_id': model_id, 'task': 'temperature', 'algorithm': 'xgboost',
                'input_points': points, 'target_points': targets, 'target_files': target_files,
                'feature_names': names, 'feature_min': x.min(axis=0).tolist(), 'feature_max': x.max(axis=0).tolist(),
                'parameters': chosen_params, 'validation_status': 'measured_day_holdout', 'training_rows': len(train),
                'validation_mae_mean_c': vm_mean, 'test_mae_mean_c': tm_mean,
                'test_baseline_mae_mean_c': bm_mean, 'validation': each_validation, 'test': each_test,
                'baseline_test': baseline, 'physical_S1_S4_mapping': 'unconfirmed'}
            results.append({'model_id': model_id, 'points': ','.join(points), 'n_points': n,
                            'validation_mae_mean_c': vm_mean, 'test_mae_mean_c': tm_mean,
                            'baseline_test_mae_mean_c': bm_mean})
            target_metrics[model_id] = {'validation': each_validation, 'test': each_test, 'baseline_test': baseline}
            print(f'Temperature {points}: val MAE={vm_mean:.3f}, test MAE={tm_mean:.3f}, baseline={bm_mean:.3f} C', flush=True)
    # Best validation MAE defines default; per-configuration results remain available.
    chosen = min(results, key=lambda r: (r['validation_mae_mean_c'], r['n_points']))
    registry['defaults']['temperature'] = chosen['model_id']
    registry['selection_policy']['temperature'] = 'min mean validation MAE across target sensors; depth/variant chosen without test data'
    pd.DataFrame(results).to_csv(REPORTS/'temperature_comparison.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(REPORTS/'temperature_test_predictions.csv', index=False)
    write_json(REPORTS/'temperature_per_target.json', target_metrics)
    write_json(REPORTS/'temperature_validation_search.json', candidates_log)


def make_examples(registry, raw_temperature):
    from a03.inference import Predictor
    predictor = Predictor(model_dir=MODELS)
    for task in ['occupancy', 'temperature']:
        entry = registry['models'][registry['defaults'][task]]
        if task == 'occupancy':
            frames = {n: pd.read_csv(SOURCE/f'scenarios/S09/{n}_synthetic.csv', low_memory=False) for n in ('N01', 'N02')}
            w = wide(frames, True)
        else:
            w = raw_temperature
        found = None
        for epoch in w.index[(day_of(w.index) == '2026-10-24') & (w.index % 300 == 0)]:
            window = w.loc[epoch-270:epoch]
            try:
                extract_window(window, entry['input_points'], task)
            except ValueError:
                continue
            found = window
            if pd.Timestamp(epoch, unit='s', tz='UTC').tz_convert('Asia/Jakarta').hour >= 10:
                break
        assert found is not None
        payload = {'room_id': 'room1', 'model_id': entry['model_id'],
                   'records': records_from_frame(found, entry['input_points'], task)}
        write_json(ROOT/f'examples/{task}_input.json', payload)
        output = predictor.predict(payload, task)
        assert output['estimate_status'] == 'available'
        write_json(ROOT/f'examples/{task}_output.json', output)
        # Capture feature parity against batch tables including serialized JSON.
        from a03.features import frame_from_records
        roundtrip = json.loads(json.dumps(payload))
        np.testing.assert_allclose(extract_window(frame_from_records(roundtrip['records']), entry['input_points'], task),
                                   extract_window(found, entry['input_points'], task), atol=1e-9)
    for epoch in raw_temperature.index[(day_of(raw_temperature.index) == '2026-10-24') & (raw_temperature.index % 300 == 0)]:
        if pd.Timestamp(epoch, unit='s', tz='UTC').tz_convert('Asia/Jakarta').hour < 10:
            continue
        window = raw_temperature.loc[epoch-270:epoch]
        try:
            extract_window(window, POINTS, 'occupancy')
        except ValueError:
            continue
        write_json(ROOT/'examples/all_points_input.json', {'room_id': 'room1',
                   'records': records_from_frame(window, POINTS, 'occupancy')})
        break
    else:
        raise RuntimeError('No all-point example window')


def main():
    global SOURCE, ROOT, MODELS, REPORTS
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--use-feature-cache', action='store_true')
    parser.add_argument('--new-run', action='store_true', help='Preserve existing evaluated models in the main project')
    args = parser.parse_args()
    SOURCE = args.source.resolve()
    if args.new_run:
        ROOT = ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S')
        ROOT.mkdir(parents=True, exist_ok=False)
        MODELS, REPORTS = ROOT/'models', ROOT/'reports'
    if (MODELS/'registry.json').exists():
        raise RuntimeError('Models already exist. Preserve the evaluated run; create a new project copy for a new run.')
    for folder in [MODELS, REPORTS, ROOT/'data', ROOT/'examples']:
        folder.mkdir(exist_ok=True)
    registry = {'schema_version': 'a03.models.v1', 'created_date_wib': '2026-10-28', 'seed': SEED,
                'defaults': {}, 'selection_policy': {}, 'models': {}}
    splits = {'train_days_wib': TRAIN_DAYS, 'validation_days_wib': VAL_DAYS, 'test_days_wib': TEST_DAYS,
              'occupancy_train_scenarios': TRAIN_SCENARIOS,
              'occupancy_validation_scenarios': VAL_SCENARIOS, 'occupancy_test_scenarios': TEST_SCENARIOS,
              'temperature_source': 'real measurements only, all 4 SHT valid histories, 5-minute nonoverlap endpoints',
              'window': '(end-300s,end], 10 samples, 30s cadence, no gap interpolation',
              'protocol': 'blocked calendar days/events; not a forward-only time forecast',
              'simulator_environment_fit_uses_full_period': True,
              'occupancy_test_interpretation': 'conditional scenario/day stress test, not independent physical validation'}
    write_json(REPORTS/'split_protocol.json', splits)
    if args.use_feature_cache:
        dataset = pd.read_csv(ROOT/'data/occupancy_windows.csv.gz')
        manifest = [{'path_relative_to_dataset': str(p.relative_to(SOURCE)), 'sha256': sha(p)}
                    for p in sorted((SOURCE/'scenarios').glob('*/*.csv'))]
    else:
        dataset, manifest = prepare_occupancy()
    occupancy_train(dataset, registry)
    thermal, raw = prepare_temperature()
    temperature_train(thermal, registry)
    write_json(MODELS/'registry.json', registry)
    make_examples(registry, raw)
    versions = {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'xgboost',
                                                           'joblib', 'fastapi', 'uvicorn', 'pytest', 'httpx', 'matplotlib']}
    write_json(REPORTS/'environment.json', {'python': sys.version, 'platform': platform.platform(), 'packages': versions})
    for n in ('N01', 'N02'):
        path = SOURCE/f'reference/{n}_observed.csv'
        manifest.append({'path_relative_to_dataset': str(path.relative_to(SOURCE)), 'sha256': sha(path)})
    write_json(REPORTS/'input_manifest_sha256.json', manifest)
    print(json.dumps({'model_count': len(registry['models']), 'defaults': registry['defaults']}, indent=2), flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
