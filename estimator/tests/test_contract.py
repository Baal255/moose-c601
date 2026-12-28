"""Contract, causality, feature parity and saved-artifact integration checks."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from a03.features import (extract_window, frame_from_records, rolling_features, InputError,
                          POINTS, CLASSES)
from a03.inference import Predictor
from app import app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def predictor():
    return Predictor()


def example(task):
    return json.loads((ROOT/f'examples/{task}_input.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('task', ['occupancy', 'temperature'])
def test_saved_example_replays(predictor, task):
    expected = json.loads((ROOT/f'examples/{task}_output.json').read_text(encoding='utf-8'))
    assert predictor.predict(example(task), task) == expected


@pytest.mark.parametrize('task', ['occupancy', 'temperature'])
def test_feature_batch_and_request_parity(predictor, task):
    p = example(task)
    e = predictor.registry['models'][p['model_id']]
    d = frame_from_records(p['records'])
    direct = extract_window(d, e['input_points'], task)
    batch = pd.concat([rolling_features(d, point, task) for point in e['input_points']], axis=1)
    np.testing.assert_allclose(direct, batch.iloc[-1].to_numpy(), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize('task', ['occupancy', 'temperature'])
def test_gap_rejected_not_filled(predictor, task):
    p = example(task)
    del p['records'][3]
    result = predictor.predict(p, task)
    assert result['estimate_status'] == 'unavailable'
    assert result['quality_status'] == 'invalid'
    assert result['occupancy_level' if task == 'occupancy' else 'estimated_temperature_c'] is None


def test_invalid_mq_does_not_mean_empty(predictor):
    p = example('occupancy')
    point = predictor.registry['models'][p['model_id']]['input_points'][0]
    p['records'][-1]['sensors'][point]['mq_mv'] = 0
    r = predictor.predict(p, 'occupancy')
    assert r['occupancy_level'] is None
    assert 'MQ_QUALITY_OR_NEAR_ZERO' in r['reason_codes'][0]


def test_heater_counter_filter(predictor):
    p = example('occupancy')
    point = predictor.registry['models'][p['model_id']]['input_points'][0]
    p['records'][-1]['sensors'][point]['heat_s'] = 30
    assert predictor.predict(p, 'occupancy')['estimate_status'] == 'unavailable'


def test_constant_window_has_finite_kurtosis(predictor):
    p = example('occupancy')
    e = predictor.registry['models'][p['model_id']]
    for rec in p['records']:
        for sensor in rec['sensors'].values():
            sensor.update(temperature_c=28., rh_pct=65., mq_mv=100.)
    x = extract_window(frame_from_records(p['records']), e['input_points'], 'occupancy')
    assert np.isfinite(x).all()
    assert (x[2::3] == 0).all()


@pytest.mark.parametrize('task', ['occupancy', 'temperature'])
def test_boot_change_invalid(predictor, task):
    p = example(task)
    point = predictor.registry['models'][p['model_id']]['input_points'][0]
    p['records'][-1]['sensors'][point]['boot'] += 1
    assert predictor.predict(p, task)['estimate_status'] == 'unavailable'


def test_unretained_target_values_cannot_change_temperature(predictor):
    p = example('temperature')
    before = predictor.predict(p, 'temperature')
    e = predictor.registry['models'][p['model_id']]
    for rec in p['records']:
        for target in e['target_points']:
            rec['sensors'][target] = {'temperature_c': 99999, 'rh_pct': 99999, 'boot': -10, 'sht_q': 255}
    assert predictor.predict(p, 'temperature') == before


def test_nan_invalid_not_model_exception(predictor):
    p = example('occupancy')
    point = predictor.registry['models'][p['model_id']]['input_points'][0]
    p['records'][0]['sensors'][point]['mq_mv'] = None
    assert predictor.predict(p, 'occupancy')['occupancy_level'] is None


def test_duplicate_time_rejected(predictor):
    p = example('occupancy')
    p['records'][-1]['epoch'] = p['records'][-2]['epoch']
    assert predictor.predict(p, 'occupancy')['estimate_status'] == 'unavailable'


def test_models_do_not_use_labels_or_timestamp(predictor):
    for e in predictor.registry['models'].values():
        assert not any(s in feature for feature in e['feature_names']
                       for s in ['epoch', 'scenario', 'label', 'occupancy', 'fault', 'gas_index', 'event'])
        for target in e.get('target_points', []):
            assert not any(feature.startswith(target+'.') for feature in e['feature_names'])


def test_day_and_scenario_splits_disjoint():
    protocol = json.loads((ROOT/'reports/split_protocol.json').read_text(encoding='utf-8'))
    for kind in ['days_wib', 'scenarios']:
        prefix = '' if kind == 'days_wib' else 'occupancy_'
        groups = [set(protocol[f'{prefix}{part}_{kind}']) for part in ['train', 'validation', 'test']]
        assert all(not groups[i] & groups[j] for i in range(3) for j in range(i))


def test_http_and_direct_are_identical(predictor):
    with TestClient(app) as client:
        assert client.get('/health').status_code == 200
        for task in ['occupancy', 'temperature']:
            p = example(task)
            response = client.post(f'/predict/{task}', json=p)
            assert response.status_code == 200
            assert response.json() == predictor.predict(p, task)
        bad = example('occupancy')
        bad['model_id'] = 'nonexistent'
        assert client.post('/predict/occupancy', json=bad).status_code == 422


def test_all_model_artifacts_can_be_loaded_and_predict(predictor):
    payload = json.loads((ROOT/'examples/all_points_input.json').read_text(encoding='utf-8'))
    window = frame_from_records(payload['records'])
    from a03.features import records_from_frame
    for e in predictor.registry['models'].values():
        p = {'model_id': e['model_id'], 'records': records_from_frame(window, e['input_points'], e['task'])}
        result = predictor.predict(p, e['task'])
        assert result['estimate_status'] == 'available'
        if e['task'] == 'occupancy':
            assert result['occupancy_level'] in CLASSES
            assert result['validation_status'] == 'simulation_only'
        else:
            assert set(result['estimated_temperature_c']) == set(e['target_points'])
            assert np.isfinite(list(result['estimated_temperature_c'].values())).all()
