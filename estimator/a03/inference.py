"""Portable offline inference. No training data or cloud connection required."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import joblib
from xgboost import XGBClassifier, XGBRegressor
from .features import CLASSES, InputError, frame_from_records, extract_window

PROJECT = Path(__file__).resolve().parents[1]


class Predictor:
    def __init__(self, model_dir=None):
        self.model_dir = Path(model_dir) if model_dir else PROJECT/'models'
        self.registry = json.loads((self.model_dir/'registry.json').read_text(encoding='utf-8'))
        self.cache = {}

    def _load(self, entry):
        model_id = entry['model_id']
        if model_id not in self.cache:
            if entry['algorithm'] in ['knn', 'logistic']:
                self.cache[model_id] = joblib.load(self.model_dir/entry['file'])
            elif entry['task'] == 'occupancy':
                m = XGBClassifier()
                m.load_model(self.model_dir/entry['file'])
                self.cache[model_id] = m
            else:
                models = {}
                for target, file in entry['target_files'].items():
                    m = XGBRegressor()
                    m.load_model(self.model_dir/file)
                    models[target] = m
                self.cache[model_id] = models
        return self.cache[model_id]

    def predict(self, payload, task):
        if task not in ('occupancy', 'temperature'):
            raise InputError('UNKNOWN_TASK')
        model_id = payload.get('model_id') or self.registry['defaults'][task]
        if model_id not in self.registry['models']:
            raise InputError('UNKNOWN_MODEL_ID')
        entry = self.registry['models'][model_id]
        if entry['task'] != task:
            raise InputError('MODEL_TASK_MISMATCH')
        answer = {'schema_version': f'a03.{task}.v1', 'room_id': payload.get('room_id', 'room1'),
                  'model_id': model_id, 'input_points': entry['input_points'],
                  'estimate_status': 'unavailable', 'quality_status': 'invalid', 'reason_codes': [],
                  'validation_status': entry['validation_status'],
                  'training_source': 'synthetic' if task == 'occupancy' else 'real',
                  'window_end_epoch': None}
        answer['occupancy_level' if task == 'occupancy' else 'estimated_temperature_c'] = None
        try:
            w = frame_from_records(payload.get('records'))
            answer['window_end_epoch'] = int(w.index[-1])
            x = extract_window(w, entry['input_points'], task, entry.get('mq_only', False))
        except InputError as exc:
            answer['reason_codes'] = [str(exc)]
            return answer
        lo, hi = np.asarray(entry['feature_min']), np.asarray(entry['feature_max'])
        # Min/max are diagnostics, not a calibrated OOD probability or acceptance gate.
        outside = (x < lo - 1e-7) | (x > hi + 1e-7)
        answer.update(estimate_status='available', quality_status='degraded' if outside.any() else 'ok')
        if outside.any():
            answer['reason_codes'].append('FEATURES_OUTSIDE_TRAINING_RANGE')
        model = self._load(entry)
        if task == 'occupancy':
            idx = int(model.predict(x[None, :])[0])
            answer['occupancy_level'] = CLASSES[idx]
            answer['physical_people_count'] = None
            if entry['algorithm'] == 'knn':
                answer['neighbor_vote_fraction'] = float(np.max(model.predict_proba(x[None, :])))
            answer['occupancy_class_definition'] = 'assumed_relative: low<1/3; medium<2/3; high>=2/3'
        else:
            answer['estimated_temperature_c'] = {p: float(m.predict(x[None, :])[0]) for p, m in model.items()}
            answer['target_points'] = entry['target_points']
        return answer


@lru_cache(maxsize=1)
def default_predictor():
    return Predictor()


def predict_occupancy(payload):
    return default_predictor().predict(payload, 'occupancy')


def predict_temperature(payload):
    return default_predictor().predict(payload, 'temperature')
