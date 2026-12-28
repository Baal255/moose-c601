"""Run: python -m uvicorn app:app --host 127.0.0.1 --port 8000"""
from typing import Any
from fastapi import FastAPI, HTTPException
from a03.inference import default_predictor
from a03.features import InputError

app = FastAPI(title='A-03 AI prototype', version='1.0.0',
              description='MQ occupancy simulation prototype and measured-temperature virtual sensors. No AC actuator commands.')


@app.get('/health')
def health():
    p = default_predictor()
    return {'status': 'ok', 'model_count': len(p.registry['models']), 'defaults': p.registry['defaults']}


@app.get('/models')
def models():
    p = default_predictor()
    return {'defaults': p.registry['defaults'], 'models': p.registry['models']}


def run(payload, task):
    try:
        return default_predictor().predict(payload, task)
    except InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post('/predict/occupancy')
def occupancy(payload: dict[str, Any]):
    return run(payload, 'occupancy')


@app.post('/predict/temperature')
def temperature(payload: dict[str, Any]):
    return run(payload, 'temperature')
