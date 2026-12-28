"""Offline smoke demo using the same predictor as HTTP."""
from pathlib import Path
import json
from a03.inference import Predictor

if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    predictor = Predictor()
    for task in ('occupancy', 'temperature'):
        payload = json.loads((root/f'examples/{task}_input.json').read_text(encoding='utf-8'))
        print(json.dumps(predictor.predict(payload, task), indent=2))
