# A-03 estimator, version 1 (28 October 2026)

Two prototype models behind one small API.

| Task | Input | Output | Trained on |
|---|---|---|---|
| Temperature | last 10 readings of N01 channel 1 and N02 channel 1 | temperature at N01 channel 0 and N02 channel 0 | real recordings |
| Occupancy | last 10 gas, temperature and humidity readings of N01 channel 0 | `low`, `medium` or `high` | real environment with simulated occupancy |

Readings must be 30 seconds apart, in order, with no gap. When the input is incomplete the service returns `null` and a reason. It never fills gaps with guesses.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | is the model loaded |
| GET | `/models` | all 58 stored configurations with their scores |
| POST | `/predict/temperature` | estimated temperature in °C |
| POST | `/predict/occupancy` | relative occupancy class |

Complete requests and responses are in [`examples/`](examples/).

## Files

| Path | Content |
|---|---|
| `a03/features.py` | builds and checks the input window, shared by training and serving |
| `a03/inference.py` | loads the stored models and predicts |
| `train.py` | training, model selection on validation days, evaluation on test days |
| `models/` | stored models and `registry.json` |
| `reports/` | scores, splits and test predictions |
| `MODEL_CARD.md`, `HASIL_DAN_INTEGRASI.md` | model card and full results, in Indonesian |

Model selection used the validation day only. On the test days the temperature model lost to the simple baseline (0.468 °C against 0.234 °C). Use it as a prototype, not as a replacement for a sensor.
