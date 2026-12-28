# MOOSE: machine learning and control for a multi-zone air-conditioned room

MOOSE is a team capstone project at Universitas Gadjah Mada (2026). It reads the temperature of a computer lab at a few points, estimates the points that have no sensor, and sends setpoint commands to five split air conditioners.

This repository holds my part of the project: where to put the sensors, the temperature and occupancy models, and the control logic that uses them.

![Sensor node N02 during installation in the lab](docs/images/node-n02.jpg)

## Results at a glance

| Question | Result | Measured on |
|---|---|---|
| Which two of four positions tell the most about the room? | The two middle positions, S2 and S3. They stay best in all 128 perturbed models. | Room model |
| Can two sensors replace four? | Error of 0.048 °C against 0.065 °C for a simple baseline | 13,497 real pairs, 14 to 16 November, room mostly empty |
| Does that hold with people in the room? | Not reliably. The error at P2 rose to 0.481 °C. | Live session, 20 November |
| Can a gas sensor tell how full the room is? | Not yet. Balanced accuracy is 54%, and the middle class is almost never found. | Simulated labels |

## How it works

```mermaid
flowchart LR
    subgraph Room
        S["Sensor nodes N01 and N02<br/>temperature, humidity, gas"]
        AC["Five split air conditioners"]
    end
    S -- "MQTT, every 30 s" --> B["BEMS backend<br/>checks and stores readings"]
    B --> E["Soft sensor<br/>residual XGBoost"]
    B --> T["Representative<br/>temperature"]
    E --> T
    T --> F["State machine<br/>with hysteresis"]
    F -- "infrared command" --> AC
    AC -. "cools" .-> S
```

### 1. Sensor placement

The room is modelled as four zones in a row that exchange heat with each other. The observability Gramian then scores every sensor pair by the disturbance that is hardest to see. The middle pair wins at all three horizons.

![Gramian score of every sensor pair at 5, 30 and 120 minutes](docs/images/sensor-placement.png)

Code: [`analysis/sensor_placement.py`](analysis/sensor_placement.py). The numbers come from the early 13 × 6 × 3 m room model, so they rank positions and do not predict sensor error.

### 2. Soft sensor for temperature

The two nodes recorded four channels every 30 seconds. The sharp drop below is an afternoon class with the air conditioners on.

![Four temperature channels on one day of recording](docs/images/four-channels-one-day.png)

The November model reads P1 and P3 and estimates P2 and P4. XGBoost learns only the residual, which is the gap between the real reading and the mean of the two inputs plus a fixed offset.

![Error of the soft sensor and the baseline on validation and test days](docs/images/soft-sensor-error.png)

The first version, from October, estimated the points in the other direction and lost to the baseline (0.468 °C against 0.234 °C). The later version uses the residual design described above. The October package is the one stored in [`estimator/`](estimator/). The November weights are part of the team backend and are not in this repository.

### 3. Occupancy from a gas sensor

Nobody counted people during the recordings, so the labels come from [12 simulated scenarios](data/synthesis/generate_mq_synthetic.py). The model separates an almost empty room from a full one, but it calls nearly every medium case high.

![Confusion matrix of the occupancy model](docs/images/occupancy-confusion.png)

### 4. Control

```mermaid
stateDiagram-v2
    [*] --> monitoring
    monitoring --> comfort: first valid cycle
    comfort --> cooling_required: too warm for long enough
    cooling_required --> comfort: back inside the band
    comfort --> reduce_cooling: too cold for long enough
    reduce_cooling --> comfort: back inside the band
    comfort --> failsafe: no valid sensor or broker lost
    failsafe --> monitoring: data valid again
```

The state machine waits for a condition to last before it acts, and it leaves a gap between commands. The diagram leaves out `hold_empty` and `hold_occupied`, two states that use occupancy. From any state, invalid data leads to `failsafe`. In the team's simulation, the occupancy policy cut compressor time from 16.00 to 12.75 hours, while the share of time in the comfort band fell from 74.15% to 69.07%. No electricity saving has been measured.

![Dashboard of the team's building management system](docs/images/bems-dashboard.png)

## Repository layout

```
analysis/       sensor placement with the observability Gramian
estimator/      temperature and occupancy models, FastAPI service, tests, model card
data/
  measurements/ temperature, humidity and gas recordings from the lab, 16 to 27 October 2026
  synthesis/    generator for the simulated gas and occupancy data
bukti/          evidence files cited by my report, in Indonesian, with paths kept as cited
docs/           figures and the script that draws them
tests/          tests for the sensor placement
```

## Run it

Python 3.13 is recommended.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r estimator/requirements-lock.txt

python analysis/sensor_placement.py                    # ranks the sensor pairs
python -m pytest tests                                 # placement tests
cd estimator && python -m pytest                       # model and API tests
python demo.py                                         # one prediction for each model
python -m uvicorn app:app --port 8000                  # API at http://127.0.0.1:8000/docs
```

To rebuild the occupancy data and train everything again, from the repository root:

```bash
pip install reportlab pypdfium2
python data/synthesis/generate_mq_synthetic.py --no-zip
cd estimator && python train.py --new-run
```

I repeated this on Linux. The kNN and logistic regression scores came out identical. The XGBoost scores moved slightly (0.458 °C instead of 0.468 °C for the selected temperature model), and logistic regression replaced XGBoost as the selected occupancy model.

The full numerical analysis for my report is in [`bukti/C601_Analisis_Numerik.ipynb`](bukti/C601_Analisis_Numerik.ipynb).

## Who did what

I worked on the room model, sensor placement, the design of the estimators, the concept and evaluation of the control policy, and the servo angles. The estimator code was written with AI assistance. My teammates built the node hardware and firmware, the communication layer, and the BEMS backend and dashboard. Their files in [`bukti/rujukan`](bukti/rujukan/) are there only because my report refers to them.
