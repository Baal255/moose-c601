# Data

`measurements/` holds the readings that two sensor nodes wrote to their SD cards in the lab from 16 to 27 October 2026, one row every 30 seconds. Each row ends with a CRC32 checksum. The N02 files were recovered from a card whose files had been deleted, and every recovered row passed its checksum.

| Column | Meaning |
|---|---|
| `epoch` | time in seconds, UTC |
| `t0`, `h0`, `q0` | temperature (°C), relative humidity (%) and quality code of channel 0. A quality code of 0 means valid. |
| `t1`, `h1`, `q1` | the same for channel 1 |
| `mq0_mv`, `mq1_mv` | raw gas sensor voltage in mV. It is not a CO₂ concentration. |
| `heat_s` | how long the gas sensor heater has been on |

`synthesis/generate_mq_synthetic.py` keeps the real timestamps, temperature and humidity, and simulates the gas signal and occupancy for 12 scenarios. It writes about 200 MB to `data/synthetic/`, which is not stored in Git.
