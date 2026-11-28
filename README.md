# micmon

Indicative environmental noise monitor following Costa Rica Decreto Ejecutivo 44486-S
("Reglamento para el control del ruido ambiental"). It is **not** a Class 1/2 IEC 61672-1
sound level meter and its readings have no legal validity (Art. 20).

## What it measures
- LAeq over continuous 15-minute intervals (Art. 34 b) and per day/night period (Art. 21)
- L10 / L50 / L90 (L90 as ambient level, Art. 33), Fast/Slow max/min, LCpeak
- A, C and Z weighting; 1/3-octave and octave band levels from 25 Hz
- Table 1 limits per receiving zone, with Art. 16 penalties
- Admin web UI on `:8080` (settings, calibration, timed measurements)
- Read-only public view on `127.0.0.1:8081`, published through a Cloudflare tunnel

## Hardware

| Part | Status | Notes |
|---|---|---|
| Orange Pi, Allwinner A733, 4 GB (micnode-01) | In use | Armbian/Orange Pi OS, Ethernet or Wi-Fi |
| Superlux ECM999U (USB, 10 Hz–20 kHz) | In use | Frequency-response correction from Superlux's curve; gain pinned at 20 |
| Raspberry Pi (2 B or newer) | Planned | Any Linux SBC with ALSA works; set `MICMON_DEVICE` |
| INMP441 I2S MEMS microphone | Planned | Needs an I2S overlay; datasheet response ~60 Hz–15 kHz, so it under-reads bass below ~60 Hz. Needs its own calibration offset. |
| GT-U7 GPS (NEO-6M compatible, USB + PPS) | Planned | For µs time sync between nodes: wire PPS to a GPIO (`pps-gpio`) and use chrony. USB alone gives only ~ms timing. |

## Calibration
Readings are dBFS until a calibration offset is set (dB SPL = dBFS + offset, Art. 32.3).
Methods: 94 dB / 1 kHz acoustic calibrator (preferred), reference sound level meter, or phone app (approximate).
The offset is only valid at the gain it was taken at.

micnode-01 (28 Nov 2026): offset 105.2 dB at gain 20, from an iPhone meter app against pink noise at
57.5 and 60.2 dB(A) (agreement within 0.15 dB). Noise floor ≈ 36 dB(A). Provisional (±2 dB) until
checked with an acoustic calibrator.

## Files
- `micmon.py` – capture, analysis, web server
- `index.html` – web UI
- `mic-cal.txt` – Superlux ECM999U frequency-response curve (not in this repo: download the ECM999U response file from Superlux and save it as `mic-cal.txt`; without it micmon runs with no response correction)
- `config.json` – zone, penalties, gain, calibration
- `deploy/micmon.service` – systemd unit

Runtime data (`intervals.jsonl`, `period.json`) is not in git.

## License
MIT, see `LICENSE`.
