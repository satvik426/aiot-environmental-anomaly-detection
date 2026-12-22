# Environmental Anomaly Detection on ESP32 (AIoT Course Project)

On-device environmental anomaly detection prototype built for ESP32 (Wokwi simulation) using a DHT22 temperature/humidity sensor and an MQ2 analog gas sensor, running a Quantization-Aware Trained (QAT) `int8` Multi-Layer Perceptron directly on the microcontroller.

## Repository Structure

```text
.
├── artifacts/
│   └── metrics.json                # Reproducible benchmark and evaluation metrics
├── firmware/
│   ├── diagram.json                # Wokwi ESP32 + DHT22 + MQ2 + LEDs + Pushbutton schematic
│   ├── libraries.txt               # Wokwi Arduino library dependencies
│   ├── model_fp32.h                # Exported Float32 baseline model weights
│   ├── model_int8.h                # Exported Int8 QAT weights + Q16 fixed-point scales
│   └── sketch.ino                  # ESP32 sensing, duty cycling, MQTT telemetry, and Int8 inference
├── report/
│   ├── assets/                     # Generated plots embedded in the report
│   └── ENVIRONMENTAL-ANOMALY-DETECTION-REPORT.pdf
├── scripts/
│   ├── run_pipeline.py             # Dataset generation, Float32/PTQ/QAT training, plots, header export
│   └── verify_firmware_math.py     # Verifies Q16 fixed-point firmware header matches test accuracy
├── requirements.txt
└── wokwi.toml
```

## Quick Start & Reproducing All Results

1. Create and activate a Python virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Run the full training, PTQ/QAT quantization, evaluation, figure generation, and C header export pipeline:

```bash
python scripts/run_pipeline.py
```

3. Verify that the exported `Q16` fixed-point integer parameters in `firmware/model_int8.h` match the reported evaluation accuracy:

```bash
python scripts/verify_firmware_math.py
```

## Summary of Results (Group-Aware Unseen Session Split, 630 Test Windows)

| Model Variant    | Test Accuracy | Macro F1 | Footprint (Bytes) | Est. ESP32 Latency |
|------------------|---------------|----------|-------------------|--------------------|
| Float32 Baseline | 95.40%        | 0.9372   | 2,316 B           | 185 us             |
| PTQ Int8         | 95.24%        | 0.9348   | 696 B             | 52 us              |
| QAT Int8         | 96.67%        | 0.9552   | 696 B             | 52 us              |

## Running the Simulation in Wokwi

1. Open [Wokwi](https://wokwi.com/projects/new/esp32) (or use the Wokwi VS Code extension with `wokwi.toml`).
2. Copy `firmware/diagram.json`, `firmware/libraries.txt`, `firmware/model_int8.h`, and `firmware/sketch.ino` into the project.
3. Start the simulation, adjust the DHT22 temperature/humidity sliders or press the diagnostic button on `GPIO14` (gas stress test), and observe the Red/Green status LEDs and JSON MQTT payloads in the Serial Monitor.
