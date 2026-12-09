# drone-sim-env

A lightweight drone simulation environment with USB transmitter input and a web-based 3D flight simulator.

## Install

Run the following commands from the project root (`drone-sim-env/`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r drone_web_app/requirements.txt
```

## Usage

Activate the virtual environment and start the simulator at 100 Hz.

```bash
source .venv/bin/activate
python drone_web_app/web_app.py --hz 100
```

Open http://127.0.0.1:8767 in your browser.

Connect your transmitter via USB and select USB Joystick mode.
