<div align="center">

# 🚗 DriverSense — ADAS Drowsiness Safe-Stop System

**An end-to-end Advanced Driver Assistance System (ADAS) for drowsiness detection and autonomous safe-stop,  
simulated inside the CARLA autonomous driving environment.**

[![Python](https://img.shields.io/badge/Python-3.7%20%7C%203.10-blue?logo=python)](https://www.python.org/)
[![CARLA](https://img.shields.io/badge/CARLA-0.9.15-orange?logo=unrealengine)](https://carla.org/)
[![PySide6](https://img.shields.io/badge/UI-PySide6-green)](https://doc.qt.io/qtforpython/)
[![License](https://img.shields.io/badge/License-Academic-lightgrey)](LICENSE)

---

> **PFA — Projet de Fin d'Études**  
> Real-time drowsiness detection + finite-state machine safe-stop sequence  
> fully integrated with the CARLA simulator.

</div>

---

## 📋 Table of Contents

1. [Project Description](#-project-description)
2. [Dataset — BDD100K](#-dataset--bdd100k)
3. [CARLA Simulator](#-carla-simulator)
4. [System Architecture](#-system-architecture)
5. [Key Screenshots](#-key-screenshots)
6. [Models & Results](#-models--results)
7. [Tools & Technologies](#-tools--technologies)
8. [Local Installation](#-local-installation)
9. [How to Launch (without .bat)](#-how-to-launch-without-bat)
10. [Project Structure](#-project-structure)

---

## 📖 Project Description

**DriverSense** is a real-time ADAS prototype that monitors the driver's state and autonomously executes a safety manoeuvre when drowsiness is confirmed. The system integrates:

| Component | Role |
|---|---|
| **Drowsiness Detector** | Webcam + dlib EAR (Eye Aspect Ratio) with dual-gate EWMA confirmation |
| **Road Detector** | YOLOv8 (BDD100K-trained) for object detection + CLRNet for lane detection |
| **RF-DETR** | Transformer-based real-time object detector (experimental branch) |
| **FSM Brain** | Automotive-grade Finite State Machine orchestrating the full safe-stop sequence |
| **CARLA Bridge** | Real-time two-way Python API bridge to the CARLA simulator |
| **PySide6 GUI** | Live multi-panel dashboard with ADAS status, video feeds, and telemetry |

**Safe-Stop Sequence:**
```
Driver Awake → Drowsiness Suspected → Drowsiness Confirmed (5 s)
  → AUTOPILOT takeover → Lane 3→2→1 → Gradual Brake → Full Stop + Hazard Lights
```

---

## 🗄️ Dataset — BDD100K

> **BDD100K** is the largest open driving video dataset for multi-task learning.

- 🔗 **Official site & download:** [https://bdd-data.berkeley.edu/](https://bdd-data.berkeley.edu/)
- 100 000 HD driving videos, 10 tasks (detection, segmentation, lane marking, etc.)
- **Used in this project for:**
  - Training the YOLOv8 object detector (vehicles, pedestrians, traffic signs)
  - Training / fine-tuning the RF-DETR detector
  - CLRNet lane-detection evaluation

<div align="center">

| Sample Frame | Ground-Truth Annotation |
|---|---|
| ![BDD100K frame](resultat/b1d0a191-2ed2269e.jpg) | ![BDD100K GT](resultat/gt_b1c66a42-6f7d68ca.jpg) |

</div>

---

## 🏙️ CARLA Simulator

> CARLA is an open-source simulator for autonomous driving research.

- 🔗 **Official site & download:** [https://carla.org/](https://carla.org/)
- 🔗 **GitHub releases:** [https://github.com/carla-simulator/carla/releases](https://github.com/carla-simulator/carla/releases)

**Version used:** CARLA **0.9.15**

**This project requires CARLA to be installed separately.**  
Download the Windows package from the GitHub releases page above, extract it, and launch `CarlaUE4.exe` before starting the system.

---

## 🏗️ System Architecture

The system follows a **publisher-subscriber** microservice architecture using **ZMQ** sockets for inter-process communication.

```
┌──────────────────────────────────────────────────────────────────────┐
│                         CARLA Simulator                              │
│              (CarlaUE4.exe — TCP :2000)                              │
└─────────────────────────┬────────────────────────────────────────────┘
                          │ Python CARLA API
          ┌───────────────▼───────────────┐
          │       carla_bridge.py         │  ← ZMQ PUB :5557 (commands)
          │  Vehicle control + telemetry  │  → ZMQ PUB :5559 (status)
          └───────────────────────────────┘
                          │
          ┌───────────────▼───────────────┐
          │  carla_camera_publisher.py    │  → ZMQ PUB :5558 (frames + metrics)
          │  Spawns cameras on ego vehicle│
          └───────────────────────────────┘
                          │ ZMQ frames
┌─────────────────────────▼────────────────────────────────────────────┐
│                        main.py  (GUI process)                        │
│                                                                      │
│  ┌─────────────┐   ┌────────────────┐   ┌──────────────────────┐   │
│  │  Drowsiness │   │  Road Detector │   │  FSM State Machine   │   │
│  │  Detector   │   │  (YOLO+CLRNet) │   │  (safe-stop brain)   │   │
│  │  dlib EAR   │   │  background    │   │  9 states / 100 ms   │   │
│  │  EWMA dual  │   │  thread        │   │  tick                │   │
│  │  gate       │   └────────────────┘   └──────────────────────┘   │
│  └─────────────┘                                                     │
│                                                                      │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │             PySide6 Dashboard (driversense.ui)               │   │
│  │  Driver cam │ Road cam │ ADAS panel │ Telemetry │ Eye crops  │   │
│  └──────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────┘
```

### ZMQ Socket Map

| Socket | Port | Direction | Content |
|--------|------|-----------|---------|
| CMD PUB | 5557 | GUI → Bridge | JSON commands (MANUAL_CONTROL, BRAKE, etc.) |
| FRAME PUB | 5558 | Camera → GUI | JPEG frames + metric JSON |
| STATUS PUB | 5559 | Bridge → GUI | JSON FSM phase, speed, lane info |

### FSM States

```
NORMAL → DROWSINESS_SUSPECTED → DROWSINESS_CONFIRMED_ALERT
  → KEEP_LANE_SLOWDOWN → CHECK_RIGHT_LANE → CHANGE_ONE_LANE_RIGHT
  → REPEAT_TO_RIGHTMOST → GRADUAL_BRAKE → STOPPED_HAZARD
```

---

## 📸 Key Screenshots

### System Interface
![Annotated Interface](resultat/interface_annotee.png)

### Initial CARLA Scene
![CARLA Scene](resultat/carla_scene_initiale.png)

### Drowsiness Confirmed
![Drowsiness Confirmed](resultat/drowsiness_confirmed.png)

### Safe Stop in Progress
![Safe Stop](resultat/safe_stop_progress.png)

### FSM State Diagram
![FSM Diagram](resultat/05_fsm_diagram.png)

### Architecture Overview
![Architecture 1](resultat/arch1.png)
![Architecture 2](resultat/arch2.png)

### Qualitative Detection Results (4 Models)
![Qualitative Results](resultat/qualitative_real_scene_4_models.jpg)

### RF-DETR Test
![RF-DETR Test](resultat/Rfdeter_test.png)

---

## 🤖 Models & Results

### 📥 Model Download Links

> **The model weights are NOT included in this repository** (too large for git).  
> Download them from Google Drive and place them in the correct directories.

| Model | Description | Download |
|-------|-------------|----------|
| **CLRNet** `culane_r18.pth` | Lane detection backbone (ResNet-18, CULane) | [⬇️ Download CLRNet](https://drive.google.com/file/d/18xLv2Vdbvc7_nIh9tkmNkV8w11_bQOMB/view?usp=sharing) |
| **dlib** `shape_predictor_68_face_landmarks.dat` | 68-point facial landmark model for EAR | [⬇️ Download dlib model](https://drive.google.com/file/d/1th99LZbMbm2Ts0HyNsRvtqZY7xNNJQSj/view?usp=sharing) |
| **RF-DETR** `best.pt` | Real-time transformer object detector (BDD100K) | [⬇️ Download RF-DETR](https://drive.google.com/file/d/11kyRL9JkUCMgd8l76b5rKJ14kscd2z-O/view?usp=sharing) |

**After downloading, place the files as follows:**

```
projet_finale/
├── road/
│   └── culane_r18.pth                        ← CLRNet checkpoint
└── drowsiness/
    └── models/
        └── shape_predictor_68_face_landmarks.dat  ← dlib landmark model

# RF-DETR best.pt → set path in road/yolo_detector.py → YOLO_PATH
```

---

### 📊 Training Results

#### Object Detection (RF-DETR / YOLOv8 on BDD100K)

| Metric | Value |
|--------|-------|
| mAP@0.5 | See chart |
| Precision | See chart |
| Recall | See chart |

![Evaluation Figure](resultat/EVALUATION%20FIG.png)
![Score](resultat/score.png)

#### Training Curves

![Train/Val Loss](resultat/Train%20loss%20et%20Validation%20loss%20vs%20%C3%89poque.png)
![Precision/Recall/F1](resultat/Precision%2C%20Recall%20et%20F1-score%20vs%20%C3%89poque.png)

#### RF-DETR Confusion Matrix
![Confusion Matrix](resultat/rfdetr_confusion_matrix_normalized.png)

#### RF-DETR Fit
![RF-DETR Fit](resultat/rfdetr_fit.png)

---

## 🛠️ Tools & Technologies

| Category | Technology | Version |
|----------|-----------|---------|
| **Simulation** | CARLA Simulator | 0.9.15 |
| **UI Framework** | PySide6 (Qt for Python) | ≥ 6.5 |
| **Deep Learning** | PyTorch | ≥ 2.0 |
| **Object Detection** | Ultralytics YOLOv8 | ≥ 8.0 |
| **Object Detection** | RF-DETR (transformer) | — |
| **Lane Detection** | CLRNet (culane_r18) | — |
| **Drowsiness** | dlib + EAR + EWMA | ≥ 19.24 |
| **Computer Vision** | OpenCV | ≥ 4.8 |
| **Messaging / IPC** | ZeroMQ (pyzmq) | ≥ 25.0 |
| **Dataset** | BDD100K | — |
| **Language** | Python | 3.7 / 3.10 |
| **Environment** | Anaconda / venv | — |

---

## 💻 Local Installation

### Prerequisites

- **Windows 10/11** (tested)
- **CARLA 0.9.15** installed ([download here](https://github.com/carla-simulator/carla/releases))
- **Python 3.10** (for the UI/ML stack) — via [Anaconda](https://www.anaconda.com/) or system Python
- **Python 3.7** (for the CARLA bridge, because CARLA 0.9.15 ships a Python 3.7 egg)
- **Git**

---

### Step 1 — Clone the repository

```bash
git clone https://github.com/<your-username>/DriverSense.git
cd DriverSense
```

---

### Step 2 — Create the UI virtual environment (Python 3.10)

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

Install all Python dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** `dlib` may require CMake and a C++ compiler.  
> On Windows, install Visual Studio Build Tools first, or use a pre-built wheel:  
> `pip install dlib --find-links https://github.com/jloh02/dlib/releases`

---

### Step 3 — Create the CARLA bridge environment (Python 3.7)

The CARLA Python API only works with **Python 3.7**.

```bash
# Using conda:
conda create -n carla37 python=3.7
conda activate carla37

# Install the CARLA egg (adjust path to your CARLA installation):
cd "C:\path\to\CARLA_0.9.15\WindowsNoEditor\PythonAPI\carla\dist"
pip install carla-0.9.15-cp37-cp37m-win_amd64.whl

# Or add the egg to PYTHONPATH:
# set PYTHONPATH=C:\path\to\CARLA_0.9.15\WindowsNoEditor\PythonAPI\carla\dist\carla-0.9.15-cp37-cp37m-win_amd64.egg;%PYTHONPATH%
```

---

### Step 4 — Download model weights

Download the three model files from the links in the [Models section](#-model-download-links) and place them as described.

---

### Step 5 — Configure CLRNet

CLRNet requires its own repository cloned alongside the project:

```bash
git clone https://github.com/Turoad/CLRNet.git
```

Update the paths at the top of `road/yolo_detector.py`:

```python
CLRNET_REPO = r"C:\path\to\CLRNet"
CLRNET_CFG  = r"C:\path\to\CLRNet\configs\clrnet\clr_resnet18_culane.py"
CLRNET_CKPT = r"C:\path\to\projet_finale\road\culane_r18.pth"
```

---

## 🚀 How to Launch (without .bat)

> Open **three separate terminals** and run the commands in order.

### Terminal 1 — CARLA Bridge (Python 3.7 env)

```bash
# Activate the CARLA Python 3.7 environment
conda activate carla37

# Launch CarlaUE4.exe FIRST and wait for the map to fully load, then:
python carla/carla_bridge.py
```

### Terminal 2 — Camera Publisher (Python 3.7 env)

```bash
conda activate carla37
python carla/carla_camera_publisher.py
```

### Terminal 3 — Main GUI (Python 3.10 / UI venv)

```bash
# Activate the UI virtual environment
venv\Scripts\activate       # Windows
# or: source venv/bin/activate  (Linux/macOS)

python main.py
```

> **Keyboard controls in the GUI:**
> | Key | Action |
> |-----|--------|
> | `↑` | Throttle (forward) |
> | `↓` | Brake / Reverse |
> | `←` `→` | Steer left / right |
> | `Space` | Hand brake |
> | `R` | Reset scene |
> | `M` | Return to Manual mode |

---

## 📁 Project Structure

```
projet_finale/
│
├── main.py                         # Entry point — launches the PySide6 GUI
│
├── requirements.txt                # Python dependencies (UI + ML stack)
├── .gitignore
│
├── carla/                          # CARLA bridge (Python 3.7)
│   ├── carla_bridge.py             # Vehicle control & FSM command receiver
│   ├── carla_camera_publisher.py   # Camera spawner & ZMQ frame publisher
│   ├── carla_client.py             # Lightweight CARLA client helper
│   ├── optimize_world.py           # World optimisation script
│   └── spawn_traffic.py            # NPC traffic spawner
│
├── drowsiness/                     # Drowsiness detection module
│   ├── detector.py                 # EAR + EWMA dual-gate detector
│   └── models/
│       └── shape_predictor_68_face_landmarks.dat  ← (download separately)
│
├── road/                           # Road perception module
│   ├── yolo_detector.py            # YOLOv8 + CLRNet integrated detector
│   └── culane_r18.pth              ← (download separately)
│
├── fsm/
│   └── state_machine.py            # 9-state ADAS FSM
│
├── gui/
│   ├── main_window.py              # Qt main window — ZMQ, timers, rendering
│   └── driversense.ui              # Qt Designer UI layout
│
├── config/
│   └── config.yaml                 # System configuration
│
├── assets/                         # Logo and UI assets
│
└── resultat/                       # Screenshots & evaluation results
    ├── arch1.png … arch6.png       # Architecture diagrams
    ├── 05_fsm_diagram.png          # FSM state diagram
    ├── interface_annotee.png       # Annotated GUI screenshot
    ├── drowsiness_confirmed.png    # Drowsiness confirmation state
    ├── safe_stop_progress.png      # Safe-stop sequence screenshot
    ├── EVALUATION FIG.png          # mAP / metric charts
    ├── rfdetr_confusion_matrix_normalized.png
    ├── Train loss et Validation loss vs Époque.png
    └── Precision, Recall et F1-score vs Époque.png
```

---

<div align="center">

**DriverSense** — PFA Project · 2025–2026

</div>
