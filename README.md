# Embodied Neurocomputation

Embodied Neurocomputation is a standardised framework for interacting with biological neural networks (BNN). It describes how digital inputs are encoded as electrical stimulation, transformed by the biological neurons, decoded to digital outputs. Feedback is a special type of encoding that encourages BNNs to adapt towards task relevant input and output mappings. In our [paper](https://doi.org/10.48550/arXiv.2605.13315), we apply this framework to a simulated grid-world navigation task in which an agent follows an odor-like gradient toward a goal and tested 1,296 encoding parameter combinations using an automated hyperparameter optimisation framework across 26 distinct biological neural cultures to understand whether certain parameters are more helpful for task performance.

<div style="max-width: 450px; margin: auto">
    <img src="figs/framework.svg">
</div>

This repository contains the [source code](#source-code) for the implementation used in the study and describes the associated [dataset](#dataset). See below for more details.


## Citation

If you use this code or dataset in your research, please cite:

```bibtex
@article{zhou2026embodied,
  title   = {Embodied Neurocomputation: A Framework for Interfacing Biological Neural Cultures with Scaled Task-Driven Validation},
  author  = {Zhou, Johnson and Tanneberg, Daniel and Habibollahi, Forough and Loeffler, Alon and Lawson, Kiaran and Baccetti, Valentina and Abu-Bonsrah, Kwaku Dad and Desouza, Candice and Doensen, Finn and Watmuff, Bradley and others},
  journal = {Advances in Neural Information Processing Systems},
  year    = {2026},
}
```


## Source Code

The navigation task is implemented as a [Gymnasium](https://gymnasium.farama.org/) compatible environment operating within the [CL-API applications framework](https://docs.corticallabs.com/cl/app).  It can be run both locally or on the CL1 device as per instructions below.

### Run Locally

Prepare a Python virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run with the CL-SDK simulator with recordings going to `./outputs`:
```bash
python3 -m cl.app.run . default.json ./outputs
```

Run in accelerated time mode as an in-silico control (optionally with seed 42):
```bash
CL_SDK_ACCELERATED_TIME=1 CL_SDK_RANDOM_SEED=42 CL_SDK_REPLAY_START_OFFSET=0 \
    python3 -m cl.app.run . default.json ./outputs
```


### Run on CL1

Prepare and pack the application:
```bash
python3 -m cl.app.pack .
```

Then, drag and drop the packed `zip` file into the Application installer on the CL1.

### Run with Human Control

```bash
python3 human_agent.py --layout lvl_01 --max-steps 30 --seed 123
```


## Dataset

The dataset comprises HDF5 recordings from navigation experiments, media controls, and baseline activity assays of neural cultures. The experiments were conducted as an automated hyperparameter optimization using [Optuna](https://optuna.org/) with one optimization trial run simultaneously on multiple CL1 devices, each containing a distinct neural culture.  The [manifest](#manifest) describes trial level information and the associated recording path in the dataset. 

Please refer to the [Get to Know a Dataset: Embodied Neurocomputation](notebooks/example.ipynb) notebook for an interactive walkthrough of the manifest and data.

The dataset can be accessed from:
```
TBD
```

### Manifest

The `manifest.csv` contains trial, device and episode rows for Optuna studies and contains the following columns:

- `stage`: Experimental stage, such as `stage-1` or `stage-2`.
- `group`: Study or recording group within the stage. Please refer to the [notebook](notebooks/example.ipynb).
- `trial_number`: Optuna trial number within the study.
- `trial_state`: State of the Optuna trial, such as `COMPLETE` or `FAIL`.
- `system_id_chip_id`: Combined CL1 system and chip identifier.
- `episode_number`: Zero-based episode index within the trial.
- `max_encoding_frequency_hz`: Maximum input encoding stimulation frequency in hertz.
- `min_encoding_frequency_hz`: Minimum input encoding stimulation frequency in hertz.
- `pacing_type`: Stimulation pacing category, such as `burst` or `silent`.
- `steps_per_feedback`: Number of game steps between feedback events.
- `stim_current_uA`: Stimulation current in microamperes.
- `stim_pulsewidth_usec`: Stimulation pulse width in microseconds.
- `ticks_per_second`: Number of application ticks per second.
- `ticks_per_step`: Number of application ticks per game step.
- `trial_total_reward`: Per-device trial reward from the source results.
- `episode_total_reward`: Total reward for the episode.
- `recording_path`: Path to the HDF5 recording relative to dataset root.

Fields are blank when they are not applicable or the corresponding information is unavailable.

### Data Layout

The HDF5 recordings are organised by recording type, experimental stage, and CL1 system and chip. The dataset root has the following structure:

```text
data/
├── experiment/
│   ├── stage-01/<system-id>_<chip-id>/<recording>.h5
│   └── stage-02/<system-id>_<chip-id>/<recording>.h5
├── media-control/
│   └── stage-02/<system-id>_<chip-id>/<recording>.h5
└── culture-baseline/
    └── stage-02/<system-id>_<chip-id>/<activity-assay-recording>.h5
```

- `experiment/`: Recordings from navigation experiments with biological neural cultures.
- `media-control/`: Recordings from the matched media controls used in stage 2.
- `culture-baseline/`: Baseline activity assay recordings from neural cultures used in stage 2.

The `stage-01` and `stage-02` directories correspond to `stage-1` and `stage-2` in the manifest. Each `<system-id>_<chip-id>` directory identifies the CL1 system and chip used for the recording. Use the manifest's `recording_path` to locate each available recording relative to the dataset root.