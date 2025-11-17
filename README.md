
# Learning, sleep replay, and consolidation of contextual fear memories: A neural network model

**Authors**: Lars Werne et al. (2024-2025)

**Citation**: *(Manuscript currently under review)*

## Overview

This repository contains the Python implementation of the neural network model presented in our manuscript, exploring the computational mechanisms underlying fear memory formation, consolidation, extinction, and renewal. The model integrates Bayesian Confidence Propagation Neural Networks (BCPNNs), k-Winner-Takes-All (kWTA) networks, and novel binary activation modules to simulate learning and memory processes in cortical and amygdala circuits.

### Model Structure

- **BCPNN Modules**: Represent cortical computations with soft competition dynamics.
- **kWTA Modules**: Enforce hard competition to maintain sparse population activity.
- **Binary Modules**: Used for valence-coding amygdala neurons with binary activation.
- **Threshold Cells**: Single units with a sigmoidal activation function.

## Repository Contents

- `model/`: Contains the neural network classes defining modules (`BCPNN`, `kWTA`, `BinaryModule`, `ThresholdCell`, etc.), and the model architecture (`AmygdalaEngrams` in file model.py).
- `utils/`: Helper scripts, including functions for generating patterns, computing similarity metrics, and managing simulation phases.
- `stability/`: Analyses for evaluating the robustness of our main results, as per S3 Appendix.
- `requirements.txt`: Lists required Python packages.

## Installation and Setup

### Prerequisites

Python version **3.8 or later** is recommended.

### Dependencies

To install dependencies, navigate to the project root directory and run:

```bash
pip install -r requirements.txt
```

## Usage

### Running Simulations

Navigate to the repository's root folder. You can run scripts directly from the command line, for example:

```bash
python run_simulation.py
```

Due to the way file imports are set up, the stability analyses can instead be run using, e.g.,
```bash
python -m stability.stability_generalization
```


### Reproducing Figures

To reproduce figures from the paper, execute the corresponding methods in `run_simulation.py`. Each method corresponds to a figure or analysis presented in our manuscript.
The scripts named `sim_renewal_context.py`, `toy_multi_context_extinction.py` and `sim_sleep_homeostasis.py` were added on the latest revision of our manuscript and correspond to Figure 6, Supplementary Figure S4 and Supplementary Figure S5, respectively.


## Folder Structure

```
project_root/
├── model/
│   ├── __init__.py
│   ├── model.py
│   ├── binary_module.py
│   ├── kWTA.py
│   ├── BCPNN.py
│   ├── threshold_cell.py
│   ├── feedback.py
│   └── phase.py
├── utils/
│   ├── __init__.py
│   └── util.py
├── stability/
│   ├── __init__.py
│   └── stability_common.py
│   └── stability_gen_increase.py
│   └── stability_generalization.py
│   └── stability_sefl.py
│   └── stability_sleep_disruption.py
│   └── viz_gen_increase.py
│   └── viz_generalization.py
│   └── viz_sefl.py
│   └── viz_sleep_stability.py
├── run_simulation.py
├── sim_renewal_context.py
├── sim_sleep_homeostasis.py
├── toy_multi_context_extinction.py
├── requirements.txt
├── README.md
└── LICENSE
```

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

Please cite our work when using or adapting this code for your own research.
