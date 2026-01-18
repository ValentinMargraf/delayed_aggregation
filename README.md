# Repository for Experimental Results

This repository contains the code and data used for the experiments reported in the paper Imprecise Acquisitions in Bayesian Optimization.  
All identifying information (e.g., author names, affiliations, and institution-specific details) has been removed to preserve anonymity.

---

## 🔬 Overview

This repository provides:

- Implementations of the methods described in the paper  
- Experiment scripts for running synthetic and real-world tests  
- Evaluation routines for reproducing figures and metrics

Experiments can be reproduced using the provided configurations and instructions below.

---

## ⚙️ Requirements

- **Python** >= 3.10  
- Dependencies are listed in `requirements.txt`  

Install all dependencies via:

```bash
pip install -r requirements.txt
```


## ▶️ Running Experiments

Low-dimensional synthetic test functions

```bash
python experiments/synth_func_experimenter.py 
```

High-dimensional synthetic test functions

```bash
python experiments/high_dim_synth_func_experimenter.py 
```

Real-world test functions (e.g., HPO tasks)

```bash
python experiments/hpo_func_experimenter.py 
```

Notes:
The results will be stored in a database using the py_experimenter. To this end, a database connection needs to be specified in the config files in 
```
experiments/configs
```
For further information, please consider the py_experimenter documentation https://tornede.github.io/py_experimenter/

---

## 📈 Evaluation

To evaluate methods and generate the plots from the paper, use the following Jupyter notebooks:
```bash
eval_gp.ipynb
eval_botorch.ipynb
eval_high_dim_botorch.ipynb
eval_hpo.ipynb
```
Evaluation metrics and visualizations will be stored in ```../figs```.

---

## 🔒 Anonymization Notes

- All references to institutions, datasets with identifiable origins, or personal identifiers have been removed or replaced with placeholders.  
  - This repository is intended solely for **anonymous peer review** and will be updated with attribution upon acceptance.

---

