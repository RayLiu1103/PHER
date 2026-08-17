# PHER
Code for paper "Hierarchical and Permutation-Invariant Feature Transformation Learning via Policy-Guided Embedding Search"

## Installation
`conda` virtual environment is recommended. 
```
conda create -n pher python=3.10
conda activate pher
pip install -r requirements.txt
```
## Training Pipeline
We provide a one-click script to train the full PHER pipeline (TLT → LCM → fine-tuning → RL search):

```
python run_all.py --task_name spectf --gpu 0
```
You may adjust training epochs:

```
python run_all.py --task_name higgs --gpu 0 --tlt_epochs 100 --lcm_epochs 800 --finetune_epochs 50 --ppo_epochs 20
```
