# Hierarchical and Permutation-Invariant Feature Transformation Learning via Policy-Guided Embedding Search

## Basic info:
This is the release code for :
[Hierarchical and Permutation-Invariant Feature Transformation Learning via Policy-Guided Embedding Search](https://arxiv.org/abs/2609.10225) \(PHER\)
which is accepted by CIKM 2026!

Paper (ACM DL): https://doi.org/10.1145/3799682.3840882

![PHER framework](images/framework.png)


Recommended Bib:
```
@inproceedings{10.1145/3799682.3840882,
author = {Liu, Rui and Zhe, Tao and Huang, Yanyong and Guria, Sankha Narayan and Luo, Xiao and Fan, Wei and Fu, Yanjie and Wang, Dongjie},
title = {Hierarchical and Permutation-Invariant Feature Transformation Learning via Policy-Guided Embedding Search},
year = {2026},
isbn = {9798400725395},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3799682.3840882},
doi = {10.1145/3799682.3840882},
booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
pages = {3225–3234},
numpages = {10},
keywords = {automated feature transformation, hierarchical representation learning, reinforcement learning},
location = {Rome, Italy},
series = {CIKM '26}
}
```

***
## Paper Abstract
Feature transformation improves predictive performance on tabular data by constructing informative abstractions from raw features. Recent generative approaches encode transformation knowledge into continuous embedding spaces for efficient exploration of candidate strategies, but face three key limitations: 1) overlooking hierarchical relationships between low-level features, operations, and high-level abstractions; 2) enforcing order-sensitive embeddings on inherently permutation-invariant transformation sequences, introducing systematic bias; and 3) relying on gradient-based search ill-suited to non-convex transformation spaces. We propose a framework with two complementary components. First, a permutation-invariant hierarchical module captures interactions across features, operations, and abstraction levels, with a self-attention pooling mechanism that maps semantically equivalent structures to consistent embeddings aligned with downstream performance. Second, a policy-guided multi-objective reinforcement learning strategy initializes search from empirically strong seeds and jointly optimizes predictive accuracy and transformation efficiency. Extensive experiments on diverse tabular benchmarks demonstrate the effectiveness and robustness of our framework against strong baselines.
***


## How to run:
### Step 1: Download the code and dataset:
```
git clone git@github.com:RayLiu1103/PHER.git
```
then:
```
follow the instruction in README.md in `/data/history/` to get the dataset
```

### Step 2: Installation
`conda` virtual environment is recommended.
```
conda create -n pher python=3.10
conda activate pher
pip install -r requirements.txt
```

### Step 3: Training Pipeline
We provide a one-click script to train the full PHER pipeline (TLT → LCM → fine-tuning → RL search):

```
cd code/models
python run_all.py --task_name spectf --gpu 0
```
You may adjust training epochs:

```
python run_all.py --task_name higgs --gpu 0 --tlt_epochs 100 --lcm_epochs 800 --finetune_epochs 50 --ppo_epochs 20
```
