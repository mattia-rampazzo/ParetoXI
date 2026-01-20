# ParetoXI

Multi-objective optimization for football squad construction using NSGA-II.

Builds Pareto-optimal 11-player squads (4-3-3 formation) under a €50M budget constraint, balancing attacking and defensive strength using 2024-25 season data from Europe's top five leagues.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run single optimization
python main.py

# Run repair vs penalty comparison
python main.py --ablation

# Run sensitivity analysis (population size & generations)
python main.py --sensitivity

# Run full experimental analysis
python main.py --full-analysis
```