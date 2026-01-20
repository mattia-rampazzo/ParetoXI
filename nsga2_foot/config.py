"""
Configuration and hyperparams
"""

# Budget constraint
BUDGET = 50_000_000  # €50M
# BUDGET = 200_000_000  # €100M

# These will be calculated dynamically in initialize_data()
# based on budget-constrained greedy optimization
# theoretical max
# MAX_ATTACK = 15.0  # 3 MF × 2 + 3 FW × 3
# MAX_DEFENSE = 24.0  # 1 GK × 2 + 4 DF × 4 + 3 MF × 2

# empirical, unconstrained max
# MAX_ATTACK = 11.59
# MAX_DEFENSE = 15.31

# calculated dynamically in initialize_data
MAX_ATTACK = None
MAX_DEFENSE = None

# Evolution parameters
POPULATION_SIZE = 200
GENERATIONS = 100
CROSSOVER_PROB = 0.7
MUTATION_PROB = 0.2

# Constraint handling mode: 'repair' or 'penalty'
CONSTRAINT_MODE = 'repair'

# Random seed for reproducibility
SEED = 42

# Position requirements for a valid squad
SQUAD_FORMATION = {
    'GK': 1,
    'DF': 4,
    'MF': 3,
    'FW': 3,
}

# Stats used for each position
POSITION_STATS = {
    'GK': ['PSxG_per_SoT_Expected_norm', 'Save_percent_norm'],
    'DF': ['Won_percent_Aerial_norm', 'TklW_Tackles_norm', 'Blocks_Blocks_norm', 'Int_norm'],
    'MF': ['PrgP_Progression_norm', 'KP_norm', 'Int_norm', 'TklW_Tackles_norm'],
    'FW': ['npxG_Expected_norm', 'SoT_percent_Standard_norm', 'KP_norm']
}

# Attack contribution weights by position
ATTACK_WEIGHTS = {
    'GK': 0.1,
    'DF': 0.3,
    'MF': 0.8,
    'FW': 1.0,
}

# Defense contribution weights by position
DEFENSE_WEIGHTS = {
    'GK': 1.0,
    'DF': 1.0,
    'MF': 0.6,
    'FW': 0.2,
}
