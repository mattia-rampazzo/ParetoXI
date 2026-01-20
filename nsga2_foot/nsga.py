"""
NSGA-II implementatiok
"""

import random
import time
import numpy as np
from deap import base, creator, tools
from . import config
from . import data_loader


### Evolutionary operators

def fix_duplicates(individual):
    
    
    ## if i select same player twice

    seen = set()
    pos_ranges = [
        (0, 1, data_loader.gk_pool),
        (1, 5, data_loader.df_pool),
        (5, 8, data_loader.mf_pool),
        (8, 11, data_loader.fw_pool)
    ]

    for start, end, pool in pos_ranges:
        for i in range(start, end):
            if individual[i] in seen:
                available = [p for p in pool if p not in seen]
                if available:
                    individual[i] = random.choice(available)
            seen.add(individual[i])

    return individual


def repair_budget(individual):

    # check if toal cost exceed budget
    total_cost = data_loader.df.loc[individual]['player_market_value_euro'].sum()
    attempts = 0

    # if so try n times to repair
    while total_cost > config.BUDGET and attempts < 20:
        costs = data_loader.df.loc[individual]['player_market_value_euro']

        # find the most expensive and replace it 
        most_expensive_player = costs.idxmax()
        list_position = individual.index(most_expensive_player)

        if list_position == 0:
            pos_key, pool = 'GK', data_loader.gk_pool
        elif list_position < 5:
            pos_key, pool = 'DF', data_loader.df_pool
        elif list_position < 8:
            pos_key, pool = 'MF', data_loader.mf_pool
        else:
            pos_key, pool = 'FW', data_loader.fw_pool

        current_cost = data_loader.df.loc[most_expensive_player]['player_market_value_euro']
        current_players = set(individual)

        cheaper_options = [
            p for p in pool
            if p not in current_players
            and data_loader.df.loc[p]['player_market_value_euro'] < current_cost
        ]

        # fid the best cheapest option
        if cheaper_options:
            cheaper_options.sort(key=lambda p: data_loader.quality_by_role[pos_key].get(p, 0), reverse=True)
            replacement = random.choice(cheaper_options[:max(1, len(cheaper_options) // 2)])
            individual[list_position] = replacement
        else:
            break

        # Update costs
        total_cost = data_loader.df.loc[individual]['player_market_value_euro'].sum()
        attempts += 1

    return individual


def create_individual(constraint_mode='repair'):
    # sample from the available players, each pos
    ind = creator.Individual([
        random.choice(data_loader.gk_pool),
        *random.sample(data_loader.df_pool, 4),
        *random.sample(data_loader.mf_pool, 3),
        *random.sample(data_loader.fw_pool, 3),
    ])
    if constraint_mode == 'repair':
        return repair_budget(ind)
    return ind


def mutate_squad(individual, constraint_mode='repair'):
    pos_ranges = [
        (0, 1, data_loader.gk_pool),
        (1, 5, data_loader.df_pool),
        (5, 8, data_loader.mf_pool),
        (8, 11, data_loader.fw_pool)
    ]

    # randomly swap entire block with ew sampled
    for start, end, pool in pos_ranges:
        if random.random() < 0.25:
            idx = random.randint(start, end - 1)
            current_players = set(individual)
            available = [p for p in pool if p not in current_players]
            if available:
                individual[idx] = random.choice(available)

    ## if i select same player twice
    fix_duplicates(individual)

    if constraint_mode == 'repair':
        repair_budget(individual)

    return (individual,)


def crossover_squad(ind1, ind2, constraint_mode='repair'):

    # swap blocks between two solutions
    if random.random() < 0.5:
        ind1[0], ind2[0] = ind2[0], ind1[0]  # GK swap
    if random.random() < 0.5:
        ind1[1:5], ind2[1:5] = list(ind2[1:5]), list(ind1[1:5])
    if random.random() < 0.5:
        ind1[5:8], ind2[5:8] = list(ind2[5:8]), list(ind1[5:8])
    if random.random() < 0.5:
        ind1[8:11], ind2[8:11] = list(ind2[8:11]), list(ind1[8:11])


    # check if same player appears
    fix_duplicates(ind1)
    fix_duplicates(ind2)

    # budget handling
    if constraint_mode == 'repair':
        repair_budget(ind1)
        repair_budget(ind2)

    return ind1, ind2


def is_valid_squad(individual):
    return len(individual) == 11 and len(set(individual)) == 11


### Evaluate function

# def compute_synergy(individual):
#     """Multi-faceted synergy score."""
#     def_ids = individual[1:5]
#     squad_data = df.loc[individual]
#     def_data = df.loc[def_ids]
    
#     club_counts = squad_data['Squad'].value_counts()
#     club_chemistry = sum(
#         0.5 * (count - 1) + 0.3 * max(0, count - 2)
#         for count in club_counts if count > 1
#     )
    
#     nation_counts = squad_data['Nation'].value_counts()
#     nation_chemistry = sum(
#         0.3 * (count - 1)
#         for count in nation_counts if count > 1
#     )
    
#     ages = squad_data['Age'].values
#     experienced = np.sum(ages >= 28)
#     young = np.sum(ages <= 23)
#     prime = np.sum((ages > 23) & (ages < 28))
#     age_balance = min(experienced, 3) * 0.3 + min(young, 3) * 0.3 + min(prime, 5) * 0.2
    
#     aerial_specialist = (def_data['Won_percent_Aerial_norm'] > 0.8).sum()
#     tackle_specialist = (def_data['TklW_Tackles_norm'] > 0.8).sum()
#     skill_complement = min(aerial_specialist, 2) * 0.3 + min(tackle_specialist, 2) * 0.3
    
#     return club_chemistry + nation_chemistry + age_balance + skill_complement


# def evaluate(individual, constraint_mode='repair'):
#     # Extract positions
#     gk_id = [individual[0]]
#     def_ids = individual[1:5]
#     mf_ids = individual[5:8]
#     fw_ids = individual[8:11]

#     print(gk_id, def_ids, mf_ids, fw_ids); exit()
    
#     # Get player data
#     gk_data = df.loc[gk_id]
#     def_data = df.loc[def_ids]
#     mf_data = df.loc[mf_ids]
#     fw_data = df.loc[fw_ids]
    
#     # Attack components
#     fw_attack = fw_data[['npxG_Expected_norm', 'SoT_percent_Standard_norm']].sum().sum()
#     mf_creativity = mf_data[['PrgP_Progression_norm', 'KP_norm']].mean().mean()
    
#     # Defense components
#     gk_defense = gk_data[['PSxG_per_SoT_Expected_norm', 'Save_percent_norm']].sum().sum()
#     def_defense = def_data[['Won_percent_Aerial_norm', 'TklW_Tackles_norm',
#                             'Blocks_Blocks_norm', 'Int_norm']].sum().sum()
#     mf_shielding = mf_data[['Int_norm', 'TklW_Tackles_norm']].mean().mean()
    
#     # --- Synergy 1: Creative MF + Prolific FW (Attack) ---
#     fw_finishing_avg = fw_data[['npxG_Expected_norm', 'SoT_percent_Standard_norm']].mean().mean()
    
#     attack_synergy_bonus = 0.0
#     if mf_creativity > 0.8 and fw_finishing_avg > 0.8:
#         attack_synergy_bonus = 0.3  # 30% boost
    
#     # --- Synergy 2: Aerial + Tackling Specialists (Defense) ---
#     aerial_specialists = (def_data['Won_percent_Aerial_norm'] > 0.8).sum()
#     tackle_specialists = (def_data['TklW_Tackles_norm'] > 0.8).sum()
    
#     defense_synergy_bonus = 0.0
#     if aerial_specialists >= 1 and tackle_specialists >= 1:
#         defense_synergy_bonus = 0.2  # 20% boost
    
#     # --- Synergy 3: Defensive MF + Creative MF (Balance) ---
#     has_defensive_mf = False
#     has_creative_mf = False
    
#     for idx in mf_ids:
#         mf = df.loc[idx]
#         defensive_score = mf['Int_norm'] + mf['TklW_Tackles_norm']
#         creative_score = mf['PrgP_Progression_norm'] + mf['KP_norm']
        
#         # Specialist = one score significantly higher than the other
#         if defensive_score > creative_score + 0.4:
#             has_defensive_mf = True
#         if creative_score > defensive_score + 0.4:
#             has_creative_mf = True
    
#     midfield_balance_bonus = 0.0
#     if has_defensive_mf and has_creative_mf:
#         midfield_balance_bonus = 0.15  # 15% boost, split between attack/defense
    
#     # Attack score: base calculation + synergy bonuses
#     attack_raw = fw_attack * (1.0 + 0.5 * mf_creativity)
#     attack_raw *= (1.0 + attack_synergy_bonus + midfield_balance_bonus * 0.5)
#     attack_score = min(attack_raw / ATTACK_MAX, 1.0)
    
#     # Defense score: base calculation + synergy bonuses
#     defense_raw = (gk_defense + def_defense) * (1.0 + 0.3 * mf_shielding)
#     defense_raw *= (1.0 + defense_synergy_bonus + midfield_balance_bonus * 0.5)
#     defense_score = min(defense_raw / DEFENSE_MAX, 1.0)
    
#     # Validity check
#     if not is_valid_squad(individual):
#         return (0.0, 0.0)
    
#     # Budget check
#     total_cost = df.loc[individual]['player_market_value_euro'].sum()
    
#     if total_cost > BUDGET:
#         if constraint_mode == 'repair':
#             # Repaired squads should never reach here, but return 0 if they do
#             return (0.0, 0.0)
#         else:  # penalty mode
#             violation = (total_cost - BUDGET) / BUDGET
#             penalty = 1 + 10 * violation
#             return (attack_score / penalty, defense_score / penalty)
    
#     return (attack_score, defense_score)


# def evaluate(individual, constraint_mode='repair'):

#     squad = df.loc[individual]
    
#     # Goalkeeper Metrics
#     gk_cols = ['PSxG_per_SoT_Expected_norm', 'Save_percent_norm']
    
#     # Defender Metrics (Aerials, Tackles, Blocks, Interceptions)
#     df_cols = ['Won_percent_Aerial_norm', 'TklW_Tackles_norm', 
#                'Blocks_Blocks_norm', 'Int_norm']
    
#     # Midfielder Metrics (Progression + Defense)
#     mf_cols = ['PrgP_Progression_norm', 'KP_norm', 'Int_norm', 
#                'TklW_Tackles_norm']
    
#     mf_off_cols = ['PrgP_Progression_norm', 'KP_norm']
#     mf_def_cols = ['Int_norm', 'TklW_Tackles_norm']
    
#     # Forward Metrics (Goals, Shot Accuracy, Creativity)
#     fw_cols = ['npxG_Expected_norm', 'SoT_percent_Standard_norm', 'KP_norm']

#     # We filter the squad by position, select relevant cols, and sum them up
#     score_gk = squad[squad['Pos'] == 'GK'][gk_cols].sum().sum()
#     score_df = squad[squad['Pos'] == 'DF'][df_cols].sum().sum()
#     score_mf = squad[squad['Pos'] == 'MF'][mf_cols].sum().sum()
#     score_mf_off = squad[squad['Pos'] == 'MF'][mf_off_cols].sum().sum()
#     score_mf_def = squad[squad['Pos'] == 'MF'][mf_def_cols].sum().sum()
#     score_fw = squad[squad['Pos'] == 'FW'][fw_cols].sum().sum()

#     # Defense = GK + Defenders + 50% of Midfield work
#     # team_defense = score_gk + score_df + (score_mf * 0.5)
#     team_defense = score_gk + score_df + score_mf_def
    
#     # Attack = Forwards + 50% of Midfield work
#     # team_attack = score_fw + (score_mf * 0.5)
#     team_attack = score_fw + score_mf_off

#     attack_score = team_attack / MAX_ATTACK
#     defense_score = team_defense / MAX_DEFENSE

#     total_cost = squad['player_market_value_euro'].sum()
#     if total_cost > BUDGET:
#         if constraint_mode == 'repair':
#         # Repaired squads should never reach here, but return 0 if they do
#             return (0.0, 0.0)
#         else:  # penalty mode

#             # soft, proportional
#             # factor = BUDGET / total_cost
#             # return (attack_score * factor, defense_score * factor)

#             violation = (total_cost - BUDGET) / BUDGET
#             penalty = 1 + 10 * violation
#             return (attack_score / penalty, defense_score / penalty)
    

#     return (attack_score, defense_score)

def evaluate(individual, constraint_mode='repair'):
 
    squad = data_loader.df.loc[individual]

    # attack
    gk_atk = squad[squad['Pos'] == 'GK'][['PrgP_Progression_norm']].sum().sum()
    df_atk = squad[squad['Pos'] == 'DF'][['PrgP_Progression_norm', 'KP_norm']].sum().sum()
    mf_atk = squad[squad['Pos'] == 'MF'][['PrgP_Progression_norm', 'KP_norm']].sum().sum()
    fw_atk = squad[squad['Pos'] == 'FW'][['npxG_Expected_norm', 'SoT_percent_Standard_norm', 'KP_norm']].sum().sum()

    # defenses
    gk_def = squad[squad['Pos'] == 'GK'][['PSxG_per_SoT_Expected_norm', 'Save_percent_norm']].sum().sum()
    df_def = squad[squad['Pos'] == 'DF'][['Won_percent_Aerial_norm', 'TklW_Tackles_norm', 'Blocks_Blocks_norm', 'Int_norm']].sum().sum()
    mf_def = squad[squad['Pos'] == 'MF'][['Int_norm', 'TklW_Tackles_norm']].sum().sum()
    fw_def = squad[squad['Pos'] == 'FW'][['Int_norm', 'TklW_Tackles_norm']].sum().sum()

    # weig by position importance
    team_attack = (fw_atk * config.ATTACK_WEIGHTS['FW'] +
                   mf_atk * config.ATTACK_WEIGHTS['MF'] +
                   df_atk * config.ATTACK_WEIGHTS['DF'] +
                   gk_atk * config.ATTACK_WEIGHTS['GK'])

    team_defense = (gk_def * config.DEFENSE_WEIGHTS['GK'] +
                    df_def * config.DEFENSE_WEIGHTS['DF'] +
                    mf_def * config.DEFENSE_WEIGHTS['MF'] +
                    fw_def * config.DEFENSE_WEIGHTS['FW'])

    # Normalize
    attack_score = team_attack / config.MAX_ATTACK
    defense_score = team_defense / config.MAX_DEFENSE

    # Constraint Handling
    total_cost = squad['player_market_value_euro'].sum()
    if total_cost > config.BUDGET:
        if constraint_mode == 'repair':
                # code never reach this in theory
            return (0.0, 0.0)
        else:  # penalty mode
            violation = (total_cost - config.BUDGET) / config.BUDGET
            penalty = 1 + 10 * violation
            return (attack_score / penalty, defense_score / penalty)

    return (attack_score, defense_score)



# Setup deap
def setup_deap():

    if "FitnessMulti" in creator.__dict__:
        del creator.FitnessMulti
    if "Individual" in creator.__dict__:
        del creator.Individual

    creator.create("FitnessMulti", base.Fitness, weights=(1.0, 1.0))
    creator.create("Individual", list, fitness=creator.FitnessMulti)


# Main NSGA-II function
def run_nsga2(pop_size=None, ngen=None,
              cxpb=None, mutpb=None,
              constraint_mode=None, seed=None, verbose=True):


    # main parameters
    pop_size = pop_size or config.POPULATION_SIZE
    ngen = ngen or config.GENERATIONS
    cxpb = cxpb or config.CROSSOVER_PROB
    mutpb = mutpb or config.MUTATION_PROB
    constraint_mode = constraint_mode or config.CONSTRAINT_MODE
    seed = seed or config.SEED

    # seed for reproducibility
    random.seed(seed)
    np.random.seed(seed)

    if verbose:
        print("=" * 60)
        print(f"NSGA-II ({constraint_mode.upper()} MODE)")
        print("=" * 60)
        print(f"Population: {pop_size} | Generations: {ngen}")
        print(f"Crossover: {cxpb} | Mutation: {mutpb}")
        print(f"Constraint: {constraint_mode} | Seed: {seed}")
        print("=" * 60)

    # toolbox register all operators
    toolbox = base.Toolbox()
    toolbox.register("individual", create_individual, constraint_mode=constraint_mode)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate, constraint_mode=constraint_mode)
    toolbox.register("mate", crossover_squad, constraint_mode=constraint_mode)
    toolbox.register("mutate", mutate_squad, constraint_mode=constraint_mode)
    toolbox.register("select", tools.selNSGA2) # nsga2
    population = toolbox.population(n=pop_size)

    # Evaluate initial population
    for ind in population:
        ind.fitness.values = toolbox.evaluate(ind)

    # sorting + ranks + distance
    population = toolbox.select(population, len(population))

    # Statistics
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", lambda x: np.mean(x, axis=0).round(4))
    stats.register("max", lambda x: np.max(x, axis=0).round(4))

    logbook = tools.Logbook()
    logbook.header = ["gen", "evals", "avg", "max"]

    record = stats.compile(population)
    logbook.record(gen=0, evals=len(population), **record)

    if verbose:
        print(f"Gen   0 | Avg: {record['avg']} | Max: {record['max']}")

    # Evolution
    start_time = time.time()

    for gen in range(1, ngen + 1):
        
        # sorting + distance
        offspring = tools.selTournamentDCD(population, len(population))
        offspring = [toolbox.clone(ind) for ind in offspring]

        # each pair of neighbors has cxpb prob f getting a crossover
        # pairs already permured before
        for i in range(0, len(offspring) - 1, 2):
            if random.random() < cxpb:
                toolbox.mate(offspring[i], offspring[i + 1])

                # Clear old fitness

                del offspring[i].fitness.values
                del offspring[i + 1].fitness.values

        # each individual has mutpb probability of getting a mutation
        for i in range(len(offspring)):
            if random.random() < mutpb:
                toolbox.mutate(offspring[i])

                # Clear old fitness
                del offspring[i].fitness.values


        # for inficiduals that got modified, evaluate
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid_ind:
            ind.fitness.values = toolbox.evaluate(ind)

        # apply selection Parent + offspring
        population = toolbox.select(population + offspring, pop_size)

        record = stats.compile(population)
        logbook.record(gen=gen, evals=len(invalid_ind), **record)

        # print out every 20 gen.
        if verbose and gen % 20 == 0:
            print(f"Gen {gen:3d} | Avg: {record['avg']} | Max: {record['max']}")

    elapsed = time.time() - start_time

    if verbose:
        print("=" * 60)
        print(f"Evolution complete! Time: {elapsed:.1f}s")

    return population, logbook, elapsed
