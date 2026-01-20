"""
Analysis functions for performance metrics and solution diversity
"""

import random
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
import scipy.stats as stats
from deap import tools
from . import config
from . import data_loader
from .nsga import run_nsga2

import time
from .nsga import create_individual, evaluate

from deap import creator



def compute_hypervolume_approx(pareto_front, seed=None):

    # use montecarlo for eff

    points = np.array([ind.fitness.values for ind in pareto_front])
    n_samples = 50000

    # Set seed for reproducibility
    if seed is not None:
        rng = np.random.RandomState(seed)
        samples = rng.uniform(0, 1.1, (n_samples, 2))
    else:
        samples = np.random.uniform(0, 1.1, (n_samples, 2))

    dominated = sum(1 for s in samples if any(all(p >= s) for p in points))
    return (dominated / n_samples) * (1.1 ** 2)


def compute_spread(pareto_front):

    points = np.array([ind.fitness.values for ind in pareto_front])
    if len(points) < 2:
        return {'mean_distance': 0, 'std_distance': 0}
    distances = pdist(points)
    return {
        'mean_distance': np.mean(distances),
        'std_distance': np.std(distances)
    }


def compute_all_metrics(pareto_front, name="Algorithm"):


    points = np.array([ind.fitness.values for ind in pareto_front])

    return {
        'name': name,
        'pareto_size': len(pareto_front),
        'hypervolume': compute_hypervolume_approx(pareto_front),
        'avg_attack': np.mean(points[:, 0]),
        'avg_defense': np.mean(points[:, 1]),
        'max_attack': np.max(points[:, 0]),
        'max_defense': np.max(points[:, 1]),
        **compute_spread(pareto_front)
    }


def analyze_solution_diversity(population):

    print("\n" + "=" * 70)
    print("SOLUTION DIVERSITY ANALYSIS")
    print("=" * 70)

    pareto = tools.sortNondominated(population, len(population), first_front_only=True)[0]

    # Track player usage across Pareto-optimal solutions
    player_usage = {}
    position_diversity = {'GK': [], 'DF': [], 'MF': [], 'FW': []}

    for ind in pareto:
        for i, player_id in enumerate(ind):
            player_usage[player_id] = player_usage.get(player_id, 0) + 1

            if i == 0:
                position_diversity['GK'].append(player_id)
            elif i < 5:
                position_diversity['DF'].append(player_id)
            elif i < 8:
                position_diversity['MF'].append(player_id)
            else:
                position_diversity['FW'].append(player_id)

    # Unique players per position
    print("\nPlayer Diversity by Position:")
    print("-" * 50)
    for pos, players in position_diversity.items():
        unique = len(set(players))
        total = len(players)
        print(f"  {pos}: {unique} unique players across {total} slots ({unique/total*100:.1f}% diversity)")

    # Most common players
    print("\nMost Frequently Selected Players:")
    print("-" * 50)
    sorted_usage = sorted(player_usage.items(), key=lambda x: x[1], reverse=True)[:10]

    for player_id, count in sorted_usage:
        player_info = data_loader.df.loc[player_id]
        print(f"  {player_info['Player']:<25} ({player_info['Pos']}) - "
              f"Selected {count}/{len(pareto)} times ({count/len(pareto)*100:.1f}%)")

    # Calculate Simpson's Diversity Index for each position
    print("\nSimpson's Diversity Index by Position (higher = more diverse):")
    print("-" * 50)

    for pos, players in position_diversity.items():
        from collections import Counter
        counts = Counter(players)
        n = len(players)
        if n > 1:
            diversity = 1 - sum(c * (c - 1) for c in counts.values()) / (n * (n - 1))
        else:
            diversity = 0
        print(f"  {pos}: {diversity:.4f}")

    return player_usage, position_diversity



# routie to compare between repaira and penalty mode
def repair_penalty_comp(n_seeds=30, pop_size=100, ngen=100):

    print("\n" + "=" * 70)
    print("TESTING PENALTY vs REPAIR MODE")
    print("=" * 70)
    print(f"Running {n_seeds} independent trials for each constraint mode...")
    print(f"Parameters: pop_size={pop_size}, ngen={ngen}")

    all_results = []
    logbooks = {'repair': [], 'penalty': []}

    for seed in range(n_seeds):
        for mode in ['repair', 'penalty']:

            # Run optimization
            pop, logbook, elapsed = run_nsga2(
                pop_size=pop_size,
                ngen=ngen,
                constraint_mode=mode,
                seed=seed,
                verbose=False
            )

            # Store logbook for convergence plots
            logbooks[mode].append(logbook)

            # Extract Pareto front
            pareto = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]

            # Compute metrics
            points = np.array([ind.fitness.values for ind in pareto])
            hv = compute_hypervolume_approx(pareto, seed=seed)

            # Check feasibility
            infeasible = sum(1 for ind in pop
                           if data_loader.df.loc[ind]['player_market_value_euro'].sum() > config.BUDGET)

            result = {
                'seed': seed,
                'mode': mode,
                'hypervolume': hv,
                'pareto_size': len(pareto),
                'avg_attack': np.mean(points[:, 0]),
                'avg_defense': np.mean(points[:, 1]),
                'max_attack': np.max(points[:, 0]),
                'max_defense': np.max(points[:, 1]),
                'min_attack': np.min(points[:, 0]),
                'min_defense': np.min(points[:, 1]),
                'attack_range': np.max(points[:, 0]) - np.min(points[:, 0]),
                'defense_range': np.max(points[:, 1]) - np.min(points[:, 1]),
                'infeasible_pct': infeasible / pop_size * 100,
                'time': elapsed
            }
            all_results.append(result)

        if (seed + 1) % 5 == 0:
            print(f"  Completed {seed + 1}/{n_seeds} seeds...")

    results_df = pd.DataFrame(all_results)

    # Statistical comparison
    print("\n" + "-" * 70)
    print("Statistical Comparison: Repair vs Penalty")
    print("-" * 70)

    repair_results = results_df[results_df['mode'] == 'repair']
    penalty_results = results_df[results_df['mode'] == 'penalty']

    metrics_to_compare = ['hypervolume', 'avg_attack', 'avg_defense',
                          'max_attack', 'max_defense', 'attack_range',
                          'defense_range', 'time']

    comparison_results = []

    print(f"\n{'Metric':<20} {'Repair (μ±σ)':<20} {'Penalty (μ±σ)':<20} {'p-value':<12} {'Effect Size':<12} {'Winner':<10}")
    print("-" * 94)

    for metric in metrics_to_compare:
        repair_vals = repair_results[metric].values
        penalty_vals = penalty_results[metric].values

        # Welch's t-test (doesn't assume equal variances)
        t_stat, p_value = stats.ttest_ind(repair_vals, penalty_vals, equal_var=False)

        # Cohen's d effect size
        pooled_std = np.sqrt((repair_vals.std()**2 + penalty_vals.std()**2) / 2)
        if pooled_std > 0:
            cohens_d = (repair_vals.mean() - penalty_vals.mean()) / pooled_std
        else:
            cohens_d = 0

        # Determine winner (considering statistical significance)
        if p_value < 0.05:
            if metric == 'time':  # Lower is better for time
                winner = "Repair" if repair_vals.mean() < penalty_vals.mean() else "Penalty"
            else:  # Higher is better for other metrics
                winner = "Repair" if repair_vals.mean() > penalty_vals.mean() else "Penalty"
            winner += " *"
        else:
            winner = "No diff"

        repair_str = f"{repair_vals.mean():.4f}±{repair_vals.std():.4f}"
        penalty_str = f"{penalty_vals.mean():.4f}±{penalty_vals.std():.4f}"

        print(f"{metric:<20} {repair_str:<20} {penalty_str:<20} {p_value:<12.4f} {cohens_d:<12.2f} {winner:<10}")

        comparison_results.append({
            'metric': metric,
            'repair_mean': repair_vals.mean(),
            'repair_std': repair_vals.std(),
            'penalty_mean': penalty_vals.mean(),
            'penalty_std': penalty_vals.std(),
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significant': p_value < 0.05
        })

    print("\n* Statistically significant at α=0.05")
    print("Effect size interpretation: |d| < 0.2 small, 0.2-0.8 medium, > 0.8 large")

    return results_df, pd.DataFrame(comparison_results), logbooks


def random_search_baseline(n_evaluations, constraint_mode='repair', seed=None):

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    start_time = time.time()

    # Maintain only Pareto front instead of all individuals (memory efficient)
    pareto_archive = []
    batch_size = 1000  # Process in batches for periodic Pareto update

    for i in range(0, n_evaluations, batch_size):
        current_batch_size = min(batch_size, n_evaluations - i)
        batch = []

        # Generate batch of individuals
        for _ in range(current_batch_size):
            ind = create_individual(constraint_mode=constraint_mode)
            fitness = evaluate(ind, constraint_mode=constraint_mode)
            ind.fitness.values = fitness
            batch.append(ind)

        # Merge batch with current archive and update Pareto front
        combined = pareto_archive + batch
        pareto_archive = tools.sortNondominated(combined, len(combined), first_front_only=True)[0]

        # Keep archive size reasonable (avoid memory bloat)
        if len(pareto_archive) > 500:
            pareto_archive = list(pareto_archive[:500])

    # Final Pareto front extraction
    pareto_front = tools.sortNondominated(pareto_archive, len(pareto_archive), first_front_only=True)[0]

    elapsed = time.time() - start_time

    return pareto_front, elapsed


# routine to comp againts base
def run_baseline_comparison(n_seeds=10, pop_size=200, ngen=100):
    
    # same budget
    n_evaluations = pop_size * ngen 
    results = {
        'seed': [],
        'algorithm': [],
        'hypervolume': [],
        'pareto_size': [],
        'avg_attack': [],
        'avg_defense': [],
        'max_attack': [],
        'max_defense': [],
        'min_attack': [],
        'min_defense': [],
        'attack_range': [],
        'defense_range': [],
        'time': []
    }
    
    print("\n" + "=" * 70)
    print("BASELINE COMPARISON: NSGA-II vs Random Search")
    print("=" * 70)
    print(f"NSGA-II: pop_size={pop_size}, ngen={ngen} ({n_evaluations} evaluations)")
    print(f"Random Search: {n_evaluations} evaluations")
    print(f"Running {n_seeds} independent trials...")
    
    for seed in range(n_seeds):
        # Run NSGA-II
        final_pop, _, elapsed_nsga = run_nsga2(
            pop_size=pop_size, ngen=ngen, 
            constraint_mode='repair', seed=seed, verbose=False
        )
        pareto_nsga = tools.sortNondominated(final_pop, len(final_pop), first_front_only=True)[0]
        
        # Run Random Search
        pareto_random, elapsed_random = random_search_baseline(
            n_evaluations=n_evaluations, constraint_mode='repair', seed=seed
        )
        
        # Compute metrics for both
        for alg, pareto, elapsed in [('NSGA-II', pareto_nsga, elapsed_nsga),
                                      ('Random', pareto_random, elapsed_random)]:
            points = np.array([ind.fitness.values for ind in pareto])
            attacks = points[:, 0]
            defenses = points[:, 1]

            hv = compute_hypervolume_approx(pareto, seed=seed)
            
            results['seed'].append(seed)
            results['algorithm'].append(alg)
            results['hypervolume'].append(hv)
            results['pareto_size'].append(len(pareto))
            results['avg_attack'].append(np.mean(attacks))
            results['avg_defense'].append(np.mean(defenses))
            results['max_attack'].append(np.max(attacks))
            results['max_defense'].append(np.max(defenses))
            results['min_attack'].append(np.min(attacks))
            results['min_defense'].append(np.min(defenses))
            results['attack_range'].append(np.max(attacks) - np.min(attacks))
            results['defense_range'].append(np.max(defenses) - np.min(defenses))
            results['time'].append(elapsed)
        
        if (seed + 1) % 5 == 0:
            print(f"  Completed {seed + 1}/{n_seeds} seeds...")
    
    results_df = pd.DataFrame(results)
    
    # Statistical comparison
    comparison = []
    metrics = ['hypervolume', 'pareto_size', 'avg_attack', 'avg_defense', 
               'max_attack', 'max_defense', 'attack_range', 'defense_range', 'time']
    
    nsga_results = results_df[results_df['algorithm'] == 'NSGA-II']
    random_results = results_df[results_df['algorithm'] == 'Random']
    
    print("\n" + "-" * 94)
    print(f"{'Metric':<15} {'NSGA-II (μ±σ)':<20} {'Random (μ±σ)':<20} {'p-value':<10} {'Effect':<10} {'Winner':<12}")
    print("-" * 94)
    
    for metric in metrics:
        nsga_vals = nsga_results[metric].values
        random_vals = random_results[metric].values
        
        # Mann-Whitney U test
        stat, p_value = stats.mannwhitneyu(nsga_vals, random_vals, alternative='two-sided')
        
        # Cohen's d effect size
        pooled_std = np.sqrt((np.std(nsga_vals)**2 + np.std(random_vals)**2) / 2)
        effect_size = (np.mean(nsga_vals) - np.mean(random_vals)) / pooled_std if pooled_std > 0 else 0
        
        # Determine winner
        if p_value < 0.05:
            if metric == 'time':
                winner = 'Random *' if np.mean(random_vals) < np.mean(nsga_vals) else 'NSGA-II *'
            else:
                winner = 'NSGA-II *' if np.mean(nsga_vals) > np.mean(random_vals) else 'Random *'
        else:
            winner = 'No diff'
        
        print(f"{metric:<15} {np.mean(nsga_vals):.4f}±{np.std(nsga_vals):.4f}      "
              f"{np.mean(random_vals):.4f}±{np.std(random_vals):.4f}      "
              f"{p_value:.4f}    {effect_size:>6.2f}    {winner:<12}")
        
        comparison.append({
            'metric': metric,
            'nsga_mean': np.mean(nsga_vals),
            'nsga_std': np.std(nsga_vals),
            'random_mean': np.mean(random_vals),
            'random_std': np.std(random_vals),
            'p_value': p_value,
            'effect_size': effect_size,
            'winner': winner
        })
    
    print("\n* Statistically significant at α=0.05")
    
    return results_df, pd.DataFrame(comparison)


# routine for analysis of hyperparams
def run_sensitivity_analysis(base_pop_size=200, base_ngen=100, n_seeds=5):
    
    results = {
        'parameter': [],
        'value': [],
        'seed': [],
        'hypervolume': [],
        'max_attack': [],
        'max_defense': [],
        'pareto_size': [],
        'time': []
    }
    
    print("\n" + "=" * 70)
    print("SENSITIVITY ANALYSIS")
    print("=" * 70)
    
    # Parameter configurations to test
    configs = [
        ('pop_size', [52, 100, 200, 400], base_ngen),
        ('ngen', [25, 50, 100, 200], base_pop_size),
    ]
    
    for param_name, values, fixed_value in configs:
        print(f"\nTesting {param_name} sensitivity...")
        
        for value in values:
            if param_name == 'pop_size':
                pop_size, ngen = value, fixed_value
            else:
                pop_size, ngen = fixed_value, value
            
            print(f"  {param_name}={value}: ", end="", flush=True)
            
            hvs = []
            for seed in range(n_seeds):
                final_pop, logbook, elapsed = run_nsga2(
                    pop_size=pop_size, ngen=ngen,
                    constraint_mode='repair', seed=seed, verbose=False
                )

                pareto = tools.sortNondominated(final_pop, len(final_pop), first_front_only=True)[0]
                points = np.array([ind.fitness.values for ind in pareto])

                hv = compute_hypervolume_approx(pareto, seed=seed)
                hvs.append(hv)
                
                results['parameter'].append(param_name)
                results['value'].append(value)
                results['seed'].append(seed)
                results['hypervolume'].append(hv)
                results['max_attack'].append(np.max(points[:, 0]))
                results['max_defense'].append(np.max(points[:, 1]))
                results['pareto_size'].append(len(pareto))
                results['time'].append(elapsed)
            
            print(f"done (avg HV: {np.mean(hvs):.4f})")
    
    results_df = pd.DataFrame(results)
    
    # Print summary
    print("\n" + "-" * 70)
    print("SENSITIVITY SUMMARY")
    print("-" * 70)
    
    for param_name in ['pop_size', 'ngen']:
        print(f"\n{param_name.upper()} SENSITIVITY:")
        param_data = results_df[results_df['parameter'] == param_name]
        summary = param_data.groupby('value').agg({
            'hypervolume': ['mean', 'std'],
            'max_attack': ['mean'],
            'max_defense': ['mean'],
            'time': ['mean']
        }).round(4)
        print(summary.to_string())
    
    return results_df