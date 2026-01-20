"""
Main
"""

import argparse
import numpy as np
from deap import tools


from nsga2_foot import (
    initialize_data, setup_deap, run_nsga2,
    BUDGET, POPULATION_SIZE, GENERATIONS
)
from nsga2_foot import config
from nsga2_foot import data_loader
from nsga2_foot.analysis_utils import *
from nsga2_foot.plot_utils import *




def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='NSGA-II Football Squad Optimization')

    # Run repair vs penalty comparison
    parser.add_argument('--ablation', action='store_true',
                       help='Run multi-seed statistical analysis (repair vs penalty)')

    # Run baseline comparison
    parser.add_argument('--baseline', action='store_true',
                       help='Run baseline comparison (NSGA-II vs Random Search)')

    # Run sensitivity analysis
    parser.add_argument('--sensitivity', action='store_true',
                       help='Run sensitivity analysis')

    # Run full experimental analysis
    parser.add_argument('--full-analysis', action='store_true',
                       help='Run complete experimental analysis (baseline + repair/penalty + sensitivity)')

    args = parser.parse_args()

    # Configuration constants
    DATA_PATH = 'data/final_data.csv'
    POP_SIZE = config.POPULATION_SIZE
    GENERATIONS = config.GENERATIONS
    N_SEEDS = 10
    SEED = config.SEED
    CONSTRAINT_MODE = config.CONSTRAINT_MODE
    VERBOSE = True
    SHOW_DIVERSITY = True
    SHOW_SQUADS = True
    SHOW_FORMATION = True
    SAVE_PLOTS = True

    # Initialize
    print("\n" + "=" * 80)
    print("NSGA-II FOOTBALL SQUAD OPTIMIZATION")
    print("=" * 80)

    initialize_data(DATA_PATH)
    setup_deap()

    # Full experimental analysis
    if args.full_analysis:
        print("\n>>> RUNNING FULL EXPERIMENTAL ANALYSIS <<<\n")
        
        # 1. Baseline comparison
        print("\n" + "=" * 80)
        print("[1/3] BASELINE COMPARISON: NSGA-II vs Random Search")
        print("=" * 80)
        baseline_results, baseline_comparison = run_baseline_comparison(
            n_seeds=N_SEEDS, pop_size=POP_SIZE, ngen=GENERATIONS
        )
        baseline_results.to_csv('baseline_results.csv', index=False)
        baseline_comparison.to_csv('baseline_comparison.csv', index=False)
        print("✓ Saved to 'baseline_results.csv' and 'baseline_comparison.csv'")
        
        # 2. Repair vs Penalty comparison
        print("\n" + "=" * 80)
        print("[2/3] CONSTRAINT MODE COMPARISON: Repair vs Penalty")
        print("=" * 80)
        repair_penalty_results, repair_penalty_comparison, logbooks = repair_penalty_comp(
            n_seeds=N_SEEDS, pop_size=POP_SIZE, ngen=GENERATIONS
        )
        repair_penalty_results.to_csv('repair_penalty_results.csv', index=False)
        repair_penalty_comparison.to_csv('repair_penalty_comparison.csv', index=False)
        print("✓ Saved to 'repair_penalty_results.csv' and 'repair_penalty_comparison.csv'")

        # Generate convergence plots
        if SAVE_PLOTS:
            plot_repair_penalty_convergence(logbooks, save_path='repair_penalty_convergence.png')
        
        # 3. Sensitivity analysis
        print("\n" + "=" * 80)
        print("[3/3] SENSITIVITY ANALYSIS")
        print("=" * 80)
        sensitivity_results = run_sensitivity_analysis(
            base_pop_size=POP_SIZE, base_ngen=GENERATIONS, n_seeds=5
        )
        sensitivity_results.to_csv('sensitivity_results.csv', index=False)
        print("✓ Saved to 'sensitivity_results.csv'")
        
        if SAVE_PLOTS:
            plot_sensitivity_analysis(sensitivity_results, save_path='sensitivity_analysis.png')
        
        print("\n" + "=" * 80)
        print("FULL ANALYSIS COMPLETE")
        print("=" * 80)
        return

    # Baseline comparison only
    if args.baseline:
        baseline_results, baseline_comparison = run_baseline_comparison(
            n_seeds=N_SEEDS, pop_size=POP_SIZE, ngen=GENERATIONS
        )
        baseline_results.to_csv('baseline_results.csv', index=False)
        baseline_comparison.to_csv('baseline_comparison.csv', index=False)
        print("\n✓ Results saved to 'baseline_results.csv' and 'baseline_comparison.csv'")
        
        print("\n" + "=" * 80)
        print("DONE")
        print("=" * 80 + "\n")
        return

    # Sensitivity analysis only
    if args.sensitivity:
        sensitivity_results = run_sensitivity_analysis(
            base_pop_size=POP_SIZE, base_ngen=GENERATIONS, n_seeds=5
        )
        sensitivity_results.to_csv('sensitivity_results.csv', index=False)
        
        if SAVE_PLOTS:
            plot_sensitivity_analysis(sensitivity_results, save_path='sensitivity_analysis.png')
        
        print("\n✓ Results saved to 'sensitivity_results.csv'")
        
        print("\n" + "=" * 80)
        print("DONE")
        print("=" * 80 + "\n")
        return

    
    # Repair vs Penalty comparison only
    if args.ablation:
        results_df, comparison_df, logbooks = run_multi_seed_analysis(
            n_seeds=N_SEEDS,
            pop_size=POP_SIZE,
            ngen=GENERATIONS
        )
        results_df.to_csv('multi_seed_results.csv', index=False)
        comparison_df.to_csv('statistical_comparison.csv', index=False)
        print("\n✓ Results saved to 'multi_seed_results.csv' and 'statistical_comparison.csv'")

        # Generate convergence plots
        if SAVE_PLOTS:
            plot_repair_penalty_convergence(logbooks, save_path='repair_penalty_convergence.png')

        print("\n" + "=" * 80)
        print("DONE")
        print("=" * 80 + "\n")
        return


    # Run single optimization
    final_pop, logbook, elapsed = run_nsga2(
        pop_size=POP_SIZE,
        ngen=GENERATIONS,
        constraint_mode=CONSTRAINT_MODE,
        seed=SEED,
        verbose=VERBOSE
    )

    # Extract Pareto front
    pareto = tools.sortNondominated(final_pop, len(final_pop), first_front_only=True)[0]

    # Display results
    print("\n" + "=" * 80)
    print(f"OPTIMIZATION COMPLETE")
    print("=" * 80)
    print(f"Time elapsed: {elapsed:.1f}s")
    print(f"Pareto front size: {len(pareto)} solutions")

    # Find extreme and balanced squads
    max_attack_squad = max(pareto, key=lambda x: x.fitness.values[0])
    max_defense_squad = max(pareto, key=lambda x: x.fitness.values[1])
    
    # Balanced: closest to ideal point
    ideal = (max(p.fitness.values[0] for p in pareto), 
             max(p.fitness.values[1] for p in pareto))
    balanced_squad = min(pareto, key=lambda x: np.sqrt(
        (x.fitness.values[0] - ideal[0])**2 + (x.fitness.values[1] - ideal[1])**2
    ))

    # Display squads
    if SHOW_SQUADS:
        display_squad_table(max_attack_squad, data_loader.df, "MAX ATTACK SQUAD")
        display_squad_table(max_defense_squad, data_loader.df, "MAX DEFENSE SQUAD")
        display_squad_table(balanced_squad, data_loader.df, "BALANCED SQUAD")
    else:
        # Brief display
        print("\n" + "-" * 80)
        print("MAX ATTACK SQUAD")
        print("-" * 80)
        print(f"Attack: {max_attack_squad.fitness.values[0]:.4f}, Defense: {max_attack_squad.fitness.values[1]:.4f}")
        total_cost = data_loader.df.loc[max_attack_squad]['player_market_value_euro'].sum()
        for i, pid in enumerate(max_attack_squad):
            p = data_loader.df.loc[pid]
            pos = "GK" if i == 0 else "DF" if i < 5 else "MF" if i < 8 else "FW"
            print(f"  {pos}: {p['Player']:<30} (€{p['player_market_value_euro']/1e6:.1f}M)")
        print(f"  Total cost: €{total_cost/1e6:.1f}M / €{config.BUDGET/1e6:.0f}M")

        print("\n" + "-" * 80)
        print("MAX DEFENSE SQUAD")
        print("-" * 80)
        print(f"Attack: {max_defense_squad.fitness.values[0]:.4f}, Defense: {max_defense_squad.fitness.values[1]:.4f}")
        total_cost = data_loader.df.loc[max_defense_squad]['player_market_value_euro'].sum()
        for i, pid in enumerate(max_defense_squad):
            p = data_loader.df.loc[pid]
            pos = "GK" if i == 0 else "DF" if i < 5 else "MF" if i < 8 else "FW"
            print(f"  {pos}: {p['Player']:<30} (€{p['player_market_value_euro']/1e6:.1f}M)")
        print(f"  Total cost: €{total_cost/1e6:.1f}M / €{config.BUDGET/1e6:.0f}M")

        # Count differences
        diff = sum(1 for a, b in zip(max_attack_squad, max_defense_squad) if a != b)
        print(f"\nPlayer difference: {diff}/11 players")

    # Solution diversity analysis
    if SHOW_DIVERSITY:
        analyze_solution_diversity(final_pop)

    # Save plots
    if SAVE_PLOTS:
        plot_pareto_front(pareto, final_pop, save_path='pareto_front.png')
        plot_convergence(logbook, save_path='convergence.png')
        
        if SHOW_FORMATION:
            plot_squad_formation(max_attack_squad, data_loader.df, 
                               "Max Attack Squad", save_path='squad_max_attack.png')
            plot_squad_formation(max_defense_squad, data_loader.df,
                               "Max Defense Squad", save_path='squad_max_defense.png')
            plot_squad_formation(balanced_squad, data_loader.df,
                               "Balanced Squad", save_path='squad_balanced.png')
        
        print("\n✓ Plots saved")

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()