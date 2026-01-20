"""
Visualization and plotting utilities
"""

# import os
import matplotlib.pyplot as plt
import numpy as np
# from mpl_toolkits.mplot3d import Axes3D


# def plot_and_save_histogram(df, column, file_path, bins=30):
#     """Plot and save histogram of a given column."""
#     plt.figure(figsize=(8, 5))
#     plt.hist(df[column].dropna(), bins=bins, color='skyblue', edgecolor='black')
#     plt.title(f'Histogram of {column}')
#     plt.xlabel(column)
#     plt.ylabel('Frequency')
#     plt.grid(axis='y', alpha=0.75)
#     plt.savefig(file_path)
#     plt.close()


# def plot_key_stats_normalized(df):
#     """Generate histograms for all normalized stats by position."""
#     # This is a subset of the most relevant stats for our purposes
#     stat_columns = [
#         'npxG_Expected', 'SoT_percent_Standard',
#         'PrgP_Progression', 'KP',
#         'Int', 'TklW_Tackles',
#         'Won_percent_Aerial', 'Blocks_Blocks',
#         'PSxG_per_SoT_Expected', 'Save_percent'
#     ]

#     if not os.path.exists('plots'):
#         os.makedirs('plots')

#     for pos in df['Pos'].unique():
#         if not os.path.exists(f'plots/{pos}'):
#             os.makedirs(f'plots/{pos}')

#         sub_df = df[df['Pos'] == pos]

#         for col in stat_columns:
#             norm_col = f'{col}_norm'
#             if norm_col in sub_df.columns:
#                 plot_and_save_histogram(sub_df, norm_col, f'plots/{pos}/histogram_{col}_norm.png')





def plot_sensitivity_results(sensitivity_df, save_path='sensitivity_analysis.png'):
    """Create visualization of sensitivity analysis results."""

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    parameters = ['budget', 'pop_size', 'ngen', 'mutpb', 'cxpb']
    titles = ['Budget', 'Population Size', 'Generations', 'Mutation Prob', 'Crossover Prob']

    for idx, (param, title) in enumerate(zip(parameters, titles)):
        ax = axes[idx // 3, idx % 3]
        param_data = sensitivity_df[sensitivity_df['parameter'] == param]

        ax.plot(param_data['value'], param_data['hypervolume'], 'b-o', label='Hypervolume', linewidth=2)
        ax.set_xlabel(title)
        ax.set_ylabel('Hypervolume', color='b')
        ax.tick_params(axis='y', labelcolor='b')

        ax2 = ax.twinx()
        ax2.plot(param_data['value'], param_data['avg_attack'], 'r--s', label='Avg Attack', alpha=0.7)
        ax2.plot(param_data['value'], param_data['avg_defense'], 'g--^', label='Avg Defense', alpha=0.7)
        ax2.set_ylabel('Objective Scores', color='gray')

        ax.set_title(f'Sensitivity to {title}')
        ax.grid(True, alpha=0.3)

        if param == 'budget':
            ax.set_xticklabels([f'€{x/1e6:.0f}M' for x in param_data['value']], rotation=45)

    # Remove empty subplot
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nSensitivity plot saved to '{save_path}'")



def plot_sensitivity_analysis(results_df, save_path=None):
    """Plot sensitivity analysis results (population size and generations)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Population size vs Hypervolume
    ax = axes[0, 0]
    pop_data = results_df[results_df['parameter'] == 'pop_size']
    pop_summary = pop_data.groupby('value')['hypervolume'].agg(['mean', 'std']).reset_index()
    ax.errorbar(pop_summary['value'], pop_summary['mean'], yerr=pop_summary['std'], 
                marker='o', capsize=5, linewidth=2, markersize=8)
    ax.set_xlabel('Population Size', fontsize=12)
    ax.set_ylabel('Hypervolume', fontsize=12)
    ax.set_title('Population Size Sensitivity', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Generations vs Hypervolume
    ax = axes[0, 1]
    gen_data = results_df[results_df['parameter'] == 'ngen']
    gen_summary = gen_data.groupby('value')['hypervolume'].agg(['mean', 'std']).reset_index()
    ax.errorbar(gen_summary['value'], gen_summary['mean'], yerr=gen_summary['std'],
                marker='s', capsize=5, linewidth=2, markersize=8, color='orange')
    ax.set_xlabel('Number of Generations', fontsize=12)
    ax.set_ylabel('Hypervolume', fontsize=12)
    ax.set_title('Generations Sensitivity', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Population size vs Time
    ax = axes[1, 0]
    pop_time = pop_data.groupby('value')['time'].agg(['mean', 'std']).reset_index()
    ax.errorbar(pop_time['value'], pop_time['mean'], yerr=pop_time['std'],
                marker='o', capsize=5, linewidth=2, markersize=8, color='green')
    ax.set_xlabel('Population Size', fontsize=12)
    ax.set_ylabel('Runtime (seconds)', fontsize=12)
    ax.set_title('Population Size vs Runtime', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Generations vs Time
    ax = axes[1, 1]
    gen_time = gen_data.groupby('value')['time'].agg(['mean', 'std']).reset_index()
    ax.errorbar(gen_time['value'], gen_time['mean'], yerr=gen_time['std'],
                marker='s', capsize=5, linewidth=2, markersize=8, color='red')
    ax.set_xlabel('Number of Generations', fontsize=12)
    ax.set_ylabel('Runtime (seconds)', fontsize=12)
    ax.set_title('Generations vs Runtime', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Sensitivity plot saved to '{save_path}'")
        plt.close()
    else:
        plt.show()
    
    return fig


def plot_convergence(logbook, save_path=None):
    """
    Enhanced convergence plot with 4 panels.
    """
    gen = logbook.select("gen")
    avg_fitness = logbook.select("avg")
    max_fitness = logbook.select("max")
    
    avg_attack = [f[0] for f in avg_fitness]
    avg_defense = [f[1] for f in avg_fitness]
    max_attack = [f[0] for f in max_fitness]
    max_defense = [f[1] for f in max_fitness]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Attack convergence
    ax = axes[0, 0]
    ax.plot(gen, max_attack, 'r-', label='Maximum', linewidth=2)
    ax.plot(gen, avg_attack, 'r--', label='Average', linewidth=1.5, alpha=0.7)
    ax.fill_between(gen, avg_attack, max_attack, alpha=0.2, color='red')
    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Attack Score', fontsize=12)
    ax.set_title('Attack Score Convergence', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Defense convergence
    ax = axes[0, 1]
    ax.plot(gen, max_defense, 'b-', label='Maximum', linewidth=2)
    ax.plot(gen, avg_defense, 'b--', label='Average', linewidth=1.5, alpha=0.7)
    ax.fill_between(gen, avg_defense, max_defense, alpha=0.2, color='blue')
    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Defense Score', fontsize=12)
    ax.set_title('Defense Score Convergence', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Combined max objectives
    ax = axes[1, 0]
    ax.plot(gen, max_attack, 'r-', label='Max Attack', linewidth=2)
    ax.plot(gen, max_defense, 'b-', label='Max Defense', linewidth=2)
    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Maximum Objectives Over Time', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Approximate hypervolume (sum of max objectives as proxy)
    ax = axes[1, 1]
    hv_proxy = [a * d for a, d in zip(max_attack, max_defense)]
    ax.plot(gen, hv_proxy, 'purple', linewidth=2)
    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Max Attack × Max Defense', fontsize=12)
    ax.set_title('Hypervolume Proxy Convergence', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Convergence plot saved to '{save_path}'")
        plt.close()
    else:
        plt.show()
    
    return fig


def plot_pareto_front(pareto, all_pop=None, save_path=None):
    """
    Enhanced Pareto front visualization with annotations.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot all population if provided (dominated solutions)
    if all_pop is not None:
        pareto_set = set(id(ind) for ind in pareto)
        dominated = [ind for ind in all_pop if id(ind) not in pareto_set]
        if dominated:
            dom_fits = np.array([ind.fitness.values for ind in dominated])
            ax.scatter(dom_fits[:, 0], dom_fits[:, 1],
                      c='lightgray', alpha=0.3, s=20, label='Dominated')
    
    # Plot Pareto front
    pareto_fits = np.array([ind.fitness.values for ind in pareto])
    attacks = pareto_fits[:, 0]
    defenses = pareto_fits[:, 1]
    
    # Sort for line plot
    sorted_idx = np.argsort(attacks)
    sorted_attacks = attacks[sorted_idx]
    sorted_defenses = defenses[sorted_idx]
    
    ax.plot(sorted_attacks, sorted_defenses, 'b-', linewidth=1.5, alpha=0.5)
    ax.scatter(attacks, defenses, c='blue', s=60, zorder=5, label='Pareto Front')
    
    # Highlight extreme solutions
    max_atk_idx = np.argmax(attacks)
    max_def_idx = np.argmax(defenses)
    
    ax.scatter(attacks[max_atk_idx], defenses[max_atk_idx], c='red', s=200, 
               marker='*', zorder=10, label='Max Attack', edgecolors='black')
    ax.scatter(attacks[max_def_idx], defenses[max_def_idx], c='green', s=200,
               marker='*', zorder=10, label='Max Defense', edgecolors='black')
    
    # Find balanced solution (closest to ideal point)
    ideal = (np.max(attacks), np.max(defenses))
    distances = np.sqrt((attacks - ideal[0])**2 + (defenses - ideal[1])**2)
    balanced_idx = np.argmin(distances)
    ax.scatter(attacks[balanced_idx], defenses[balanced_idx], c='orange', s=200,
               marker='*', zorder=10, label='Balanced', edgecolors='black')
    
    ax.set_xlabel('Attack Score (normalized)', fontsize=14)
    ax.set_ylabel('Defense Score (normalized)', fontsize=14)
    ax.set_title('Pareto Front: Attack vs Defense Trade-off', fontsize=16)
    ax.legend(loc='lower left', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    
    # Add annotations
    ax.annotate(f'({attacks[max_atk_idx]:.3f}, {defenses[max_atk_idx]:.3f})',
                (attacks[max_atk_idx], defenses[max_atk_idx]),
                textcoords="offset points", xytext=(10, -15), fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.7))
    ax.annotate(f'({attacks[max_def_idx]:.3f}, {defenses[max_def_idx]:.3f})',
                (attacks[max_def_idx], defenses[max_def_idx]),
                textcoords="offset points", xytext=(10, 10), fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', fc='lightgreen', alpha=0.7))
    ax.annotate(f'({attacks[balanced_idx]:.3f}, {defenses[balanced_idx]:.3f})',
                (attacks[balanced_idx], defenses[balanced_idx]),
                textcoords="offset points", xytext=(-60, -15), fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', fc='orange', alpha=0.7))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Pareto front plot saved to '{save_path}'")
        plt.close()
    else:
        plt.show()
    
    return fig


def plot_squad_formation(individual, df, title="Squad Formation", save_path=None):
    """
    Visualize squad in 4-3-3 formation layout.
    
    Parameters:
        individual: List of player IDs
        df: DataFrame with player data
        title: Title for the plot
        save_path: Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Field background
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 80)
    ax.set_facecolor('#228B22')
    
    # Draw field lines
    ax.axvline(x=60, color='white', linewidth=2, alpha=0.5)
    center_circle = plt.Circle((60, 40), 10, fill=False, color='white', linewidth=2, alpha=0.5)
    ax.add_patch(center_circle)
    
    # Formation positions (4-3-3)
    positions = {
        0: (10, 40),   # GK
        1: (30, 10),   # DF
        2: (30, 30),   # DF
        3: (30, 50),   # DF
        4: (30, 70),   # DF
        5: (55, 20),   # MF
        6: (55, 40),   # MF
        7: (55, 60),   # MF
        8: (85, 15),   # FW
        9: (85, 40),   # FW
        10: (85, 65),  # FW
    }
    
    position_labels = ['GK'] + ['DF']*4 + ['MF']*3 + ['FW']*3
    colors = {'GK': '#FFD700', 'DF': '#4169E1', 'MF': '#32CD32', 'FW': '#FF4500'}
    
    total_cost = 0
    
    for i, pid in enumerate(individual):
        x, y = positions[i]
        pos = position_labels[i]
        player = df.loc[pid]
        
        # Get last name, truncated
        name_parts = str(player['Player']).split()
        name = name_parts[-1][:10] if name_parts else 'Unknown'
        
        value = player['player_market_value_euro']
        total_cost += value
        
        # Player circle
        circle = plt.Circle((x, y), 5, color=colors[pos], ec='white', linewidth=2, zorder=5)
        ax.add_patch(circle)
        
        # Player name
        ax.text(x, y - 8, name, ha='center', va='top', fontsize=9, 
                color='white', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', fc='black', alpha=0.5))
        
        # Value
        ax.text(x, y + 7, f'€{value/1e6:.1f}M', ha='center', va='bottom', fontsize=8,
                color='white', alpha=0.9)
    
    # Title and fitness
    attack, defense = individual.fitness.values
    ax.set_title(f'{title}\nAttack: {attack:.3f} | Defense: {defense:.3f} | Total: €{total_cost/1e6:.1f}M', 
                 fontsize=14, fontweight='bold', color='white', pad=10)
    
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Set background color for the figure
    fig.patch.set_facecolor('#228B22')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='#228B22')
        print(f"✓ Formation plot saved to '{save_path}'")
        plt.close()
    else:
        plt.show()
    
    return fig


def display_squad_table(individual, df, title="SQUAD"):
    """
    Display a squad with full details in a formatted table.
    
    Parameters:
        individual: List of player IDs  
        df: DataFrame with player data
        title: Title for the display
    """
    print("\n" + "=" * 85)
    print(f"{title}")
    print("=" * 85)
    
    attack, defense = individual.fitness.values
    print(f"Fitness: Attack = {attack:.4f}, Defense = {defense:.4f}")
    print("-" * 85)
    print(f"{'Pos':<4} {'Player':<30} {'Age':<5} {'Club':<20} {'Value (€M)':<12}")
    print("-" * 85)
    
    total_cost = 0
    position_labels = ['GK'] + ['DF']*4 + ['MF']*3 + ['FW']*3
    
def plot_sensitivity_results(sensitivity_df, save_path='sensitivity_analysis.png'):
    """Create visualization of sensitivity analysis results."""

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    parameters = ['budget', 'pop_size', 'ngen', 'mutpb', 'cxpb']
    titles = ['Budget', 'Population Size', 'Generations', 'Mutation Prob', 'Crossover Prob']

    for idx, (param, title) in enumerate(zip(parameters, titles)):
        ax = axes[idx // 3, idx % 3]
        param_data = sensitivity_df[sensitivity_df['parameter'] == param]

        ax.plot(param_data['value'], param_data['hypervolume'], 'b-o', label='Hypervolume', linewidth=2)
        ax.set_xlabel(title)
        ax.set_ylabel('Hypervolume', color='b')
        ax.tick_params(axis='y', labelcolor='b')

        ax2 = ax.twinx()
        ax2.plot(param_data['value'], param_data['avg_attack'], 'r--s', label='Avg Attack', alpha=0.7)
        ax2.plot(param_data['value'], param_data['avg_defense'], 'g--^', label='Avg Defense', alpha=0.7)
        ax2.set_ylabel('Objective Scores', color='gray')

        ax.set_title(f'Sensitivity to {title}')
        ax.grid(True, alpha=0.3)

        if param == 'budget':
            ax.set_xticklabels([f'€{x/1e6:.0f}M' for x in param_data['value']], rotation=45)

    # Remove empty subplot
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nSensitivity plot saved to '{save_path}'")



def plot_sensitivity_analysis(results_df, save_path=None):
    """Plot sensitivity analysis results (population size and generations)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for i, pid in enumerate(individual):
        player = df.loc[pid]
        pos = position_labels[i]
        cost = player['player_market_value_euro']
        total_cost += cost
        
        name = str(player['Player'])[:28]
        club = str(player.get('Squad', 'N/A'))[:18]
        age = int(player['Age']) if not np.isnan(player['Age']) else 'N/A'
        
        print(f"{pos:<4} {name:<30} {age:<5} {club:<20} €{cost/1e6:<11.1f}")
    
    print("-" * 85)
    print(f"{'TOTAL':<4} {'':<30} {'':<5} {'':<20} €{total_cost/1e6:<11.1f}")
    print(f"Budget: €50.0M | Remaining: €{(50_000_000 - total_cost)/1e6:.1f}M")
    print("=" * 85)


def plot_repair_penalty_convergence(logbooks, save_path='repair_penalty_convergence.png'):
    """
    Plot convergence comparison between repair and penalty constraint modes.

    Parameters:
        logbooks: Dict with {'repair': [logbook1, logbook2, ...], 'penalty': [logbook1, logbook2, ...]}
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Convergence Comparison: Repair vs Penalty Constraint Handling', fontsize=16, fontweight='bold')

    colors = {'repair': '#2E86AB', 'penalty': '#A23B72'}

    # Extract data for all seeds
    data = {'repair': {}, 'penalty': {}}

    for mode in ['repair', 'penalty']:
        all_gens = []
        all_avg_attack = []
        all_avg_defense = []
        all_hypervolume = []

        for logbook in logbooks[mode]:
            gens = logbook.select("gen")
            avg_fitness = np.array(logbook.select("avg"))

            all_gens.append(gens)
            all_avg_attack.append(avg_fitness[:, 0])
            all_avg_defense.append(avg_fitness[:, 1])

            # Approximate hypervolume from avg fitness (simplified)
            all_hypervolume.append(avg_fitness[:, 0] * avg_fitness[:, 1])

        data[mode]['gens'] = all_gens[0]  # All should have same generation range
        data[mode]['avg_attack'] = np.array(all_avg_attack)
        data[mode]['avg_defense'] = np.array(all_avg_defense)
        data[mode]['hypervolume'] = np.array(all_hypervolume)

    # Plot 1: Average Attack over generations
    ax = axes[0, 0]
    for mode in ['repair', 'penalty']:
        mean_vals = np.mean(data[mode]['avg_attack'], axis=0)
        std_vals = np.std(data[mode]['avg_attack'], axis=0)
        gens = data[mode]['gens']

        ax.plot(gens, mean_vals, label=mode.capitalize(), color=colors[mode], linewidth=2)
        ax.fill_between(gens, mean_vals - std_vals, mean_vals + std_vals,
                        color=colors[mode], alpha=0.2)

    ax.set_xlabel('Generation', fontsize=11)
    ax.set_ylabel('Average Attack Score', fontsize=11)
    ax.set_title('Average Attack Convergence', fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Plot 2: Average Defense over generations
    ax = axes[0, 1]
    for mode in ['repair', 'penalty']:
        mean_vals = np.mean(data[mode]['avg_defense'], axis=0)
        std_vals = np.std(data[mode]['avg_defense'], axis=0)
        gens = data[mode]['gens']

        ax.plot(gens, mean_vals, label=mode.capitalize(), color=colors[mode], linewidth=2)
        ax.fill_between(gens, mean_vals - std_vals, mean_vals + std_vals,
                        color=colors[mode], alpha=0.2)

    ax.set_xlabel('Generation', fontsize=11)
    ax.set_ylabel('Average Defense Score', fontsize=11)
    ax.set_title('Average Defense Convergence', fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Plot 3: Hypervolume proxy over generations
    ax = axes[1, 0]
    for mode in ['repair', 'penalty']:
        mean_vals = np.mean(data[mode]['hypervolume'], axis=0)
        std_vals = np.std(data[mode]['hypervolume'], axis=0)
        gens = data[mode]['gens']

        ax.plot(gens, mean_vals, label=mode.capitalize(), color=colors[mode], linewidth=2)
        ax.fill_between(gens, mean_vals - std_vals, mean_vals + std_vals,
                        color=colors[mode], alpha=0.2)

    ax.set_xlabel('Generation', fontsize=11)
    ax.set_ylabel('Hypervolume Proxy (Attack × Defense)', fontsize=11)
    ax.set_title('Solution Quality Convergence', fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Plot 4: Convergence speed comparison (normalized to [0,1])
    ax = axes[1, 1]
    for mode in ['repair', 'penalty']:
        mean_attack = np.mean(data[mode]['avg_attack'], axis=0)
        mean_defense = np.mean(data[mode]['avg_defense'], axis=0)

        # Normalize to [0, 1]
        norm_attack = (mean_attack - mean_attack[0]) / (mean_attack[-1] - mean_attack[0] + 1e-10)
        norm_defense = (mean_defense - mean_defense[0]) / (mean_defense[-1] - mean_defense[0] + 1e-10)
        combined = (norm_attack + norm_defense) / 2

        gens = data[mode]['gens']
        ax.plot(gens, combined, label=mode.capitalize(), color=colors[mode], linewidth=2)

    ax.set_xlabel('Generation', fontsize=11)
    ax.set_ylabel('Normalized Improvement', fontsize=11)
    ax.set_title('Convergence Speed Comparison', fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-0.1, 1.1])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Convergence comparison plot saved to '{save_path}'")



# def plot_pareto_front(pareto_front, save_path='pareto_front.png', title='Pareto Front'):
#     """
#     Plot the Pareto front in objective space.

#     Parameters:
#         pareto_front: List of individuals on the Pareto front
#         save_path: Path to save the plot
#         title: Title of the plot
#     """
#     points = np.array([ind.fitness.values for ind in pareto_front])

#     plt.figure(figsize=(10, 6))
#     plt.scatter(points[:, 0], points[:, 1], c='blue', alpha=0.6, edgecolors='black', s=50)
#     plt.xlabel('Attack Score', fontsize=12)
#     plt.ylabel('Defense Score', fontsize=12)
#     plt.title(title, fontsize=14)
#     plt.grid(True, alpha=0.3)
#     plt.xlim(0, 1.05)
#     plt.ylim(0, 1.05)

#     # Add annotations for extreme points
#     max_attack_idx = np.argmax(points[:, 0])
#     max_defense_idx = np.argmax(points[:, 1])

#     plt.annotate('Max Attack',
#                 xy=(points[max_attack_idx, 0], points[max_attack_idx, 1]),
#                 xytext=(10, -10), textcoords='offset points',
#                 bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.7),
#                 arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

#     plt.annotate('Max Defense',
#                 xy=(points[max_defense_idx, 0], points[max_defense_idx, 1]),
#                 xytext=(10, 10), textcoords='offset points',
#                 bbox=dict(boxstyle='round,pad=0.3', fc='lightgreen', alpha=0.7),
#                 arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

#     plt.tight_layout()
#     plt.savefig(save_path, dpi=150, bbox_inches='tight')
#     plt.close()

#     print(f"\nPareto front plot saved to '{save_path}'")

# def plot_convergence(logbook, save_path='convergence.png'):
#     """
#     Plot convergence of objectives over generations.

#     Parameters:
#         logbook: DEAP logbook with generation statistics
#         save_path: Path to save the plot
#     """
#     gen = logbook.select("gen")
#     avg_fitness = logbook.select("avg")
#     max_fitness = logbook.select("max")

#     avg_attack = [f[0] for f in avg_fitness]
#     avg_defense = [f[1] for f in avg_fitness]
#     max_attack = [f[0] for f in max_fitness]
#     max_defense = [f[1] for f in max_fitness]

#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

#     # Attack convergence
#     ax1.plot(gen, avg_attack, 'r-', label='Average', linewidth=2)
#     ax1.plot(gen, max_attack, 'r--', label='Maximum', linewidth=2)
#     ax1.set_xlabel('Generation', fontsize=12)
#     ax1.set_ylabel('Attack Score', fontsize=12)
#     ax1.set_title('Attack Convergence', fontsize=14)
#     ax1.legend()
#     ax1.grid(True, alpha=0.3)

#     # Defense convergence
#     ax2.plot(gen, avg_defense, 'b-', label='Average', linewidth=2)
#     ax2.plot(gen, max_defense, 'b--', label='Maximum', linewidth=2)
#     ax2.set_xlabel('Generation', fontsize=12)
#     ax2.set_ylabel('Defense Score', fontsize=12)
#     ax2.set_title('Defense Convergence', fontsize=14)
#     ax2.legend()
#     ax2.grid(True, alpha=0.3)

#     plt.tight_layout()
#     plt.savefig(save_path, dpi=150, bbox_inches='tight')
#     plt.close()

#     print(f"Convergence plot saved to '{save_path}'")

