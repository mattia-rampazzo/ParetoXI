"""
Data loading, preprocessing, and normalization functions.
"""

import pandas as pd
from . import config


# Global data structures
df = None
stat_columns = None
gk_pool = None
df_pool = None
mf_pool = None
fw_pool = None
quality_by_role = None


def load_and_preprocess_data(filepath):

    df = pd.read_csv(filepath, encoding='utf-8')

    print(f"Initial dataset size: {len(df)} players")
    df.dropna(subset=['Age', 'player_market_value_euro'], inplace=True)
    print(f"After dropping missing Age/Value: {len(df)} players")

    # This is a subset of the most relevant stats for our purposes
    stat_columns = [
        'npxG_Expected', 'SoT_percent_Standard',
        'PrgP_Progression', 'KP',
        'Int', 'TklW_Tackles',
        'Won_percent_Aerial', 'Blocks_Blocks',
        'PSxG_per_SoT_Expected', 'Save_percent'
    ]

    for col in stat_columns:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    print(df.shape[0])

    # Extract primary position
    df["Pos"] = df["Pos"].apply(lambda x: str(x).split(",")[0])

    return df, stat_columns


# It hides the superstar effect. It makes a 15-goal striker and a 30-goal striker look closer than they are.
def percentile_normalize(df, columns, by_position=True):

    for col in columns:
        if col not in df.columns:
            continue
        norm_col = f'{col}_norm'
        if by_position:
            df[norm_col] = df.groupby('Pos')[col].rank(pct=True)
        else:
            df[norm_col] = df[col].rank(pct=True)
        df[norm_col].fillna(0, inplace=True)
    return df

# potentially soffer for extreme outliers
def min_max_normalize(df, stat_columns):

    for pos in df['Pos'].unique():
        pos_mask = df['Pos'] == pos

        for col in stat_columns:
            # Create a specific column name for normalized stats
            norm_col_name = f"{col}_norm"

            # Get the raw data for this position only
            col_data = df.loc[pos_mask, col]

            # Min-Max Scale: (Value - Min) / (Max - Min)
            if col_data.max() > col_data.min():  # Avoid division by zero
                df.loc[pos_mask, norm_col_name] = (col_data - col_data.min()) / (col_data.max() - col_data.min())
            else:
                df.loc[pos_mask, norm_col_name] = 0.0

    return df

# def calculate_theoretical_max(df):
#     """
#     Calculate true theoretical max by optimizing each objective separately.
    
#     Returns:
#         MAX_ATTACK: Maximum achievable attack score
#         MAX_DEFENSE: Maximum achievable defense score
#     """
#     # Defense: best defensive players at each position
#     gk_def = df[df['Pos'] == 'GK'][['PSxG_per_SoT_Expected_norm', 'Save_percent_norm']].sum(axis=1).max()
#     df_def = df[df['Pos'] == 'DF'][['Won_percent_Aerial_norm', 'TklW_Tackles_norm', 'Blocks_Blocks_norm', 'Int_norm']].sum(axis=1).nlargest(4).sum()
#     mf_def = df[df['Pos'] == 'MF'][['Int_norm', 'TklW_Tackles_norm']].sum(axis=1).nlargest(3).sum()
    
#     MAX_DEFENSE = gk_def + df_def + mf_def
    
#     # Attack: best attacking players at each position
#     mf_off = df[df['Pos'] == 'MF'][['PrgP_Progression_norm', 'KP_norm']].sum(axis=1).nlargest(3).sum()
#     fw_off = df[df['Pos'] == 'FW'][['npxG_Expected_norm', 'SoT_percent_Standard_norm', 'KP_norm']].sum(axis=1).nlargest(3).sum()
    
#     MAX_ATTACK = mf_off + fw_off
    
#     print(f"Theoretical MAX_DEFENSE: {MAX_DEFENSE:.4f}")
#     print(f"Theoretical MAX_ATTACK: {MAX_ATTACK:.4f}")
    
#     return MAX_ATTACK, MAX_DEFENSE

def calculate_theoretical_max(df, budget=None):

    if budget is None:
        # Unconstrained theoretical max (original behavior)
        gk_atk = df[df['Pos'] == 'GK']['PrgP_Progression_norm'].max() * config.ATTACK_WEIGHTS['GK']
        df_atk = df[df['Pos'] == 'DF'][['PrgP_Progression_norm', 'KP_norm']].sum(axis=1).nlargest(4).sum() * config.ATTACK_WEIGHTS['DF']
        mf_atk = df[df['Pos'] == 'MF'][['PrgP_Progression_norm', 'KP_norm']].sum(axis=1).nlargest(3).sum() * config.ATTACK_WEIGHTS['MF']
        fw_atk = df[df['Pos'] == 'FW'][['npxG_Expected_norm', 'SoT_percent_Standard_norm', 'KP_norm']].sum(axis=1).nlargest(3).sum() * config.ATTACK_WEIGHTS['FW']

        MAX_ATTACK = gk_atk + df_atk + mf_atk + fw_atk

        gk_def = df[df['Pos'] == 'GK'][['PSxG_per_SoT_Expected_norm', 'Save_percent_norm']].sum(axis=1).max() * config.DEFENSE_WEIGHTS['GK']
        df_def = df[df['Pos'] == 'DF'][['Won_percent_Aerial_norm', 'TklW_Tackles_norm', 'Blocks_Blocks_norm', 'Int_norm']].sum(axis=1).nlargest(4).sum() * config.DEFENSE_WEIGHTS['DF']
        mf_def = df[df['Pos'] == 'MF'][['Int_norm', 'TklW_Tackles_norm']].sum(axis=1).nlargest(3).sum() * config.DEFENSE_WEIGHTS['MF']
        fw_def = df[df['Pos'] == 'FW'][['Int_norm', 'TklW_Tackles_norm']].sum(axis=1).nlargest(3).sum() * config.DEFENSE_WEIGHTS['FW']

        MAX_DEFENSE = gk_def + df_def + mf_def + fw_def

        print(f"Unconstrained Theoretical MAX_ATTACK: {MAX_ATTACK:.4f}")
        print(f"Unconstrained Theoretical MAX_DEFENSE: {MAX_DEFENSE:.4f}")
        print(f"\nAttack breakdown: GK={gk_atk:.2f}, DF={df_atk:.2f}, MF={mf_atk:.2f}, FW={fw_atk:.2f}")
        print(f"Defense breakdown: GK={gk_def:.2f}, DF={df_def:.2f}, MF={mf_def:.2f}, FW={fw_def:.2f}")

    else:
        # Budget-constrained max using greedy selection
        print(f"\nCalculating budget-constrained max (Budget: €{budget/1e6:.1f}M)...")

        # Helper function to calculate attack score for a player
        def calc_attack_contrib(row):
            if row['Pos'] == 'GK':
                return row['PrgP_Progression_norm'] * config.ATTACK_WEIGHTS['GK']
            elif row['Pos'] == 'DF':
                return (row['PrgP_Progression_norm'] + row['KP_norm']) * config.ATTACK_WEIGHTS['DF']
            elif row['Pos'] == 'MF':
                return (row['PrgP_Progression_norm'] + row['KP_norm']) * config.ATTACK_WEIGHTS['MF']
            else:  # FW
                return (row['npxG_Expected_norm'] + row['SoT_percent_Standard_norm'] + row['KP_norm']) * config.ATTACK_WEIGHTS['FW']

        # Helper function to calculate defense score for a player
        def calc_defense_contrib(row):
            if row['Pos'] == 'GK':
                return (row['PSxG_per_SoT_Expected_norm'] + row['Save_percent_norm']) * config.DEFENSE_WEIGHTS['GK']
            elif row['Pos'] == 'DF':
                return (row['Won_percent_Aerial_norm'] + row['TklW_Tackles_norm'] +
                       row['Blocks_Blocks_norm'] + row['Int_norm']) * config.DEFENSE_WEIGHTS['DF']
            elif row['Pos'] == 'MF':
                return (row['Int_norm'] + row['TklW_Tackles_norm']) * config.DEFENSE_WEIGHTS['MF']
            else:  # FW
                return (row['Int_norm'] + row['TklW_Tackles_norm']) * config.DEFENSE_WEIGHTS['FW']

        # Add contribution columns
        df_temp = df.copy()
        df_temp['attack_contrib'] = df_temp.apply(calc_attack_contrib, axis=1)
        df_temp['defense_contrib'] = df_temp.apply(calc_defense_contrib, axis=1)

        # Greedy selection for max attack under budget
        def greedy_select(objective='attack'):
            squad = []
            total_cost = 0

            for pos, count in [('GK', 1), ('DF', 4), ('MF', 3), ('FW', 3)]:
                pos_players = df_temp[df_temp['Pos'] == pos].copy()

                # Sort by objective (attack or defense contribution) per euro
                if objective == 'attack':
                    pos_players['efficiency'] = pos_players['attack_contrib'] / (pos_players['player_market_value_euro'] + 1)
                else:
                    pos_players['efficiency'] = pos_players['defense_contrib'] / (pos_players['player_market_value_euro'] + 1)

                pos_players = pos_players.sort_values('efficiency', ascending=False)

                selected = 0
                for idx, player in pos_players.iterrows():
                    if idx not in squad and total_cost + player['player_market_value_euro'] <= budget:
                        squad.append(idx)
                        total_cost += player['player_market_value_euro']
                        selected += 1
                        if selected == count:
                            break

                # If couldn't afford efficient players, try cheapest ones
                if selected < count:
                    pos_players = pos_players.sort_values('player_market_value_euro')
                    for idx, player in pos_players.iterrows():
                        if idx not in squad and total_cost + player['player_market_value_euro'] <= budget:
                            squad.append(idx)
                            total_cost += player['player_market_value_euro']
                            selected += 1
                            if selected == count:
                                break

            if len(squad) == 11:
                attack_score = df_temp.loc[squad, 'attack_contrib'].sum()
                defense_score = df_temp.loc[squad, 'defense_contrib'].sum()
                return attack_score, defense_score, total_cost
            else:
                return 0.0, 0.0, 0

        max_attack_score, _, cost_atk = greedy_select('attack')
        _, max_defense_score, cost_def = greedy_select('defense')

        MAX_ATTACK = max_attack_score
        MAX_DEFENSE = max_defense_score

        print(f"Budget-Constrained MAX_ATTACK: {MAX_ATTACK:.4f} (cost: €{cost_atk/1e6:.1f}M)")
        print(f"Budget-Constrained MAX_DEFENSE: {MAX_DEFENSE:.4f} (cost: €{cost_def/1e6:.1f}M)")

    return MAX_ATTACK, MAX_DEFENSE


def initialize_data(filepath="data/final_data.csv"):
    """
    Initialize all global data structures.

    This function must be called before running any optimization.
    """
    global df, stat_columns, gk_pool, df_pool, mf_pool, fw_pool, quality_by_role

    # Load data
    print("Loading and preprocessing data...")
    df, stat_columns = load_and_preprocess_data(filepath)

    # Normalize
    df = min_max_normalize(df, stat_columns)

    # Pre-compute player quality scores
    quality_by_role = {}

    for pos, cols in config.POSITION_STATS.items():
        # Only calculate for players actually in that position pool
        pos_df = df[df['Pos'] == pos]
        # Calculate the average (or sum) of only the relevant columns
        quality_by_role[pos] = pos_df[cols].mean(axis=1).to_dict()

    # Create position pools
    gk_pool = df[df['Pos'] == 'GK'].index.tolist()
    df_pool = df[df['Pos'] == 'DF'].index.tolist()
    mf_pool = df[df['Pos'] == 'MF'].index.tolist()
    fw_pool = df[df['Pos'] == 'FW'].index.tolist()

    print(gk_pool[:3])
    print(df_pool[:3])
    print(mf_pool[:3])
    print(fw_pool[:3])

    print(f"Pool sizes - GK: {len(gk_pool)}, DF: {len(df_pool)}, MF: {len(mf_pool)}, FW: {len(fw_pool)}")

    # Calculate theoretical maxima
    print("\n" + "=" * 70)
    print("CALCULATING THEORETICAL MAXIMA")
    print("=" * 70)

    # Then calculate budget-constrained max (this is what we'll use for normalization)
    # MAX_ATTACK, MAX_DEFENSE = calculate_theoretical_max(df, budget=config.BUDGET)
    MAX_ATTACK, MAX_DEFENSE = calculate_theoretical_max(df, budget=None)
    # Update config module
    config.MAX_ATTACK = MAX_ATTACK
    config.MAX_DEFENSE = MAX_DEFENSE

    print("\n" + "=" * 70)
    print(f"Using Budget-Constrained Maxima for Normalization:")
    print(f"  MAX_ATTACK: {MAX_ATTACK:.4f}")
    print(f"  MAX_DEFENSE: {MAX_DEFENSE:.4f}")
    print("=" * 70)

    return df
