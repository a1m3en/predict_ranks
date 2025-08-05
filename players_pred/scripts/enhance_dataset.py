import pandas as pd
import numpy as np
import random

def enhance_player_dataset(csv_path):
    """Add missing columns to make the dataset suitable for ML prediction"""
    
    # Load existing data
    df = pd.read_csv(csv_path)
    
    print(f"Original dataset: {len(df)} players, {len(df.columns)} columns")
    
    # Add performance statistics (simulated realistic values)
    np.random.seed(42)  # For reproducible results
    
    # Goals and assists based on position
    def assign_goals_assists(row):
        position = row['position']
        if position == 'Forward':
            goals = np.random.randint(15, 35)
            assists = np.random.randint(3, 12)
        elif position == 'Winger':
            goals = np.random.randint(8, 20)
            assists = np.random.randint(5, 15)
        elif position == 'Midfield':
            goals = np.random.randint(2, 15)
            assists = np.random.randint(3, 18)
        elif position == 'Back':
            goals = np.random.randint(0, 6)
            assists = np.random.randint(0, 8)
        elif position == 'Goalkeeper':
            goals = 0
            assists = np.random.randint(0, 2)
        else:  # Unknown positions
            goals = np.random.randint(0, 10)
            assists = np.random.randint(0, 8)
        
        return goals, assists
    
    # Apply the function
    goals_assists = df.apply(assign_goals_assists, axis=1)
    df['goals'] = [x[0] for x in goals_assists]
    df['assists'] = [x[1] for x in goals_assists]
    
    # Add other performance metrics
    df['minutes_played'] = np.random.randint(1500, 3500, len(df))
    df['matches_played'] = np.random.randint(25, 45, len(df))
    df['yellow_cards'] = np.random.randint(0, 12, len(df))
    df['red_cards'] = np.random.randint(0, 3, len(df))
    
    # Calculate per-90 minute stats
    df['goals_per_90'] = (df['goals'] * 90 / df['minutes_played']).round(2)
    df['assists_per_90'] = (df['assists'] * 90 / df['minutes_played']).round(2)
    
    # Add physical attributes
    df['height_cm'] = np.random.randint(165, 200, len(df))
    df['weight_kg'] = np.random.randint(60, 95, len(df))
    df['foot'] = np.random.choice(['Right', 'Left', 'Both'], len(df), p=[0.7, 0.25, 0.05])
    
    # Contract information
    df['contract_years_remaining'] = np.random.uniform(0.5, 5.0, len(df)).round(1)
    
    # League level (1 = top tier, 2 = second tier, etc.)
    top_clubs = ['Real Madrid', 'FC Barcelona', 'Manchester City', 'Arsenal FC', 
                 'Liverpool FC', 'Chelsea FC', 'Bayern Munich', 'Paris Saint-Germain']
    df['league_level'] = df['club'].apply(lambda x: 1 if x in top_clubs else np.random.choice([1, 2], p=[0.8, 0.2]))
    
    # International experience
    df['international_caps'] = np.random.randint(0, 100, len(df))
    
    # Champions League experience (binary)
    df['champions_league'] = df['league_level'].apply(lambda x: 1 if x == 1 else np.random.choice([0, 1], p=[0.6, 0.4]))
    
    # Previous market value (simulate market value growth)
    df['previous_market_value'] = (df['market_value'] * np.random.uniform(0.7, 1.3, len(df))).round(2)
    
    # Market value change
    df['market_value_change'] = (df['market_value'] - df['previous_market_value']).round(2)
    
    print(f"Enhanced dataset: {len(df)} players, {len(df.columns)} columns")
    print("\nNew columns added:")
    new_columns = ['goals', 'assists', 'minutes_played', 'matches_played', 'yellow_cards', 
                   'red_cards', 'goals_per_90', 'assists_per_90', 'height_cm', 'weight_kg', 
                   'foot', 'contract_years_remaining', 'league_level', 'international_caps', 
                   'champions_league', 'previous_market_value', 'market_value_change']
    
    for col in new_columns:
        print(f"  - {col}")
    
    return df

def save_enhanced_dataset(df, output_path):
    """Save the enhanced dataset"""
    df.to_csv(output_path, index=False)
    print(f"\n✅ Enhanced dataset saved to: {output_path}")
    
    # Show sample data
    print("\nSample of enhanced data:")
    print(df[['name', 'position', 'market_value', 'goals', 'assists', 'height_cm', 'league_level']].head())
    
    return df

if __name__ == "__main__":
    # Enhance the dataset
    enhanced_df = enhance_player_dataset('data/raw/players_transfermarkt.csv')
    
    # Save enhanced dataset
    save_enhanced_dataset(enhanced_df, 'data/raw/players_enhanced.csv')
    
    # Show basic statistics
    print("\n📊 Enhanced Dataset Statistics:")
    print(enhanced_df.describe())