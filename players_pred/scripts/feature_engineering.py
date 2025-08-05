import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

def prepare_features_for_ml(df):
    """Prepare features for machine learning model"""
    
    # Create a copy to avoid modifying original data
    df_ml = df.copy()
    
    # Encode categorical variables
    le_position = LabelEncoder()
    le_nationality = LabelEncoder()
    le_club = LabelEncoder()
    le_foot = LabelEncoder()
    
    df_ml['position_encoded'] = le_position.fit_transform(df_ml['position'])
    df_ml['nationality_encoded'] = le_nationality.fit_transform(df_ml['nationality'])
    df_ml['club_encoded'] = le_club.fit_transform(df_ml['club'])
    df_ml['foot_encoded'] = le_foot.fit_transform(df_ml['foot'])
    
    # Create age categories
    df_ml['age_category'] = pd.cut(df_ml['age'], bins=[0, 20, 25, 30, 40], labels=['Young', 'Prime', 'Experienced', 'Veteran'])
    df_ml['age_category_encoded'] = LabelEncoder().fit_transform(df_ml['age_category'])
    
    # Create performance ratios
    df_ml['goal_assist_ratio'] = df_ml['goals'] / (df_ml['assists'] + 1)  # +1 to avoid division by zero
    df_ml['performance_index'] = (df_ml['goals_per_90'] + df_ml['assists_per_90']) * 10
    
    # Select features for ML model
    feature_columns = [
        'age', 'position_encoded', 'nationality_encoded', 'club_encoded',
        'goals', 'assists', 'minutes_played', 'matches_played',
        'goals_per_90', 'assists_per_90', 'height_cm', 'weight_kg',
        'foot_encoded', 'contract_years_remaining', 'league_level',
        'international_caps', 'champions_league', 'previous_market_value',
        'age_category_encoded', 'goal_assist_ratio', 'performance_index'
    ]
    
    X = df_ml[feature_columns]
    y = df_ml['market_value']
    
    return X, y, feature_columns

if __name__ == "__main__":
    # Load enhanced dataset
    df = pd.read_csv('data/raw/players_enhanced.csv')
    
    # Prepare features
    X, y, features = prepare_features_for_ml(df)
    
    print("Features prepared for ML:")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    print(f"Features: {features}")