import joblib
import pandas as pd
import numpy as np

def load_saved_model():
    """Load the trained model and encoders"""
    model = joblib.load('models/market_value_predictor.pkl')
    encoders = joblib.load('models/encoders.pkl')
    feature_names = joblib.load('models/feature_names.pkl')
    return model, encoders, feature_names

def predict_new_player(model, encoders, feature_names, player_data):
    """Predict market value for a new player"""
    
    # Create a DataFrame with the new player data
    df_new = pd.DataFrame([player_data])
    
    # Apply the same preprocessing as training
    # Encode categorical variables
    for col, encoder in encoders.items():
        if col in df_new.columns:
            df_new[f'{col}_encoded'] = encoder.transform(df_new[col])
    
    # Create derived features
    df_new['age_category'] = pd.cut(df_new['age'], 
                                   bins=[0, 20, 25, 30, 40], 
                                   labels=['Young', 'Prime', 'Experienced', 'Veteran'])
    df_new['age_category_encoded'] = encoders['age_category'].transform(df_new['age_category'].astype(str))
    
    df_new['goal_assist_ratio'] = df_new['goals'] / (df_new['assists'] + 1)
    df_new['performance_index'] = (df_new['goals_per_90'] + df_new['assists_per_90']) * 10
    df_new['efficiency'] = (df_new['goals'] + df_new['assists']) / df_new['matches_played']
    df_new['value_per_year'] = df_new['previous_market_value'] / (df_new['age'] + 1)  # Use previous value for prediction
    df_new['bmi'] = df_new['weight_kg'] / ((df_new['height_cm'] / 100) ** 2)
    df_new['contract_value_indicator'] = df_new['previous_market_value'] * df_new['contract_years_remaining']
    
    # Select features in the same order as training
    X_new = df_new[feature_names]
    
    # Make prediction
    predicted_value = model.predict(X_new)[0]
    
    return predicted_value

def test_realistic_scenarios():
    """Test the model with realistic player scenarios"""
    
    model, encoders, feature_names = load_saved_model()
    
    # Test scenarios
    test_players = [
        {
            'name': 'Rising Star Midfielder',
            'age': 20,
            'position': 'Midfield',
            'nationality': 'Brazil',
            'club': 'Real Madrid',
            'goals': 8,
            'assists': 12,
            'minutes_played': 2500,
            'matches_played': 30,
            'goals_per_90': 0.29,
            'assists_per_90': 0.43,
            'height_cm': 175,
            'weight_kg': 72,
            'foot': 'Right',
            'contract_years_remaining': 4.0,
            'league_level': 1,
            'international_caps': 5,
            'champions_league': 1,
            'previous_market_value': 45.0,  # Previous value 45M€
            'yellow_cards': 3,
            'red_cards': 0
        },
        {
            'name': 'Veteran Striker',
            'age': 32,
            'position': 'Forward',
            'nationality': 'England',
            'club': 'Manchester City',
            'goals': 25,
            'assists': 8,
            'minutes_played': 2800,
            'matches_played': 35,
            'goals_per_90': 0.80,
            'assists_per_90': 0.26,
            'height_cm': 185,
            'weight_kg': 80,
            'foot': 'Right',
            'contract_years_remaining': 1.5,
            'league_level': 1,
            'international_caps': 60,
            'champions_league': 1,
            'previous_market_value': 90.0,  # Previous value 90M€
            'yellow_cards': 5,
            'red_cards': 1
        }
    ]
    
    print("🔮 Testing Model Predictions on New Players")
    print("=" * 50)
    
    for i, player in enumerate(test_players, 1):
        predicted_value = predict_new_player(model, encoders, feature_names, player)
        
        print(f"\n🧑‍⚽ Player {i}: {player['name']}")
        print(f"Age: {player['age']}, Position: {player['position']}")
        print(f"Goals: {player['goals']}, Assists: {player['assists']}")
        print(f"Previous Market Value: {player['previous_market_value']}M€")
        print(f"🎯 Predicted Current Value: {predicted_value:.1f}M€")
        
        # Calculate change
        change = predicted_value - player['previous_market_value']
        change_percent = (change / player['previous_market_value']) * 100
        
        if change > 0:
            print(f"📈 Value increased by {change:.1f}M€ ({change_percent:.1f}%)")
        else:
            print(f"📉 Value decreased by {abs(change):.1f}M€ ({abs(change_percent):.1f}%)")

if __name__ == "__main__":
    test_realistic_scenarios()