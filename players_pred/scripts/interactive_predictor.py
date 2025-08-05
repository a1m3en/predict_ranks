import joblib
import pandas as pd

def load_model():
    """Load the trained model and encoders"""
    try:
        model = joblib.load('models/market_value_predictor.pkl')
        encoders = joblib.load('models/encoders.pkl')
        feature_names = joblib.load('models/feature_names.pkl')
        return model, encoders, feature_names
    except FileNotFoundError:
        print("❌ Model files not found. Please run 'python scripts/model.py' first!")
        return None, None, None

def safe_int_input(prompt, min_val=None, max_val=None):
    """Safely get integer input with validation"""
    while True:
        try:
            value = int(input(prompt))
            if min_val is not None and value < min_val:
                print(f"⚠️ Value must be at least {min_val}")
                continue
            if max_val is not None and value > max_val:
                print(f"⚠️ Value must be at most {max_val}")
                continue
            return value
        except ValueError:
            print("⚠️ Please enter a valid integer number")

def safe_float_input(prompt, min_val=None, max_val=None):
    """Safely get float input with validation"""
    while True:
        try:
            value = float(input(prompt))
            if min_val is not None and value < min_val:
                print(f"⚠️ Value must be at least {min_val}")
                continue
            if max_val is not None and value > max_val:
                print(f"⚠️ Value must be at most {max_val}")
                continue
            return value
        except ValueError:
            print("⚠️ Please enter a valid number")

def safe_height_input():
    """Get height input and convert to centimeters if needed"""
    while True:
        height_str = input("Height (cm or m, e.g., 182 or 1.82): ").strip()
        try:
            height = float(height_str)
            # If height is less than 10, assume it's in meters
            if height < 10:
                height_cm = int(height * 100)
                print(f"✅ Converted {height}m to {height_cm}cm")
            else:
                height_cm = int(height)
            
            # Validate reasonable height range
            if 150 <= height_cm <= 220:
                return height_cm
            else:
                print("⚠️ Height should be between 150cm and 220cm")
        except ValueError:
            print("⚠️ Please enter a valid height (e.g., 182 or 1.82)")

def get_user_input():
    """Get player details from user input"""
    print("\n⚽ Enter Player Details:")
    print("=" * 30)
    
    player_data = {}
    
    # Basic info
    player_data['name'] = input("Player Name: ").strip()
    player_data['age'] = safe_int_input("Age (15-40): ", 15, 40)
    
    # Position
    print("\nPosition options: Forward, Midfield, Winger, Back, Goalkeeper")
    while True:
        position = input("Position: ").strip()
        valid_positions = ['Forward', 'Midfield', 'Winger', 'Back', 'Goalkeeper']
        if position in valid_positions:
            player_data['position'] = position
            break
        else:
            print(f"⚠️ Please choose from: {', '.join(valid_positions)}")
    
    # Performance
    player_data['goals'] = safe_int_input("Goals scored this season (0-50): ", 0, 50)
    player_data['assists'] = safe_int_input("Assists this season (0-30): ", 0, 30)
    player_data['matches_played'] = safe_int_input("Matches played (1-50): ", 1, 50)
    player_data['minutes_played'] = safe_int_input("Minutes played (100-4000): ", 100, 4000)
    
    # Calculate per-90 stats
    player_data['goals_per_90'] = round((player_data['goals'] * 90) / player_data['minutes_played'], 2)
    player_data['assists_per_90'] = round((player_data['assists'] * 90) / player_data['minutes_played'], 2)
    
    print(f"✅ Calculated: {player_data['goals_per_90']} goals/90min, {player_data['assists_per_90']} assists/90min")
    
    # Physical
    player_data['height_cm'] = safe_height_input()
    player_data['weight_kg'] = safe_int_input("Weight (kg, 50-120): ", 50, 120)
    
    # Foot
    print("\nFoot options: Right, Left, Both")
    while True:
        foot = input("Preferred foot: ").strip()
        if foot in ['Right', 'Left', 'Both']:
            player_data['foot'] = foot
            break
        else:
            print("⚠️ Please choose: Right, Left, or Both")
    
    # Club info
    print("\nClub examples: Real Madrid, FC Barcelona, Manchester City, Arsenal FC, Liverpool FC")
    player_data['club'] = input("Current club: ").strip()
    
    print("\nNationality examples: Spain, England, Brazil, France, Germany, Argentina")
    player_data['nationality'] = input("Nationality: ").strip()
    
    # Contract and competition
    player_data['contract_years_remaining'] = safe_float_input("Contract years remaining (0.5-5.0): ", 0.5, 5.0)
    
    print("\nLeague level: 1 (top leagues like Premier League, La Liga), 2 (second tier)")
    player_data['league_level'] = safe_int_input("League level (1-2): ", 1, 2)
    
    player_data['international_caps'] = safe_int_input("International caps (0-150): ", 0, 150)
    
    print("\nChampions League: 1 (yes), 0 (no)")
    player_data['champions_league'] = safe_int_input("Champions League experience (1/0): ", 0, 1)
    
    # Previous market value
    player_data['previous_market_value'] = safe_float_input("Previous market value (M€, 1-300): ", 1, 300)
    
    # Discipline
    player_data['yellow_cards'] = safe_int_input("Yellow cards this season (0-15): ", 0, 15)
    player_data['red_cards'] = safe_int_input("Red cards this season (0-5): ", 0, 5)
    
    return player_data

def predict_player_value(model, encoders, feature_names, player_data):
    """Predict market value for the input player"""
    
    try:
        # Create DataFrame
        df_new = pd.DataFrame([player_data])
        
        # Encode categorical variables
        for col, encoder in encoders.items():
            if col in df_new.columns:
                try:
                    df_new[f'{col}_encoded'] = encoder.transform(df_new[col])
                except ValueError:
                    # Handle unknown categories by using the most common value
                    most_common = encoder.classes_[0]
                    print(f"⚠️ Unknown {col}: '{df_new[col].iloc[0]}'. Using '{most_common}' instead.")
                    df_new[col] = most_common
                    df_new[f'{col}_encoded'] = encoder.transform(df_new[col])
        
        # Create derived features
        df_new['age_category'] = pd.cut(df_new['age'], 
                                       bins=[0, 20, 25, 30, 40], 
                                       labels=['Young', 'Prime', 'Experienced', 'Veteran'])
        df_new['age_category_encoded'] = encoders['age_category'].transform(df_new['age_category'].astype(str))
        
        df_new['goal_assist_ratio'] = df_new['goals'] / (df_new['assists'] + 1)
        df_new['performance_index'] = (df_new['goals_per_90'] + df_new['assists_per_90']) * 10
        df_new['efficiency'] = (df_new['goals'] + df_new['assists']) / df_new['matches_played']
        df_new['value_per_year'] = df_new['previous_market_value'] / (df_new['age'] + 1)
        df_new['bmi'] = df_new['weight_kg'] / ((df_new['height_cm'] / 100) ** 2)
        df_new['contract_value_indicator'] = df_new['previous_market_value'] * df_new['contract_years_remaining']
        
        # Select features
        X_new = df_new[feature_names]
        
        # Make prediction
        predicted_value = model.predict(X_new)[0]
        
        return predicted_value, df_new
        
    except Exception as e:
        print(f"❌ Error making prediction: {e}")
        return None, None

def display_prediction_results(player_data, predicted_value, df_processed):
    """Display the prediction results with analysis"""
    
    print("\n" + "="*60)
    print("🎯 MARKET VALUE PREDICTION RESULTS")
    print("="*60)
    
    print(f"\n⚽ Player: {player_data['name']}")
    print(f"📍 Position: {player_data['position']}, Age: {player_data['age']}")
    print(f"🏆 Club: {player_data['club']} ({player_data['nationality']})")
    
    print(f"\n📊 Performance This Season:")
    print(f"   Goals: {player_data['goals']} ({player_data['goals_per_90']}/90min)")
    print(f"   Assists: {player_data['assists']} ({player_data['assists_per_90']}/90min)")
    print(f"   Matches: {player_data['matches_played']}")
    
    print(f"\n💰 Market Value Assessment:")
    print(f"   Previous Value: {player_data['previous_market_value']:.1f}M€")
    print(f"   🎯 PREDICTED VALUE: {predicted_value:.1f}M€")
    
    # Calculate change
    change = predicted_value - player_data['previous_market_value']
    change_percent = (change / player_data['previous_market_value']) * 100
    
    if change > 0:
        print(f"   📈 Value INCREASED by {change:.1f}M€ ({change_percent:.1f}%)")
        print(f"   💚 Positive trend!")
    elif change < 0:
        print(f"   📉 Value DECREASED by {abs(change):.1f}M€ ({abs(change_percent):.1f}%)")
        print(f"   ⚠️ Declining value")
    else:
        print(f"   ➡️ Value STABLE")
    
    # Value category
    if predicted_value >= 100:
        print(f"   🌟 SUPERSTAR tier (100M€+)")
    elif predicted_value >= 50:
        print(f"   ⭐ ELITE tier (50-100M€)")
    elif predicted_value >= 25:
        print(f"   🚀 PREMIUM tier (25-50M€)")
    else:
        print(f"   📈 DEVELOPING tier (<25M€)")

def main():
    """Main interactive prediction function"""
    
    print("🚀 INTERACTIVE PLAYER VALUE PREDICTOR")
    print("="*50)
    print("Welcome to the AI-powered football player market value predictor!")
    
    # Load model
    model, encoders, feature_names = load_model()
    if model is None:
        return
    
    while True:
        # Get user input
        player_data = get_user_input()
        
        # Make prediction
        predicted_value, df_processed = predict_player_value(model, encoders, feature_names, player_data)
        
        if predicted_value is not None:
            # Display results
            display_prediction_results(player_data, predicted_value, df_processed)
        
        # Ask if user wants to continue
        print("\n" + "="*60)
        continue_choice = input("\n🔄 Predict another player? (y/n): ").lower().strip()
        if continue_choice != 'y':
            break
    
    print("\n👋 Thanks for using the Player Value Predictor!")
    print("⚽ Keep discovering football talent! 🌟")

if __name__ == "__main__":
    main()