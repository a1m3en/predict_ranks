import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

def load_and_prepare_data():
    """Load and prepare the enhanced dataset for ML"""
    df = pd.read_csv('data/raw/players_enhanced.csv')
    
    print(f"📊 Dataset loaded: {len(df)} players")
    print("First 5 rows of the dataset")
    print(df.head())
    
    print("\nMissing values")
    print(df.isnull().sum())
    
    # Handle missing values if any
    df = df.fillna(df.mean(numeric_only=True))
    
    return df

def feature_engineering(df):
    """Create additional features and encode categorical variables"""
    df_ml = df.copy()
    
    # Encode categorical variables
    encoders = {}
    categorical_columns = ['position', 'nationality', 'club', 'foot']
    
    for col in categorical_columns:
        if col in df_ml.columns:
            le = LabelEncoder()
            df_ml[f'{col}_encoded'] = le.fit_transform(df_ml[col].astype(str))
            encoders[col] = le
    
    # Create age categories
    df_ml['age_category'] = pd.cut(df_ml['age'], 
                                   bins=[0, 20, 25, 30, 40], 
                                   labels=['Young', 'Prime', 'Experienced', 'Veteran'])
    le_age = LabelEncoder()
    df_ml['age_category_encoded'] = le_age.fit_transform(df_ml['age_category'].astype(str))
    encoders['age_category'] = le_age
    
    # Create performance ratios and indices
    df_ml['goal_assist_ratio'] = df_ml['goals'] / (df_ml['assists'] + 1)
    df_ml['performance_index'] = (df_ml['goals_per_90'] + df_ml['assists_per_90']) * 10
    df_ml['efficiency'] = (df_ml['goals'] + df_ml['assists']) / df_ml['matches_played']
    df_ml['value_per_year'] = df_ml['market_value'] / (df_ml['age'] + 1)
    
    # BMI calculation
    df_ml['bmi'] = df_ml['weight_kg'] / ((df_ml['height_cm'] / 100) ** 2)
    
    # Contract value indicator
    df_ml['contract_value_indicator'] = df_ml['market_value'] * df_ml['contract_years_remaining']
    
    return df_ml, encoders

def select_features(df_ml):
    """Select the most relevant features for the ML model"""
    feature_columns = [
        # Basic info
        'age', 'height_cm', 'weight_kg', 'bmi',
        
        # Encoded categorical
        'position_encoded', 'nationality_encoded', 'club_encoded', 'foot_encoded',
        'age_category_encoded',
        
        # Performance metrics
        'goals', 'assists', 'minutes_played', 'matches_played',
        'goals_per_90', 'assists_per_90', 'yellow_cards', 'red_cards',
        
        # Competition level
        'league_level', 'international_caps', 'champions_league',
        
        # Contract & market
        'contract_years_remaining', 'previous_market_value',
        
        # Derived features
        'goal_assist_ratio', 'performance_index', 'efficiency',
        'value_per_year', 'contract_value_indicator'
    ]
    
    # Filter only existing columns
    available_features = [col for col in feature_columns if col in df_ml.columns]
    
    X = df_ml[available_features]
    y = df_ml['market_value']  # Fixed: using 'market_value' instead of 'MarketValue'
    
    return X, y, available_features

def train_models(X_train, y_train, X_test, y_test):
    """Train multiple ML models and compare performance"""
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42),
        'Linear Regression': LinearRegression()
    }
    
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"\n🔄 Training {name}...")
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        
        results[name] = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R²': r2,
            'CV_R²_mean': cv_scores.mean(),
            'CV_R²_std': cv_scores.std()
        }
        
        trained_models[name] = model
        
        print(f"  MAE: {mae:.2f}M€")
        print(f"  RMSE: {rmse:.2f}M€") 
        print(f"  R²: {r2:.3f}")
        print(f"  CV R² (mean±std): {cv_scores.mean():.3f}±{cv_scores.std():.3f}")
    
    return results, trained_models

def optimize_best_model(X_train, y_train, X_test, y_test):
    """Optimize the best performing model with hyperparameter tuning"""
    print("\n🔧 Optimizing Random Forest model...")
    
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    rf = RandomForestRegressor(random_state=42)
    grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    
    # Evaluate optimized model
    y_pred_optimized = best_model.predict(X_test)
    mae_opt = mean_absolute_error(y_test, y_pred_optimized)
    rmse_opt = np.sqrt(mean_squared_error(y_test, y_pred_optimized))
    r2_opt = r2_score(y_test, y_pred_optimized)
    
    print(f"✅ Optimized Random Forest:")
    print(f"  Best parameters: {grid_search.best_params_}")
    print(f"  MAE: {mae_opt:.2f}M€")
    print(f"  RMSE: {rmse_opt:.2f}M€")
    print(f"  R²: {r2_opt:.3f}")
    
    return best_model, grid_search.best_params_

def analyze_feature_importance(model, feature_names):
    """Analyze and visualize feature importance"""
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n📈 Top 10 Most Important Features:")
        print(importance_df.head(10))
        
        # Plot feature importance
        plt.figure(figsize=(10, 8))
        sns.barplot(data=importance_df.head(15), x='importance', y='feature', palette='viridis')
        plt.title('Top 15 Feature Importances for Market Value Prediction')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.savefig('data/raw/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return importance_df
    
    return None

def create_prediction_visualizations(y_test, y_pred, model_name):
    """Create visualizations for model predictions"""
    plt.figure(figsize=(12, 5))
    
    # Actual vs Predicted scatter plot
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, y_pred, alpha=0.6, color='blue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Market Value (M€)')
    plt.ylabel('Predicted Market Value (M€)')
    plt.title(f'{model_name}: Actual vs Predicted')
    plt.grid(True, alpha=0.3)
    
    # Residuals plot
    plt.subplot(1, 2, 2)
    residuals = y_test - y_pred
    plt.scatter(y_pred, residuals, alpha=0.6, color='green')
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Market Value (M€)')
    plt.ylabel('Residuals (M€)')
    plt.title(f'{model_name}: Residuals Plot')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/raw/model_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()

def save_model_and_encoders(model, encoders, feature_names):
    """Save the trained model and encoders for future use"""
    os.makedirs('models', exist_ok=True)
    
    # Save model
    joblib.dump(model, 'models/market_value_predictor.pkl')
    
    # Save encoders
    joblib.dump(encoders, 'models/encoders.pkl')
    
    # Save feature names
    joblib.dump(feature_names, 'models/feature_names.pkl')
    
    print("\n💾 Model and encoders saved to 'models/' directory")

def main():
    """Main training pipeline"""
    print("🚀 Starting Player Market Value Prediction Training...")
    
    # Load and prepare data
    df = load_and_prepare_data()
    
    # Feature engineering
    df_ml, encoders = feature_engineering(df)
    
    # Select features
    X, y, feature_names = select_features(df_ml)
    
    print(f"\n📋 Final feature set: {len(feature_names)} features")
    print(f"Target variable range: {y.min():.1f}M€ - {y.max():.1f}M€")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set: {X_train.shape[0]} players")
    print(f"Test set: {X_test.shape[0]} players")
    
    # Train models
    results, trained_models = train_models(X_train, y_train, X_test, y_test)
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda k: results[k]['R²'])
    best_model = trained_models[best_model_name]
    
    print(f"\n🏆 Best model: {best_model_name} (R² = {results[best_model_name]['R²']:.3f})")
    
    # Optimize best model
    optimized_model, best_params = optimize_best_model(X_train, y_train, X_test, y_test)
    
    # Analyze feature importance
    importance_df = analyze_feature_importance(optimized_model, feature_names)
    
    # Create visualizations
    y_pred_final = optimized_model.predict(X_test)
    create_prediction_visualizations(y_test, y_pred_final, "Optimized Random Forest")
    
    # Save model
    save_model_and_encoders(optimized_model, encoders, feature_names)
    
    print("\n✅ Training completed successfully!")
    print("\nNext steps:")
    print("1. Use the saved model to predict market values for new players")
    print("2. Analyze feature importance to understand key factors")
    print("3. Create a prediction interface for real-time use")

if __name__ == "__main__":
    main()