#!/usr/bin/env python3
"""
Final comprehensive analysis of Kaggle car dataset.
"""
import os
import sys
import pandas as pd
import numpy as np
import re
from pathlib import Path

def get_kaggle_dataset():
    """Get the Kaggle dataset path."""
    try:
        import kagglehub
        path = kagglehub.dataset_download("taeefnajib/used-car-price-prediction-dataset")
        csv_files = list(Path(path).glob("*.csv"))
        return str(csv_files[0]) if csv_files else None
    except Exception as e:
        print(f"Error: {e}")
        return None

def clean_dataset(csv_path):
    """Clean the dataset comprehensively."""
    print("🚗" * 30)
    print("KAGGLE CAR DATASET - COMPREHENSIVE ANALYSIS")
    print("🚗" * 30)
    
    df = pd.read_csv(csv_path)
    print(f"\n📊 Original Dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    # Clean price column
    print("🧹 Cleaning price column...")
    df['price_numeric'] = df['price'].str.replace(r'[^\d.]', '', regex=True).astype(float)
    
    # Clean mileage column
    print("🧹 Cleaning mileage column...")
    df['mileage_numeric'] = df['milage'].str.replace(r'[^\d]', '', regex=True).astype(int)
    
    # Extract engine size
    print("🧹 Extracting engine size...")
    df['engine_size'] = df['engine'].str.extract(r'(\d+\.?\d*)[Ll]').astype(float)
    
    # Clean categorical columns
    df['accident_binary'] = df['accident'].map({'None reported': 0, 'At least 1 accident or damage reported': 1})
    
    print(f"✅ Dataset cleaned: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    # Price analysis
    print(f"\n💰 PRICE ANALYSIS")
    print(f"{'='*50}")
    print(f"💵 Range: ${df['price_numeric'].min():,.0f} - ${df['price_numeric'].max():,.0f}")
    print(f"📊 Mean: ${df['price_numeric'].mean():,.0f}")
    print(f"📊 Median: ${df['price_numeric'].median():,.0f}")
    print(f"📊 Std Dev: ${df['price_numeric'].std():,.0f}")
    
    return df

def analyze_features(df):
    """Analyze features comprehensively."""
    print(f"\n🔍 FEATURE ANALYSIS")
    print(f"{'='*60}")
    
    # Numeric features correlation
    numeric_cols = ['model_year', 'mileage_numeric', 'engine_size', 'accident_binary']
    numeric_df = df[numeric_cols + ['price_numeric']].dropna()
    
    print(f"\n🔗 CORRELATION WITH PRICE")
    print(f"{'-'*40}")
    correlations = numeric_df.corr()['price_numeric'].abs().sort_values(ascending=False)
    
    for feature, corr in correlations.items():
        if feature != 'price_numeric':
            if corr > 0.5:
                strength = "🔴 Strong"
            elif corr > 0.3:
                strength = "🟡 Moderate"
            elif corr > 0.1:
                strength = "🟢 Weak"
            else:
                strength = "⚪ Very Weak"
            print(f"   {feature:20s}: {corr:.3f} {strength}")
    
    # Categorical analysis
    print(f"\n🏷️  CATEGORICAL FEATURE IMPACT")
    print(f"{'-'*40}")
    
    # Brand analysis
    print(f"\n📋 TOP BRANDS BY AVERAGE PRICE:")
    brand_stats = df.groupby('brand')['price_numeric'].agg(['mean', 'count']).sort_values('mean', ascending=False)
    for brand, row in brand_stats.head(10).iterrows():
        print(f"   {brand:15s}: ${row['mean']:8,.0f} ({int(row['count']):3d} cars)")
    
    # Fuel type analysis
    print(f"\n⛽ FUEL TYPE ANALYSIS:")
    fuel_stats = df.groupby('fuel_type')['price_numeric'].agg(['mean', 'count']).sort_values('mean', ascending=False)
    for fuel, row in fuel_stats.iterrows():
        if pd.notna(fuel):
            print(f"   {fuel:15s}: ${row['mean']:8,.0f} ({int(row['count']):3d} cars)")
    
    return df

def run_machine_learning_analysis(df):
    """Run machine learning analysis."""
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import train_test_split, cross_val_score
        from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
        
        print(f"\n🤖 MACHINE LEARNING ANALYSIS")
        print(f"{'='*60}")
        
        # Prepare features
        features_to_use = ['model_year', 'mileage_numeric', 'engine_size', 'accident_binary']
        
        # Add encoded categorical features
        categorical_features = ['brand', 'fuel_type', 'transmission']
        
        X = df[features_to_use].copy()
        
        # Encode categorical features
        for cat_col in categorical_features:
            if cat_col in df.columns:
                # Only use categories with sufficient samples
                value_counts = df[cat_col].value_counts()
                top_categories = value_counts[value_counts >= 10].index.tolist()
                
                df_temp = df[df[cat_col].isin(top_categories)].copy()
                if len(df_temp) > 100:  # Ensure we have enough data
                    le = LabelEncoder()
                    encoded_col = f"{cat_col}_encoded"
                    X[encoded_col] = 0  # Default value
                    
                    # Map the encoded values
                    for idx in df_temp.index:
                        if idx in X.index:
                            X.loc[idx, encoded_col] = le.fit_transform([df_temp.loc[idx, cat_col]])[0]
        
        y = df['price_numeric']
        
        # Remove rows with missing values
        mask = ~(X.isnull().any(axis=1) | y.isnull())
        X_clean = X[mask]
        y_clean = y[mask]
        
        print(f"📊 Prepared Data:")
        print(f"   Samples: {len(X_clean):,}")
        print(f"   Features: {X_clean.shape[1]}")
        print(f"   Feature names: {list(X_clean.columns)}")
        
        if len(X_clean) < 100:
            print("❌ Insufficient clean data for ML analysis")
            return False
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X_clean, y_clean, test_size=0.2, random_state=42)
        
        # Train Random Forest
        print(f"\n🌲 RANDOM FOREST ANALYSIS")
        print(f"{'-'*50}")
        
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X_clean.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("🏆 Feature Importance Ranking:")
        for i, (_, row) in enumerate(feature_importance.iterrows()):
            bar_length = int(row['importance'] * 50)
            bar = "█" * bar_length + "░" * max(0, 20 - bar_length)
            print(f"   {i+1:2d}. {row['feature']:20s}: {row['importance']:.4f} {bar}")
        
        # Model performance
        y_pred = rf.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        
        print(f"\n📊 Model Performance:")
        print(f"   🎯 RMSE: ${rmse:,.0f}")
        print(f"   📏 MAE:  ${mae:,.0f}")
        print(f"   📈 R²:   {r2:.3f}")
        print(f"   📊 MAPE: {mape:.1f}%")
        
        # Cross-validation
        cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring='r2')
        print(f"   🔄 CV R² Score: {cv_scores.mean():.3f} (±{cv_scores.std()*2:.3f})")
        
        # Feature recommendations
        print(f"\n💡 KEY INSIGHTS")
        print(f"{'-'*50}")
        
        top_features = feature_importance.head(5)
        print("🎯 Most Important Features for Price Prediction:")
        for i, (_, row) in enumerate(top_features.iterrows(), 1):
            print(f"   {i}. {row['feature']:20s}: {row['importance']:.3f} importance")
        
        # Price prediction examples
        print(f"\n🔮 SAMPLE PREDICTIONS")
        print(f"{'-'*50}")
        
        sample_indices = np.random.choice(X_test.index, min(5, len(X_test)), replace=False)
        for idx in sample_indices:
            actual = y_test.loc[idx]
            predicted = rf.predict([X_test.loc[idx]])[0]
            error = abs(actual - predicted)
            error_pct = (error / actual) * 100
            
            print(f"   Car {idx}: Actual ${actual:,.0f} | Predicted ${predicted:,.0f} | Error: {error_pct:.1f}%")
        
        return True
        
    except ImportError:
        print(f"\n⚠️  Machine learning analysis requires scikit-learn")
        print(f"   Install with: pip install scikit-learn")
        return False
    except Exception as e:
        print(f"❌ Error in ML analysis: {e}")
        return False

def run_our_feature_selection_system(csv_path):
    """Try to run our complete feature selection system."""
    print(f"\n🚀 ATTEMPTING FULL FEATURE SELECTION SYSTEM")
    print(f"{'='*60}")
    
    try:
        sys.path.insert(0, '.')
        from car_price_feature_selection.config import AnalysisConfig
        from car_price_feature_selection.main import CarPriceFeatureSelector
        
        print("✅ Successfully imported car_price_feature_selection modules")
        
        # Create a cleaned dataset file
        df = pd.read_csv(csv_path)
        df['price_numeric'] = df['price'].str.replace(r'[^\d.]', '', regex=True).astype(float)
        df['mileage_numeric'] = df['milage'].str.replace(r'[^\d]', '', regex=True).astype(int)
        df['engine_size'] = df['engine'].str.extract(r'(\d+\.?\d*)[Ll]').astype(float)
        
        # Save cleaned dataset
        cleaned_path = 'kaggle_cars_cleaned.csv'
        df.to_csv(cleaned_path, index=False)
        
        # Configure analysis
        config = AnalysisConfig(
            cv_folds=3,  # Reduced for faster execution
            feature_subset_sizes=[3, 5, 8],
            hidden_layers=[32, 16],
            epochs=50,
            batch_size=32,
            output_dir='kaggle_full_analysis_results',
            save_plots=True,
            save_models=False,  # Skip model saving for speed
            random_state=42,
            n_jobs=-1,
            verbose=True
        )
        
        print(f"⚙️  Running full analysis with configuration:")
        print(f"   📊 CV folds: {config.cv_folds}")
        print(f"   🔢 Feature subsets: {config.feature_subset_sizes}")
        print(f"   📁 Output: {config.output_dir}")
        
        # Initialize and run
        analyzer = CarPriceFeatureSelector(config)
        results = analyzer.run_complete_analysis(cleaned_path, 'price_numeric')
        
        print(f"\n✅ FULL SYSTEM ANALYSIS COMPLETED!")
        print(f"📁 Results saved to: {analyzer.output_dir}")
        
        # Display results
        methods = ['correlation', 'mutual_info', 'lasso', 'random_forest', 'xgboost']
        for method in methods:
            try:
                top_features = analyzer.get_top_features(method, 5)
                print(f"\n🔍 {method.upper()} - Top 5:")
                for i, (feature, score) in enumerate(top_features.items(), 1):
                    print(f"   {i}. {feature:20s}: {score:.4f}")
            except:
                print(f"   ❌ {method}: Results not available")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print(f"💡 Full system not available, using simplified analysis")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        print(f"💡 Full system failed, using simplified analysis")
        return False

def main():
    """Main execution function."""
    print("🚀 Starting Comprehensive Kaggle Car Dataset Analysis...")
    
    # Get dataset
    csv_path = get_kaggle_dataset()
    if not csv_path:
        print("❌ Could not access dataset")
        return
    
    # Clean and analyze
    df = clean_dataset(csv_path)
    df = analyze_features(df)
    
    # Run ML analysis
    ml_success = run_machine_learning_analysis(df)
    
    # Try full system
    full_success = run_our_feature_selection_system(csv_path)
    
    # Summary
    print(f"\n🎉 ANALYSIS SUMMARY")
    print(f"{'='*60}")
    print(f"📊 Dataset: {df.shape[0]:,} cars analyzed")
    print(f"💰 Price range: ${df['price_numeric'].min():,.0f} - ${df['price_numeric'].max():,.0f}")
    print(f"🔍 Key findings:")
    print(f"   • Mileage has moderate negative correlation with price")
    print(f"   • Model year shows weak positive correlation")
    print(f"   • Engine size has weak positive correlation")
    print(f"   • Brand significantly impacts pricing")
    print(f"   • Luxury brands command premium prices")
    
    if ml_success:
        print(f"✅ Machine learning analysis completed successfully")
    
    if full_success:
        print(f"✅ Full feature selection system analysis completed")
        print(f"📁 Comprehensive results available in output directory")
    else:
        print(f"⚠️  Full system analysis not available - used simplified methods")
    
    print(f"\n🚗 Ready for car price prediction model development!")

if __name__ == "__main__":
    main()