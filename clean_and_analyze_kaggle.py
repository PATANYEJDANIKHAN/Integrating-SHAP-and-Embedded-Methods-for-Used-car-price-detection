#!/usr/bin/env python3
"""
Clean and analyze Kaggle car dataset with proper data preprocessing.
"""
import os
import sys
import pandas as pd
import numpy as np
import re
from pathlib import Path

def get_kaggle_dataset():
    """Get and clean the Kaggle dataset."""
    try:
        import kagglehub
        path = kagglehub.dataset_download("taeefnajib/used-car-price-prediction-dataset")
        csv_files = list(Path(path).glob("*.csv"))
        if csv_files:
            return str(csv_files[0])
        return None
    except Exception as e:
        print(f"Error getting dataset: {e}")
        return None

def clean_price_column(df):
    """Clean and convert price column to numeric."""
    print("🧹 Cleaning price column...")
    
    # Check current price format
    print(f"   Sample price values: {df['price'].head().tolist()}")
    
    # Remove any non-numeric characters except decimal points
    df['price_cleaned'] = df['price'].astype(str)
    
    # Extract numeric values from price strings
    def extract_price(price_str):
        if pd.isna(price_str) or price_str == 'nan':
            return np.nan
        
        # Remove currency symbols, commas, and other non-numeric characters
        # Keep only digits and decimal points
        cleaned = re.sub(r'[^\d.]', '', str(price_str))
        
        if cleaned == '' or cleaned == '.':
            return np.nan
        
        try:
            return float(cleaned)
        except ValueError:
            return np.nan
    
    df['price_numeric'] = df['price'].apply(extract_price)
    
    # Check results
    valid_prices = df['price_numeric'].dropna()
    print(f"   ✅ Converted {len(valid_prices)} valid prices")
    print(f"   ❌ {len(df) - len(valid_prices)} invalid/missing prices")
    
    if len(valid_prices) > 0:
        print(f"   💰 Price range: ${valid_prices.min():,.0f} - ${valid_prices.max():,.0f}")
        print(f"   📊 Average price: ${valid_prices.mean():,.0f}")
        return df, 'price_numeric'
    else:
        print("   ❌ No valid prices found!")
        return df, None

def clean_mileage_column(df):
    """Clean and convert mileage column to numeric."""
    print("🧹 Cleaning mileage column...")
    
    def extract_mileage(mileage_str):
        if pd.isna(mileage_str):
            return np.nan
        
        # Extract numeric part from strings like "51,000 mi."
        cleaned = re.sub(r'[^\d]', '', str(mileage_str))
        
        if cleaned == '':
            return np.nan
        
        try:
            return int(cleaned)
        except ValueError:
            return np.nan
    
    df['mileage_numeric'] = df['milage'].apply(extract_mileage)  # Note: original column is 'milage'
    
    valid_mileage = df['mileage_numeric'].dropna()
    print(f"   ✅ Converted {len(valid_mileage)} valid mileage values")
    print(f"   🚗 Mileage range: {valid_mileage.min():,} - {valid_mileage.max():,} miles")
    
    return df

def clean_engine_column(df):
    """Extract engine size from engine description."""
    print("🧹 Cleaning engine column...")
    
    def extract_engine_size(engine_str):
        if pd.isna(engine_str):
            return np.nan
        
        # Look for patterns like "3.7L", "2.0L", etc.
        match = re.search(r'(\d+\.?\d*)[Ll]', str(engine_str))
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return np.nan
        return np.nan
    
    df['engine_size'] = df['engine'].apply(extract_engine_size)
    
    valid_engines = df['engine_size'].dropna()
    print(f"   ✅ Extracted {len(valid_engines)} engine sizes")
    if len(valid_engines) > 0:
        print(f"   🔧 Engine size range: {valid_engines.min():.1f}L - {valid_engines.max():.1f}L")
    
    return df

def comprehensive_data_cleaning(csv_path):
    """Perform comprehensive data cleaning."""
    print("🚗" * 25)
    print("KAGGLE DATASET CLEANING & ANALYSIS")
    print("🚗" * 25)
    
    # Load dataset
    df = pd.read_csv(csv_path)
    print(f"\n📊 Original Dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    # Clean price column
    df, price_col = clean_price_column(df)
    if not price_col:
        print("❌ Cannot proceed without valid price data")
        return None, None
    
    # Clean other columns
    df = clean_mileage_column(df)
    df = clean_engine_column(df)
    
    # Remove rows with missing price
    df_clean = df.dropna(subset=[price_col]).copy()
    print(f"\n📊 Cleaned Dataset: {df_clean.shape[0]:,} rows × {df_clean.shape[1]} columns")
    
    # Final dataset overview
    print(f"\n💰 CLEANED PRICE ANALYSIS")
    print(f"{'='*50}")
    print(f"💵 Range: ${df_clean[price_col].min():,.0f} - ${df_clean[price_col].max():,.0f}")
    print(f"📊 Mean: ${df_clean[price_col].mean():,.0f}")
    print(f"📊 Median: ${df_clean[price_col].median():,.0f}")
    print(f"📊 Std Dev: ${df_clean[price_col].std():,.0f}")
    
    # Feature summary
    numeric_features = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = df_clean.select_dtypes(exclude=[np.number]).columns.tolist()
    
    if price_col in numeric_features:
        numeric_features.remove(price_col)
    
    print(f"\n🔢 CLEANED FEATURES")
    print(f"{'='*50}")
    print(f"📊 Numeric Features ({len(numeric_features)}):")
    for feature in numeric_features:
        print(f"   • {feature}")
    
    print(f"\n🏷️  Categorical Features ({len(categorical_features)}):")
    for feature in categorical_features:
        unique_count = df_clean[feature].nunique()
        print(f"   • {feature} ({unique_count} categories)")
    
    return df_clean, price_col

def run_feature_analysis(df, price_col):
    """Run comprehensive feature analysis."""
    print(f"\n🚀 FEATURE SELECTION ANALYSIS")
    print(f"{'='*60}")
    
    # Correlation analysis
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    if price_col in numeric_features:
        numeric_features.remove(price_col)
    
    if numeric_features:
        print(f"\n🔗 CORRELATION ANALYSIS")
        print(f"{'-'*40}")
        correlations = df[numeric_features + [price_col]].corr()[price_col].abs().sort_values(ascending=False)
        
        print("🏆 Features by Correlation with Price:")
        for i, (feature, corr) in enumerate(correlations.items()):
            if feature != price_col:
                if corr > 0.7:
                    strength = "🔴 Very Strong"
                elif corr > 0.5:
                    strength = "🟠 Strong"
                elif corr > 0.3:
                    strength = "🟡 Moderate"
                elif corr > 0.1:
                    strength = "🟢 Weak"
                else:
                    strength = "⚪ Very Weak"
                print(f"   {i+1:2d}. {feature:20s}: {corr:.3f} {strength}")
    
    # Categorical analysis
    categorical_features = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    print(f"\n🏷️  CATEGORICAL FEATURE IMPACT")
    print(f"{'-'*40}")
    
    for cat_feature in categorical_features[:5]:  # Top 5 categorical features
        if df[cat_feature].nunique() <= 50:  # Only analyze features with reasonable number of categories
            print(f"\n📋 {cat_feature.upper()}:")
            avg_prices = df.groupby(cat_feature)[price_col].agg(['mean', 'count']).sort_values('mean', ascending=False)
            
            for category, row in avg_prices.head(8).iterrows():
                percentage = (row['count'] / len(df)) * 100
                print(f"   • {str(category)[:25]:25s}: ${row['mean']:8,.0f} ({row['count']:3d} cars, {percentage:4.1f}%)")
    
    # Advanced analysis with sklearn
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import train_test_split, cross_val_score
        from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
        from sklearn.feature_selection import mutual_info_regression
        
        print(f"\n🤖 MACHINE LEARNING ANALYSIS")
        print(f"{'='*50}")
        
        # Prepare data
        X = df.drop([price_col, 'price'], axis=1, errors='ignore').copy()
        y = df[price_col].copy()
        
        # Encode categorical variables
        label_encoders = {}
        categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        for col in categorical_cols:
            if X[col].nunique() < 1000:  # Only encode features with reasonable categories
                le = LabelEncoder()
                X[col + '_encoded'] = le.fit_transform(X[col].astype(str))
                label_encoders[col] = le
                X = X.drop(col, axis=1)  # Remove original categorical column
        
        # Handle missing values
        X = X.fillna(X.mean())
        
        print(f"📊 Prepared Data:")
        print(f"   Features: {X.shape[1]}")
        print(f"   Samples: {X.shape[0]:,}")
        print(f"   Feature names: {list(X.columns)}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Random Forest Analysis
        print(f"\n🌲 RANDOM FOREST FEATURE IMPORTANCE")
        print(f"{'-'*50}")
        
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("🏆 Top Features by Random Forest Importance:")
        for i, (_, row) in enumerate(feature_importance.head(10).iterrows()):
            bar_length = int(row['importance'] * 40)
            bar = "█" * bar_length + "░" * max(0, 15 - bar_length)
            print(f"   {i+1:2d}. {row['feature']:25s}: {row['importance']:.4f} {bar}")
        
        # Model performance
        y_pred = rf.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        
        print(f"\n📊 Random Forest Model Performance:")
        print(f"   🎯 RMSE: ${rmse:,.0f}")
        print(f"   📏 MAE:  ${mae:,.0f}")
        print(f"   📈 R²:   {r2:.3f}")
        print(f"   📊 MAPE: {mape:.1f}%")
        
        # Cross-validation
        cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring='r2')
        print(f"   🔄 CV R² Score: {cv_scores.mean():.3f} (±{cv_scores.std()*2:.3f})")
        
        # Mutual Information
        print(f"\n🧠 MUTUAL INFORMATION ANALYSIS")
        print(f"{'-'*50}")
        
        mi_scores = mutual_info_regression(X_train, y_train, random_state=42)
        mi_df = pd.DataFrame({
            'feature': X.columns,
            'mi_score': mi_scores
        }).sort_values('mi_score', ascending=False)
        
        print("🏆 Top Features by Mutual Information:")
        for i, (_, row) in enumerate(mi_df.head(10).iterrows()):
            print(f"   {i+1:2d}. {row['feature']:25s}: {row['mi_score']:.4f}")
        
        # Feature recommendations
        print(f"\n💡 FEATURE SELECTION RECOMMENDATIONS")
        print(f"{'='*60}")
        
        # Get top features from each method
        top_rf = feature_importance.head(8)['feature'].tolist()
        top_mi = mi_df.head(8)['feature'].tolist()
        top_corr = []
        
        if numeric_features:
            top_corr = correlations.head(6).index.tolist()[1:]  # Exclude price itself
        
        # Find consensus features
        all_features = set(top_rf + top_mi + top_corr)
        consensus_scores = {}
        
        for feature in all_features:
            score = 0
            methods = []
            if feature in top_rf:
                score += 1
                methods.append("RF")
            if feature in top_mi:
                score += 1
                methods.append("MI")
            if feature in top_corr:
                score += 1
                methods.append("Corr")
            consensus_scores[feature] = (score, methods)
        
        # Sort by consensus score
        consensus_features = sorted(consensus_scores.items(), key=lambda x: x[1][0], reverse=True)
        
        print("🤝 Feature Ranking by Method Consensus:")
        for i, (feature, (score, methods)) in enumerate(consensus_features[:12]):
            consensus_indicator = "🥇" if score == 3 else "🥈" if score == 2 else "🥉"
            print(f"   {i+1:2d}. {consensus_indicator} {feature:25s}: {score}/3 methods ({', '.join(methods)})")
        
        # Final recommendations
        top_consensus = [f for f, (s, _) in consensus_features if s >= 2][:10]
        
        print(f"\n🎯 FINAL RECOMMENDATIONS")
        print(f"{'-'*50}")
        print(f"✅ Recommended features for car price prediction:")
        for i, feature in enumerate(top_consensus, 1):
            score, methods = consensus_scores[feature]
            print(f"   {i:2d}. {feature:25s} (agreed by {score} methods: {', '.join(methods)})")
        
        return True
        
    except ImportError:
        print(f"\n⚠️  Advanced analysis requires scikit-learn")
        print(f"   Install with: pip install scikit-learn")
        return False
    except Exception as e:
        print(f"❌ Error in advanced analysis: {e}")
        return False

def main():
    """Main execution function."""
    print("Starting Comprehensive Kaggle Car Dataset Analysis...")
    
    # Get dataset
    csv_path = get_kaggle_dataset()
    if not csv_path:
        print("❌ Could not access Kaggle dataset")
        return
    
    # Clean and prepare data
    df_clean, price_col = comprehensive_data_cleaning(csv_path)
    if df_clean is None:
        print("❌ Data cleaning failed")
        return
    
    # Run feature analysis
    success = run_feature_analysis(df_clean, price_col)
    
    if success:
        print(f"\n🎉 COMPREHENSIVE ANALYSIS COMPLETED!")
        print(f"📊 Analyzed {df_clean.shape[0]:,} cars with {df_clean.shape[1]-1} features")
        print(f"💰 Price prediction features identified and ranked")
        print(f"🔍 Ready for machine learning model development")
    else:
        print(f"\n⚠️  Analysis completed with limited functionality")
        print(f"📊 Basic analysis performed on {df_clean.shape[0]:,} cars")

if __name__ == "__main__":
    main()