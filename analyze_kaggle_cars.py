#!/usr/bin/env python3
"""
Complete analysis of Kaggle used car dataset with our feature selection system.
"""
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

def get_kaggle_dataset_path():
    """Get the path to the downloaded Kaggle dataset."""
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

def analyze_dataset_details(csv_path):
    """Analyze the Kaggle dataset in detail."""
    print("🚗" * 25)
    print("KAGGLE USED CAR DATASET ANALYSIS")
    print("🚗" * 25)
    
    df = pd.read_csv(csv_path)
    
    print(f"\n📊 DATASET OVERVIEW")
    print(f"{'='*50}")
    print(f"📁 File: {Path(csv_path).name}")
    print(f"📏 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"💾 Size: {Path(csv_path).stat().st_size / (1024*1024):.2f} MB")
    
    print(f"\n📋 COLUMN DETAILS")
    print(f"{'='*50}")
    for i, col in enumerate(df.columns, 1):
        dtype = str(df[col].dtype)
        null_count = df[col].isnull().sum()
        null_pct = (null_count / len(df)) * 100
        unique_count = df[col].nunique()
        
        print(f"{i:2d}. {col:15s}: {dtype:10s} | "
              f"Nulls: {null_count:4d} ({null_pct:5.1f}%) | "
              f"Unique: {unique_count:5d}")
    
    # Price analysis
    print(f"\n💰 PRICE ANALYSIS")
    print(f"{'='*50}")
    price_col = 'price'
    if price_col in df.columns:
        # Convert price to numeric if it's not
        df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
        
        print(f"💵 Range: ${df[price_col].min():,.0f} - ${df[price_col].max():,.0f}")
        print(f"📊 Mean: ${df[price_col].mean():,.0f}")
        print(f"📊 Median: ${df[price_col].median():,.0f}")
        print(f"📊 Std Dev: ${df[price_col].std():,.0f}")
        
        # Price quartiles
        quartiles = df[price_col].quantile([0.25, 0.5, 0.75])
        print(f"📈 Quartiles:")
        print(f"   Q1 (25%): ${quartiles[0.25]:,.0f}")
        print(f"   Q2 (50%): ${quartiles[0.5]:,.0f}")
        print(f"   Q3 (75%): ${quartiles[0.75]:,.0f}")
    
    # Feature analysis
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    if 'price' in numeric_features:
        numeric_features.remove('price')
    
    print(f"\n🔢 FEATURE BREAKDOWN")
    print(f"{'='*50}")
    print(f"📊 Numeric Features ({len(numeric_features)}):")
    for i, feature in enumerate(numeric_features, 1):
        print(f"   {i}. {feature}")
    
    print(f"\n🏷️  Categorical Features ({len(categorical_features)}):")
    for i, feature in enumerate(categorical_features, 1):
        unique_count = df[feature].nunique()
        print(f"   {i}. {feature} ({unique_count} categories)")
    
    # Sample data
    print(f"\n📈 SAMPLE DATA")
    print(f"{'='*50}")
    print(df.head(3).to_string(index=False))
    
    return df

def run_full_feature_selection(csv_path):
    """Run our complete feature selection system."""
    print(f"\n🚀 RUNNING COMPLETE FEATURE SELECTION ANALYSIS")
    print(f"{'='*60}")
    
    try:
        # Add current directory to path
        sys.path.insert(0, '.')
        
        from car_price_feature_selection.config import AnalysisConfig
        from car_price_feature_selection.main import CarPriceFeatureSelector
        
        print("✅ Successfully imported car_price_feature_selection modules")
        
        # Create comprehensive configuration
        config = AnalysisConfig(
            cv_folds=5,
            feature_subset_sizes=[3, 5, 8, 10],  # Smaller sizes for this dataset
            hidden_layers=[64, 32, 16],
            epochs=100,
            batch_size=32,
            output_dir='kaggle_car_analysis_results',
            save_plots=True,
            save_models=True,
            random_state=42,
            n_jobs=-1,
            verbose=True
        )
        
        print(f"⚙️  Analysis Configuration:")
        print(f"   📊 Cross-validation folds: {config.cv_folds}")
        print(f"   🔢 Feature subset sizes: {config.feature_subset_sizes}")
        print(f"   🧠 Neural network layers: {config.hidden_layers}")
        print(f"   🔄 Training epochs: {config.epochs}")
        print(f"   📁 Output directory: {config.output_dir}")
        
        # Initialize the analyzer
        print(f"\n🔧 Initializing CarPriceFeatureSelector...")
        analyzer = CarPriceFeatureSelector(config)
        
        # Run the complete analysis
        print(f"\n🚀 Starting comprehensive analysis...")
        print(f"   📂 Dataset: {csv_path}")
        print(f"   🎯 Target: price")
        print(f"   ⏱️  This may take several minutes...")
        
        results = analyzer.run_complete_analysis(csv_path, 'price')
        
        print(f"\n✅ ANALYSIS COMPLETED SUCCESSFULLY!")
        print(f"📁 Results saved to: {analyzer.output_dir}")
        
        # Display comprehensive results
        print(f"\n📊 DETAILED RESULTS SUMMARY")
        print(f"{'='*60}")
        
        # Feature selection results by method
        methods = ['correlation', 'mutual_info', 'lasso', 'random_forest', 'xgboost']
        
        for method in methods:
            try:
                top_features = analyzer.get_top_features(method, 8)
                print(f"\n🔍 {method.upper().replace('_', ' ')} - Top Features:")
                for i, (feature, score) in enumerate(top_features.items(), 1):
                    print(f"   {i:2d}. {feature:15s}: {score:.4f}")
            except Exception as e:
                print(f"   ❌ {method}: Could not retrieve results - {str(e)}")
        
        # Aggregated results
        try:
            print(f"\n🏆 AGGREGATED FEATURE RANKING")
            print(f"{'-'*40}")
            aggregated = analyzer.get_top_features('aggregated', 10)
            for i, (feature, score) in enumerate(aggregated.items(), 1):
                print(f"   {i:2d}. {feature:15s}: {score:.4f}")
        except Exception as e:
            print(f"   ❌ Aggregated results: {str(e)}")
        
        # Best performing feature subset
        try:
            best_subset = analyzer.get_best_model_subset()
            print(f"\n🎯 OPTIMAL FEATURE SUBSET")
            print(f"{'-'*40}")
            print(f"   📏 Size: {best_subset['size']} features")
            print(f"   📊 Performance Score: {best_subset['performance']:.4f}")
            print(f"   🔧 Selected Features:")
            for i, feature in enumerate(best_subset['features'], 1):
                print(f"      {i}. {feature}")
        except Exception as e:
            print(f"   ❌ Best subset: {str(e)}")
        
        # Consensus features
        try:
            consensus = analyzer.get_consensus_features(min_methods=3)
            print(f"\n🤝 CONSENSUS FEATURES")
            print(f"{'-'*40}")
            print(f"   Features agreed upon by 3+ methods:")
            for i, feature in enumerate(consensus, 1):
                print(f"   {i}. {feature}")
        except Exception as e:
            print(f"   ❌ Consensus features: {str(e)}")
        
        # List all generated files
        output_path = Path(analyzer.output_dir)
        if output_path.exists():
            print(f"\n📁 GENERATED OUTPUT FILES")
            print(f"{'-'*40}")
            
            file_categories = {
                'plots': [],
                'data': [],
                'models': [],
                'reports': []
            }
            
            for file_path in sorted(output_path.rglob('*')):
                if file_path.is_file():
                    size = file_path.stat().st_size
                    if size < 1024:
                        size_str = f"{size} B"
                    elif size < 1024 * 1024:
                        size_str = f"{size/1024:.1f} KB"
                    else:
                        size_str = f"{size/(1024*1024):.1f} MB"
                    
                    rel_path = file_path.relative_to(output_path)
                    file_info = f"{rel_path}: {size_str}"
                    
                    if file_path.suffix in ['.png', '.svg', '.pdf']:
                        file_categories['plots'].append(file_info)
                    elif file_path.suffix in ['.csv', '.json', '.xlsx']:
                        file_categories['data'].append(file_info)
                    elif file_path.suffix in ['.h5', '.pkl', '.joblib']:
                        file_categories['models'].append(file_info)
                    else:
                        file_categories['reports'].append(file_info)
            
            for category, files in file_categories.items():
                if files:
                    print(f"\n   📊 {category.upper()}:")
                    for file_info in files:
                        print(f"      📄 {file_info}")
        
        print(f"\n🎉 COMPREHENSIVE ANALYSIS COMPLETED!")
        print(f"📊 Dataset: {Path(csv_path).name}")
        print(f"🎯 Target: price")
        print(f"📁 Results: {analyzer.output_dir}")
        print(f"🔍 Features analyzed: {len(results.get('feature_names', []))} total")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print(f"💡 Some dependencies may be missing. Running simplified analysis...")
        return run_simplified_analysis(csv_path)
    except Exception as e:
        print(f"❌ Error during full analysis: {e}")
        print(f"💡 Running simplified analysis as fallback...")
        return run_simplified_analysis(csv_path)

def run_simplified_analysis(csv_path):
    """Run simplified analysis with basic dependencies."""
    print(f"\n🔧 RUNNING SIMPLIFIED ANALYSIS")
    print(f"{'='*50}")
    
    try:
        df = pd.read_csv(csv_path)
        
        # Convert price to numeric
        df['price'] = pd.to_numeric(df['price'], errors='coerce')
        
        # Basic statistics
        print(f"📊 Basic Analysis:")
        print(f"   📏 Dataset shape: {df.shape}")
        print(f"   💰 Price range: ${df['price'].min():,.0f} - ${df['price'].max():,.0f}")
        print(f"   📊 Average price: ${df['price'].mean():,.0f}")
        
        # Feature types
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        if 'price' in numeric_features:
            numeric_features.remove('price')
        
        print(f"\n🔢 Features:")
        print(f"   📊 Numeric ({len(numeric_features)}): {numeric_features}")
        print(f"   🏷️  Categorical ({len(categorical_features)}): {categorical_features}")
        
        # Correlation analysis
        if numeric_features:
            correlations = df[numeric_features + ['price']].corr()['price'].abs().sort_values(ascending=False)
            print(f"\n🔗 Feature Correlations with Price:")
            for i, (feature, corr) in enumerate(correlations.items()):
                if feature != 'price':
                    strength = "🔴" if corr > 0.7 else "🟡" if corr > 0.4 else "🟢" if corr > 0.2 else "⚪"
                    print(f"   {i:2d}. {strength} {feature:15s}: {corr:.3f}")
        
        # Categorical analysis
        print(f"\n🏷️  Categorical Feature Impact:")
        for cat_feature in categorical_features[:5]:  # Top 5 categorical features
            print(f"\n   📋 {cat_feature.upper()}:")
            avg_prices = df.groupby(cat_feature)['price'].mean().sort_values(ascending=False)
            for category, avg_price in avg_prices.head(5).items():
                count = df[df[cat_feature] == category].shape[0]
                print(f"      • {str(category)[:20]:20s}: ${avg_price:8,.0f} ({count:3d} cars)")
        
        # Try advanced analysis if sklearn available
        try:
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.preprocessing import LabelEncoder
            from sklearn.model_selection import train_test_split, cross_val_score
            from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
            
            print(f"\n🌲 RANDOM FOREST ANALYSIS")
            print(f"{'-'*40}")
            
            # Prepare data
            X = df.drop('price', axis=1).copy()
            y = df['price'].copy()
            
            # Remove rows with missing target
            mask = ~y.isnull()
            X = X[mask]
            y = y[mask]
            
            # Encode categorical variables
            label_encoders = {}
            for col in categorical_features:
                if col in X.columns:
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))
                    label_encoders[col] = le
            
            # Handle missing values in features
            X = X.fillna(X.mean())
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Train Random Forest
            rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X_train, y_train)
            
            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': rf.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("🏆 Top Features by Importance:")
            for i, (_, row) in enumerate(feature_importance.head(10).iterrows()):
                bar_length = int(row['importance'] * 30)
                bar = "█" * bar_length + "░" * max(0, 10 - bar_length)
                print(f"   {i+1:2d}. {row['feature']:15s}: {row['importance']:.4f} {bar}")
            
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
            top_features = feature_importance.head(8)['feature'].tolist()
            print(f"\n💡 RECOMMENDED FEATURES")
            print(f"{'-'*40}")
            print(f"   Top 8 features for car price prediction:")
            for i, feature in enumerate(top_features, 1):
                importance = feature_importance[feature_importance['feature'] == feature]['importance'].iloc[0]
                print(f"   {i}. {feature:15s} (importance: {importance:.4f})")
            
        except ImportError:
            print(f"\n⚠️  Advanced analysis requires scikit-learn")
            print(f"   Install with: pip install scikit-learn")
        
        print(f"\n✅ SIMPLIFIED ANALYSIS COMPLETED!")
        return True
        
    except Exception as e:
        print(f"❌ Error in simplified analysis: {e}")
        return False

def main():
    """Main execution function."""
    print("Starting Kaggle Car Dataset Analysis...")
    
    # Get dataset path
    csv_path = get_kaggle_dataset_path()
    if not csv_path:
        print("❌ Could not access Kaggle dataset. Please run test_kaggle_download.py first.")
        return
    
    # Analyze dataset details
    df = analyze_dataset_details(csv_path)
    
    # Run feature selection analysis
    print(f"\n" + "="*60)
    print("FEATURE SELECTION ANALYSIS")
    print("="*60)
    
    success = run_full_feature_selection(csv_path)
    
    if success:
        print(f"\n🎉 ANALYSIS COMPLETED SUCCESSFULLY!")
        print(f"📊 Kaggle dataset analyzed with {df.shape[0]:,} cars")
        print(f"🔍 {df.shape[1]-1} features evaluated for price prediction")
        print(f"📁 Detailed results available in output directory")
    else:
        print(f"\n❌ Analysis encountered issues. Check error messages above.")

if __name__ == "__main__":
    main()