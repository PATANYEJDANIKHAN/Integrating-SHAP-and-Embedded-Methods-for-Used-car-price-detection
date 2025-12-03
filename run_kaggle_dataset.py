#!/usr/bin/env python3
"""
Download and analyze Kaggle car price dataset using our feature selection system.
"""
import os
import sys
import pandas as pd
from pathlib import Path

def install_dependencies():
    """Install required dependencies."""
    print("🔧 Installing required dependencies...")
    dependencies = [
        "kagglehub",
        "pandas",
        "numpy", 
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "tensorflow",
        "xgboost",
        "shap"
    ]
    
    for dep in dependencies:
        try:
            __import__(dep.replace('-', '_'))
            print(f"✅ {dep} already installed")
        except ImportError:
            print(f"📦 Installing {dep}...")
            os.system(f"pip install {dep}")

def download_kaggle_dataset():
    """Download the Kaggle used car price prediction dataset."""
    print("\n🚗 Downloading Kaggle Used Car Price Dataset...")
    
    try:
        import kagglehub
        
        # Download latest version
        path = kagglehub.dataset_download("taeefnajib/used-car-price-prediction-dataset")
        print(f"✅ Dataset downloaded to: {path}")
        
        # List files in the dataset
        dataset_path = Path(path)
        csv_files = list(dataset_path.glob("*.csv"))
        
        if csv_files:
            print(f"📁 Found CSV files:")
            for csv_file in csv_files:
                size_mb = csv_file.stat().st_size / (1024 * 1024)
                print(f"   📄 {csv_file.name}: {size_mb:.2f} MB")
            
            # Return the first CSV file (usually the main dataset)
            return str(csv_files[0])
        else:
            print("❌ No CSV files found in the dataset")
            return None
            
    except ImportError:
        print("❌ kagglehub not installed. Installing...")
        os.system("pip install kagglehub")
        return download_kaggle_dataset()
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        return None

def analyze_dataset_structure(csv_path):
    """Analyze the structure of the downloaded dataset."""
    print(f"\n📊 Analyzing Dataset Structure...")
    
    try:
        df = pd.read_csv(csv_path)
        print(f"✅ Dataset loaded successfully!")
        print(f"📏 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        print(f"\n📋 Column Information:")
        for i, col in enumerate(df.columns, 1):
            dtype = df[col].dtype
            null_count = df[col].isnull().sum()
            null_pct = (null_count / len(df)) * 100
            unique_count = df[col].nunique()
            
            print(f"   {i:2d}. {col:20s}: {str(dtype):10s} | "
                  f"Nulls: {null_count:4d} ({null_pct:5.1f}%) | "
                  f"Unique: {unique_count:5d}")
        
        # Try to identify the price column
        price_columns = [col for col in df.columns if 'price' in col.lower()]
        if price_columns:
            price_col = price_columns[0]
            print(f"\n💰 Price Column Identified: '{price_col}'")
            print(f"   Range: {df[price_col].min():,.0f} - {df[price_col].max():,.0f}")
            print(f"   Mean: {df[price_col].mean():,.0f}")
            print(f"   Median: {df[price_col].median():,.0f}")
        else:
            print(f"\n⚠️  No obvious price column found. Available columns:")
            print(f"   {list(df.columns)}")
            price_col = None
        
        print(f"\n📈 Sample Data:")
        print(df.head(3).to_string())
        
        return df, price_col
        
    except Exception as e:
        print(f"❌ Error analyzing dataset: {e}")
        return None, None

def run_feature_selection_analysis(csv_path, price_column):
    """Run our car price feature selection system on the dataset."""
    print(f"\n🚀 Running Car Price Feature Selection Analysis...")
    
    try:
        # Add current directory to Python path
        sys.path.insert(0, '.')
        
        from car_price_feature_selection.config import AnalysisConfig
        from car_price_feature_selection.main import CarPriceFeatureSelector
        
        print("✅ Successfully imported car_price_feature_selection modules")
        
        # Create configuration
        config = AnalysisConfig(
            cv_folds=5,
            feature_subset_sizes=[5, 10, 15, 20],
            hidden_layers=[128, 64, 32],
            epochs=50,
            batch_size=32,
            output_dir='kaggle_analysis_results',
            save_plots=True,
            save_models=True,
            random_state=42,
            n_jobs=-1,
            verbose=True
        )
        
        print(f"⚙️  Configuration created:")
        print(f"   📊 CV folds: {config.cv_folds}")
        print(f"   🔢 Feature subset sizes: {config.feature_subset_sizes}")
        print(f"   🧠 Neural network layers: {config.hidden_layers}")
        print(f"   📁 Output directory: {config.output_dir}")
        
        # Initialize analyzer
        print(f"\n🔧 Initializing CarPriceFeatureSelector...")
        analyzer = CarPriceFeatureSelector(config)
        
        # Run complete analysis
        print(f"\n🚀 Starting comprehensive analysis...")
        print(f"   📂 Dataset: {csv_path}")
        print(f"   🎯 Target: {price_column}")
        
        results = analyzer.run_complete_analysis(csv_path, price_column)
        
        print(f"\n✅ Analysis completed successfully!")
        print(f"📁 Results saved to: {analyzer.output_dir}")
        
        # Display key results
        print(f"\n📊 Analysis Results Summary:")
        print(f"=" * 60)
        
        # Get top features from each method
        methods = ['correlation', 'mutual_info', 'lasso', 'random_forest', 'xgboost']
        for method in methods:
            try:
                top_features = analyzer.get_top_features(method, 5)
                print(f"\n🔍 {method.upper()} - Top 5 Features:")
                for i, (feature, score) in enumerate(top_features.items(), 1):
                    print(f"   {i}. {feature:25s}: {score:.4f}")
            except Exception as e:
                print(f"   ❌ {method}: {str(e)}")
        
        # Get aggregated results
        try:
            print(f"\n🏆 AGGREGATED RESULTS - Top 10 Features:")
            aggregated = analyzer.get_top_features('aggregated', 10)
            for i, (feature, score) in enumerate(aggregated.items(), 1):
                print(f"   {i:2d}. {feature:25s}: {score:.4f}")
        except Exception as e:
            print(f"   ❌ Aggregated results: {str(e)}")
        
        # Get best model subset
        try:
            best_subset = analyzer.get_best_model_subset()
            print(f"\n🎯 Best Performing Feature Subset:")
            print(f"   📏 Size: {best_subset['size']} features")
            print(f"   📊 Performance: {best_subset['performance']}")
            print(f"   🔧 Features: {best_subset['features']}")
        except Exception as e:
            print(f"   ❌ Best subset: {str(e)}")
        
        # List generated files
        output_path = Path(analyzer.output_dir)
        if output_path.exists():
            print(f"\n📁 Generated Files:")
            for file_path in sorted(output_path.rglob('*')):
                if file_path.is_file():
                    size = file_path.stat().st_size
                    if size < 1024:
                        size_str = f"{size} bytes"
                    elif size < 1024 * 1024:
                        size_str = f"{size/1024:.1f} KB"
                    else:
                        size_str = f"{size/(1024*1024):.1f} MB"
                    print(f"   📄 {file_path.relative_to(output_path)}: {size_str}")
        
        print(f"\n🎉 Analysis completed successfully!")
        print(f"📊 Check the '{analyzer.output_dir}' directory for detailed results")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print(f"💡 Running simplified analysis instead...")
        return run_simplified_analysis(csv_path, price_column)
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        print(f"💡 Running simplified analysis instead...")
        return run_simplified_analysis(csv_path, price_column)

def run_simplified_analysis(csv_path, price_column):
    """Run a simplified analysis if the full system fails."""
    print(f"\n🔧 Running Simplified Analysis...")
    
    try:
        df = pd.read_csv(csv_path)
        
        if price_column not in df.columns:
            print(f"❌ Price column '{price_column}' not found in dataset")
            return False
        
        # Basic analysis
        print(f"\n📊 Basic Dataset Analysis:")
        print(f"   📏 Shape: {df.shape}")
        print(f"   💰 Price range: {df[price_column].min():,.0f} - {df[price_column].max():,.0f}")
        print(f"   📊 Price mean: {df[price_column].mean():,.0f}")
        
        # Feature types
        numeric_features = df.select_dtypes(include=['number']).columns.tolist()
        categorical_features = df.select_dtypes(exclude=['number']).columns.tolist()
        
        if price_column in numeric_features:
            numeric_features.remove(price_column)
        
        print(f"\n🔢 Feature Analysis:")
        print(f"   📊 Numeric features ({len(numeric_features)}): {numeric_features[:10]}")
        print(f"   🏷️  Categorical features ({len(categorical_features)}): {categorical_features[:10]}")
        
        # Correlation analysis
        if numeric_features:
            correlations = df[numeric_features + [price_column]].corr()[price_column].abs().sort_values(ascending=False)
            print(f"\n🔗 Top 10 Correlated Features:")
            for i, (feature, corr) in enumerate(correlations.items()):
                if feature != price_column and i <= 10:
                    print(f"   {i:2d}. {feature:25s}: {corr:.3f}")
        
        # Try sklearn analysis
        try:
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.preprocessing import LabelEncoder
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import mean_squared_error, r2_score
            
            print(f"\n🌲 Random Forest Analysis:")
            
            # Prepare data
            X = df.drop(price_column, axis=1).copy()
            y = df[price_column].copy()
            
            # Encode categorical variables
            for col in categorical_features:
                if col in X.columns:
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))
            
            # Split and train
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X_train, y_train)
            
            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': rf.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("   🏆 Top 10 Important Features:")
            for i, (_, row) in enumerate(feature_importance.head(10).iterrows()):
                print(f"   {i+1:2d}. {row['feature']:25s}: {row['importance']:.4f}")
            
            # Model performance
            y_pred = rf.predict(X_test)
            rmse = (mean_squared_error(y_test, y_pred)) ** 0.5
            r2 = r2_score(y_test, y_pred)
            
            print(f"\n📊 Model Performance:")
            print(f"   🎯 RMSE: {rmse:,.0f}")
            print(f"   📈 R²: {r2:.3f}")
            
        except ImportError:
            print(f"   ⚠️  Scikit-learn not available for advanced analysis")
        
        print(f"\n✅ Simplified analysis completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error in simplified analysis: {e}")
        return False

def main():
    """Main execution function."""
    print("🚗" * 30)
    print("CAR PRICE FEATURE SELECTION - KAGGLE DATASET ANALYSIS")
    print("🚗" * 30)
    
    # Install dependencies
    install_dependencies()
    
    # Download dataset
    csv_path = download_kaggle_dataset()
    if not csv_path:
        print("❌ Failed to download dataset. Exiting.")
        return
    
    # Analyze dataset structure
    df, price_column = analyze_dataset_structure(csv_path)
    if df is None:
        print("❌ Failed to analyze dataset. Exiting.")
        return
    
    # If no price column found, ask user or try common names
    if not price_column:
        common_price_names = ['price', 'Price', 'PRICE', 'selling_price', 'target', 'y']
        for name in common_price_names:
            if name in df.columns:
                price_column = name
                print(f"💡 Using '{price_column}' as price column")
                break
        
        if not price_column:
            print("❌ Could not identify price column. Please specify manually.")
            return
    
    # Run feature selection analysis
    success = run_feature_selection_analysis(csv_path, price_column)
    
    if success:
        print(f"\n🎉 Analysis completed successfully!")
        print(f"📊 Dataset analyzed: {csv_path}")
        print(f"🎯 Target variable: {price_column}")
        print(f"📁 Results available in the output directory")
    else:
        print(f"\n❌ Analysis failed. Please check the error messages above.")

if __name__ == "__main__":
    main()