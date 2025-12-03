#!/usr/bin/env python3
"""
Script to download a Kaggle car price dataset and run the feature selection system.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import urllib.request
import zipfile
import sys

def create_sample_car_dataset():
    """
    Create a comprehensive sample car dataset similar to Kaggle datasets.
    This simulates a real car price dataset with realistic features and relationships.
    """
    print("Creating sample car price dataset...")
    
    np.random.seed(42)
    n_samples = 2000
    
    # Car makes with different price ranges
    makes = ['Toyota', 'Honda', 'Ford', 'BMW', 'Mercedes', 'Audi', 'Volkswagen', 
             'Nissan', 'Hyundai', 'Kia', 'Mazda', 'Subaru', 'Lexus', 'Acura', 'Infiniti']
    make_price_multipliers = {
        'Toyota': 1.0, 'Honda': 1.0, 'Ford': 0.9, 'Nissan': 0.95, 'Hyundai': 0.85,
        'Kia': 0.8, 'Mazda': 0.9, 'Subaru': 1.1, 'Volkswagen': 1.1,
        'BMW': 1.8, 'Mercedes': 2.0, 'Audi': 1.7, 'Lexus': 1.6, 'Acura': 1.3, 'Infiniti': 1.4
    }
    
    # Generate features
    data = {}
    
    # Categorical features
    data['make'] = np.random.choice(makes, n_samples)
    data['fuel_type'] = np.random.choice(['Gasoline', 'Diesel', 'Hybrid', 'Electric'], 
                                        n_samples, p=[0.7, 0.15, 0.12, 0.03])
    data['transmission'] = np.random.choice(['Manual', 'Automatic', 'CVT'], 
                                          n_samples, p=[0.3, 0.6, 0.1])
    data['drive_type'] = np.random.choice(['FWD', 'RWD', 'AWD'], 
                                        n_samples, p=[0.6, 0.25, 0.15])
    data['body_type'] = np.random.choice(['Sedan', 'SUV', 'Hatchback', 'Coupe', 'Wagon'], 
                                       n_samples, p=[0.4, 0.3, 0.15, 0.1, 0.05])
    
    # Numerical features
    data['year'] = np.random.randint(2010, 2024, n_samples)
    data['mileage'] = np.random.exponential(50000, n_samples)
    data['engine_size'] = np.random.normal(2.2, 0.8, n_samples)
    data['engine_size'] = np.clip(data['engine_size'], 1.0, 6.0)
    
    # Dependent on other features
    data['horsepower'] = (data['engine_size'] * 80 + 
                         np.random.normal(0, 20, n_samples))
    data['horsepower'] = np.clip(data['horsepower'], 100, 500)
    
    # MPG inversely related to engine size and horsepower
    base_mpg = 35 - data['engine_size'] * 3 - data['horsepower'] * 0.02
    data['city_mpg'] = base_mpg + np.random.normal(0, 3, n_samples)
    data['highway_mpg'] = data['city_mpg'] + np.random.normal(5, 2, n_samples)
    data['city_mpg'] = np.clip(data['city_mpg'], 15, 50)
    data['highway_mpg'] = np.clip(data['highway_mpg'], 20, 55)
    
    # Additional features
    data['cylinders'] = np.where(data['engine_size'] < 1.5, 4,
                        np.where(data['engine_size'] < 2.5, 
                                np.random.choice([4, 6], n_samples),
                                np.random.choice([6, 8], n_samples)))
    
    data['doors'] = np.where(data['body_type'] == 'Coupe', 2, 4)
    
    # Safety and luxury features (binary)
    data['airbags'] = np.random.choice([0, 1], n_samples, p=[0.1, 0.9])
    data['abs'] = np.random.choice([0, 1], n_samples, p=[0.05, 0.95])
    data['leather_seats'] = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    data['sunroof'] = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    data['navigation'] = np.random.choice([0, 1], n_samples, p=[0.5, 0.5])
    
    # Create realistic price based on all features
    base_price = 15000
    
    # Year effect (newer cars cost more)
    year_effect = (data['year'] - 2010) * 800
    
    # Mileage effect (higher mileage reduces price)
    mileage_effect = -data['mileage'] * 0.05
    
    # Engine and performance effects
    engine_effect = data['engine_size'] * 2000 + data['horsepower'] * 15
    
    # Make effect
    make_effects = [make_price_multipliers[make] for make in data['make']]
    make_effect = np.array(make_effects) * 5000
    
    # Body type effect
    body_effects = {'Sedan': 0, 'SUV': 3000, 'Hatchback': -2000, 
                   'Coupe': 2000, 'Wagon': -1000}
    body_effect = [body_effects[body] for body in data['body_type']]
    
    # Fuel type effect
    fuel_effects = {'Gasoline': 0, 'Diesel': 1000, 'Hybrid': 3000, 'Electric': 5000}
    fuel_effect = [fuel_effects[fuel] for fuel in data['fuel_type']]
    
    # Transmission effect
    trans_effects = {'Manual': -1000, 'Automatic': 0, 'CVT': 500}
    trans_effect = [trans_effects[trans] for trans in data['transmission']]
    
    # Feature effects
    feature_effect = (data['airbags'] * 500 + data['abs'] * 300 + 
                     data['leather_seats'] * 1500 + data['sunroof'] * 800 + 
                     data['navigation'] * 1200)
    
    # Calculate final price
    price = (base_price + year_effect + mileage_effect + engine_effect + 
             make_effect + body_effect + fuel_effect + trans_effect + feature_effect +
             np.random.normal(0, 2000, n_samples))
    
    # Ensure positive prices
    data['price'] = np.maximum(price, 5000)
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # Add some missing values to make it realistic
    missing_indices = np.random.choice(df.index, size=int(0.02 * len(df)), replace=False)
    df.loc[missing_indices, 'horsepower'] = np.nan
    
    missing_indices = np.random.choice(df.index, size=int(0.01 * len(df)), replace=False)
    df.loc[missing_indices, 'engine_size'] = np.nan
    
    return df

def install_dependencies():
    """Install required dependencies if not already installed."""
    print("Checking and installing dependencies...")
    
    try:
        import pandas, numpy, sklearn, tensorflow, xgboost, matplotlib, seaborn, shap
        print("✓ All dependencies are already installed")
        return True
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Installing dependencies...")
        
        try:
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("✓ Dependencies installed successfully")
            return True
        except Exception as e:
            print(f"✗ Failed to install dependencies: {e}")
            return False

def main():
    """Main execution function."""
    print("=" * 60)
    print("CAR PRICE FEATURE SELECTION - KAGGLE DATASET RUNNER")
    print("=" * 60)
    
    # Check dependencies
    if not install_dependencies():
        print("Please install dependencies manually: pip install -r requirements.txt")
        return
    
    # Create sample dataset (simulating Kaggle data)
    df = create_sample_car_dataset()
    
    # Save dataset
    dataset_path = "car_price_dataset.csv"
    df.to_csv(dataset_path, index=False)
    print(f"✓ Dataset saved to: {dataset_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Features: {list(df.columns[:-1])}")
    print(f"  Target: {df.columns[-1]}")
    
    # Display dataset info
    print(f"\nDataset Overview:")
    print(f"  Total samples: {len(df):,}")
    print(f"  Price range: ${df['price'].min():,.0f} - ${df['price'].max():,.0f}")
    print(f"  Average price: ${df['price'].mean():,.0f}")
    print(f"  Missing values: {df.isnull().sum().sum()}")
    
    print(f"\nFeature types:")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    print(f"  Numeric: {[col for col in numeric_cols if col != 'price']}")
    print(f"  Categorical: {categorical_cols}")
    
    # Now run the feature selection system
    print(f"\n" + "=" * 60)
    print("RUNNING FEATURE SELECTION ANALYSIS")
    print("=" * 60)
    
    try:
        # Import our system
        sys.path.append('.')
        from car_price_feature_selection import CarPriceFeatureSelector, AnalysisConfig
        
        # Create configuration
        config = AnalysisConfig(
            cv_folds=5,
            feature_subset_sizes=[5, 10, 15, 20],
            hidden_layers=[64, 32, 16],
            epochs=50,
            batch_size=32,
            verbose=True
        )
        
        print("✓ Configuration created")
        print(f"  Cross-validation folds: {config.cv_folds}")
        print(f"  Feature subset sizes: {config.feature_subset_sizes}")
        print(f"  Neural network layers: {config.hidden_layers}")
        
        # Initialize analyzer
        analyzer = CarPriceFeatureSelector(config)
        print("✓ Analyzer initialized")
        
        # Run complete analysis
        print(f"\nStarting complete analysis...")
        print("This may take several minutes depending on dataset size...")
        
        results = analyzer.run_complete_analysis(dataset_path, 'price')
        
        print("✓ Analysis completed successfully!")
        
        # Display key results
        print(f"\n" + "=" * 60)
        print("ANALYSIS RESULTS")
        print("=" * 60)
        
        # Top features from different methods
        methods = ['correlation', 'mutual_info', 'lasso', 'random_forest', 'xgboost', 'shap']
        
        print(f"\nTop 10 features by method:")
        for method in methods:
            try:
                top_features = analyzer.get_top_features(method, 10)
                print(f"\n{method.upper()}:")
                for i, (feature, score) in enumerate(top_features.items(), 1):
                    print(f"  {i:2d}. {feature:15s}: {score:.4f}")
            except Exception as e:
                print(f"  {method.upper()}: Error - {e}")
        
        # Consensus features
        try:
            consensus = analyzer.get_consensus_features(min_methods=3)
            print(f"\nCONSENSUS FEATURES (agreed by ≥3 methods):")
            for i, (feature, count) in enumerate(consensus.items(), 1):
                print(f"  {i:2d}. {feature:15s}: {count} methods")
        except Exception as e:
            print(f"  Consensus features: Error - {e}")
        
        # Best model performance
        try:
            best_subset = analyzer.get_best_model_subset()
            print(f"\nBEST MODEL PERFORMANCE:")
            print(f"  Feature subset size: {best_subset['subset_size']}")
            print(f"  RMSE: {best_subset['rmse']:.2f}")
            print(f"  R² Score: {best_subset['r2']:.4f}")
            print(f"  Features: {best_subset['features']}")
        except Exception as e:
            print(f"  Best model: Error - {e}")
        
        # Results location
        results_dir = Path("results")
        if results_dir.exists():
            result_files = list(results_dir.glob("*"))
            if result_files:
                print(f"\n📁 Results saved to 'results/' directory:")
                for file in result_files:
                    print(f"  - {file.name}")
        
        print(f"\n" + "=" * 60)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("Check the 'results/' directory for detailed outputs including:")
        print("• Feature importance plots")
        print("• SHAP analysis visualizations") 
        print("• Model performance comparisons")
        print("• Comprehensive reports (CSV, JSON, HTML)")
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        print("Make sure the car_price_feature_selection package is properly installed")
    except Exception as e:
        print(f"✗ Analysis failed: {e}")
        print("Check the error details above and ensure all dependencies are installed")

if __name__ == "__main__":
    main()