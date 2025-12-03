"""
Basic usage example for car price feature selection.

This example demonstrates the simplest way to use the CarPriceFeatureSelector
for analyzing car price data.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Import the main class
from car_price_feature_selection import CarPriceFeatureSelector, AnalysisConfig


def create_sample_data():
    """Create sample car data for demonstration."""
    np.random.seed(42)
    
    # Generate synthetic car data
    n_samples = 1000
    
    data = {
        'make': np.random.choice(['Toyota', 'Honda', 'Ford', 'BMW', 'Audi'], n_samples),
        'model': np.random.choice(['Sedan', 'SUV', 'Hatchback', 'Coupe'], n_samples),
        'year': np.random.randint(2010, 2024, n_samples),
        'mileage': np.random.exponential(50000, n_samples),
        'engine_size': np.random.normal(2.0, 0.5, n_samples),
        'fuel_type': np.random.choice(['Gasoline', 'Diesel', 'Hybrid', 'Electric'], n_samples),
        'transmission': np.random.choice(['Manual', 'Automatic'], n_samples),
        'condition': np.random.choice(['Excellent', 'Good', 'Fair', 'Poor'], n_samples),
        'city_mpg': np.random.normal(25, 5, n_samples),
        'highway_mpg': np.random.normal(35, 7, n_samples),
    }
    
    # Create realistic price based on features
    price_base = 20000
    price = (
        price_base +
        (data['year'] - 2010) * 1000 +  # Newer cars cost more
        -data['mileage'] * 0.1 +  # Higher mileage reduces price
        data['engine_size'] * 3000 +  # Larger engines cost more
        np.random.normal(0, 3000, n_samples)  # Random noise
    )
    
    # Ensure positive prices
    price = np.maximum(price, 5000)
    data['price'] = price
    
    return pd.DataFrame(data)


def main():
    """Run basic usage example."""
    print("=" * 60)
    print("CAR PRICE FEATURE SELECTION - BASIC USAGE EXAMPLE")
    print("=" * 60)
    
    # Create sample data
    print("Creating sample car data...")
    df = create_sample_data()
    
    # Save sample data
    sample_data_path = Path('examples') / 'sample_car_data.csv'
    sample_data_path.parent.mkdir(exist_ok=True)
    df.to_csv(sample_data_path, index=False)
    print(f"Sample data saved to: {sample_data_path}")
    print(f"Data shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print()
    
    # Initialize analyzer with default configuration
    print("Initializing CarPriceFeatureSelector...")
    analyzer = CarPriceFeatureSelector()
    print("✓ Analyzer initialized")
    print()
    
    # Run complete analysis
    print("Running complete feature selection analysis...")
    print("This may take a few minutes...")
    print()
    
    try:
        results = analyzer.run_complete_analysis(
            data_path=str(sample_data_path),
            target_column='price',
            output_dir='examples/basic_results'
        )
        
        print("✓ Analysis completed successfully!")
        print()
        
        # Print summary
        analyzer.print_summary()
        
        # Show some specific results
        print("\nDETAILED RESULTS:")
        print("-" * 40)
        
        # Top features from aggregated method
        try:
            top_features = analyzer.get_top_features('aggregated', 5)
            print(f"Top 5 features (aggregated): {top_features}")
        except:
            print("Aggregated results not available")
        
        # Best model configuration
        try:
            best_model = analyzer.get_best_model_subset()
            if best_model:
                print(f"Best model subset: {best_model['subset_name']}")
                print(f"Best R² score: {best_model['cv_r2_mean']:.4f}")
                print(f"Best RMSE: {best_model['cv_rmse_mean']:.4f}")
        except:
            print("Model comparison results not available")
        
        # Consensus features
        try:
            consensus = analyzer.get_consensus_features(min_methods=2)
            if consensus:
                print(f"Consensus features (2+ methods): {consensus[:5]}")
        except:
            print("Consensus analysis not available")
        
        print()
        print("Results saved to: examples/basic_results/")
        print("Check the following files:")
        print("  - exports/top_features.csv")
        print("  - exports/model_performance.csv")
        print("  - exports/summary_report.html")
        print("  - visualizations/summary_dashboard.png")
        
    except Exception as e:
        print(f"✗ Analysis failed: {str(e)}")
        print("This might be due to missing dependencies or insufficient data.")
        print("Please check the installation and try again.")


if __name__ == '__main__':
    main()