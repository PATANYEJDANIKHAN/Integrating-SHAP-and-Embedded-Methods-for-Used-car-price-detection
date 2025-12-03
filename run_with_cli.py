#!/usr/bin/env python3
"""
Simple script to run the car price feature selection using the CLI interface.
"""

import subprocess
import sys
import pandas as pd
import numpy as np

def create_sample_dataset():
    """Create a sample car price dataset."""
    print("Creating sample car price dataset...")
    
    np.random.seed(42)
    n_samples = 1000
    
    # Generate realistic car data
    data = {
        'make': np.random.choice(['Toyota', 'Honda', 'Ford', 'BMW', 'Mercedes', 'Audi'], n_samples),
        'year': np.random.randint(2015, 2024, n_samples),
        'mileage': np.random.exponential(40000, n_samples),
        'engine_size': np.random.normal(2.0, 0.6, n_samples),
        'horsepower': np.random.normal(200, 50, n_samples),
        'fuel_type': np.random.choice(['Gasoline', 'Diesel', 'Hybrid'], n_samples),
        'transmission': np.random.choice(['Manual', 'Automatic'], n_samples),
        'city_mpg': np.random.normal(25, 5, n_samples),
        'highway_mpg': np.random.normal(35, 7, n_samples),
        'doors': np.random.choice([2, 4], n_samples, p=[0.2, 0.8]),
        'airbags': np.random.choice([0, 1], n_samples, p=[0.1, 0.9]),
        'abs': np.random.choice([0, 1], n_samples, p=[0.05, 0.95]),
    }
    
    # Create price based on features
    price_base = 20000
    price = (
        price_base +
        (data['year'] - 2015) * 1000 +
        -data['mileage'] * 0.06 +
        data['engine_size'] * 2000 +
        data['horsepower'] * 20 +
        np.random.normal(0, 3000, n_samples)
    )
    
    data['price'] = np.maximum(price, 8000)
    
    df = pd.DataFrame(data)
    return df

def main():
    print("=" * 50)
    print("CAR PRICE FEATURE SELECTION - CLI RUNNER")
    print("=" * 50)
    
    # Create dataset
    df = create_sample_dataset()
    dataset_path = "sample_car_data.csv"
    df.to_csv(dataset_path, index=False)
    
    print(f"✓ Sample dataset created: {dataset_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Price range: ${df['price'].min():,.0f} - ${df['price'].max():,.0f}")
    
    # Run using CLI
    print(f"\nRunning feature selection analysis...")
    
    try:
        # Basic CLI command
        cmd = [
            sys.executable, "-m", "car_price_feature_selection.cli",
            dataset_path, "price",
            "--cv-folds", "3",
            "--feature-sizes", "5,10,15",
            "--verbose"
        ]
        
        print(f"Command: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print("✓ Analysis completed successfully!")
            print("\nOutput:")
            print(result.stdout)
        else:
            print("✗ Analysis failed!")
            print("Error output:")
            print(result.stderr)
            
    except subprocess.TimeoutExpired:
        print("✗ Analysis timed out (>5 minutes)")
    except Exception as e:
        print(f"✗ Error running CLI: {e}")

if __name__ == "__main__":
    main()