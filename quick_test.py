#!/usr/bin/env python3
"""
Quick test of the car price feature selection system.
"""

import pandas as pd
import numpy as np
import sys
import os

def create_test_data():
    """Create minimal test dataset."""
    np.random.seed(42)
    n = 200  # Small dataset for quick testing
    
    data = {
        'make': np.random.choice(['Toyota', 'Honda', 'Ford'], n),
        'year': np.random.randint(2015, 2024, n),
        'mileage': np.random.exponential(30000, n),
        'engine_size': np.random.normal(2.0, 0.5, n),
        'fuel_type': np.random.choice(['Gas', 'Hybrid'], n),
        'transmission': np.random.choice(['Manual', 'Auto'], n),
    }
    
    # Simple price calculation
    price = (15000 + 
             (data['year'] - 2015) * 800 + 
             -data['mileage'] * 0.05 + 
             data['engine_size'] * 1500 +
             np.random.normal(0, 2000, n))
    
    data['price'] = np.maximum(price, 8000)
    return pd.DataFrame(data)

def test_imports():
    """Test if we can import our modules."""
    try:
        sys.path.insert(0, '.')
        from car_price_feature_selection.config import AnalysisConfig
        from car_price_feature_selection.data_processor import DataProcessor
        from car_price_feature_selection.feature_selector import FeatureSelector
        print("✓ Core modules imported successfully")
        return True
    except Exception as e:
        print(f"✗ Import failed: {e}")
        return False

def test_data_processing():
    """Test data processing functionality."""
    try:
        from car_price_feature_selection.data_processor import DataProcessor
        from car_price_feature_selection.config import AnalysisConfig
        
        # Create test data
        df = create_test_data()
        print(f"✓ Test data created: {df.shape}")
        
        # Test data processor
        config = AnalysisConfig()
        processor = DataProcessor(config)
        
        X, y = processor.prepare_data(df, 'price')
        print(f"✓ Data processed: X={X.shape}, y={y.shape}")
        
        return True
    except Exception as e:
        print(f"✗ Data processing failed: {e}")
        return False

def test_feature_selection():
    """Test feature selection functionality."""
    try:
        from car_price_feature_selection.data_processor import DataProcessor
        from car_price_feature_selection.feature_selector import FeatureSelector
        from car_price_feature_selection.config import AnalysisConfig
        
        # Prepare data
        df = create_test_data()
        config = AnalysisConfig()
        processor = DataProcessor(config)
        X, y = processor.prepare_data(df, 'price')
        
        # Test feature selector
        selector = FeatureSelector(config)
        
        # Test correlation method
        corr_scores = selector.select_by_correlation(X, y)
        print(f"✓ Correlation selection: {len(corr_scores)} features")
        
        # Test mutual information
        mi_scores = selector.select_by_mutual_info(X, y)
        print(f"✓ Mutual info selection: {len(mi_scores)} features")
        
        return True
    except Exception as e:
        print(f"✗ Feature selection failed: {e}")
        return False

def main():
    """Run quick tests."""
    print("=" * 50)
    print("QUICK TEST - CAR PRICE FEATURE SELECTION")
    print("=" * 50)
    
    # Test imports
    print("\n1. Testing imports...")
    if not test_imports():
        return
    
    # Test data processing
    print("\n2. Testing data processing...")
    if not test_data_processing():
        return
    
    # Test feature selection
    print("\n3. Testing feature selection...")
    if not test_feature_selection():
        return
    
    print("\n" + "=" * 50)
    print("✓ ALL TESTS PASSED!")
    print("The system is working correctly.")
    print("=" * 50)

if __name__ == "__main__":
    main()