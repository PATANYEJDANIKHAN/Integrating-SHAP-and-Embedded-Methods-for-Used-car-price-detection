#!/usr/bin/env python3
"""
Simple test script to download Kaggle dataset.
"""
import os
import sys

def main():
    print("🚗 Starting Kaggle Dataset Download Test...")
    
    # Test basic imports
    try:
        import pandas as pd
        print("✅ pandas imported successfully")
    except ImportError:
        print("❌ pandas not available, installing...")
        os.system("pip install pandas")
    
    # Test kagglehub
    try:
        import kagglehub
        print("✅ kagglehub imported successfully")
    except ImportError:
        print("❌ kagglehub not available, installing...")
        os.system("pip install kagglehub")
        try:
            import kagglehub
            print("✅ kagglehub installed and imported")
        except ImportError:
            print("❌ Failed to install kagglehub")
            return
    
    # Download dataset
    try:
        print("📥 Downloading Kaggle dataset...")
        path = kagglehub.dataset_download("taeefnajib/used-car-price-prediction-dataset")
        print(f"✅ Dataset downloaded to: {path}")
        
        # List files
        from pathlib import Path
        dataset_path = Path(path)
        files = list(dataset_path.glob("*"))
        print(f"📁 Files in dataset:")
        for file in files:
            if file.is_file():
                size_mb = file.stat().st_size / (1024 * 1024)
                print(f"   📄 {file.name}: {size_mb:.2f} MB")
        
        # Find CSV files
        csv_files = list(dataset_path.glob("*.csv"))
        if csv_files:
            csv_file = csv_files[0]
            print(f"📊 Analyzing {csv_file.name}...")
            
            import pandas as pd
            df = pd.read_csv(csv_file)
            print(f"✅ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
            print(f"📋 Columns: {list(df.columns)}")
            
            # Look for price column
            price_cols = [col for col in df.columns if 'price' in col.lower()]
            if price_cols:
                price_col = price_cols[0]
                print(f"💰 Price column found: {price_col}")
                print(f"   Range: {df[price_col].min():,.0f} - {df[price_col].max():,.0f}")
                print(f"   Mean: {df[price_col].mean():,.0f}")
            
            print(f"📈 Sample data:")
            print(df.head(3))
            
            return str(csv_file), price_col if price_cols else None
        else:
            print("❌ No CSV files found")
            return None, None
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return None, None

if __name__ == "__main__":
    main()