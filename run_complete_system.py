#!/usr/bin/env python3
"""
Run the complete car price feature selection system on Kaggle dataset.
"""
import os
import sys
import pandas as pd
import numpy as np
import re
from pathlib import Path

def prepare_kaggle_dataset():
    """Download and prepare the Kaggle dataset for analysis."""
    print("🚗" * 30)
    print("COMPLETE CAR PRICE FEATURE SELECTION SYSTEM")
    print("🚗" * 30)
    
    try:
        import kagglehub
        path = kagglehub.dataset_download("taeefnajib/used-car-price-prediction-dataset")
        csv_files = list(Path(path).glob("*.csv"))
        original_path = str(csv_files[0])
        
        print(f"✅ Dataset downloaded: {original_path}")
        
        # Load and clean the dataset
        df = pd.read_csv(original_path)
        print(f"📊 Original dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        # Clean price column (remove $ and commas)
        df['price'] = df['price'].str.replace(r'[^\d.]', '', regex=True).astype(float)
        
        # Clean mileage column (extract numeric value)
        df['mileage'] = df['milage'].str.replace(r'[^\d]', '', regex=True).astype(int)
        
        # Extract engine size from engine description
        df['engine_size'] = df['engine'].str.extract(r'(\d+\.?\d*)[Ll]').astype(float)
        
        # Create binary accident indicator
        df['accident'] = df['accident'].map({
            'None reported': 0, 
            'At least 1 accident or damage reported': 1
        }).fillna(0)
        
        # Clean fuel type
        df['fuel_type'] = df['fuel_type'].fillna('Unknown')
        
        # Select relevant columns for analysis
        columns_to_keep = [
            'brand', 'model', 'model_year', 'mileage', 'fuel_type', 
            'engine_size', 'transmission', 'ext_col', 'int_col', 
            'accident', 'price'
        ]
        
        df_clean = df[columns_to_keep].copy()
        
        # Remove rows with missing critical data
        df_clean = df_clean.dropna(subset=['price', 'model_year', 'mileage'])
        
        print(f"✅ Cleaned dataset: {df_clean.shape[0]:,} rows × {df_clean.shape[1]} columns")
        print(f"💰 Price range: ${df_clean['price'].min():,.0f} - ${df_clean['price'].max():,.0f}")
        print(f"📊 Average price: ${df_clean['price'].mean():,.0f}")
        
        # Save cleaned dataset
        cleaned_path = 'kaggle_cars_cleaned.csv'
        df_clean.to_csv(cleaned_path, index=False)
        print(f"💾 Cleaned dataset saved: {cleaned_path}")
        
        return cleaned_path, df_clean
        
    except Exception as e:
        print(f"❌ Error preparing dataset: {e}")
        return None, None

def run_complete_feature_selection(dataset_path):
    """Run our complete feature selection system."""
    print(f"\n🚀 RUNNING COMPLETE FEATURE SELECTION SYSTEM")
    print(f"{'='*70}")
    
    try:
        # Import our system
        sys.path.insert(0, '.')
        from car_price_feature_selection.config import AnalysisConfig
        from car_price_feature_selection.main import CarPriceFeatureSelector
        
        print("✅ Successfully imported car_price_feature_selection system")
        
        # Create comprehensive configuration
        config = AnalysisConfig(
            cv_folds=5,
            feature_subset_sizes=[3, 5, 8, 10],
            hidden_layers=[64, 32, 16],
            epochs=100,
            batch_size=32,
            output_dir='kaggle_complete_results',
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
        print(f"\n🚀 Starting comprehensive feature selection analysis...")
        print(f"   📂 Dataset: {dataset_path}")
        print(f"   🎯 Target variable: price")
        print(f"   ⏱️  This will take several minutes...")
        print(f"   📊 Running all feature selection methods:")
        print(f"      • Correlation analysis")
        print(f"      • Mutual information")
        print(f"      • LASSO regularization")
        print(f"      • Random Forest importance")
        print(f"      • XGBoost importance")
        print(f"      • SHAP analysis")
        print(f"      • Neural network comparison")
        
        results = analyzer.run_complete_analysis(dataset_path, 'price')
        
        print(f"\n✅ COMPLETE ANALYSIS FINISHED!")
        print(f"📁 All results saved to: {analyzer.output_dir}")
        
        # Display comprehensive results
        print(f"\n📊 COMPREHENSIVE RESULTS SUMMARY")
        print(f"{'='*70}")
        
        # Feature selection results by method
        methods = ['correlation', 'mutual_info', 'lasso', 'random_forest', 'xgboost']
        
        print(f"\n🔍 FEATURE RANKINGS BY METHOD:")
        print(f"{'-'*50}")
        
        for method in methods:
            try:
                top_features = analyzer.get_top_features(method, 8)
                print(f"\n{method.upper().replace('_', ' ')} - Top Features:")
                for i, (feature, score) in enumerate(top_features.items(), 1):
                    print(f"   {i:2d}. {feature:20s}: {score:.4f}")
            except Exception as e:
                print(f"   ❌ {method}: Could not retrieve results - {str(e)}")
        
        # Aggregated feature ranking
        try:
            print(f"\n🏆 AGGREGATED FEATURE RANKING")
            print(f"{'-'*50}")
            aggregated = analyzer.get_top_features('aggregated', 12)
            print("Combined ranking from all methods:")
            for i, (feature, score) in enumerate(aggregated.items(), 1):
                print(f"   {i:2d}. {feature:20s}: {score:.4f}")
        except Exception as e:
            print(f"   ❌ Aggregated results: {str(e)}")
        
        # Best performing feature subset
        try:
            best_subset = analyzer.get_best_model_subset()
            print(f"\n🎯 OPTIMAL FEATURE SUBSET")
            print(f"{'-'*50}")
            print(f"   📏 Optimal size: {best_subset['size']} features")
            print(f"   📊 Performance score: {best_subset['performance']:.4f}")
            print(f"   🔧 Selected features:")
            for i, feature in enumerate(best_subset['features'], 1):
                print(f"      {i:2d}. {feature}")
        except Exception as e:
            print(f"   ❌ Best subset: {str(e)}")
        
        # Consensus features across methods
        try:
            consensus = analyzer.get_consensus_features(min_methods=3)
            print(f"\n🤝 CONSENSUS FEATURES")
            print(f"{'-'*50}")
            print(f"   Features agreed upon by 3+ methods:")
            for i, feature in enumerate(consensus, 1):
                print(f"   {i:2d}. {feature}")
        except Exception as e:
            print(f"   ❌ Consensus features: {str(e)}")
        
        # List all generated output files
        output_path = Path(analyzer.output_dir)
        if output_path.exists():
            print(f"\n📁 GENERATED OUTPUT FILES")
            print(f"{'-'*50}")
            
            file_types = {
                'Visualizations': ['.png', '.svg', '.pdf'],
                'Data Reports': ['.csv', '.json', '.xlsx'],
                'Models': ['.h5', '.pkl', '.joblib'],
                'Documentation': ['.html', '.md', '.txt']
            }
            
            for category, extensions in file_types.items():
                files = []
                for ext in extensions:
                    files.extend(list(output_path.rglob(f'*{ext}')))
                
                if files:
                    print(f"\n   📊 {category}:")
                    for file_path in sorted(files):
                        size = file_path.stat().st_size
                        if size < 1024:
                            size_str = f"{size} B"
                        elif size < 1024 * 1024:
                            size_str = f"{size/1024:.1f} KB"
                        else:
                            size_str = f"{size/(1024*1024):.1f} MB"
                        
                        rel_path = file_path.relative_to(output_path)
                        print(f"      📄 {rel_path}: {size_str}")
        
        print(f"\n🎉 COMPREHENSIVE FEATURE SELECTION COMPLETED!")
        print(f"📊 Dataset: Kaggle used car dataset ({results.get('n_samples', 'N/A')} samples)")
        print(f"🎯 Target: Car price prediction")
        print(f"🔍 Features analyzed: {results.get('n_features', 'N/A')} total")
        print(f"📁 Complete results: {analyzer.output_dir}")
        print(f"🚀 Ready for production car price prediction models!")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print(f"💡 Please ensure all dependencies are installed:")
        print(f"   pip install tensorflow xgboost shap openpyxl")
        return False
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main execution function."""
    print("🚀 Starting Complete Car Price Feature Selection Analysis...")
    
    # Prepare the dataset
    dataset_path, df = prepare_kaggle_dataset()
    if not dataset_path:
        print("❌ Failed to prepare dataset")
        return
    
    # Run the complete feature selection system
    success = run_complete_feature_selection(dataset_path)
    
    if success:
        print(f"\n🎉 SUCCESS! COMPLETE ANALYSIS FINISHED!")
        print(f"📊 Kaggle car dataset fully analyzed")
        print(f"🔍 All feature selection methods applied")
        print(f"📁 Comprehensive results generated")
        print(f"🚗 System ready for car price prediction!")
    else:
        print(f"\n❌ Analysis encountered issues")
        print(f"💡 Check error messages above for troubleshooting")

if __name__ == "__main__":
    main()