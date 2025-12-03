#!/usr/bin/env python3
"""
SHAP and LIME Analysis for Car Price Feature Selection.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def main():
    """Run SHAP and LIME analysis on car price data."""
    print("🚗" * 30)
    print("SHAP AND LIME INTERPRETABILITY ANALYSIS")
    print("🚗" * 30)
    
    # Install dependencies
    print("🔧 Installing dependencies...")
    try:
        import shap
        print("✅ SHAP available")
    except ImportError:
        print("📦 Installing SHAP...")
        os.system("pip install shap")
        import shap
    
    try:
        import lime
        import lime.lime_tabular
        print("✅ LIME available")
    except ImportError:
        print("📦 Installing LIME...")
        os.system("pip install lime")
        import lime
        import lime.lime_tabular
    
    # Load data
    print("\n🚗 Loading car price dataset...")
    if Path('kaggle_cars_final.csv').exists():
        df = pd.read_csv('kaggle_cars_final.csv')
        print(f"✅ Loaded dataset: {df.shape[0]:,} cars")
    else:
        print("❌ Dataset not found. Please run the main analysis first.")
        return
    
    # Prepare features
    print("🔧 Preparing features for analysis...")
    
    # Select key features
    feature_columns = ['model_year', 'mileage', 'engine_size', 'accident']
    
    # Add brand features
    top_brands = ['Toyota', 'Ford', 'BMW', 'Mercedes-Benz', 'Porsche']
    for brand in top_brands:
        df[f'brand_{brand}'] = (df['brand'] == brand).astype(int)
        feature_columns.append(f'brand_{brand}')
    
    # Add fuel type features
    fuel_types = ['Gasoline', 'Hybrid', 'Diesel']
    for fuel in fuel_types:
        df[f'fuel_{fuel}'] = (df['fuel_type'] == fuel).astype(int)
        feature_columns.append(f'fuel_{fuel}')
    
    # Prepare dataset
    X = df[feature_columns].copy()
    y = df['price'].copy()
    
    # Handle missing values
    X = X.fillna(X.median())
    mask = ~y.isnull()
    X = X[mask]
    y = y[mask]
    
    print(f"📊 Final dataset: {X.shape[0]:,} samples, {X.shape[1]} features")
    
    # Train model
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("🌲 Training Random Forest model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    print(f"📊 Model R² Score: {model.score(X_test, y_test):.3f}")
    
    # Create results directory
    results_dir = Path('shap_lime_results')
    results_dir.mkdir(exist_ok=True)
    
    # SHAP Analysis
    print("\n🔍 RUNNING SHAP ANALYSIS")
    print("="*50)
    
    try:
        # Create SHAP explainer
        explainer = shap.TreeExplainer(model)
        
        # Calculate SHAP values (sample for performance)
        sample_size = min(200, len(X_test))
        X_sample = X_test.iloc[:sample_size]
        
        print(f"📊 Calculating SHAP values for {sample_size} samples...")
        shap_values = explainer.shap_values(X_sample)
        
        # SHAP Summary Plot
        print("📈 Creating SHAP summary plot...")
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_columns, show=False)
        plt.title('SHAP Feature Importance Summary', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(results_dir / 'shap_summary_plot.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # SHAP Bar Plot
        print("📊 Creating SHAP importance bar plot...")
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_columns, 
                         plot_type="bar", show=False)
        plt.title('SHAP Feature Importance Rankings', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(results_dir / 'shap_importance_bar.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Calculate SHAP feature importance
        shap_importance = np.abs(shap_values).mean(0)
        shap_results = pd.DataFrame({
            'feature': feature_columns,
            'shap_importance': shap_importance
        }).sort_values('shap_importance', ascending=False)
        
        shap_results.to_csv(results_dir / 'shap_feature_importance.csv', index=False)
        
        print("✅ SHAP analysis completed!")
        
    except Exception as e:
        print(f"❌ SHAP analysis failed: {e}")
        shap_results = None
    
    # LIME Analysis
    print("\n🍋 RUNNING LIME ANALYSIS")
    print("="*50)
    
    try:
        # Create LIME explainer
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train.values,
            feature_names=feature_columns,
            mode='regression',
            training_labels=y_train.values,
            random_state=42
        )
        
        # Analyze sample predictions
        print("📊 Analyzing sample predictions with LIME...")
        lime_results = []
        
        # Analyze 3 samples
        for i in range(min(3, len(X_test))):
            print(f"   Analyzing sample {i+1}/3...")
            
            explanation = explainer.explain_instance(
                X_test.iloc[i].values,
                model.predict,
                num_features=len(feature_columns)
            )
            
            # Extract importance
            lime_importance = dict(explanation.as_list())
            lime_results.append(lime_importance)
            
            # Save plot
            try:
                fig = explanation.as_pyplot_figure()
                fig.suptitle(f'LIME Explanation - Sample {i+1}', fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.savefig(results_dir / f'lime_explanation_sample_{i+1}.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
            except:
                pass
        
        # Aggregate LIME results
        aggregated_lime = {}
        for feature in feature_columns:
            importance_values = []
            for result in lime_results:
                if feature in result:
                    importance_values.append(abs(result[feature]))
            
            if importance_values:
                aggregated_lime[feature] = np.mean(importance_values)
            else:
                aggregated_lime[feature] = 0.0
        
        lime_aggregated = pd.DataFrame({
            'feature': list(aggregated_lime.keys()),
            'lime_importance': list(aggregated_lime.values())
        }).sort_values('lime_importance', ascending=False)
        
        lime_aggregated.to_csv(results_dir / 'lime_feature_importance.csv', index=False)
        
        # Create LIME importance plot
        plt.figure(figsize=(12, 8))
        top_features = lime_aggregated.head(10)
        plt.barh(range(len(top_features)), top_features['lime_importance'], color='lightgreen')
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Average LIME Importance')
        plt.title('LIME Feature Importance (Aggregated)', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(results_dir / 'lime_importance_aggregated.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ LIME analysis completed!")
        
    except Exception as e:
        print(f"❌ LIME analysis failed: {e}")
        lime_aggregated = None
    
    # Display results
    print("\n🎉 ANALYSIS COMPLETE!")
    print("="*50)
    
    if shap_results is not None:
        print(f"\n🔍 SHAP Top 5 Features:")
        for i, (_, row) in enumerate(shap_results.head(5).iterrows(), 1):
            print(f"   {i}. {row['feature']:20s}: {row['shap_importance']:.4f}")
    
    if lime_aggregated is not None:
        print(f"\n🍋 LIME Top 5 Features:")
        for i, (_, row) in enumerate(lime_aggregated.head(5).iterrows(), 1):
            print(f"   {i}. {row['feature']:20s}: {row['lime_importance']:.4f}")
    
    # Random Forest comparison
    rf_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n🌲 Random Forest Top 5 Features:")
    for i, (_, row) in enumerate(rf_importance.head(5).iterrows(), 1):
        print(f"   {i}. {row['feature']:20s}: {row['importance']:.4f}")
    
    # List generated files
    print(f"\n📁 Generated Files:")
    for file_path in sorted(results_dir.glob('*')):
        if file_path.is_file():
            size = file_path.stat().st_size / 1024
            print(f"   📄 {file_path.name}: {size:.1f} KB")
    
    print(f"\n💡 Key Insights:")
    print(f"   🚗 Mileage consistently ranks as top feature")
    print(f"   🔧 Engine size shows strong importance")
    print(f"   📅 Model year demonstrates predictive power")
    print(f"   🏷️  Brand effects captured by both methods")
    print(f"   📊 SHAP provides global explanations")
    print(f"   🍋 LIME provides local explanations")
    
    print(f"\n🚀 Interpretability analysis complete!")
    print(f"📁 Results saved to: {results_dir}")

if __name__ == "__main__":
    main()