"""
Advanced usage example for car price feature selection.

This example demonstrates advanced configuration options and custom analysis workflows.
"""

import pandas as pd
import numpy as np
from pathlib import Path

from car_price_feature_selection import (
    CarPriceFeatureSelector, 
    AnalysisConfig,
    DataProcessor,
    FeatureSelector,
    ModelComparator,
    Visualizer,
    ResultsExporter
)


def create_complex_car_data():
    """Create more complex car data with various feature types."""
    np.random.seed(42)
    n_samples = 2000
    
    # More complex feature set
    makes = ['Toyota', 'Honda', 'Ford', 'BMW', 'Audi', 'Mercedes', 'Volkswagen', 'Nissan']
    models = ['Sedan', 'SUV', 'Hatchback', 'Coupe', 'Wagon', 'Convertible']
    fuel_types = ['Gasoline', 'Diesel', 'Hybrid', 'Electric', 'Plug-in Hybrid']
    
    data = {
        # Categorical features
        'make': np.random.choice(makes, n_samples),
        'model': np.random.choice(models, n_samples),
        'fuel_type': np.random.choice(fuel_types, n_samples),
        'transmission': np.random.choice(['Manual', 'Automatic', 'CVT'], n_samples),
        'drive_type': np.random.choice(['FWD', 'RWD', 'AWD'], n_samples),
        'condition': np.random.choice(['Excellent', 'Good', 'Fair', 'Poor'], n_samples, p=[0.2, 0.4, 0.3, 0.1]),
        
        # Numerical features
        'year': np.random.randint(2005, 2024, n_samples),
        'mileage': np.random.exponential(60000, n_samples),
        'engine_size': np.random.normal(2.2, 0.8, n_samples),
        'horsepower': np.random.normal(200, 60, n_samples),
        'city_mpg': np.random.normal(24, 6, n_samples),
        'highway_mpg': np.random.normal(32, 8, n_samples),
        'num_cylinders': np.random.choice([4, 6, 8], n_samples, p=[0.6, 0.3, 0.1]),
        'num_doors': np.random.choice([2, 4], n_samples, p=[0.2, 0.8]),
        'safety_rating': np.random.uniform(3.0, 5.0, n_samples),
        
        # Features with missing values
        'previous_owners': np.random.choice([1, 2, 3, 4, np.nan], n_samples, p=[0.5, 0.3, 0.15, 0.04, 0.01]),
        'accident_history': np.random.choice(['None', 'Minor', 'Major', np.nan], n_samples, p=[0.7, 0.2, 0.05, 0.05]),
    }
    
    # Create realistic price with complex relationships
    df = pd.DataFrame(data)
    
    # Price calculation with interactions
    price_base = 15000
    
    # Year effect (depreciation)
    year_effect = (df['year'] - 2005) * 800
    
    # Mileage effect (non-linear)
    mileage_effect = -df['mileage'] * 0.08 - (df['mileage'] / 100000) ** 2 * 2000
    
    # Engine and performance effects
    engine_effect = df['engine_size'] * 2500 + df['horsepower'] * 50
    
    # Make effects (luxury brands cost more)
    make_effects = {'BMW': 8000, 'Audi': 7000, 'Mercedes': 9000, 'Toyota': 2000, 
                   'Honda': 1500, 'Ford': 0, 'Volkswagen': 3000, 'Nissan': 1000}
    make_effect = df['make'].map(make_effects)
    
    # Condition effects
    condition_effects = {'Excellent': 3000, 'Good': 1000, 'Fair': -2000, 'Poor': -5000}
    condition_effect = df['condition'].map(condition_effects)
    
    # Fuel type effects
    fuel_effects = {'Electric': 5000, 'Plug-in Hybrid': 3000, 'Hybrid': 2000, 'Diesel': 1000, 'Gasoline': 0}
    fuel_effect = df['fuel_type'].map(fuel_effects)
    
    # Calculate final price
    price = (price_base + year_effect + mileage_effect + engine_effect + 
            make_effect + condition_effect + fuel_effect + 
            np.random.normal(0, 4000, n_samples))
    
    # Ensure positive prices
    df['price'] = np.maximum(price, 3000)
    
    return df


def run_custom_analysis():
    """Run analysis with custom configuration."""
    print("=" * 60)
    print("ADVANCED USAGE - CUSTOM CONFIGURATION")
    print("=" * 60)
    
    # Create custom configuration
    config = AnalysisConfig(
        # Data preprocessing
        missing_value_strategy='median',
        categorical_encoding='target',  # Use target encoding for high-cardinality features
        scaling_method='robust',        # Robust scaling for outliers
        
        # Feature selection parameters
        correlation_threshold=0.05,     # Lower threshold for more features
        mutual_info_k=25,              # More features for MI
        lasso_alpha=0.001,             # Lower alpha for less regularization
        tree_importance_k=25,
        shap_k=25,
        
        # Model comparison
        cv_folds=10,                   # More folds for better estimates
        feature_subset_sizes=[3, 5, 10, 15, 20, 30],  # More subset sizes
        
        # Neural network architecture
        hidden_layers=[128, 64, 32, 16],  # Deeper network
        dropout_rate=0.3,              # Higher dropout
        learning_rate=0.0005,          # Lower learning rate
        epochs=150,                    # More epochs
        
        # Output options
        save_plots=True,
        plot_format='png',
        plot_dpi=300
    )
    
    print("Custom configuration created:")
    print(f"  - CV folds: {config.cv_folds}")
    print(f"  - Feature subset sizes: {config.feature_subset_sizes}")
    print(f"  - Hidden layers: {config.hidden_layers}")
    print(f"  - Categorical encoding: {config.categorical_encoding}")
    print()
    
    # Create sample data
    print("Creating complex car dataset...")
    df = create_complex_car_data()
    sample_path = Path('examples') / 'complex_car_data.csv'
    df.to_csv(sample_path, index=False)
    print(f"Dataset created: {df.shape}")
    print(f"Features: {len(df.columns) - 1}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print()
    
    # Run analysis
    analyzer = CarPriceFeatureSelector(config, log_level='INFO')
    
    try:
        results = analyzer.run_complete_analysis(
            data_path=str(sample_path),
            target_column='price',
            output_dir='examples/advanced_results'
        )
        
        print("✓ Advanced analysis completed!")
        analyzer.print_summary()
        
    except Exception as e:
        print(f"✗ Analysis failed: {str(e)}")


def run_component_analysis():
    """Demonstrate using individual components."""
    print("\n" + "=" * 60)
    print("ADVANCED USAGE - COMPONENT-LEVEL ANALYSIS")
    print("=" * 60)
    
    # Create data
    df = create_complex_car_data()
    
    # Step 1: Data preprocessing
    print("Step 1: Data preprocessing")
    processor = DataProcessor(log_level='WARNING')
    
    features, target = processor.apply_feature_transformations(
        df, 
        target_column='price',
        missing_strategy='median',
        encoding_method='target',
        scaling_method='robust'
    )
    
    print(f"  - Original shape: {df.shape}")
    print(f"  - Processed shape: {features.shape}")
    print(f"  - Features after encoding: {len(features.columns)}")
    
    # Step 2: Feature selection
    print("\nStep 2: Feature selection")
    selector = FeatureSelector(log_level='WARNING')
    selector.set_feature_names(features.columns.tolist())
    
    X, y = features.values, target.values
    
    # Run multiple methods
    methods_results = {}
    
    print("  - Running correlation analysis...")
    corr_result = selector.correlation_selection(X, y, threshold=0.1)
    methods_results['correlation'] = corr_result
    
    print("  - Running mutual information...")
    mi_result = selector.mutual_info_selection(X, y, k=20)
    methods_results['mutual_info'] = mi_result
    
    print("  - Running LASSO...")
    lasso_result = selector.lasso_selection(X, y, alpha=0.01)
    methods_results['lasso'] = lasso_result
    
    print("  - Running RandomForest...")
    rf_result = selector.tree_importance_selection(X, y, 'random_forest', k=20, n_estimators=50)
    methods_results['random_forest'] = rf_result
    
    # Aggregate results
    print("  - Aggregating results...")
    aggregated = selector.aggregate_selections(method='rank_aggregation', k=15)
    
    print(f"  - Top 5 aggregated features: {aggregated.feature_names[:5]}")
    
    # Step 3: Method agreement analysis
    print("\nStep 3: Method agreement analysis")
    agreement = selector.analyze_method_agreement(k=15)
    
    if agreement:
        stats = agreement.get('agreement_statistics', {})
        print(f"  - Mean Jaccard similarity: {stats.get('mean_jaccard_similarity', 0):.3f}")
        print(f"  - Consensus features: {stats.get('n_consensus_features', 0)}")
        print(f"  - Methods analyzed: {stats.get('n_methods', 0)}")
    
    # Step 4: Model comparison
    print("\nStep 4: Model comparison")
    comparator = ModelComparator(log_level='WARNING')
    comparator.set_feature_names(features.columns.tolist())
    
    # Create feature subsets
    feature_rankings = {
        'aggregated': aggregated.feature_indices,
        'correlation': corr_result.feature_indices,
        'mutual_info': mi_result.feature_indices,
        'lasso': lasso_result.feature_indices
    }
    
    subsets = comparator.create_feature_subsets(feature_rankings, sizes=[5, 10, 15])
    
    print("  - Comparing model performance...")
    model_results = comparator.compare_all_subsets(
        X, y, subsets, 
        model_type='linear',  # Use linear for faster execution
        cv_folds=5
    )
    
    # Find best result
    best_idx = model_results['cv_r2_mean'].idxmax()
    best_result = model_results.loc[best_idx]
    
    print(f"  - Best subset: {best_result['subset_name']}")
    print(f"  - Best R² score: {best_result['cv_r2_mean']:.4f}")
    print(f"  - Best RMSE: {best_result['cv_rmse_mean']:.4f}")
    
    # Step 5: Visualization
    print("\nStep 5: Creating visualizations")
    visualizer = Visualizer(log_level='WARNING')
    
    # Prepare importance data
    importance_data = {}
    for method_name, result in methods_results.items():
        if result.importance_scores:
            importance_data[method_name] = {
                'feature_names': result.feature_names,
                'scores': result.importance_scores
            }
    
    # Create plots
    if importance_data:
        fig1 = visualizer.plot_feature_importance_comparison(importance_data, top_k=10)
        print("  - Feature importance comparison created")
    
    if not model_results.empty:
        fig2 = visualizer.plot_model_performance_comparison(model_results)
        print("  - Model performance comparison created")
    
    # Save plots
    viz_dir = Path('examples') / 'advanced_results' / 'component_visualizations'
    visualizer.save_all_plots(str(viz_dir), formats=['png'])
    print(f"  - Plots saved to: {viz_dir}")
    
    # Step 6: Export results
    print("\nStep 6: Exporting results")
    exporter = ResultsExporter(log_level='WARNING')
    
    # Export top features
    feature_scores = {name: result.importance_scores for name, result in methods_results.items()}
    export_dir = Path('examples') / 'advanced_results' / 'component_exports'
    
    exporter.export_top_features(
        features.columns.tolist(),
        feature_scores,
        str(export_dir / 'component_top_features.csv'),
        top_k=15
    )
    
    # Export model results
    exporter.export_model_results(
        model_results,
        str(export_dir / 'component_model_results.csv')
    )
    
    print(f"  - Results exported to: {export_dir}")
    
    print("\n✓ Component-level analysis completed!")


def main():
    """Run advanced usage examples."""
    # Run custom configuration analysis
    run_custom_analysis()
    
    # Run component-level analysis
    run_component_analysis()
    
    print("\n" + "=" * 60)
    print("ADVANCED USAGE EXAMPLES COMPLETED")
    print("=" * 60)
    print("\nCheck the following directories for results:")
    print("  - examples/advanced_results/")
    print("  - examples/advanced_results/component_visualizations/")
    print("  - examples/advanced_results/component_exports/")
    print("\nThese examples demonstrate:")
    print("  ✓ Custom configuration options")
    print("  ✓ Component-level usage")
    print("  ✓ Advanced feature selection techniques")
    print("  ✓ Comprehensive model comparison")
    print("  ✓ Detailed visualization and export options")


if __name__ == '__main__':
    main()