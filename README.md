# Car Price Feature Selection

A comprehensive feature selection module for used car price prediction using multiple machine learning techniques and model comparison.

## Features

- **Multiple Feature Selection Methods**: Correlation analysis, mutual information, LASSO regularization, tree-based importance (RandomForest, XGBoost), and SHAP values
- **Comprehensive Model Comparison**: Cross-validation with TensorFlow/Keras neural networks
- **Advanced Visualizations**: Feature importance plots, SHAP summary plots, model performance comparisons
- **Robust Analysis**: Method agreement analysis and consensus-based feature ranking
- **Multiple Export Formats**: CSV, JSON, Excel, and automated HTML/Markdown reports
- **Command-Line Interface**: Easy-to-use CLI with extensive configuration options

## Installation

### Requirements

- Python 3.8+
- TensorFlow 2.10+
- scikit-learn 1.1+
- XGBoost 1.6+
- SHAP 0.41+

### Install from Source

```bash
git clone https://github.com/your-repo/car-price-feature-selection.git
cd car-price-feature-selection
pip install -r requirements.txt
pip install -e .
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Quick Start

### Command Line Usage

```bash
# Basic usage
car-price-feature-selection data.csv price

# With custom configuration
car-price-feature-selection data.csv price --output results_2024 --cv-folds 10

# Verbose output with custom feature sizes
car-price-feature-selection data.csv price --verbose --feature-sizes 5,10,20,30
```

### Python API Usage

```python
from car_price_feature_selection import CarPriceFeatureSelector, AnalysisConfig

# Create configuration
config = AnalysisConfig(
    cv_folds=10,
    feature_subset_sizes=[5, 10, 15, 20],
    hidden_layers=[128, 64, 32]
)

# Initialize analyzer
analyzer = CarPriceFeatureSelector(config)

# Run complete analysis
results = analyzer.run_complete_analysis(
    data_path='car_data.csv',
    target_column='price',
    output_dir='results'
)

# Get top features
top_features = analyzer.get_top_features(method='aggregated', k=10)
print("Top 10 features:", top_features)

# Get best model configuration
best_model = analyzer.get_best_model_subset()
print("Best model:", best_model)
```

## Feature Selection Methods

### 1. Correlation Analysis
- **Pearson correlation**: Linear relationships with target
- **Spearman correlation**: Monotonic relationships
- **Multicollinearity detection**: Identifies highly correlated features

### 2. Mutual Information
- **Continuous features**: Captures non-linear relationships
- **Discrete features**: Automatic detection and appropriate handling
- **Mixed data types**: Seamless processing of categorical and numerical features

### 3. LASSO Regularization
- **L1 penalty**: Automatic feature selection through sparsity
- **Cross-validation**: Optimal alpha parameter selection
- **Regularization path**: Analysis of feature selection stability

### 4. Tree-Based Importance
- **RandomForest**: Ensemble-based feature importance
- **XGBoost**: Gradient boosting feature importance
- **Hyperparameter sensitivity**: Analysis of importance stability

### 5. SHAP Values
- **Model-agnostic**: Works with any machine learning model
- **Local explanations**: Individual prediction explanations
- **Global importance**: Aggregated feature importance across dataset
- **Feature interactions**: Pairwise feature interaction analysis

### 6. Aggregation Methods
- **Rank aggregation**: Borda count method for combining rankings
- **Score aggregation**: Weighted combination of importance scores
- **Voting methods**: Simple and weighted voting across methods
- **Consensus analysis**: Identification of robust feature selections

## Model Comparison

### Neural Network Architecture
- **Flexible architecture**: Configurable hidden layers and parameters
- **Regularization**: Dropout and batch normalization options
- **Early stopping**: Prevents overfitting during training
- **Cross-validation**: K-fold CV for robust performance estimation

### Evaluation Metrics
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination
- **MAPE**: Mean Absolute Percentage Error

## Visualization

### Feature Importance Plots
- **Horizontal bar charts**: Compare importance across methods
- **Method overlap**: Venn diagrams showing feature agreement
- **Correlation heatmaps**: Feature correlation matrices

### SHAP Visualizations
- **Summary plots**: Feature impact overview
- **Waterfall plots**: Individual prediction explanations
- **Beeswarm plots**: Feature value vs. SHAP value relationships

### Model Performance
- **Performance comparison**: Bar charts with error bars
- **Feature count analysis**: Performance vs. number of features
- **Method comparison**: Average performance by selection method

### Summary Dashboard
- **Comprehensive overview**: All key results in one visualization
- **Interactive elements**: Detailed plots for deeper analysis

## Configuration

### Analysis Configuration

```python
from car_price_feature_selection import AnalysisConfig

config = AnalysisConfig(
    # Data preprocessing
    missing_value_strategy='median',  # 'drop', 'mean', 'median', 'mode'
    categorical_encoding='onehot',    # 'onehot', 'label', 'target'
    scaling_method='standard',        # 'standard', 'minmax', 'robust'
    
    # Feature selection
    correlation_threshold=0.1,
    mutual_info_k=20,
    lasso_alpha=0.01,
    tree_importance_k=20,
    shap_k=20,
    
    # Model comparison
    cv_folds=5,
    feature_subset_sizes=[5, 10, 15, 20],
    
    # Neural network
    hidden_layers=[64, 32, 16],
    dropout_rate=0.2,
    learning_rate=0.001,
    epochs=100,
    batch_size=32,
    
    # Output
    save_plots=True,
    plot_format='png',
    plot_dpi=300
)
```

### Command Line Options

```bash
# Data preprocessing
--missing-strategy {drop,mean,median,mode}
--encoding-method {onehot,label,target}
--scaling-method {standard,minmax,robust}

# Feature selection
--correlation-threshold 0.1
--mutual-info-k 20
--lasso-alpha 0.01
--tree-importance-k 20
--shap-k 20

# Model comparison
--cv-folds 5
--feature-sizes 5,10,15,20
--hidden-layers 64,32,16
--dropout-rate 0.2
--learning-rate 0.001
--epochs 100

# Output options
--output results
--no-plots
--plot-format {png,pdf,svg}
--plot-dpi 300

# Logging
--verbose
--quiet
--log-file analysis.log
```

## Output Structure

```
results/
├── exports/
│   ├── top_features.csv              # Top features from each method
│   ├── model_performance.csv         # Cross-validation results
│   ├── comprehensive_results.json    # Complete analysis results
│   ├── comprehensive_results.xlsx    # Excel format with multiple sheets
│   ├── summary_report.md             # Markdown summary report
│   └── summary_report.html           # HTML summary report
├── visualizations/
│   ├── feature_importance_comparison.png
│   ├── shap_summary.png
│   ├── model_performance_comparison.png
│   ├── correlation_heatmap.png
│   ├── feature_selection_overlap.png
│   └── summary_dashboard.png
└── csv_exports/
    ├── feature_importance.csv
    └── model_performance.csv
```

## Examples

### Example 1: Basic Analysis

```python
from car_price_feature_selection import CarPriceFeatureSelector

# Initialize with default configuration
analyzer = CarPriceFeatureSelector()

# Run analysis
results = analyzer.run_complete_analysis(
    data_path='car_data.csv',
    target_column='price'
)

# Print summary
analyzer.print_summary()
```

### Example 2: Custom Configuration

```python
from car_price_feature_selection import CarPriceFeatureSelector, AnalysisConfig

# Custom configuration
config = AnalysisConfig(
    missing_value_strategy='mean',
    categorical_encoding='target',
    cv_folds=10,
    feature_subset_sizes=[3, 5, 10, 15, 25],
    hidden_layers=[128, 64, 32, 16]
)

analyzer = CarPriceFeatureSelector(config)
results = analyzer.run_complete_analysis('data.csv', 'selling_price', 'custom_results')
```

### Example 3: Feature Analysis Only

```python
from car_price_feature_selection import FeatureSelector, DataProcessor

# Load and preprocess data
processor = DataProcessor()
df = processor.load_data('car_data.csv')
features, target = processor.apply_feature_transformations(df, 'price')

# Feature selection
selector = FeatureSelector()
selector.set_feature_names(features.columns.tolist())

X, y = features.values, target.values

# Run different methods
correlation_result = selector.correlation_selection(X, y)
mi_result = selector.mutual_info_selection(X, y)
lasso_result = selector.lasso_selection(X, y)

# Aggregate results
aggregated = selector.aggregate_selections(method='rank_aggregation')

print("Top 10 features:", aggregated.feature_names[:10])
```

### Example 4: Model Comparison Only

```python
from car_price_feature_selection import ModelComparator

# Initialize comparator
comparator = ModelComparator()

# Define feature subsets
feature_rankings = {
    'method1': [0, 1, 2, 3, 4],  # Top 5 features from method 1
    'method2': [1, 0, 3, 2, 5],  # Top 5 features from method 2
}

# Create subsets
subsets = comparator.create_feature_subsets(feature_rankings, sizes=[3, 5])

# Compare models
results = comparator.compare_all_subsets(X, y, subsets, model_type='keras')
print(results)
```

## Data Format

### Input Data Requirements

- **Format**: CSV file with headers
- **Target column**: Numerical values (car prices)
- **Features**: Mix of numerical and categorical features
- **Missing values**: Handled automatically based on configuration
- **Encoding**: UTF-8, Latin-1, or other common encodings supported

### Example Data Structure

```csv
make,model,year,mileage,fuel_type,transmission,engine_size,price
Toyota,Camry,2018,45000,Gasoline,Automatic,2.5,18500
Honda,Civic,2019,32000,Gasoline,Manual,1.5,16800
BMW,X3,2017,58000,Gasoline,Automatic,2.0,28900
...
```

## Performance Considerations

### Memory Usage
- **Large datasets**: Automatic sampling for SHAP analysis
- **Feature scaling**: Memory-efficient processing
- **Model training**: GPU support when available

### Execution Time
- **Parallel processing**: Multi-core support for tree models
- **Early stopping**: Prevents unnecessary training
- **Progress reporting**: Real-time execution updates

### Scalability
- **Feature count**: Tested with up to 1000 features
- **Sample size**: Efficient processing of 100k+ samples
- **Method combination**: All methods can run simultaneously

## Troubleshooting

### Common Issues

1. **Memory errors**: Reduce sample sizes or feature subset sizes
2. **Convergence issues**: Adjust learning rates or regularization parameters
3. **Missing dependencies**: Install all required packages from requirements.txt
4. **Data format errors**: Ensure CSV format with proper encoding

### Performance Optimization

1. **Use GPU**: Install TensorFlow-GPU for faster neural network training
2. **Reduce CV folds**: Use fewer folds for faster execution
3. **Limit feature subsets**: Test fewer subset sizes initially
4. **Sample data**: Use representative samples for large datasets

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Clone repository
git clone https://github.com/your-repo/car-price-feature-selection.git
cd car-price-feature-selection

# Install development dependencies
pip install -r requirements.txt
pip install -e .[dev]

# Run tests
pytest tests/

# Run linting
flake8 car_price_feature_selection/
black car_price_feature_selection/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this software in your research, please cite:

```bibtex
@software{car_price_feature_selection,
  title={Car Price Feature Selection: Comprehensive Feature Selection for Car Price Prediction},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/car-price-feature-selection}
}
```

## Acknowledgments

- **scikit-learn**: Machine learning library
- **TensorFlow**: Deep learning framework
- **XGBoost**: Gradient boosting framework
- **SHAP**: Model explainability library
- **Matplotlib/Seaborn**: Visualization libraries

## Support

- **Documentation**: [Full documentation](https://your-docs-site.com)
- **Issues**: [GitHub Issues](https://github.com/your-repo/car-price-feature-selection/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/car-price-feature-selection/discussions)
- **Email**: support@your-domain.com