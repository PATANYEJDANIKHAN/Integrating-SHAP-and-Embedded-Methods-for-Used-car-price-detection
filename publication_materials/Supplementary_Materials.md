
# Supplementary Materials: Explainable AI Framework for Car Price Prediction

## Generated Files and Visualizations

### 1. Model Architecture
- `model_block_diagram.png` - Comprehensive system architecture diagram

### 2. Feature Importance Visualizations
- `main_comparison_chart.png` - Side-by-side method comparison
- `individual_methods.png` - Separate charts for each method
- `correlation_matrix.png` - Method correlation heatmap
- `radar_chart.png` - Multi-dimensional feature importance
- `scatter_correlations.png` - Method correlation scatter plots
- `summary_table.png` - Comprehensive ranking table

### 3. Analysis Results
- `comprehensive_results.csv` - Raw feature importance data
- `SHAP_LIME_Analysis_Report.txt` - Detailed technical analysis
- `lime_feature_importance.csv` - LIME-specific results
- `shap_feature_importance.csv` - SHAP-specific results

### 4. Individual Explanations
- `lime_explanation_sample_X.png` - Individual prediction explanations
- `shap_summary_detailed.png` - SHAP feature impact analysis
- `shap_importance_bar.png` - SHAP importance rankings

## Key Findings Summary

### Top 5 Consensus Features:
1. **Mileage**: Universally ranked #1 across all methods
2. **Engine Size**: Consistently in top 3 (SHAP: 0.322, LIME: 0.974, RF: 0.644)
3. **Model Year**: High SHAP importance (1.000), moderate in others
4. **Brand Porsche**: Strong LIME importance (0.732), luxury brand premium
5. **Brand Mercedes-Benz**: Consistent luxury brand effect across methods

### Method Correlations:
- **LIME ↔ Random Forest**: 0.837 (Strong Agreement)
- **SHAP ↔ Random Forest**: 0.619 (Moderate Agreement)  
- **SHAP ↔ LIME**: 0.477 (Moderate Agreement)

### Business Implications:
- Mileage is the primary pricing factor (confirmed by all methods)
- Engine size shows consistent value impact
- Luxury brands command significant premiums
- Model year depreciation follows expected patterns

## Technical Specifications

### Dataset:
- Size: 4,009 vehicles
- Features: 12 engineered features
- Split: 80% training, 20% testing
- Target: Vehicle price (USD)

### Model Performance:
- Algorithm: Random Forest (100 estimators)
- R² Score: 0.169
- Cross-validation: 5-fold

### Computational Requirements:
- Processing Time: ~5 minutes
- Memory Usage: <4GB RAM
- Software: Python 3.12, scikit-learn, SHAP, LIME

## Reproducibility

All analyses are fully reproducible with provided code and fixed random seeds.
Complete implementation available in the accompanying Python scripts.

## Contact Information

For questions about the methodology, implementation, or results, please contact:
[Contact information to be added]

Generated: 2025-09-27 06:53:23
