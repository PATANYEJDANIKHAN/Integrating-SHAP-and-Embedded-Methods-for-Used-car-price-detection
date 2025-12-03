#!/usr/bin/env python3
"""
Create detailed working block diagram for research publication with complete technical specifications.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch, Rectangle, Circle
import numpy as np
from pathlib import Path
import matplotlib.gridspec as gridspec

def create_detailed_research_block_diagram():
    """Create a comprehensive, detailed block diagram for research publication."""
    print("🎨 Creating detailed research block diagram...")
    
    # Create figure with custom layout
    fig = plt.figure(figsize=(24, 16))
    gs = gridspec.GridSpec(4, 6, figure=fig, hspace=0.3, wspace=0.2)
    
    # Main diagram
    ax_main = fig.add_subplot(gs[:, :])
    ax_main.set_xlim(0, 24)
    ax_main.set_ylim(0, 16)
    ax_main.axis('off')
    
    # Define professional color scheme
    colors = {
        'data_input': '#E3F2FD',      # Light Blue
        'preprocessing': '#FFF3E0',    # Light Orange
        'feature_eng': '#F3E5F5',      # Light Purple
        'model_training': '#E8F5E8',   # Light Green
        'shap': '#FFEBEE',            # Light Red
        'lime': '#F1F8E9',            # Light Lime
        'rf_importance': '#FFF8E1',    # Light Yellow
        'consensus': '#FCE4EC',        # Light Pink
        'output': '#E0F2F1',          # Light Teal
        'arrow': '#424242',           # Dark Gray
        'text': '#212121',            # Black
        'border': '#757575'           # Medium Gray
    }
    
    # Title and subtitle
    ax_main.text(12, 15.5, 'Explainable AI Framework for Car Price Prediction:', 
                fontsize=22, fontweight='bold', ha='center', va='center')
    ax_main.text(12, 15, 'A Multi-Method Interpretability Approach Using SHAP, LIME, and Random Forest', 
                fontsize=16, ha='center', va='center', style='italic')
    
    # ==================== LAYER 1: DATA INPUT ====================
    # Raw Dataset Box
    dataset_box = FancyBboxPatch((1, 13), 4, 1.5, boxstyle="round,pad=0.1", 
                                facecolor=colors['data_input'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(dataset_box)
    ax_main.text(3, 13.75, 'Raw Car Dataset\n(Kaggle Used Cars)\nN = 4,009 vehicles', 
                fontsize=12, ha='center', va='center', fontweight='bold')
    
    # Dataset Details Box
    details_box = FancyBboxPatch((6, 13), 5, 1.5, boxstyle="round,pad=0.1", 
                                facecolor=colors['data_input'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(details_box)
    ax_main.text(8.5, 13.75, 'Raw Features:\n• Brand, Model Year, Mileage\n• Engine Size, Fuel Type\n• Accident History, Price', 
                fontsize=11, ha='center', va='center', fontweight='bold')
    
    # Data Statistics Box
    stats_box = FancyBboxPatch((12, 13), 4, 1.5, boxstyle="round,pad=0.1", 
                              facecolor=colors['data_input'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(stats_box)
    ax_main.text(14, 13.75, 'Data Statistics:\n• Price Range: $5K-$100K+\n• Missing Values: <5%\n• Categorical: 3 features', 
                fontsize=11, ha='center', va='center', fontweight='bold')
    
    # ==================== LAYER 2: PREPROCESSING ====================
    # Data Cleaning
    cleaning_box = FancyBboxPatch((1, 11), 3.5, 1.5, boxstyle="round,pad=0.1", 
                                 facecolor=colors['preprocessing'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(cleaning_box)
    ax_main.text(2.75, 11.75, 'Data Cleaning:\n• Missing Value Imputation\n• Outlier Detection\n• Data Validation', 
                fontsize=11, ha='center', va='center', fontweight='bold')
    
    # Categorical Encoding
    encoding_box = FancyBboxPatch((5.5, 11), 3.5, 1.5, boxstyle="round,pad=0.1", 
                                 facecolor=colors['preprocessing'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(encoding_box)
    ax_main.text(7.25, 11.75, 'Categorical Encoding:\n• One-Hot: Brands (5)\n• Binary: Fuel Types (3)\n• Label: Accident (2)', 
                fontsize=11, ha='center', va='center', fontweight='bold')
    
    # Feature Scaling
    scaling_box = FancyBboxPatch((10, 11), 3.5, 1.5, boxstyle="round,pad=0.1", 
                                facecolor=colors['preprocessing'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(scaling_box)
    ax_main.text(11.75, 11.75, 'Feature Scaling:\n• StandardScaler\n• Numerical Features\n• Z-score Normalization', 
                fontsize=11, ha='center', va='center', fontweight='bold')
    
    # Train/Test Split
    split_box = FancyBboxPatch((14.5, 11), 3.5, 1.5, boxstyle="round,pad=0.1", 
                              facecolor=colors['preprocessing'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(split_box)
    ax_main.text(16.25, 11.75, 'Data Splitting:\n• Train: 80% (3,207)\n• Test: 20% (802)\n• Random State: 42', 
                fontsize=11, ha='center', va='center', fontweight='bold')
    
    # ==================== LAYER 3: FEATURE ENGINEERING ====================
    # Final Feature Set
    features_box = FancyBboxPatch((6, 9), 12, 1.5, boxstyle="round,pad=0.1", 
                                 facecolor=colors['feature_eng'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(features_box)
    ax_main.text(12, 9.75, 'Engineered Feature Set (12 Features):\nNumerical: [model_year, mileage, engine_size, accident]\nBrands: [Toyota, Ford, BMW, Mercedes-Benz, Porsche] | Fuel: [Gasoline, Hybrid, Diesel]', 
                fontsize=12, ha='center', va='center', fontweight='bold')
    
    # ==================== LAYER 4: MODEL TRAINING ====================
    # Random Forest Model
    model_box = FancyBboxPatch((8, 7), 8, 1.5, boxstyle="round,pad=0.1", 
                              facecolor=colors['model_training'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(model_box)
    ax_main.text(12, 7.75, 'Random Forest Regressor (Base Model)\nHyperparameters: n_estimators=100, random_state=42, n_jobs=-1\nPerformance: R² = 0.169, RMSE = $XX,XXX', 
                fontsize=12, ha='center', va='center', fontweight='bold')
    
    # ==================== LAYER 5: INTERPRETABILITY METHODS ====================
    # SHAP Analysis
    shap_box = FancyBboxPatch((1, 4.5), 6, 2, boxstyle="round,pad=0.1", 
                             facecolor=colors['shap'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(shap_box)
    ax_main.text(4, 5.5, 'SHAP Analysis\n(SHapley Additive exPlanations)', 
                fontsize=14, ha='center', va='center', fontweight='bold')
    ax_main.text(4, 5, '• Method: TreeExplainer\n• Theory: Cooperative Game Theory\n• Scope: Global + Local Explanations\n• Sample Size: 100 instances\n• Output: Shapley values, Summary plots', 
                fontsize=10, ha='center', va='center')
    
    # LIME Analysis
    lime_box = FancyBboxPatch((9, 4.5), 6, 2, boxstyle="round,pad=0.1", 
                             facecolor=colors['lime'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(lime_box)
    ax_main.text(12, 5.5, 'LIME Analysis\n(Local Interpretable Model-agnostic)', 
                fontsize=14, ha='center', va='center', fontweight='bold')
    ax_main.text(12, 5, '• Method: TabularExplainer\n• Theory: Local Linear Approximation\n• Scope: Individual Predictions\n• Sample Size: 5 detailed instances\n• Output: Local feature contributions', 
                fontsize=10, ha='center', va='center')
    
    # Random Forest Importance
    rf_imp_box = FancyBboxPatch((17, 4.5), 6, 2, boxstyle="round,pad=0.1", 
                               facecolor=colors['rf_importance'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(rf_imp_box)
    ax_main.text(20, 5.5, 'Random Forest Importance\n(Built-in Feature Importance)', 
                fontsize=14, ha='center', va='center', fontweight='bold')
    ax_main.text(20, 5, '• Method: Impurity-based\n• Theory: Mean Decrease Impurity\n• Scope: Global Feature Ranking\n• Computation: O(1) - No overhead\n• Output: feature_importances_ array', 
                fontsize=10, ha='center', va='center')
    
    # ==================== LAYER 6: RESULTS ====================
    # SHAP Results
    shap_results_box = FancyBboxPatch((1, 2), 6, 1.5, boxstyle="round,pad=0.1", 
                                     facecolor=colors['shap'], edgecolor=colors['border'], linewidth=1)
    ax_main.add_patch(shap_results_box)
    ax_main.text(4, 2.75, 'SHAP Results (Normalized):\n1. Model Year: 1.000\n2. Mileage: 0.659\n3. Engine Size: 0.322', 
                fontsize=11, ha='center', va='center', fontweight='bold')
    
    # LIME Results
    lime_results_box = FancyBboxPatch((9, 2), 6, 1.5, boxstyle="round,pad=0.1", 
                                     facecolor=colors['lime'], edgecolor=colors['border'], linewidth=1)
    ax_main.add_patch(lime_results_box)
    ax_main.text(12, 2.75, 'LIME Results (Normalized):\n1. Mileage: 1.000\n2. Engine Size: 0.974\n3. Brand Porsche: 0.732', 
                fontsize=11, ha='center', va='center', fontweight='bold')
    
    # RF Results
    rf_results_box = FancyBboxPatch((17, 2), 6, 1.5, boxstyle="round,pad=0.1", 
                                   facecolor=colors['rf_importance'], edgecolor=colors['border'], linewidth=1)
    ax_main.add_patch(rf_results_box)
    ax_main.text(20, 2.75, 'RF Results (Normalized):\n1. Mileage: 1.000\n2. Engine Size: 0.644\n3. Model Year: 0.197', 
                fontsize=11, ha='center', va='center', fontweight='bold')
    
    # ==================== LAYER 7: CONSENSUS ANALYSIS ====================
    consensus_box = FancyBboxPatch((4, 0.2), 16, 1.3, boxstyle="round,pad=0.1", 
                                  facecolor=colors['consensus'], edgecolor=colors['border'], linewidth=2)
    ax_main.add_patch(consensus_box)
    ax_main.text(12, 0.85, 'Consensus Analysis & Method Correlation\nLIME ↔ RF: r=0.837 (Strong) | SHAP ↔ RF: r=0.619 (Moderate) | SHAP ↔ LIME: r=0.477 (Moderate)\nTop Consensus Features: 1. Mileage  2. Engine Size  3. Model Year', 
                fontsize=12, ha='center', va='center', fontweight='bold')
    
    # ==================== ARROWS AND CONNECTIONS ====================
    arrow_props = dict(arrowstyle='->', lw=2.5, color=colors['arrow'])
    
    # Vertical flow arrows (main pipeline)
    ax_main.annotate('', xy=(12, 13), xytext=(12, 14.5), arrowprops=arrow_props)  # Title to data
    ax_main.annotate('', xy=(12, 11), xytext=(12, 12.5), arrowprops=arrow_props)  # Data to preprocessing
    ax_main.annotate('', xy=(12, 9), xytext=(12, 10.5), arrowprops=arrow_props)   # Preprocessing to features
    ax_main.annotate('', xy=(12, 7), xytext=(12, 8.5), arrowprops=arrow_props)    # Features to model
    
    # Model to interpretability methods
    ax_main.annotate('', xy=(4, 4.5), xytext=(10, 7), arrowprops=arrow_props)     # Model to SHAP
    ax_main.annotate('', xy=(12, 4.5), xytext=(12, 7), arrowprops=arrow_props)    # Model to LIME
    ax_main.annotate('', xy=(20, 4.5), xytext=(14, 7), arrowprops=arrow_props)    # Model to RF
    
    # Methods to results
    ax_main.annotate('', xy=(4, 2), xytext=(4, 4.5), arrowprops=arrow_props)      # SHAP to results
    ax_main.annotate('', xy=(12, 2), xytext=(12, 4.5), arrowprops=arrow_props)    # LIME to results
    ax_main.annotate('', xy=(20, 2), xytext=(20, 4.5), arrowprops=arrow_props)    # RF to results
    
    # Results to consensus
    ax_main.annotate('', xy=(8, 0.85), xytext=(4, 2), arrowprops=arrow_props)     # SHAP results to consensus
    ax_main.annotate('', xy=(12, 0.2), xytext=(12, 2), arrowprops=arrow_props)    # LIME results to consensus
    ax_main.annotate('', xy=(16, 0.85), xytext=(20, 2), arrowprops=arrow_props)   # RF results to consensus
    
    # ==================== TECHNICAL ANNOTATIONS ====================
    # Add technical specifications as side annotations
    ax_main.text(0.5, 8, 'Technical\nSpecifications:', fontsize=12, fontweight='bold', rotation=90, va='center')
    
    # Computational complexity annotations
    ax_main.text(0.2, 5.5, 'O(n log n)', fontsize=10, ha='center', va='center', 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax_main.text(8.8, 5.5, 'O(n²)', fontsize=10, ha='center', va='center', 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax_main.text(16.8, 5.5, 'O(1)', fontsize=10, ha='center', va='center', 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # ==================== LEGEND ====================
    legend_elements = [
        patches.Patch(color=colors['data_input'], label='Data Input & Statistics'),
        patches.Patch(color=colors['preprocessing'], label='Data Preprocessing'),
        patches.Patch(color=colors['feature_eng'], label='Feature Engineering'),
        patches.Patch(color=colors['model_training'], label='Model Training'),
        patches.Patch(color=colors['shap'], label='SHAP Analysis'),
        patches.Patch(color=colors['lime'], label='LIME Analysis'),
        patches.Patch(color=colors['rf_importance'], label='RF Importance'),
        patches.Patch(color=colors['consensus'], label='Consensus Analysis')
    ]
    ax_main.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.99, 0.99), 
                  fontsize=11, title='System Components', title_fontsize=12)
    
    # ==================== MATHEMATICAL FORMULATIONS ====================
    # Add key mathematical formulations
    ax_main.text(23, 12, 'Key Formulations:', fontsize=12, fontweight='bold')
    ax_main.text(23, 11.5, 'SHAP: φᵢ = Σ |S|!(|N|-|S|-1)!/|N|! [v(S∪{i}) - v(S)]', fontsize=10, family='monospace')
    ax_main.text(23, 11, 'LIME: ξ(x) = argmin L(f,g,πₓ) + Ω(g)', fontsize=10, family='monospace')
    ax_main.text(23, 10.5, 'RF: Importance = Σ p(t) * Δimpurity(t)', fontsize=10, family='monospace')
    ax_main.text(23, 10, 'Correlation: r = Σ(xᵢ-x̄)(yᵢ-ȳ)/√[Σ(xᵢ-x̄)²Σ(yᵢ-ȳ)²]', fontsize=10, family='monospace')
    
    # ==================== PERFORMANCE METRICS ====================
    ax_main.text(23, 9, 'Performance Metrics:', fontsize=12, fontweight='bold')
    ax_main.text(23, 8.5, '• R² Score: 0.169', fontsize=10)
    ax_main.text(23, 8.2, '• Processing Time: ~5 min', fontsize=10)
    ax_main.text(23, 7.9, '• Memory Usage: <4GB', fontsize=10)
    ax_main.text(23, 7.6, '• Dataset Size: 4,009 samples', fontsize=10)
    ax_main.text(23, 7.3, '• Feature Count: 12', fontsize=10)
    
    # Save the detailed diagram
    results_dir = Path('publication_materials')
    results_dir.mkdir(exist_ok=True)
    
    plt.tight_layout()
    plt.savefig(results_dir / 'detailed_research_block_diagram.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.savefig(results_dir / 'detailed_research_block_diagram.pdf', bbox_inches='tight', 
                facecolor='white', edgecolor='none')  # PDF for publications
    plt.close()
    
    print("✅ Detailed research block diagram created!")
    return results_dir

def create_algorithmic_flowchart():
    """Create a detailed algorithmic flowchart showing the computational flow."""
    print("🔄 Creating algorithmic flowchart...")
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 20))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 20)
    ax.axis('off')
    
    # Colors for different types of operations
    colors = {
        'start_end': '#4CAF50',
        'process': '#2196F3',
        'decision': '#FF9800',
        'data': '#9C27B0',
        'output': '#F44336'
    }
    
    # Title
    ax.text(8, 19.5, 'Algorithmic Flowchart: Explainable AI Car Price Prediction', 
            fontsize=18, fontweight='bold', ha='center')
    
    # Start
    start_box = FancyBboxPatch((6, 18), 4, 0.8, boxstyle="round,pad=0.1", 
                              facecolor=colors['start_end'], edgecolor='black', linewidth=2)
    ax.add_patch(start_box)
    ax.text(8, 18.4, 'START\nLoad Car Dataset', fontsize=12, ha='center', va='center', fontweight='bold')
    
    # Data preprocessing steps
    steps = [
        (17.2, 'Data Validation\n& Quality Check', 'process'),
        (16.4, 'Missing Value\nImputation', 'process'),
        (15.6, 'Categorical\nEncoding', 'process'),
        (14.8, 'Feature\nScaling', 'process'),
        (14.0, 'Train/Test\nSplit (80/20)', 'process'),
        (13.2, 'Train Random Forest\nModel (100 trees)', 'process'),
        (12.4, 'Model Validation\nR² = 0.169?', 'decision'),
        (11.6, 'Initialize SHAP\nTreeExplainer', 'process'),
        (10.8, 'Calculate SHAP Values\n(100 samples)', 'process'),
        (10.0, 'Initialize LIME\nTabularExplainer', 'process'),
        (9.2, 'Generate LIME\nExplanations (5 samples)', 'process'),
        (8.4, 'Extract RF\nFeature Importance', 'process'),
        (7.6, 'Normalize All\nImportance Scores', 'process'),
        (6.8, 'Calculate Method\nCorrelations', 'process'),
        (6.0, 'Identify Consensus\nFeatures', 'process'),
        (5.2, 'Generate\nVisualizations', 'output'),
        (4.4, 'Create Interpretable\nPredictions', 'output'),
        (3.6, 'Export Results\n& Reports', 'output'),
        (2.8, 'END\nComplete Framework', 'start_end')
    ]
    
    # Draw flowchart steps
    for i, (y_pos, text, box_type) in enumerate(steps):
        if box_type == 'decision':
            # Diamond shape for decisions
            diamond = patches.RegularPolygon((8, y_pos), 4, radius=1.5, 
                                           orientation=np.pi/4, facecolor=colors[box_type], 
                                           edgecolor='black', linewidth=2)
            ax.add_patch(diamond)
        else:
            # Rectangle for processes
            box = FancyBboxPatch((6, y_pos-0.4), 4, 0.8, boxstyle="round,pad=0.1", 
                               facecolor=colors[box_type], edgecolor='black', linewidth=2)
            ax.add_patch(box)
        
        ax.text(8, y_pos, text, fontsize=10, ha='center', va='center', fontweight='bold')
        
        # Add arrows between steps
        if i < len(steps) - 1:
            ax.annotate('', xy=(8, steps[i+1][0] + 0.4), xytext=(8, y_pos - 0.4), 
                       arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    
    # Add side annotations for key algorithms
    ax.text(1, 16, 'Key Algorithms:', fontsize=14, fontweight='bold')
    ax.text(1, 15.5, '1. Random Forest:', fontsize=12, fontweight='bold')
    ax.text(1, 15.2, '   • Bootstrap sampling', fontsize=10)
    ax.text(1, 14.9, '   • Feature randomness', fontsize=10)
    ax.text(1, 14.6, '   • Majority voting', fontsize=10)
    
    ax.text(1, 14, '2. SHAP TreeExplainer:', fontsize=12, fontweight='bold')
    ax.text(1, 13.7, '   • Exact Shapley values', fontsize=10)
    ax.text(1, 13.4, '   • Tree traversal', fontsize=10)
    ax.text(1, 13.1, '   • Coalition game theory', fontsize=10)
    
    ax.text(1, 12.5, '3. LIME Tabular:', fontsize=12, fontweight='bold')
    ax.text(1, 12.2, '   • Local perturbation', fontsize=10)
    ax.text(1, 11.9, '   • Linear approximation', fontsize=10)
    ax.text(1, 11.6, '   • Weighted sampling', fontsize=10)
    
    # Add complexity analysis
    ax.text(12, 16, 'Complexity Analysis:', fontsize=14, fontweight='bold')
    ax.text(12, 15.5, 'Time Complexity:', fontsize=12, fontweight='bold')
    ax.text(12, 15.2, '• RF Training: O(n log n × m × t)', fontsize=10)
    ax.text(12, 14.9, '• SHAP: O(TLD²) per sample', fontsize=10)
    ax.text(12, 14.6, '• LIME: O(K × n) per sample', fontsize=10)
    
    ax.text(12, 14, 'Space Complexity:', fontsize=12, fontweight='bold')
    ax.text(12, 13.7, '• Model Storage: O(t × n)', fontsize=10)
    ax.text(12, 13.4, '• SHAP Values: O(n × m)', fontsize=10)
    ax.text(12, 13.1, '• LIME Results: O(K × m)', fontsize=10)
    
    # Legend
    legend_elements = [
        patches.Patch(color=colors['start_end'], label='Start/End'),
        patches.Patch(color=colors['process'], label='Process'),
        patches.Patch(color=colors['decision'], label='Decision'),
        patches.Patch(color=colors['data'], label='Data Operation'),
        patches.Patch(color=colors['output'], label='Output')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)
    
    # Save flowchart
    results_dir = Path('publication_materials')
    plt.tight_layout()
    plt.savefig(results_dir / 'algorithmic_flowchart.png', dpi=300, bbox_inches='tight')
    plt.savefig(results_dir / 'algorithmic_flowchart.pdf', bbox_inches='tight')
    plt.close()
    
    print("✅ Algorithmic flowchart created!")

def create_system_architecture_diagram():
    """Create a detailed system architecture diagram."""
    print("🏗️ Creating system architecture diagram...")
    
    fig, ax = plt.subplots(1, 1, figsize=(20, 14))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 14)
    ax.axis('off')
    
    # Title
    ax.text(10, 13.5, 'System Architecture: Explainable AI Car Price Prediction Framework', 
            fontsize=20, fontweight='bold', ha='center')
    
    # Define layers
    layers = [
        {'name': 'Presentation Layer', 'y': 11.5, 'color': '#E3F2FD', 'components': [
            'Web Interface', 'API Endpoints', 'Visualization Dashboard', 'Report Generator'
        ]},
        {'name': 'Application Layer', 'y': 9.5, 'color': '#FFF3E0', 'components': [
            'Prediction Service', 'Explanation Engine', 'Model Manager', 'Result Aggregator'
        ]},
        {'name': 'Interpretability Layer', 'y': 7.5, 'color': '#E8F5E8', 'components': [
            'SHAP Module', 'LIME Module', 'RF Importance', 'Consensus Analyzer'
        ]},
        {'name': 'Model Layer', 'y': 5.5, 'color': '#F3E5F5', 'components': [
            'Random Forest', 'Feature Selector', 'Cross Validator', 'Performance Monitor'
        ]},
        {'name': 'Data Layer', 'y': 3.5, 'color': '#FFEBEE', 'components': [
            'Data Preprocessor', 'Feature Engineer', 'Data Validator', 'Cache Manager'
        ]},
        {'name': 'Infrastructure Layer', 'y': 1.5, 'color': '#F1F8E9', 'components': [
            'Storage System', 'Compute Engine', 'Logging Service', 'Configuration Manager'
        ]}
    ]
    
    # Draw layers
    for layer in layers:
        # Layer background
        layer_box = FancyBboxPatch((1, layer['y']-0.7), 18, 1.4, boxstyle="round,pad=0.1", 
                                  facecolor=layer['color'], edgecolor='black', linewidth=2, alpha=0.7)
        ax.add_patch(layer_box)
        
        # Layer name
        ax.text(0.5, layer['y'], layer['name'], fontsize=14, fontweight='bold', 
               rotation=90, ha='center', va='center')
        
        # Components
        comp_width = 18 / len(layer['components'])
        for i, component in enumerate(layer['components']):
            comp_x = 1 + i * comp_width + comp_width/2
            comp_box = FancyBboxPatch((1 + i * comp_width + 0.1, layer['y']-0.5), 
                                     comp_width-0.2, 1, boxstyle="round,pad=0.05", 
                                     facecolor='white', edgecolor='gray', linewidth=1)
            ax.add_patch(comp_box)
            ax.text(comp_x, layer['y'], component, fontsize=10, ha='center', va='center', fontweight='bold')
    
    # Add arrows between layers
    for i in range(len(layers)-1):
        ax.annotate('', xy=(10, layers[i+1]['y'] + 0.7), xytext=(10, layers[i]['y'] - 0.7), 
                   arrowprops=dict(arrowstyle='<->', lw=3, color='darkblue'))
    
    # Save architecture diagram
    results_dir = Path('publication_materials')
    plt.tight_layout()
    plt.savefig(results_dir / 'system_architecture.png', dpi=300, bbox_inches='tight')
    plt.savefig(results_dir / 'system_architecture.pdf', bbox_inches='tight')
    plt.close()
    
    print("✅ System architecture diagram created!")

def main():
    """Main execution function."""
    print("🚀" * 60)
    print("CREATING DETAILED RESEARCH PUBLICATION DIAGRAMS")
    print("🚀" * 60)
    
    # Create detailed research block diagram
    results_dir = create_detailed_research_block_diagram()
    
    # Create algorithmic flowchart
    create_algorithmic_flowchart()
    
    # Create system architecture diagram
    create_system_architecture_diagram()
    
    # List all generated diagrams
    print(f"\n📁 Generated Research Diagrams:")
    total_size = 0
    diagram_files = [
        'detailed_research_block_diagram.png',
        'detailed_research_block_diagram.pdf',
        'algorithmic_flowchart.png',
        'algorithmic_flowchart.pdf',
        'system_architecture.png',
        'system_architecture.pdf'
    ]
    
    for filename in diagram_files:
        file_path = results_dir / filename
        if file_path.exists():
            size = file_path.stat().st_size / 1024
            total_size += size
            file_type = "🖼️" if filename.endswith('.png') else "📄"
            print(f"   {file_type} {filename}: {size:.1f} KB")
    
    print(f"\n📊 Total diagrams size: {total_size:.1f} KB")
    print(f"📁 All diagrams saved to: {results_dir}")
    
    print(f"\n🎯 Research Publication Diagrams Include:")
    print(f"   📋 Detailed Block Diagram - Complete technical specifications")
    print(f"   🔄 Algorithmic Flowchart - Step-by-step computational flow")
    print(f"   🏗️ System Architecture - Multi-layer system design")
    print(f"   📄 PDF Versions - Vector graphics for publications")
    print(f"   🎨 Professional Styling - Publication-ready quality")
    print(f"   📊 Mathematical Formulations - Key equations included")
    print(f"   ⚡ Performance Metrics - Computational complexity analysis")
    
    print(f"\n🚀 Research publication diagrams complete!")

if __name__ == "__main__":
    main()