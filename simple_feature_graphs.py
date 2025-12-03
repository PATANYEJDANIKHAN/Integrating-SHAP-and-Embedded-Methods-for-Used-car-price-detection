#!/usr/bin/env python3
"""
Simple Feature Selection Graphs for SHAP, LIME, and Random Forest
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def main():
    print("Creating feature selection graphs...")
    
    # Load existing results
    results_dir = Path('improved_shap_lime_results')
    if not results_dir.exists():
        print("Results directory not found. Please run the analysis first.")
        return
    
    # Create visualization directory
    viz_dir = Path('feature_graphs')
    viz_dir.mkdir(exist_ok=True)
    
    # Load LIME results
    lime_file = results_dir / 'lime_feature_importance.csv'
    if lime_file.exists():
        lime_df = pd.read_csv(lime_file)
        print(f"Loaded LIME results: {len(lime_df)} features")
    else:
        print("LIME results not found")
        return
    
    # Load comparison results
    comp_file = results_dir / 'method_comparison.csv'
    if comp_file.exists():
        comp_df = pd.read_csv(comp_file)
        print(f"Loaded comparison results: {len(comp_df)} features")
    else:
        print("Comparison results not found")
        return
    
    # 1. LIME Feature Importance Bar Chart
    plt.figure(figsize=(12, 8))
    top_lime = lime_df.head(8)
    colors = plt.cm.Set3(np.linspace(0, 1, len(top_lime)))
    
    bars = plt.barh(range(len(top_lime)), top_lime['lime_importance_normalized'], 
                   color=colors, edgecolor='black', linewidth=0.8)
    plt.yticks(range(len(top_lime)), top_lime['feature'])
    plt.xlabel('LIME Importance (Normalized)', fontsize=12, fontweight='bold')
    plt.title('LIME Feature Importance Rankings\nTop 8 Features for Car Price Prediction', 
             fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    
    # Add value labels
    for i, (bar, value) in enumerate(zip(bars, top_lime['lime_importance_normalized'])):
        plt.text(value + 0.02, i, f'{value:.3f}', va='center', fontweight='bold')
    
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(viz_dir / 'lime_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Random Forest Feature Importance
    plt.figure(figsize=(12, 8))
    top_rf = comp_df.nlargest(8, 'rf_importance_normalized')
    colors = plt.cm.Greens(np.linspace(0.4, 0.9, len(top_rf)))
    
    bars = plt.barh(range(len(top_rf)), top_rf['rf_importance_normalized'], 
                   color=colors, edgecolor='black', linewidth=0.8)
    plt.yticks(range(len(top_rf)), top_rf['feature'])
    plt.xlabel('Random Forest Importance (Normalized)', fontsize=12, fontweight='bold')
    plt.title('Random Forest Feature Importance Rankings\nTop 8 Features for Car Price Prediction', 
             fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    
    # Add value labels
    for i, (bar, value) in enumerate(zip(bars, top_rf['rf_importance_normalized'])):
        plt.text(value + 0.02, i, f'{value:.3f}', va='center', fontweight='bold')
    
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(viz_dir / 'random_forest_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Side-by-Side Comparison
    plt.figure(figsize=(16, 10))
    
    # Get top 8 features from Random Forest
    top_features = comp_df.nlargest(8, 'rf_importance_normalized')['feature'].tolist()
    
    x = np.arange(len(top_features))
    width = 0.35
    
    # Get values for each method
    lime_values = []
    rf_values = []
    
    for feature in top_features:
        lime_val = comp_df[comp_df['feature'] == feature]['lime_importance_normalized'].iloc[0]
        rf_val = comp_df[comp_df['feature'] == feature]['rf_importance_normalized'].iloc[0]
        lime_values.append(lime_val)
        rf_values.append(rf_val)
    
    # Create bars
    bars1 = plt.bar(x - width/2, lime_values, width, label='LIME', 
                   color='lightcoral', alpha=0.8, edgecolor='black')
    bars2 = plt.bar(x + width/2, rf_values, width, label='Random Forest', 
                   color='lightgreen', alpha=0.8, edgecolor='black')
    
    plt.xlabel('Features', fontsize=14, fontweight='bold')
    plt.ylabel('Normalized Importance', fontsize=14, fontweight='bold')
    plt.title('Feature Importance Comparison: LIME vs Random Forest\nTop 8 Features', 
             fontsize=16, fontweight='bold')
    plt.xticks(x, top_features, rotation=45, ha='right')
    plt.legend(fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(viz_dir / 'lime_vs_random_forest.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Correlation Scatter Plot
    plt.figure(figsize=(10, 8))
    
    plt.scatter(comp_df['lime_importance_normalized'], 
               comp_df['rf_importance_normalized'], 
               alpha=0.7, s=100, color='blue', edgecolors='black')
    
    # Add feature labels for top features
    for _, row in comp_df.nlargest(5, 'rf_importance_normalized').iterrows():
        plt.annotate(row['feature'], 
                    (row['lime_importance_normalized'], row['rf_importance_normalized']),
                    xytext=(5, 5), textcoords='offset points', fontsize=10)
    
    plt.xlabel('LIME Importance (Normalized)', fontsize=12, fontweight='bold')
    plt.ylabel('Random Forest Importance (Normalized)', fontsize=12, fontweight='bold')
    plt.title('LIME vs Random Forest Feature Importance Correlation', 
             fontsize=14, fontweight='bold')
    
    # Add diagonal line
    max_val = max(comp_df['lime_importance_normalized'].max(), 
                  comp_df['rf_importance_normalized'].max())
    plt.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, linewidth=2)
    
    # Calculate correlation
    correlation = comp_df['lime_importance_normalized'].corr(comp_df['rf_importance_normalized'])
    plt.text(0.05, 0.95, f'Correlation: {correlation:.3f}', 
             transform=plt.gca().transAxes, fontsize=12, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(viz_dir / 'correlation_scatter.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Top 5 Features Radar Chart
    plt.figure(figsize=(10, 10))
    
    # Get top 5 features
    top_5 = comp_df.nlargest(5, 'rf_importance_normalized')
    
    # Prepare data for radar chart
    categories = top_5['feature'].tolist()
    lime_values = top_5['lime_importance_normalized'].tolist()
    rf_values = top_5['rf_importance_normalized'].tolist()
    
    # Number of variables
    N = len(categories)
    
    # Compute angle for each axis
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the circle
    
    # Add values to complete the circle
    lime_values += lime_values[:1]
    rf_values += rf_values[:1]
    
    # Create subplot
    ax = plt.subplot(111, projection='polar')
    
    # Plot data
    ax.plot(angles, lime_values, 'o-', linewidth=2, label='LIME', color='red')
    ax.fill(angles, lime_values, alpha=0.25, color='red')
    
    ax.plot(angles, rf_values, 'o-', linewidth=2, label='Random Forest', color='green')
    ax.fill(angles, rf_values, alpha=0.25, color='green')
    
    # Add labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1)
    ax.set_title('Feature Importance Radar Chart\nTop 5 Features', 
                fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(viz_dir / 'radar_chart.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Summary Statistics Table
    plt.figure(figsize=(12, 8))
    
    # Create summary data
    summary_data = []
    for i, (_, row) in enumerate(comp_df.nlargest(8, 'rf_importance_normalized').iterrows(), 1):
        summary_data.append([
            i,
            row['feature'],
            f"{row['lime_importance_normalized']:.3f}",
            f"{row['rf_importance_normalized']:.3f}"
        ])
    
    # Create table
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(cellText=summary_data,
                    colLabels=['Rank', 'Feature', 'LIME Importance', 'RF Importance'],
                    cellLoc='center',
                    loc='center')
    
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 2)
    
    # Style the table
    for i in range(len(summary_data) + 1):
        for j in range(4):
            cell = table[(i, j)]
            if i == 0:  # Header
                cell.set_facecolor('#4CAF50')
                cell.set_text_props(weight='bold', color='white')
            else:
                if j == 0:  # Rank column
                    cell.set_facecolor('#E8F5E8')
                    cell.set_text_props(weight='bold')
                else:
                    cell.set_facecolor('#F5F5F5')
    
    plt.title('Feature Importance Summary Table\nTop 8 Features by Random Forest Ranking', 
             fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(viz_dir / 'summary_table.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Print results
    print(f"\n✅ Generated 6 visualization graphs!")
    print(f"📁 Saved to: {viz_dir}")
    
    # List files
    for file_path in sorted(viz_dir.glob('*.png')):
        size = file_path.stat().st_size / 1024
        print(f"   🖼️  {file_path.name}: {size:.1f} KB")
    
    print(f"\n🎯 Top 5 Features Summary:")
    for i, (_, row) in enumerate(comp_df.nlargest(5, 'rf_importance_normalized').iterrows(), 1):
        print(f"   {i}. {row['feature']:20s}: LIME={row['lime_importance_normalized']:.3f}, RF={row['rf_importance_normalized']:.3f}")

if __name__ == "__main__":
    main()