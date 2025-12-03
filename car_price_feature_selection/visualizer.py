"""
Visualization module for car price feature selection.

This module creates comprehensive visualizations for feature importance
and model performance analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from typing import List, Dict, Optional, Any, Tuple
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from .config import setup_logging


class Visualizer:
    """Creates comprehensive visualizations for feature importance and model performance."""
    
    def __init__(self, log_level: str = 'INFO', style: str = 'whitegrid'):
        """Initialize Visualizer with logging and style configuration."""
        self.logger = setup_logging(log_level)
        
        # Set plotting style
        plt.style.use('default')
        sns.set_style(style)
        sns.set_palette("husl")
        
        # Configure matplotlib
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10
        plt.rcParams['legend.fontsize'] = 10
        
        self.figures = {}  # Store generated figures
        
    def plot_feature_importance_comparison(self, importance_scores: Dict[str, Dict], 
                                         top_k: int = 10,
                                         figsize: Tuple[int, int] = (14, 10)) -> plt.Figure:
        """
        Create horizontal bar charts for feature importance comparison.
        
        Args:
            importance_scores: Dict of method_name -> {'feature_names': [...], 'scores': [...]}
            top_k: Number of top features to display
            figsize: Figure size
            
        Returns:
            plt.Figure: Generated figure
        """
        self.logger.info(f"Creating feature importance comparison plot for top {top_k} features")
        
        # Prepare data
        methods = list(importance_scores.keys())
        n_methods = len(methods)
        
        if n_methods == 0:
            self.logger.warning("No importance scores provided")
            return plt.figure()
        
        # Create subplots
        fig, axes = plt.subplots(n_methods, 1, figsize=figsize, sharex=False)
        if n_methods == 1:
            axes = [axes]
        
        colors = sns.color_palette("husl", n_methods)
        
        for i, (method_name, data) in enumerate(importance_scores.items()):
            feature_names = data.get('feature_names', [])
            scores = data.get('scores', [])
            
            if not feature_names or not scores:
                continue
            
            # Take top k features
            top_indices = np.argsort(scores)[::-1][:top_k]
            top_features = [feature_names[idx] for idx in top_indices]
            top_scores = [scores[idx] for idx in top_indices]
            
            # Create horizontal bar plot
            y_pos = np.arange(len(top_features))
            bars = axes[i].barh(y_pos, top_scores, color=colors[i], alpha=0.7)
            
            # Customize subplot
            axes[i].set_yticks(y_pos)
            axes[i].set_yticklabels(top_features)
            axes[i].set_xlabel('Importance Score')
            axes[i].set_title(f'{method_name.replace("_", " ").title()} - Top {len(top_features)} Features')
            axes[i].grid(axis='x', alpha=0.3)
            
            # Add value labels on bars
            for j, (bar, score) in enumerate(zip(bars, top_scores)):
                axes[i].text(bar.get_width() + max(top_scores) * 0.01, bar.get_y() + bar.get_height()/2,
                           f'{score:.3f}', ha='left', va='center', fontsize=9)
            
            # Invert y-axis to show highest importance at top
            axes[i].invert_yaxis()
        
        plt.tight_layout()
        
        # Store figure
        self.figures['feature_importance_comparison'] = fig
        
        self.logger.info("Feature importance comparison plot created")
        return fig
    
    def plot_shap_summary(self, shap_values: np.ndarray, X: np.ndarray, 
                         feature_names: List[str],
                         plot_type: str = 'summary',
                         max_display: int = 10,
                         figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
        """
        Create SHAP summary plots, waterfall plots, and beeswarm plots.
        
        Args:
            shap_values: SHAP values array
            X: Feature matrix
            feature_names: List of feature names
            plot_type: Type of plot ('summary', 'waterfall', 'beeswarm')
            max_display: Maximum number of features to display
            figsize: Figure size
            
        Returns:
            plt.Figure: Generated figure
        """
        self.logger.info(f"Creating SHAP {plot_type} plot")
        
        try:
            fig = plt.figure(figsize=figsize)
            
            if plot_type == 'summary':
                shap.summary_plot(shap_values, X, feature_names=feature_names, 
                                max_display=max_display, show=False)
            elif plot_type == 'waterfall':
                # For waterfall plot, use first sample
                if len(shap_values.shape) > 1:
                    shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                                       base_values=np.mean(shap_values),
                                                       data=X[0],
                                                       feature_names=feature_names),
                                      max_display=max_display, show=False)
            elif plot_type == 'beeswarm':
                shap.plots.beeswarm(shap.Explanation(values=shap_values,
                                                   data=X,
                                                   feature_names=feature_names),
                                   max_display=max_display, show=False)
            else:
                raise ValueError(f"Invalid plot_type '{plot_type}'. Must be one of: 'summary', 'waterfall', 'beeswarm'")
            
            plt.tight_layout()
            
            # Store figure
            self.figures[f'shap_{plot_type}'] = fig
            
            self.logger.info(f"SHAP {plot_type} plot created")
            return fig
            
        except Exception as e:
            self.logger.error(f"Failed to create SHAP {plot_type} plot: {str(e)}")
            # Return empty figure on failure
            fig = plt.figure(figsize=figsize)
            plt.text(0.5, 0.5, f'SHAP {plot_type} plot failed to generate', 
                    ha='center', va='center', transform=plt.gca().transAxes)
            return fig
    
    def plot_model_performance_comparison(self, results: pd.DataFrame,
                                        metric: str = 'cv_rmse_mean',
                                        figsize: Tuple[int, int] = (14, 10)) -> plt.Figure:
        """
        Create bar charts and box plots for cross-validation results comparison.
        
        Args:
            results: DataFrame with model performance results
            metric: Metric to plot ('cv_rmse_mean', 'cv_mae_mean', 'cv_r2_mean')
            figsize: Figure size
            
        Returns:
            plt.Figure: Generated figure
        """
        self.logger.info(f"Creating model performance comparison plot for {metric}")
        
        if results.empty:
            self.logger.warning("No results provided for plotting")
            return plt.figure()
        
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
        
        # Prepare data
        std_metric = metric.replace('_mean', '_std')
        
        # Plot 1: Bar chart with error bars
        subset_names = results['subset_name']
        means = results[metric]
        stds = results[std_metric] if std_metric in results.columns else np.zeros(len(means))
        
        # Color by method
        unique_methods = results['method_name'].unique() if 'method_name' in results.columns else ['unknown']
        colors = sns.color_palette("husl", len(unique_methods))
        method_colors = {method: colors[i] for i, method in enumerate(unique_methods)}
        
        bar_colors = [method_colors.get(results.iloc[i].get('method_name', 'unknown'), 'gray') 
                     for i in range(len(results))]
        
        bars = ax1.bar(range(len(subset_names)), means, yerr=stds, 
                      color=bar_colors, alpha=0.7, capsize=5)
        
        ax1.set_xlabel('Feature Subset')
        ax1.set_ylabel(metric.replace('_', ' ').title())
        ax1.set_title(f'Model Performance Comparison - {metric.replace("_", " ").title()}')
        ax1.set_xticks(range(len(subset_names)))
        ax1.set_xticklabels(subset_names, rotation=45, ha='right')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + std + max(means) * 0.01,
                    f'{mean:.3f}', ha='center', va='bottom', fontsize=8)
        
        # Plot 2: Performance by feature count
        if 'feature_count' in results.columns:
            feature_counts = results['feature_count']
            
            # Scatter plot
            for method in unique_methods:
                method_data = results[results.get('method_name', 'unknown') == method]
                if not method_data.empty:
                    ax2.scatter(method_data['feature_count'], method_data[metric], 
                              label=method, alpha=0.7, s=60)
            
            ax2.set_xlabel('Number of Features')
            ax2.set_ylabel(metric.replace('_', ' ').title())
            ax2.set_title(f'Performance vs Feature Count')
            ax2.grid(alpha=0.3)
            ax2.legend()
        else:
            # Alternative plot: method comparison
            if 'method_name' in results.columns:
                method_performance = results.groupby('method_name')[metric].agg(['mean', 'std']).reset_index()
                
                bars2 = ax2.bar(method_performance['method_name'], method_performance['mean'],
                               yerr=method_performance['std'], color=colors[:len(method_performance)],
                               alpha=0.7, capsize=5)
                
                ax2.set_xlabel('Selection Method')
                ax2.set_ylabel(f'Average {metric.replace("_", " ").title()}')
                ax2.set_title('Average Performance by Selection Method')
                ax2.tick_params(axis='x', rotation=45)
                ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        # Store figure
        self.figures['model_performance_comparison'] = fig
        
        self.logger.info("Model performance comparison plot created")
        return fig
    
    def plot_correlation_heatmap(self, correlation_matrix: np.ndarray, 
                               feature_names: List[str],
                               figsize: Tuple[int, int] = (12, 10)) -> plt.Figure:
        """
        Create correlation heatmap for features.
        
        Args:
            correlation_matrix: Correlation matrix
            feature_names: List of feature names
            figsize: Figure size
            
        Returns:
            plt.Figure: Generated figure
        """
        self.logger.info("Creating correlation heatmap")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Create heatmap
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))  # Mask upper triangle
        
        sns.heatmap(correlation_matrix, 
                   mask=mask,
                   xticklabels=feature_names,
                   yticklabels=feature_names,
                   annot=True if len(feature_names) <= 20 else False,
                   cmap='RdBu_r',
                   center=0,
                   square=True,
                   fmt='.2f',
                   cbar_kws={"shrink": .8},
                   ax=ax)
        
        ax.set_title('Feature Correlation Matrix')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Store figure
        self.figures['correlation_heatmap'] = fig
        
        self.logger.info("Correlation heatmap created")
        return fig
    
    def plot_feature_selection_overlap(self, method_results: Dict[str, List[str]],
                                     top_k: int = 10,
                                     figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
        """
        Create visualization showing overlap between different selection methods.
        
        Args:
            method_results: Dict of method_name -> list of selected feature names
            top_k: Number of top features to consider
            figsize: Figure size
            
        Returns:
            plt.Figure: Generated figure
        """
        self.logger.info("Creating feature selection overlap visualization")
        
        # Prepare data
        methods = list(method_results.keys())
        
        # Get top k features for each method
        method_top_features = {}
        for method, features in method_results.items():
            method_top_features[method] = set(features[:top_k])
        
        # Create overlap matrix
        n_methods = len(methods)
        overlap_matrix = np.zeros((n_methods, n_methods))
        
        for i, method_i in enumerate(methods):
            for j, method_j in enumerate(methods):
                if i != j:
                    overlap = len(method_top_features[method_i].intersection(method_top_features[method_j]))
                    overlap_pct = overlap / top_k * 100
                    overlap_matrix[i, j] = overlap_pct
                else:
                    overlap_matrix[i, j] = 100  # Perfect overlap with itself
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(overlap_matrix,
                   xticklabels=[m.replace('_', ' ').title() for m in methods],
                   yticklabels=[m.replace('_', ' ').title() for m in methods],
                   annot=True,
                   fmt='.1f',
                   cmap='Blues',
                   cbar_kws={'label': 'Overlap Percentage'},
                   ax=ax)
        
        ax.set_title(f'Feature Selection Method Overlap (Top {top_k} Features)')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Store figure
        self.figures['feature_selection_overlap'] = fig
        
        self.logger.info("Feature selection overlap visualization created")
        return fig
    
    def save_all_plots(self, output_dir: str, 
                      formats: List[str] = ['png'],
                      dpi: int = 300) -> None:
        """
        Save all generated plots to files.
        
        Args:
            output_dir: Directory to save plots
            formats: List of formats to save ('png', 'pdf', 'svg')
            dpi: Resolution for raster formats
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Saving {len(self.figures)} plots to {output_path}")
        
        for plot_name, fig in self.figures.items():
            for fmt in formats:
                filename = output_path / f"{plot_name}.{fmt}"
                try:
                    fig.savefig(filename, format=fmt, dpi=dpi, bbox_inches='tight')
                    self.logger.info(f"Saved {filename}")
                except Exception as e:
                    self.logger.error(f"Failed to save {filename}: {str(e)}")
        
        self.logger.info("Plot saving completed")
    
    def create_summary_dashboard(self, importance_scores: Dict[str, Dict],
                               model_results: pd.DataFrame,
                               correlation_matrix: Optional[np.ndarray] = None,
                               feature_names: Optional[List[str]] = None,
                               figsize: Tuple[int, int] = (20, 16)) -> plt.Figure:
        """
        Create comprehensive summary dashboard with multiple plots.
        
        Args:
            importance_scores: Feature importance scores from different methods
            model_results: Model performance comparison results
            correlation_matrix: Feature correlation matrix (optional)
            feature_names: List of feature names (optional)
            figsize: Figure size
            
        Returns:
            plt.Figure: Generated dashboard figure
        """
        self.logger.info("Creating summary dashboard")
        
        # Create figure with subplots
        fig = plt.figure(figsize=figsize)
        
        # Define subplot layout
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # Plot 1: Feature importance comparison (top subplot, spans both columns)
        ax1 = fig.add_subplot(gs[0, :])
        if importance_scores:
            # Get first method for demonstration
            first_method = list(importance_scores.keys())[0]
            data = importance_scores[first_method]
            
            feature_names_plot = data.get('feature_names', [])[:10]
            scores = data.get('scores', [])[:10]
            
            if feature_names_plot and scores:
                bars = ax1.barh(range(len(feature_names_plot)), scores, alpha=0.7)
                ax1.set_yticks(range(len(feature_names_plot)))
                ax1.set_yticklabels(feature_names_plot)
                ax1.set_xlabel('Importance Score')
                ax1.set_title(f'Top 10 Features - {first_method.replace("_", " ").title()}')
                ax1.invert_yaxis()
                ax1.grid(axis='x', alpha=0.3)
        
        # Plot 2: Model performance comparison
        ax2 = fig.add_subplot(gs[1, 0])
        if not model_results.empty and 'cv_rmse_mean' in model_results.columns:
            subset_names = model_results['subset_name'][:10]  # Limit to 10 for readability
            rmse_values = model_results['cv_rmse_mean'][:10]
            
            bars = ax2.bar(range(len(subset_names)), rmse_values, alpha=0.7)
            ax2.set_xticks(range(len(subset_names)))
            ax2.set_xticklabels(subset_names, rotation=45, ha='right')
            ax2.set_ylabel('RMSE')
            ax2.set_title('Model Performance (RMSE)')
            ax2.grid(axis='y', alpha=0.3)
        
        # Plot 3: R² scores
        ax3 = fig.add_subplot(gs[1, 1])
        if not model_results.empty and 'cv_r2_mean' in model_results.columns:
            r2_values = model_results['cv_r2_mean'][:10]
            
            bars = ax3.bar(range(len(subset_names)), r2_values, alpha=0.7, color='green')
            ax3.set_xticks(range(len(subset_names)))
            ax3.set_xticklabels(subset_names, rotation=45, ha='right')
            ax3.set_ylabel('R² Score')
            ax3.set_title('Model Performance (R²)')
            ax3.grid(axis='y', alpha=0.3)
        
        # Plot 4: Feature count vs performance
        ax4 = fig.add_subplot(gs[2, 0])
        if not model_results.empty and 'feature_count' in model_results.columns:
            ax4.scatter(model_results['feature_count'], model_results.get('cv_r2_mean', []), alpha=0.7)
            ax4.set_xlabel('Number of Features')
            ax4.set_ylabel('R² Score')
            ax4.set_title('Performance vs Feature Count')
            ax4.grid(alpha=0.3)
        
        # Plot 5: Method comparison
        ax5 = fig.add_subplot(gs[2, 1])
        if not model_results.empty and 'method_name' in model_results.columns:
            method_performance = model_results.groupby('method_name')['cv_r2_mean'].mean()
            
            bars = ax5.bar(range(len(method_performance)), method_performance.values, alpha=0.7)
            ax5.set_xticks(range(len(method_performance)))
            ax5.set_xticklabels(method_performance.index, rotation=45, ha='right')
            ax5.set_ylabel('Average R² Score')
            ax5.set_title('Average Performance by Method')
            ax5.grid(axis='y', alpha=0.3)
        
        # Add main title
        fig.suptitle('Car Price Feature Selection - Summary Dashboard', fontsize=16, y=0.98)
        
        # Store figure
        self.figures['summary_dashboard'] = fig
        
        self.logger.info("Summary dashboard created")
        return fig