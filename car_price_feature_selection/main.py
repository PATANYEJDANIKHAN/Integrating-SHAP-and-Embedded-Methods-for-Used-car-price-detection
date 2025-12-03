"""
Main pipeline orchestrator for car price feature selection.

This module provides the main CarPriceFeatureSelector class that orchestrates
the complete feature selection pipeline from data loading to results export.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import logging
from pathlib import Path
import time

from .config import AnalysisConfig, setup_logging
from .data_processor import DataProcessor
from .feature_selector import FeatureSelector
from .model_comparator import ModelComparator
from .visualizer import Visualizer
from .results_exporter import ResultsExporter


class CarPriceFeatureSelector:
    """Main class for end-to-end feature selection pipeline orchestration."""
    
    def __init__(self, config: Optional[AnalysisConfig] = None, log_level: str = 'INFO'):
        """
        Initialize CarPriceFeatureSelector with configuration.
        
        Args:
            config: Analysis configuration (uses default if None)
            log_level: Logging level
        """
        self.config = config or AnalysisConfig()
        self.logger = setup_logging(log_level)
        
        # Initialize components
        self.data_processor = DataProcessor(log_level)
        self.feature_selector = FeatureSelector(log_level)
        self.model_comparator = ModelComparator(log_level)
        self.visualizer = Visualizer(log_level)
        self.results_exporter = ResultsExporter(log_level)
        
        # Store pipeline results
        self.pipeline_results = {
            'data_info': {},
            'feature_importance': {},
            'model_performance': None,
            'method_agreement': {},
            'robust_ranking': {},
            'execution_times': {}
        }
        
        self.logger.info("CarPriceFeatureSelector initialized")
    
    def run_complete_analysis(self, data_path: str, target_column: str,
                            output_dir: str = 'results') -> Dict[str, Any]:
        """
        Run complete feature selection analysis pipeline.
        
        Args:
            data_path: Path to the CSV data file
            target_column: Name of the target column
            output_dir: Directory to save results
            
        Returns:
            Dict[str, Any]: Complete analysis results
        """
        start_time = time.time()
        self.logger.info("Starting complete feature selection analysis")
        self.logger.info(f"  - Data path: {data_path}")
        self.logger.info(f"  - Target column: {target_column}")
        self.logger.info(f"  - Output directory: {output_dir}")
        
        try:
            # Step 1: Load and preprocess data
            self.logger.info("Step 1: Loading and preprocessing data")
            step_start = time.time()
            
            X, y, feature_names = self._load_and_preprocess_data(data_path, target_column)
            
            self.pipeline_results['execution_times']['data_preprocessing'] = time.time() - step_start
            self.logger.info(f"Data preprocessing completed in {self.pipeline_results['execution_times']['data_preprocessing']:.2f}s")
            
            # Step 2: Feature selection analysis
            self.logger.info("Step 2: Running feature selection methods")
            step_start = time.time()
            
            self._run_feature_selection_methods(X, y, feature_names)
            
            self.pipeline_results['execution_times']['feature_selection'] = time.time() - step_start
            self.logger.info(f"Feature selection completed in {self.pipeline_results['execution_times']['feature_selection']:.2f}s")
            
            # Step 3: Model comparison
            self.logger.info("Step 3: Comparing model performance")
            step_start = time.time()
            
            self._run_model_comparison(X, y, feature_names)
            
            self.pipeline_results['execution_times']['model_comparison'] = time.time() - step_start
            self.logger.info(f"Model comparison completed in {self.pipeline_results['execution_times']['model_comparison']:.2f}s")
            
            # Step 4: Method agreement analysis
            self.logger.info("Step 4: Analyzing method agreement")
            step_start = time.time()
            
            self._analyze_method_agreement()
            
            self.pipeline_results['execution_times']['method_agreement'] = time.time() - step_start
            self.logger.info(f"Method agreement analysis completed in {self.pipeline_results['execution_times']['method_agreement']:.2f}s")
            
            # Step 5: Generate visualizations
            self.logger.info("Step 5: Generating visualizations")
            step_start = time.time()
            
            self._generate_visualizations(X, feature_names, output_dir)
            
            self.pipeline_results['execution_times']['visualization'] = time.time() - step_start
            self.logger.info(f"Visualization completed in {self.pipeline_results['execution_times']['visualization']:.2f}s")
            
            # Step 6: Export results
            self.logger.info("Step 6: Exporting results")
            step_start = time.time()
            
            self._export_results(feature_names, output_dir)
            
            self.pipeline_results['execution_times']['export'] = time.time() - step_start
            self.logger.info(f"Results export completed in {self.pipeline_results['execution_times']['export']:.2f}s")
            
            # Calculate total execution time
            total_time = time.time() - start_time
            self.pipeline_results['execution_times']['total'] = total_time
            
            self.logger.info(f"Complete analysis finished in {total_time:.2f}s")
            self.logger.info(f"Results saved to: {output_dir}")
            
            return self.pipeline_results
            
        except Exception as e:
            self.logger.error(f"Analysis pipeline failed: {str(e)}")
            raise
    
    def _load_and_preprocess_data(self, data_path: str, target_column: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Load and preprocess the data."""
        # Load data
        df = self.data_processor.load_data(data_path)
        
        # Store basic data info
        self.pipeline_results['data_info'] = {
            'original_shape': df.shape,
            'target_column': target_column,
            'column_info': self.data_processor.get_column_info(df)
        }
        
        # Apply complete preprocessing pipeline
        features, target = self.data_processor.apply_feature_transformations(
            df,
            target_column=target_column,
            missing_strategy=self.config.missing_value_strategy,
            encoding_method=self.config.categorical_encoding,
            scaling_method=self.config.scaling_method
        )
        
        # Update data info with processed data
        self.pipeline_results['data_info']['processed_shape'] = features.shape
        self.pipeline_results['data_info']['feature_names'] = features.columns.tolist()
        
        # Convert to numpy arrays
        X = features.values
        y = target.values
        feature_names = features.columns.tolist()
        
        # Set feature names in components
        self.feature_selector.set_feature_names(feature_names)
        self.model_comparator.set_feature_names(feature_names)
        
        return X, y, feature_names
    
    def _run_feature_selection_methods(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> None:
        """Run all feature selection methods."""
        methods_to_run = [
            ('correlation', lambda: self.feature_selector.correlation_selection(
                X, y, threshold=self.config.correlation_threshold)),
            ('mutual_information', lambda: self.feature_selector.mutual_info_selection(
                X, y, k=self.config.mutual_info_k)),
            ('lasso', lambda: self.feature_selector.lasso_selection(
                X, y, alpha=self.config.lasso_alpha)),
            ('random_forest', lambda: self.feature_selector.tree_importance_selection(
                X, y, 'random_forest', k=self.config.tree_importance_k)),
            ('xgboost', lambda: self.feature_selector.tree_importance_selection(
                X, y, 'xgboost', k=self.config.tree_importance_k)),
            ('shap', lambda: self.feature_selector.shap_selection(
                X, y, k=self.config.shap_k))
        ]
        
        for method_name, method_func in methods_to_run:
            try:
                self.logger.info(f"  - Running {method_name} selection")
                result = method_func()
                
                if result.importance_scores:
                    self.pipeline_results['feature_importance'][method_name] = {
                        'feature_names': result.feature_names,
                        'scores': result.importance_scores,
                        'feature_indices': result.feature_indices,
                        'execution_time': result.execution_time
                    }
                    self.logger.info(f"    ✓ {method_name} completed successfully")
                else:
                    self.logger.warning(f"    ⚠ {method_name} returned no results")
                    
            except Exception as e:
                self.logger.error(f"    ✗ {method_name} failed: {str(e)}")
        
        # Run aggregation
        try:
            self.logger.info("  - Running feature selection aggregation")
            aggregated_result = self.feature_selector.aggregate_selections(
                method='rank_aggregation', k=20
            )
            
            if aggregated_result.importance_scores:
                self.pipeline_results['feature_importance']['aggregated'] = {
                    'feature_names': aggregated_result.feature_names,
                    'scores': aggregated_result.importance_scores,
                    'feature_indices': aggregated_result.feature_indices,
                    'execution_time': aggregated_result.execution_time,
                    'methods_used': getattr(aggregated_result, 'methods_used', [])
                }
                self.logger.info("    ✓ Aggregation completed successfully")
            
        except Exception as e:
            self.logger.error(f"    ✗ Aggregation failed: {str(e)}")
    
    def _run_model_comparison(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> None:
        """Run model performance comparison."""
        try:
            # Create feature subsets from selection results
            feature_rankings = {}
            for method_name, results in self.pipeline_results['feature_importance'].items():
                if 'feature_indices' in results:
                    feature_rankings[method_name] = results['feature_indices']
            
            if not feature_rankings:
                self.logger.warning("No feature rankings available for model comparison")
                return
            
            # Create subsets
            subsets = self.model_comparator.create_feature_subsets(
                feature_rankings, 
                sizes=self.config.feature_subset_sizes
            )
            
            # Compare model performance
            model_results = self.model_comparator.compare_all_subsets(
                X, y, subsets,
                model_type='keras',
                cv_folds=self.config.cv_folds,
                architecture={
                    'hidden_layers': self.config.hidden_layers,
                    'dropout_rate': self.config.dropout_rate,
                    'learning_rate': self.config.learning_rate
                }
            )
            
            self.pipeline_results['model_performance'] = model_results
            
        except Exception as e:
            self.logger.error(f"Model comparison failed: {str(e)}")
    
    def _analyze_method_agreement(self) -> None:
        """Analyze agreement between feature selection methods."""
        try:
            # Method agreement analysis
            agreement_analysis = self.feature_selector.analyze_method_agreement(k=20)
            self.pipeline_results['method_agreement'] = agreement_analysis
            
            # Robust feature ranking
            robust_ranking = self.feature_selector.get_robust_feature_ranking(
                k=10, min_methods=2
            )
            self.pipeline_results['robust_ranking'] = robust_ranking
            
        except Exception as e:
            self.logger.error(f"Method agreement analysis failed: {str(e)}")
    
    def _generate_visualizations(self, X: np.ndarray, feature_names: List[str], output_dir: str) -> None:
        """Generate all visualizations."""
        try:
            viz_dir = Path(output_dir) / 'visualizations'
            viz_dir.mkdir(parents=True, exist_ok=True)
            
            # Feature importance comparison
            if self.pipeline_results['feature_importance']:
                importance_data = {}
                for method, results in self.pipeline_results['feature_importance'].items():
                    if 'feature_names' in results and 'scores' in results:
                        importance_data[method] = {
                            'feature_names': results['feature_names'],
                            'scores': results['scores']
                        }
                
                if importance_data:
                    self.visualizer.plot_feature_importance_comparison(importance_data, top_k=10)
            
            # Model performance visualization
            if self.pipeline_results['model_performance'] is not None:
                self.visualizer.plot_model_performance_comparison(
                    self.pipeline_results['model_performance']
                )
            
            # Method overlap visualization
            if self.pipeline_results['feature_importance']:
                method_features = {}
                for method, results in self.pipeline_results['feature_importance'].items():
                    if 'feature_names' in results:
                        method_features[method] = results['feature_names']
                
                if len(method_features) > 1:
                    self.visualizer.plot_feature_selection_overlap(method_features, top_k=10)
            
            # SHAP visualization (if SHAP results available)
            if 'shap' in self.pipeline_results['feature_importance']:
                shap_result = self.feature_selector.selection_results.get('shap')
                if shap_result and hasattr(shap_result, 'shap_values'):
                    try:
                        shap_values = np.array(shap_result.shap_values)
                        self.visualizer.plot_shap_summary(
                            shap_values, X, feature_names, plot_type='summary'
                        )
                    except Exception as e:
                        self.logger.warning(f"SHAP visualization failed: {str(e)}")
            
            # Create summary dashboard
            self.visualizer.create_summary_dashboard(
                self.pipeline_results['feature_importance'],
                self.pipeline_results['model_performance'] or pd.DataFrame()
            )
            
            # Save all plots
            self.visualizer.save_all_plots(
                str(viz_dir),
                formats=['png', 'pdf'] if self.config.save_plots else ['png'],
                dpi=self.config.plot_dpi
            )
            
        except Exception as e:
            self.logger.error(f"Visualization generation failed: {str(e)}")
    
    def _export_results(self, feature_names: List[str], output_dir: str) -> None:
        """Export all results."""
        try:
            export_dir = Path(output_dir) / 'exports'
            export_dir.mkdir(parents=True, exist_ok=True)
            
            # Export top features
            if self.pipeline_results['feature_importance']:
                feature_scores = {}
                for method, results in self.pipeline_results['feature_importance'].items():
                    if 'scores' in results:
                        feature_scores[method] = results['scores']
                
                if feature_scores:
                    self.results_exporter.export_top_features(
                        feature_names, feature_scores,
                        str(export_dir / 'top_features.csv'),
                        top_k=10
                    )
            
            # Export model results
            if self.pipeline_results['model_performance'] is not None:
                self.results_exporter.export_model_results(
                    self.pipeline_results['model_performance'],
                    str(export_dir / 'model_performance.csv')
                )
            
            # Export comprehensive results
            self.results_exporter.export_comprehensive_results(
                self.pipeline_results,
                str(export_dir),
                formats=['json', 'excel']
            )
            
            # Generate summary report
            self.results_exporter.generate_summary_report(
                self.pipeline_results,
                str(export_dir / 'summary_report.md'),
                format='markdown'
            )
            
            self.results_exporter.generate_summary_report(
                self.pipeline_results,
                str(export_dir / 'summary_report.html'),
                format='html'
            )
            
        except Exception as e:
            self.logger.error(f"Results export failed: {str(e)}")
    
    def get_top_features(self, method: str = 'aggregated', k: int = 10) -> List[str]:
        """
        Get top k features from specified method.
        
        Args:
            method: Feature selection method name
            k: Number of top features to return
            
        Returns:
            List[str]: Top k feature names
        """
        if method not in self.pipeline_results['feature_importance']:
            available_methods = list(self.pipeline_results['feature_importance'].keys())
            raise ValueError(f"Method '{method}' not found. Available methods: {available_methods}")
        
        results = self.pipeline_results['feature_importance'][method]
        feature_names = results.get('feature_names', [])
        
        return feature_names[:k]
    
    def get_best_model_subset(self, metric: str = 'cv_r2_mean') -> Optional[Dict[str, Any]]:
        """
        Get the best performing feature subset based on specified metric.
        
        Args:
            metric: Metric to optimize ('cv_r2_mean', 'cv_rmse_mean', 'cv_mae_mean')
            
        Returns:
            Dict[str, Any]: Best subset information
        """
        if self.pipeline_results['model_performance'] is None:
            return None
        
        model_results = self.pipeline_results['model_performance']
        
        if metric not in model_results.columns:
            available_metrics = [col for col in model_results.columns if col.startswith('cv_')]
            raise ValueError(f"Metric '{metric}' not found. Available metrics: {available_metrics}")
        
        if metric in ['cv_rmse_mean', 'cv_mae_mean', 'cv_mape_mean']:
            # Lower is better
            best_idx = model_results[metric].idxmin()
        else:
            # Higher is better (e.g., R²)
            best_idx = model_results[metric].idxmax()
        
        best_result = model_results.loc[best_idx].to_dict()
        return best_result
    
    def get_consensus_features(self, min_methods: int = 2) -> List[str]:
        """
        Get features that are consistently selected across multiple methods.
        
        Args:
            min_methods: Minimum number of methods that must select a feature
            
        Returns:
            List[str]: Consensus feature names
        """
        if 'robust_ranking' not in self.pipeline_results:
            return []
        
        robust_ranking = self.pipeline_results['robust_ranking']
        
        if 'robust_features' not in robust_ranking:
            return []
        
        consensus_features = []
        for feature_info in robust_ranking['robust_features']:
            if feature_info.get('votes', 0) >= min_methods:
                consensus_features.append(feature_info['feature'])
        
        return consensus_features
    
    def print_summary(self) -> None:
        """Print a summary of the analysis results."""
        print("=" * 60)
        print("CAR PRICE FEATURE SELECTION - ANALYSIS SUMMARY")
        print("=" * 60)
        
        # Data info
        if 'data_info' in self.pipeline_results:
            data_info = self.pipeline_results['data_info']
            print(f"\nDATA INFORMATION:")
            print(f"  Original shape: {data_info.get('original_shape', 'N/A')}")
            print(f"  Processed shape: {data_info.get('processed_shape', 'N/A')}")
            print(f"  Target column: {data_info.get('target_column', 'N/A')}")
        
        # Feature selection results
        if self.pipeline_results['feature_importance']:
            print(f"\nFEATURE SELECTION METHODS:")
            for method, results in self.pipeline_results['feature_importance'].items():
                execution_time = results.get('execution_time', 0)
                print(f"  ✓ {method.replace('_', ' ').title()}: {execution_time:.2f}s")
        
        # Top features
        try:
            top_features = self.get_top_features('aggregated', 5)
            print(f"\nTOP 5 FEATURES (Aggregated):")
            for i, feature in enumerate(top_features, 1):
                print(f"  {i}. {feature}")
        except:
            pass
        
        # Best model
        try:
            best_model = self.get_best_model_subset()
            if best_model:
                print(f"\nBEST MODEL PERFORMANCE:")
                print(f"  Subset: {best_model.get('subset_name', 'N/A')}")
                print(f"  R² Score: {best_model.get('cv_r2_mean', 0):.4f}")
                print(f"  RMSE: {best_model.get('cv_rmse_mean', 0):.4f}")
                print(f"  Features: {best_model.get('feature_count', 0)}")
        except:
            pass
        
        # Consensus features
        try:
            consensus = self.get_consensus_features(2)
            if consensus:
                print(f"\nCONSENSUS FEATURES (2+ methods):")
                for i, feature in enumerate(consensus[:5], 1):
                    print(f"  {i}. {feature}")
        except:
            pass
        
        # Execution times
        if 'execution_times' in self.pipeline_results:
            times = self.pipeline_results['execution_times']
            total_time = times.get('total', 0)
            print(f"\nEXECUTION TIME: {total_time:.2f}s")
        
        print("=" * 60)