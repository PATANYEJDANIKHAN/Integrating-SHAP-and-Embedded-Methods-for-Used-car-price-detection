"""
Feature selection module for car price prediction.

This module implements multiple feature selection techniques including
correlation analysis, mutual information, LASSO, tree-based importance,
and SHAP-based selection.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import logging
import time
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression, SelectKBest, f_regression
from sklearn.linear_model import LassoCV, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
import xgboost as xgb
import shap
from .config import setup_logging, FeatureImportanceResult, RANDOM_STATE


class FeatureSelector:
    """Implements multiple feature selection techniques and aggregates results."""
    
    def __init__(self, log_level: str = 'INFO'):
        """Initialize FeatureSelector with logging configuration."""
        self.logger = setup_logging(log_level)
        self.feature_names = None
        self.selection_results = {}  # Store results from different methods
        
    def set_feature_names(self, feature_names: List[str]) -> None:
        """Set feature names for the selector."""
        self.feature_names = feature_names
        self.logger.info(f"Set feature names: {len(feature_names)} features")
    
    def correlation_selection(self, X: np.ndarray, y: np.ndarray, 
                            threshold: float = 0.1,
                            method: str = 'pearson') -> FeatureImportanceResult:
        """
        Select features based on correlation with target variable.
        
        Args:
            X: Feature matrix
            y: Target variable
            threshold: Minimum correlation threshold for selection
            method: Correlation method ('pearson', 'spearman')
            
        Returns:
            FeatureImportanceResult: Correlation-based feature selection results
            
        Raises:
            ValueError: If correlation method is invalid
        """
        start_time = time.time()
        
        valid_methods = ['pearson', 'spearman']
        if method not in valid_methods:
            raise ValueError(f"Invalid correlation method '{method}'. Must be one of {valid_methods}")
        
        self.logger.info(f"Starting correlation analysis using {method} correlation")
        
        # Calculate correlations
        correlations = []
        p_values = []
        
        for i in range(X.shape[1]):
            if method == 'pearson':
                corr, p_val = pearsonr(X[:, i], y)
            else:  # spearman
                corr, p_val = spearmanr(X[:, i], y)
            
            correlations.append(abs(corr))  # Use absolute correlation
            p_values.append(p_val)
        
        correlations = np.array(correlations)
        p_values = np.array(p_values)
        
        # Handle NaN correlations (constant features)
        nan_mask = np.isnan(correlations)
        correlations[nan_mask] = 0.0
        p_values[nan_mask] = 1.0
        
        # Select features above threshold
        selected_indices = np.where(correlations >= threshold)[0].tolist()
        
        # Sort by correlation strength
        sorted_indices = np.argsort(correlations)[::-1]  # Descending order
        
        execution_time = time.time() - start_time
        
        # Create result object
        result = FeatureImportanceResult(
            method_name=f'correlation_{method}',
            feature_indices=sorted_indices.tolist(),
            importance_scores=correlations[sorted_indices].tolist(),
            feature_names=[self.feature_names[i] if self.feature_names else f'feature_{i}' 
                          for i in sorted_indices],
            execution_time=execution_time
        )
        
        # Store results
        self.selection_results[f'correlation_{method}'] = result
        
        self.logger.info(f"Correlation analysis completed:")
        self.logger.info(f"  - Method: {method}")
        self.logger.info(f"  - Features above threshold ({threshold}): {len(selected_indices)}")
        self.logger.info(f"  - Highest correlation: {correlations.max():.3f}")
        self.logger.info(f"  - Execution time: {execution_time:.2f}s")
        
        return result
    
    def detect_multicollinearity(self, X: np.ndarray, 
                               threshold: float = 0.9) -> Dict[str, List[str]]:
        """
        Detect multicollinearity among features using correlation matrix.
        
        Args:
            X: Feature matrix
            threshold: Correlation threshold for multicollinearity detection
            
        Returns:
            Dict[str, List[str]]: Groups of highly correlated features
        """
        self.logger.info(f"Detecting multicollinearity with threshold {threshold}")
        
        # Calculate correlation matrix
        corr_matrix = np.corrcoef(X.T)
        
        # Handle NaN values
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
        
        # Find highly correlated pairs
        high_corr_pairs = []
        n_features = corr_matrix.shape[0]
        
        for i in range(n_features):
            for j in range(i + 1, n_features):
                if abs(corr_matrix[i, j]) >= threshold:
                    feature_i = self.feature_names[i] if self.feature_names else f'feature_{i}'
                    feature_j = self.feature_names[j] if self.feature_names else f'feature_{j}'
                    high_corr_pairs.append((feature_i, feature_j, corr_matrix[i, j]))
        
        # Group correlated features
        corr_groups = {}
        group_id = 0
        
        for feat_i, feat_j, corr_val in high_corr_pairs:
            # Find if either feature is already in a group
            existing_group = None
            for group_name, features in corr_groups.items():
                if feat_i in features or feat_j in features:
                    existing_group = group_name
                    break
            
            if existing_group:
                # Add to existing group
                corr_groups[existing_group].update([feat_i, feat_j])
            else:
                # Create new group
                group_name = f'corr_group_{group_id}'
                corr_groups[group_name] = {feat_i, feat_j}
                group_id += 1
        
        # Convert sets to lists
        corr_groups = {k: list(v) for k, v in corr_groups.items()}
        
        self.logger.info(f"Multicollinearity detection completed:")
        self.logger.info(f"  - Highly correlated pairs found: {len(high_corr_pairs)}")
        self.logger.info(f"  - Correlation groups: {len(corr_groups)}")
        
        return corr_groups
    
    def remove_correlated_features(self, X: np.ndarray, y: np.ndarray,
                                 threshold: float = 0.9,
                                 selection_method: str = 'target_corr') -> Tuple[np.ndarray, List[int]]:
        """
        Remove highly correlated features, keeping the most informative ones.
        
        Args:
            X: Feature matrix
            y: Target variable
            threshold: Correlation threshold for removal
            selection_method: Method to choose which feature to keep ('target_corr', 'variance')
            
        Returns:
            Tuple[np.ndarray, List[int]]: Filtered feature matrix and kept feature indices
        """
        self.logger.info(f"Removing correlated features with threshold {threshold}")
        
        # Detect multicollinearity groups
        corr_groups = self.detect_multicollinearity(X, threshold)
        
        features_to_remove = set()
        
        for group_name, features in corr_groups.items():
            if len(features) < 2:
                continue
            
            # Get feature indices
            feature_indices = []
            for feat_name in features:
                if self.feature_names:
                    try:
                        idx = self.feature_names.index(feat_name)
                        feature_indices.append(idx)
                    except ValueError:
                        continue
                else:
                    # Extract index from feature name like 'feature_0'
                    try:
                        idx = int(feat_name.split('_')[1])
                        feature_indices.append(idx)
                    except (IndexError, ValueError):
                        continue
            
            if len(feature_indices) < 2:
                continue
            
            # Choose which feature to keep based on selection method
            if selection_method == 'target_corr':
                # Keep feature with highest correlation to target
                target_corrs = []
                for idx in feature_indices:
                    corr, _ = pearsonr(X[:, idx], y)
                    target_corrs.append(abs(corr) if not np.isnan(corr) else 0.0)
                
                best_idx = feature_indices[np.argmax(target_corrs)]
                
            elif selection_method == 'variance':
                # Keep feature with highest variance
                variances = [np.var(X[:, idx]) for idx in feature_indices]
                best_idx = feature_indices[np.argmax(variances)]
            
            else:
                # Default: keep first feature
                best_idx = feature_indices[0]
            
            # Mark others for removal
            for idx in feature_indices:
                if idx != best_idx:
                    features_to_remove.add(idx)
        
        # Create filtered feature matrix
        kept_indices = [i for i in range(X.shape[1]) if i not in features_to_remove]
        X_filtered = X[:, kept_indices]
        
        self.logger.info(f"Feature correlation filtering completed:")
        self.logger.info(f"  - Features removed: {len(features_to_remove)}")
        self.logger.info(f"  - Features kept: {len(kept_indices)}")
        
        return X_filtered, kept_indices
    
    def get_correlation_matrix(self, X: np.ndarray, 
                             method: str = 'pearson') -> np.ndarray:
        """
        Calculate correlation matrix for features.
        
        Args:
            X: Feature matrix
            method: Correlation method ('pearson', 'spearman')
            
        Returns:
            np.ndarray: Correlation matrix
        """
        if method == 'pearson':
            corr_matrix = np.corrcoef(X.T)
        elif method == 'spearman':
            from scipy.stats import spearmanr
            corr_matrix, _ = spearmanr(X, axis=0)
        else:
            raise ValueError(f"Invalid correlation method: {method}")
        
        # Handle NaN values
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
        
        return corr_matrix
    
    def analyze_feature_correlations(self, X: np.ndarray, y: np.ndarray) -> Dict[str, any]:
        """
        Comprehensive analysis of feature correlations.
        
        Args:
            X: Feature matrix
            y: Target variable
            
        Returns:
            Dict[str, any]: Comprehensive correlation analysis results
        """
        self.logger.info("Starting comprehensive correlation analysis")
        
        analysis = {}
        
        # Target correlations
        pearson_result = self.correlation_selection(X, y, threshold=0.0, method='pearson')
        spearman_result = self.correlation_selection(X, y, threshold=0.0, method='spearman')
        
        analysis['target_correlations'] = {
            'pearson': {
                'correlations': pearson_result.importance_scores,
                'feature_names': pearson_result.feature_names
            },
            'spearman': {
                'correlations': spearman_result.importance_scores,
                'feature_names': spearman_result.feature_names
            }
        }
        
        # Feature correlation matrix
        analysis['feature_correlation_matrix'] = {
            'pearson': self.get_correlation_matrix(X, 'pearson'),
            'spearman': self.get_correlation_matrix(X, 'spearman')
        }
        
        # Multicollinearity analysis
        analysis['multicollinearity'] = {
            'high_corr_groups_0.9': self.detect_multicollinearity(X, 0.9),
            'high_corr_groups_0.8': self.detect_multicollinearity(X, 0.8),
            'high_corr_groups_0.7': self.detect_multicollinearity(X, 0.7)
        }
        
        # Summary statistics
        pearson_corrs = np.array(pearson_result.importance_scores)
        analysis['summary'] = {
            'max_target_correlation': pearson_corrs.max(),
            'mean_target_correlation': pearson_corrs.mean(),
            'features_above_0.1': (pearson_corrs >= 0.1).sum(),
            'features_above_0.3': (pearson_corrs >= 0.3).sum(),
            'features_above_0.5': (pearson_corrs >= 0.5).sum(),
        }
        
        self.logger.info("Comprehensive correlation analysis completed")
        
        return analysis
    
    def mutual_info_selection(self, X: np.ndarray, y: np.ndarray, 
                            k: int = 20,
                            discrete_features: Union[bool, List[bool], str] = 'auto',
                            random_state: int = RANDOM_STATE) -> FeatureImportanceResult:
        """
        Select features based on mutual information with target variable.
        
        Args:
            X: Feature matrix
            y: Target variable
            k: Number of top features to select (if 0, return all features ranked)
            discrete_features: Indicates which features are discrete
            random_state: Random state for reproducibility
            
        Returns:
            FeatureImportanceResult: Mutual information-based feature selection results
        """
        start_time = time.time()
        
        self.logger.info(f"Starting mutual information analysis")
        self.logger.info(f"  - Requesting top {k} features" if k > 0 else "  - Ranking all features")
        
        try:
            # Calculate mutual information scores
            mi_scores = mutual_info_regression(
                X, y, 
                discrete_features=discrete_features,
                random_state=random_state,
                n_neighbors=min(3, len(y) // 10)  # Adaptive number of neighbors
            )
            
            # Handle any NaN or infinite values
            mi_scores = np.nan_to_num(mi_scores, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Sort features by mutual information score
            sorted_indices = np.argsort(mi_scores)[::-1]  # Descending order
            
            # Select top k features if specified
            if k > 0 and k < len(sorted_indices):
                selected_indices = sorted_indices[:k]
            else:
                selected_indices = sorted_indices
            
            execution_time = time.time() - start_time
            
            # Create result object
            result = FeatureImportanceResult(
                method_name='mutual_information',
                feature_indices=sorted_indices.tolist(),
                importance_scores=mi_scores[sorted_indices].tolist(),
                feature_names=[self.feature_names[i] if self.feature_names else f'feature_{i}' 
                              for i in sorted_indices],
                execution_time=execution_time
            )
            
            # Store results
            self.selection_results['mutual_information'] = result
            
            self.logger.info(f"Mutual information analysis completed:")
            self.logger.info(f"  - Top {len(selected_indices)} features selected")
            self.logger.info(f"  - Highest MI score: {mi_scores.max():.4f}")
            self.logger.info(f"  - Mean MI score: {mi_scores.mean():.4f}")
            self.logger.info(f"  - Execution time: {execution_time:.2f}s")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Mutual information analysis failed: {str(e)}")
            # Return empty result on failure
            execution_time = time.time() - start_time
            return FeatureImportanceResult(
                method_name='mutual_information',
                feature_indices=[],
                importance_scores=[],
                feature_names=[],
                execution_time=execution_time
            )
    
    def detect_discrete_features(self, X: np.ndarray, 
                                threshold_unique_ratio: float = 0.05,
                                max_unique_values: int = 20) -> List[bool]:
        """
        Automatically detect which features are discrete/categorical.
        
        Args:
            X: Feature matrix
            threshold_unique_ratio: Maximum ratio of unique values to total values for discrete
            max_unique_values: Maximum number of unique values for discrete features
            
        Returns:
            List[bool]: Boolean mask indicating which features are discrete
        """
        discrete_mask = []
        
        for i in range(X.shape[1]):
            feature = X[:, i]
            unique_values = np.unique(feature[~np.isnan(feature)])
            unique_count = len(unique_values)
            unique_ratio = unique_count / len(feature)
            
            # Check if feature appears to be discrete
            is_discrete = (
                unique_count <= max_unique_values and 
                unique_ratio <= threshold_unique_ratio
            ) or (
                # Also check if all values are integers
                np.all(np.equal(np.mod(unique_values, 1), 0)) and 
                unique_count <= max_unique_values * 2
            )
            
            discrete_mask.append(is_discrete)
        
        discrete_count = sum(discrete_mask)
        self.logger.info(f"Detected {discrete_count} discrete features out of {X.shape[1]} total")
        
        return discrete_mask
    
    def mutual_info_with_discrete_detection(self, X: np.ndarray, y: np.ndarray,
                                          k: int = 20) -> FeatureImportanceResult:
        """
        Perform mutual information selection with automatic discrete feature detection.
        
        Args:
            X: Feature matrix
            y: Target variable
            k: Number of top features to select
            
        Returns:
            FeatureImportanceResult: Mutual information results with discrete detection
        """
        # Automatically detect discrete features
        discrete_features = self.detect_discrete_features(X)
        
        # Perform mutual information selection
        return self.mutual_info_selection(X, y, k=k, discrete_features=discrete_features)
    
    def compare_mi_correlation(self, X: np.ndarray, y: np.ndarray,
                             k: int = 20) -> Dict[str, any]:
        """
        Compare mutual information and correlation-based feature selection.
        
        Args:
            X: Feature matrix
            y: Target variable
            k: Number of top features to analyze
            
        Returns:
            Dict[str, any]: Comparison results between MI and correlation methods
        """
        self.logger.info("Comparing mutual information and correlation methods")
        
        # Get mutual information results
        mi_result = self.mutual_info_selection(X, y, k=k)
        
        # Get correlation results
        corr_result = self.correlation_selection(X, y, threshold=0.0, method='pearson')
        
        # Get top k features from each method
        mi_top_k = set(mi_result.feature_indices[:k])
        corr_top_k = set(corr_result.feature_indices[:k])
        
        # Calculate overlap
        overlap = mi_top_k.intersection(corr_top_k)
        mi_only = mi_top_k - corr_top_k
        corr_only = corr_top_k - mi_top_k
        
        # Create comparison results
        comparison = {
            'mutual_information': {
                'top_features': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                               for i in list(mi_top_k)],
                'scores': [mi_result.importance_scores[mi_result.feature_indices.index(i)] 
                          for i in list(mi_top_k)]
            },
            'correlation': {
                'top_features': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                               for i in list(corr_top_k)],
                'scores': [corr_result.importance_scores[corr_result.feature_indices.index(i)] 
                          for i in list(corr_top_k)]
            },
            'overlap': {
                'common_features': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                                  for i in list(overlap)],
                'overlap_count': len(overlap),
                'overlap_percentage': len(overlap) / k * 100
            },
            'differences': {
                'mi_only': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                           for i in list(mi_only)],
                'correlation_only': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                                   for i in list(corr_only)]
            }
        }
        
        self.logger.info(f"Method comparison completed:")
        self.logger.info(f"  - Overlap: {len(overlap)}/{k} features ({len(overlap)/k*100:.1f}%)")
        self.logger.info(f"  - MI only: {len(mi_only)} features")
        self.logger.info(f"  - Correlation only: {len(corr_only)} features")
        
        return comparison
    
    def analyze_mutual_information_properties(self, X: np.ndarray, y: np.ndarray) -> Dict[str, any]:
        """
        Analyze properties of mutual information scores for the dataset.
        
        Args:
            X: Feature matrix
            y: Target variable
            
        Returns:
            Dict[str, any]: Analysis of mutual information properties
        """
        self.logger.info("Analyzing mutual information properties")
        
        # Get MI results with automatic discrete detection
        mi_result = self.mutual_info_with_discrete_detection(X, y, k=0)  # Get all features
        
        mi_scores = np.array(mi_result.importance_scores)
        
        # Calculate statistics
        analysis = {
            'statistics': {
                'mean': mi_scores.mean(),
                'median': np.median(mi_scores),
                'std': mi_scores.std(),
                'min': mi_scores.min(),
                'max': mi_scores.max(),
                'range': mi_scores.max() - mi_scores.min()
            },
            'distribution': {
                'zero_scores': (mi_scores == 0).sum(),
                'low_scores_0.01': (mi_scores < 0.01).sum(),
                'medium_scores_0.1': ((mi_scores >= 0.01) & (mi_scores < 0.1)).sum(),
                'high_scores_0.1': (mi_scores >= 0.1).sum()
            },
            'feature_ranking': {
                'top_10_features': mi_result.feature_names[:10],
                'top_10_scores': mi_result.importance_scores[:10],
                'bottom_10_features': mi_result.feature_names[-10:],
                'bottom_10_scores': mi_result.importance_scores[-10:]
            }
        }
        
        # Detect discrete features for analysis
        discrete_features = self.detect_discrete_features(X)
        discrete_indices = [i for i, is_discrete in enumerate(discrete_features) if is_discrete]
        continuous_indices = [i for i, is_discrete in enumerate(discrete_features) if not is_discrete]
        
        if discrete_indices:
            discrete_scores = [mi_scores[i] for i in discrete_indices]
            analysis['discrete_features'] = {
                'count': len(discrete_indices),
                'mean_score': np.mean(discrete_scores),
                'max_score': np.max(discrete_scores)
            }
        
        if continuous_indices:
            continuous_scores = [mi_scores[i] for i in continuous_indices]
            analysis['continuous_features'] = {
                'count': len(continuous_indices),
                'mean_score': np.mean(continuous_scores),
                'max_score': np.max(continuous_scores)
            }
        
        self.logger.info("Mutual information properties analysis completed")
        
        return analysis
    
    def lasso_selection(self, X: np.ndarray, y: np.ndarray, 
                       alpha: Optional[float] = None,
                       cv_folds: int = 5,
                       max_iter: int = 1000,
                       random_state: int = RANDOM_STATE) -> FeatureImportanceResult:
        """
        Select features using LASSO (L1 regularization) regression.
        
        Args:
            X: Feature matrix
            y: Target variable
            alpha: Regularization strength (if None, uses cross-validation)
            cv_folds: Number of cross-validation folds for alpha selection
            max_iter: Maximum number of iterations for LASSO
            random_state: Random state for reproducibility
            
        Returns:
            FeatureImportanceResult: LASSO-based feature selection results
        """
        start_time = time.time()
        
        self.logger.info(f"Starting LASSO feature selection")
        
        try:
            if alpha is None:
                # Use cross-validation to find optimal alpha
                self.logger.info(f"Using {cv_folds}-fold CV to select optimal alpha")
                
                lasso_cv = LassoCV(
                    cv=cv_folds,
                    random_state=random_state,
                    max_iter=max_iter,
                    n_alphas=100,  # Test 100 different alpha values
                    selection='random'  # Random coordinate descent
                )
                
                lasso_cv.fit(X, y)
                optimal_alpha = lasso_cv.alpha_
                coefficients = lasso_cv.coef_
                
                self.logger.info(f"Optimal alpha selected: {optimal_alpha:.6f}")
                
            else:
                # Use specified alpha
                self.logger.info(f"Using specified alpha: {alpha}")
                
                lasso = Lasso(
                    alpha=alpha,
                    random_state=random_state,
                    max_iter=max_iter,
                    selection='random'
                )
                
                lasso.fit(X, y)
                optimal_alpha = alpha
                coefficients = lasso.coef_
            
            # Calculate feature importance as absolute coefficient values
            importance_scores = np.abs(coefficients)
            
            # Sort features by importance (absolute coefficient value)
            sorted_indices = np.argsort(importance_scores)[::-1]  # Descending order
            
            # Identify selected features (non-zero coefficients)
            selected_mask = importance_scores > 1e-10  # Small threshold for numerical precision
            selected_count = selected_mask.sum()
            
            execution_time = time.time() - start_time
            
            # Create result object
            result = FeatureImportanceResult(
                method_name='lasso',
                feature_indices=sorted_indices.tolist(),
                importance_scores=importance_scores[sorted_indices].tolist(),
                feature_names=[self.feature_names[i] if self.feature_names else f'feature_{i}' 
                              for i in sorted_indices],
                execution_time=execution_time
            )
            
            # Store additional LASSO-specific information
            result.alpha = optimal_alpha
            result.selected_features_count = selected_count
            result.coefficients = coefficients.tolist()
            
            # Store results
            self.selection_results['lasso'] = result
            
            self.logger.info(f"LASSO feature selection completed:")
            self.logger.info(f"  - Alpha used: {optimal_alpha:.6f}")
            self.logger.info(f"  - Features selected (non-zero coef): {selected_count}/{X.shape[1]}")
            self.logger.info(f"  - Max coefficient: {importance_scores.max():.4f}")
            self.logger.info(f"  - Execution time: {execution_time:.2f}s")
            
            return result
            
        except Exception as e:
            self.logger.error(f"LASSO feature selection failed: {str(e)}")
            # Return empty result on failure
            execution_time = time.time() - start_time
            return FeatureImportanceResult(
                method_name='lasso',
                feature_indices=[],
                importance_scores=[],
                feature_names=[],
                execution_time=execution_time
            )
    
    def lasso_path_analysis(self, X: np.ndarray, y: np.ndarray,
                           n_alphas: int = 100) -> Dict[str, any]:
        """
        Analyze LASSO regularization path to understand feature selection behavior.
        
        Args:
            X: Feature matrix
            y: Target variable
            n_alphas: Number of alpha values to test
            
        Returns:
            Dict[str, any]: LASSO path analysis results
        """
        self.logger.info("Starting LASSO path analysis")
        
        try:
            from sklearn.linear_model import lasso_path
            
            # Compute LASSO path
            alphas, coefs, _ = lasso_path(X, y, n_alphas=n_alphas, random_state=RANDOM_STATE)
            
            # Analyze path
            analysis = {
                'alphas': alphas.tolist(),
                'coefficients_path': coefs.T.tolist(),  # Transpose for easier interpretation
                'feature_selection_path': [],
                'sparsity_path': []
            }
            
            # Track feature selection and sparsity for each alpha
            for i, alpha in enumerate(alphas):
                coef_at_alpha = coefs[:, i]
                selected_features = np.where(np.abs(coef_at_alpha) > 1e-10)[0].tolist()
                sparsity = (np.abs(coef_at_alpha) <= 1e-10).sum() / len(coef_at_alpha)
                
                analysis['feature_selection_path'].append({
                    'alpha': alpha,
                    'selected_features': selected_features,
                    'n_selected': len(selected_features),
                    'sparsity': sparsity
                })
                
                analysis['sparsity_path'].append(sparsity)
            
            # Find key alpha values
            analysis['key_alphas'] = {
                'min_alpha': alphas.min(),
                'max_alpha': alphas.max(),
                'alpha_all_zero': None,  # Alpha where all coefficients become zero
                'alpha_half_features': None  # Alpha where ~half features are selected
            }
            
            # Find alpha where all coefficients become zero
            for i, sparsity in enumerate(analysis['sparsity_path']):
                if sparsity >= 0.99:  # 99% sparsity
                    analysis['key_alphas']['alpha_all_zero'] = alphas[i]
                    break
            
            # Find alpha where approximately half features are selected
            target_sparsity = 0.5
            best_diff = float('inf')
            for i, sparsity in enumerate(analysis['sparsity_path']):
                diff = abs(sparsity - target_sparsity)
                if diff < best_diff:
                    best_diff = diff
                    analysis['key_alphas']['alpha_half_features'] = alphas[i]
            
            self.logger.info("LASSO path analysis completed")
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"LASSO path analysis failed: {str(e)}")
            return {}
    
    def compare_lasso_alphas(self, X: np.ndarray, y: np.ndarray,
                           alphas: List[float]) -> Dict[str, any]:
        """
        Compare LASSO feature selection results across different alpha values.
        
        Args:
            X: Feature matrix
            y: Target variable
            alphas: List of alpha values to compare
            
        Returns:
            Dict[str, any]: Comparison results across different alphas
        """
        self.logger.info(f"Comparing LASSO results across {len(alphas)} alpha values")
        
        comparison = {
            'alphas': alphas,
            'results': [],
            'feature_stability': {},
            'selection_overlap': {}
        }
        
        # Run LASSO for each alpha
        all_selected_features = []
        
        for alpha in alphas:
            result = self.lasso_selection(X, y, alpha=alpha)
            
            # Get selected features (non-zero coefficients)
            selected_indices = [i for i, score in enumerate(result.importance_scores) 
                              if score > 1e-10]
            
            comparison['results'].append({
                'alpha': alpha,
                'n_selected': len(selected_indices),
                'selected_features': selected_indices,
                'max_coefficient': max(result.importance_scores) if result.importance_scores else 0,
                'mean_coefficient': np.mean([s for s in result.importance_scores if s > 1e-10]) if any(s > 1e-10 for s in result.importance_scores) else 0
            })
            
            all_selected_features.append(set(selected_indices))
        
        # Analyze feature stability across alphas
        if self.feature_names:
            feature_selection_counts = {}
            for feature_idx in range(X.shape[1]):
                count = sum(1 for selected_set in all_selected_features 
                           if feature_idx in selected_set)
                feature_name = self.feature_names[feature_idx]
                feature_selection_counts[feature_name] = {
                    'selection_count': count,
                    'selection_frequency': count / len(alphas)
                }
            
            comparison['feature_stability'] = feature_selection_counts
        
        # Calculate pairwise overlap between alpha results
        for i in range(len(alphas)):
            for j in range(i + 1, len(alphas)):
                alpha_i, alpha_j = alphas[i], alphas[j]
                set_i, set_j = all_selected_features[i], all_selected_features[j]
                
                overlap = len(set_i.intersection(set_j))
                union = len(set_i.union(set_j))
                jaccard = overlap / union if union > 0 else 0
                
                comparison['selection_overlap'][f'{alpha_i:.4f}_vs_{alpha_j:.4f}'] = {
                    'overlap_count': overlap,
                    'jaccard_similarity': jaccard
                }
        
        self.logger.info("LASSO alpha comparison completed")
        
        return comparison
    
    def lasso_feature_importance_analysis(self, X: np.ndarray, y: np.ndarray,
                                        alpha: Optional[float] = None) -> Dict[str, any]:
        """
        Detailed analysis of LASSO feature importance and selection behavior.
        
        Args:
            X: Feature matrix
            y: Target variable
            alpha: Regularization strength (if None, uses cross-validation)
            
        Returns:
            Dict[str, any]: Detailed LASSO analysis results
        """
        self.logger.info("Starting detailed LASSO feature importance analysis")
        
        # Get LASSO results
        lasso_result = self.lasso_selection(X, y, alpha=alpha)
        
        if not lasso_result.importance_scores:
            return {}
        
        coefficients = np.array(lasso_result.importance_scores)
        
        # Analyze coefficient distribution
        analysis = {
            'coefficient_statistics': {
                'mean_abs_coef': coefficients.mean(),
                'median_abs_coef': np.median(coefficients),
                'max_abs_coef': coefficients.max(),
                'std_abs_coef': coefficients.std(),
                'zero_coefficients': (coefficients <= 1e-10).sum(),
                'non_zero_coefficients': (coefficients > 1e-10).sum()
            },
            'feature_groups': {
                'highly_important': [],  # Top 10% of coefficients
                'moderately_important': [],  # 10-50% of coefficients
                'weakly_important': [],  # 50-90% of coefficients
                'not_selected': []  # Bottom 10% or zero coefficients
            },
            'selection_summary': {
                'total_features': len(coefficients),
                'selected_features': (coefficients > 1e-10).sum(),
                'selection_rate': (coefficients > 1e-10).sum() / len(coefficients),
                'alpha_used': getattr(lasso_result, 'alpha', alpha)
            }
        }
        
        # Categorize features by importance
        sorted_indices = np.argsort(coefficients)[::-1]  # Descending order
        n_features = len(coefficients)
        
        # Define thresholds
        top_10_pct = max(1, n_features // 10)
        top_50_pct = max(1, n_features // 2)
        top_90_pct = max(1, int(n_features * 0.9))
        
        for i, idx in enumerate(sorted_indices):
            feature_name = lasso_result.feature_names[lasso_result.feature_indices.index(idx)]
            coef_value = coefficients[idx]
            
            if i < top_10_pct and coef_value > 1e-10:
                analysis['feature_groups']['highly_important'].append({
                    'feature': feature_name,
                    'coefficient': coef_value,
                    'rank': i + 1
                })
            elif i < top_50_pct and coef_value > 1e-10:
                analysis['feature_groups']['moderately_important'].append({
                    'feature': feature_name,
                    'coefficient': coef_value,
                    'rank': i + 1
                })
            elif i < top_90_pct and coef_value > 1e-10:
                analysis['feature_groups']['weakly_important'].append({
                    'feature': feature_name,
                    'coefficient': coef_value,
                    'rank': i + 1
                })
            else:
                analysis['feature_groups']['not_selected'].append({
                    'feature': feature_name,
                    'coefficient': coef_value,
                    'rank': i + 1
                })
        
        self.logger.info("Detailed LASSO feature importance analysis completed")
        
        return analysis
    
    def tree_importance_selection(self, X: np.ndarray, y: np.ndarray,
                                model_type: str = 'random_forest',
                                k: int = 20,
                                n_estimators: int = 100,
                                random_state: int = RANDOM_STATE,
                                **kwargs) -> FeatureImportanceResult:
        """
        Select features using tree-based feature importance (RandomForest or XGBoost).
        
        Args:
            X: Feature matrix
            y: Target variable
            model_type: Type of tree model ('random_forest', 'xgboost')
            k: Number of top features to select (if 0, return all features ranked)
            n_estimators: Number of trees in the ensemble
            random_state: Random state for reproducibility
            **kwargs: Additional parameters for the tree model
            
        Returns:
            FeatureImportanceResult: Tree-based feature selection results
        """
        start_time = time.time()
        
        valid_models = ['random_forest', 'xgboost']
        if model_type not in valid_models:
            raise ValueError(f"Invalid model_type '{model_type}'. Must be one of {valid_models}")
        
        self.logger.info(f"Starting {model_type} feature importance analysis")
        self.logger.info(f"  - Using {n_estimators} estimators")
        self.logger.info(f"  - Requesting top {k} features" if k > 0 else "  - Ranking all features")
        
        try:
            if model_type == 'random_forest':
                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    random_state=random_state,
                    n_jobs=-1,  # Use all available cores
                    **kwargs
                )
            elif model_type == 'xgboost':
                model = xgb.XGBRegressor(
                    n_estimators=n_estimators,
                    random_state=random_state,
                    n_jobs=-1,
                    verbosity=0,  # Suppress XGBoost output
                    **kwargs
                )
            
            # Fit the model
            model.fit(X, y)
            
            # Get feature importances
            if model_type == 'random_forest':
                importances = model.feature_importances_
            elif model_type == 'xgboost':
                importances = model.feature_importances_
            
            # Handle any NaN or infinite values
            importances = np.nan_to_num(importances, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Sort features by importance
            sorted_indices = np.argsort(importances)[::-1]  # Descending order
            
            # Select top k features if specified
            if k > 0 and k < len(sorted_indices):
                selected_indices = sorted_indices[:k]
            else:
                selected_indices = sorted_indices
            
            execution_time = time.time() - start_time
            
            # Create result object
            result = FeatureImportanceResult(
                method_name=f'tree_{model_type}',
                feature_indices=sorted_indices.tolist(),
                importance_scores=importances[sorted_indices].tolist(),
                feature_names=[self.feature_names[i] if self.feature_names else f'feature_{i}' 
                              for i in sorted_indices],
                execution_time=execution_time
            )
            
            # Store additional tree-specific information
            result.model_type = model_type
            result.n_estimators = n_estimators
            result.model_score = model.score(X, y)  # R² score on training data
            
            # Store results
            self.selection_results[f'tree_{model_type}'] = result
            
            self.logger.info(f"{model_type} feature importance analysis completed:")
            self.logger.info(f"  - Top {len(selected_indices)} features selected")
            self.logger.info(f"  - Highest importance: {importances.max():.4f}")
            self.logger.info(f"  - Mean importance: {importances.mean():.4f}")
            self.logger.info(f"  - Model R² score: {result.model_score:.4f}")
            self.logger.info(f"  - Execution time: {execution_time:.2f}s")
            
            return result
            
        except Exception as e:
            self.logger.error(f"{model_type} feature importance analysis failed: {str(e)}")
            # Return empty result on failure
            execution_time = time.time() - start_time
            return FeatureImportanceResult(
                method_name=f'tree_{model_type}',
                feature_indices=[],
                importance_scores=[],
                feature_names=[],
                execution_time=execution_time
            )
    
    def compare_tree_models(self, X: np.ndarray, y: np.ndarray,
                          k: int = 20,
                          n_estimators: int = 100) -> Dict[str, any]:
        """
        Compare feature importance between RandomForest and XGBoost.
        
        Args:
            X: Feature matrix
            y: Target variable
            k: Number of top features to analyze
            n_estimators: Number of trees for each model
            
        Returns:
            Dict[str, any]: Comparison results between tree models
        """
        self.logger.info("Comparing RandomForest and XGBoost feature importance")
        
        # Get results from both models
        rf_result = self.tree_importance_selection(X, y, 'random_forest', k=k, n_estimators=n_estimators)
        xgb_result = self.tree_importance_selection(X, y, 'xgboost', k=k, n_estimators=n_estimators)
        
        if not rf_result.importance_scores or not xgb_result.importance_scores:
            return {}
        
        # Get top k features from each method
        rf_top_k = set(rf_result.feature_indices[:k])
        xgb_top_k = set(xgb_result.feature_indices[:k])
        
        # Calculate overlap
        overlap = rf_top_k.intersection(xgb_top_k)
        rf_only = rf_top_k - xgb_top_k
        xgb_only = xgb_top_k - rf_only
        
        # Calculate correlation between importance scores
        rf_scores = np.array(rf_result.importance_scores)
        xgb_scores = np.array(xgb_result.importance_scores)
        
        # Align scores by feature index for correlation calculation
        aligned_rf_scores = np.zeros(X.shape[1])
        aligned_xgb_scores = np.zeros(X.shape[1])
        
        for i, idx in enumerate(rf_result.feature_indices):
            aligned_rf_scores[idx] = rf_scores[i]
        for i, idx in enumerate(xgb_result.feature_indices):
            aligned_xgb_scores[idx] = xgb_scores[i]
        
        importance_correlation, _ = pearsonr(aligned_rf_scores, aligned_xgb_scores)
        
        # Create comparison results
        comparison = {
            'random_forest': {
                'top_features': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                               for i in list(rf_top_k)],
                'scores': [rf_result.importance_scores[rf_result.feature_indices.index(i)] 
                          for i in list(rf_top_k)],
                'model_score': getattr(rf_result, 'model_score', None)
            },
            'xgboost': {
                'top_features': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                               for i in list(xgb_top_k)],
                'scores': [xgb_result.importance_scores[xgb_result.feature_indices.index(i)] 
                          for i in list(xgb_top_k)],
                'model_score': getattr(xgb_result, 'model_score', None)
            },
            'overlap': {
                'common_features': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                                  for i in list(overlap)],
                'overlap_count': len(overlap),
                'overlap_percentage': len(overlap) / k * 100
            },
            'differences': {
                'rf_only': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                           for i in list(rf_only)],
                'xgb_only': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                            for i in list(xgb_only)]
            },
            'importance_correlation': importance_correlation if not np.isnan(importance_correlation) else 0.0
        }
        
        self.logger.info(f"Tree model comparison completed:")
        self.logger.info(f"  - Overlap: {len(overlap)}/{k} features ({len(overlap)/k*100:.1f}%)")
        self.logger.info(f"  - RF only: {len(rf_only)} features")
        self.logger.info(f"  - XGBoost only: {len(xgb_only)} features")
        self.logger.info(f"  - Importance correlation: {importance_correlation:.3f}")
        
        return comparison
    
    def analyze_tree_importance_stability(self, X: np.ndarray, y: np.ndarray,
                                        model_type: str = 'random_forest',
                                        n_runs: int = 10,
                                        k: int = 20) -> Dict[str, any]:
        """
        Analyze stability of tree-based feature importance across multiple runs.
        
        Args:
            X: Feature matrix
            y: Target variable
            model_type: Type of tree model ('random_forest', 'xgboost')
            n_runs: Number of runs with different random seeds
            k: Number of top features to analyze
            
        Returns:
            Dict[str, any]: Stability analysis results
        """
        self.logger.info(f"Analyzing {model_type} feature importance stability across {n_runs} runs")
        
        all_results = []
        all_top_k_features = []
        
        # Run multiple times with different random seeds
        for run in range(n_runs):
            result = self.tree_importance_selection(
                X, y, model_type=model_type, k=0,  # Get all features
                random_state=RANDOM_STATE + run
            )
            
            if result.importance_scores:
                all_results.append(result)
                top_k_indices = set(result.feature_indices[:k])
                all_top_k_features.append(top_k_indices)
        
        if not all_results:
            return {}
        
        # Calculate feature selection stability
        feature_selection_counts = {}
        for feature_idx in range(X.shape[1]):
            count = sum(1 for top_k_set in all_top_k_features if feature_idx in top_k_set)
            feature_name = self.feature_names[feature_idx] if self.feature_names else f'feature_{feature_idx}'
            feature_selection_counts[feature_name] = {
                'selection_count': count,
                'selection_frequency': count / n_runs,
                'stability_score': count / n_runs  # Same as frequency for now
            }
        
        # Calculate importance score statistics across runs
        importance_stats = {}
        for feature_idx in range(X.shape[1]):
            feature_name = self.feature_names[feature_idx] if self.feature_names else f'feature_{feature_idx}'
            
            # Get importance scores for this feature across all runs
            scores = []
            for result in all_results:
                if feature_idx in result.feature_indices:
                    score_idx = result.feature_indices.index(feature_idx)
                    scores.append(result.importance_scores[score_idx])
                else:
                    scores.append(0.0)
            
            importance_stats[feature_name] = {
                'mean_importance': np.mean(scores),
                'std_importance': np.std(scores),
                'min_importance': np.min(scores),
                'max_importance': np.max(scores),
                'cv_importance': np.std(scores) / np.mean(scores) if np.mean(scores) > 0 else float('inf')
            }
        
        # Identify most stable features
        stable_features = sorted(
            feature_selection_counts.items(),
            key=lambda x: x[1]['selection_frequency'],
            reverse=True
        )[:k]
        
        analysis = {
            'stability_summary': {
                'n_runs': n_runs,
                'model_type': model_type,
                'k_features': k,
                'mean_overlap_rate': np.mean([
                    len(set1.intersection(set2)) / len(set1.union(set2))
                    for i, set1 in enumerate(all_top_k_features)
                    for set2 in all_top_k_features[i+1:]
                ]) if len(all_top_k_features) > 1 else 1.0
            },
            'feature_stability': feature_selection_counts,
            'importance_statistics': importance_stats,
            'most_stable_features': [
                {
                    'feature': feat_name,
                    'selection_frequency': stats['selection_frequency'],
                    'mean_importance': importance_stats[feat_name]['mean_importance'],
                    'importance_cv': importance_stats[feat_name]['cv_importance']
                }
                for feat_name, stats in stable_features
            ]
        }
        
        self.logger.info(f"Tree importance stability analysis completed:")
        self.logger.info(f"  - Mean overlap rate: {analysis['stability_summary']['mean_overlap_rate']:.3f}")
        self.logger.info(f"  - Most stable feature: {stable_features[0][0]} ({stable_features[0][1]['selection_frequency']:.2f})")
        
        return analysis
    
    def tree_hyperparameter_sensitivity(self, X: np.ndarray, y: np.ndarray,
                                      model_type: str = 'random_forest',
                                      param_ranges: Dict[str, List] = None) -> Dict[str, any]:
        """
        Analyze sensitivity of feature importance to hyperparameter changes.
        
        Args:
            X: Feature matrix
            y: Target variable
            model_type: Type of tree model ('random_forest', 'xgboost')
            param_ranges: Dictionary of parameter ranges to test
            
        Returns:
            Dict[str, any]: Hyperparameter sensitivity analysis results
        """
        self.logger.info(f"Analyzing {model_type} hyperparameter sensitivity")
        
        # Default parameter ranges
        if param_ranges is None:
            if model_type == 'random_forest':
                param_ranges = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 10, 20],
                    'min_samples_split': [2, 5, 10]
                }
            elif model_type == 'xgboost':
                param_ranges = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 6, 10],
                    'learning_rate': [0.01, 0.1, 0.3]
                }
        
        sensitivity_results = {}
        
        # Test each parameter
        for param_name, param_values in param_ranges.items():
            param_results = []
            
            for param_value in param_values:
                kwargs = {param_name: param_value}
                
                result = self.tree_importance_selection(
                    X, y, model_type=model_type, k=0,  # Get all features
                    **kwargs
                )
                
                if result.importance_scores:
                    param_results.append({
                        'param_value': param_value,
                        'importance_scores': result.importance_scores,
                        'feature_indices': result.feature_indices,
                        'model_score': getattr(result, 'model_score', None)
                    })
            
            # Analyze sensitivity for this parameter
            if len(param_results) > 1:
                # Calculate correlation between importance scores across parameter values
                correlations = []
                for i in range(len(param_results)):
                    for j in range(i + 1, len(param_results)):
                        scores_i = np.array(param_results[i]['importance_scores'])
                        scores_j = np.array(param_results[j]['importance_scores'])
                        
                        # Align scores by feature index
                        aligned_i = np.zeros(X.shape[1])
                        aligned_j = np.zeros(X.shape[1])
                        
                        for k, idx in enumerate(param_results[i]['feature_indices']):
                            aligned_i[idx] = scores_i[k]
                        for k, idx in enumerate(param_results[j]['feature_indices']):
                            aligned_j[idx] = scores_j[k]
                        
                        corr, _ = pearsonr(aligned_i, aligned_j)
                        if not np.isnan(corr):
                            correlations.append(corr)
                
                sensitivity_results[param_name] = {
                    'param_values': param_values,
                    'results': param_results,
                    'mean_correlation': np.mean(correlations) if correlations else 0.0,
                    'min_correlation': np.min(correlations) if correlations else 0.0,
                    'sensitivity_score': 1.0 - np.mean(correlations) if correlations else 1.0
                }
        
        # Overall sensitivity summary
        overall_sensitivity = np.mean([
            results['sensitivity_score'] 
            for results in sensitivity_results.values()
        ]) if sensitivity_results else 0.0
        
        analysis = {
            'model_type': model_type,
            'parameter_sensitivity': sensitivity_results,
            'overall_sensitivity': overall_sensitivity,
            'most_sensitive_param': max(
                sensitivity_results.items(),
                key=lambda x: x[1]['sensitivity_score']
            )[0] if sensitivity_results else None
        }
        
        self.logger.info(f"Hyperparameter sensitivity analysis completed:")
        self.logger.info(f"  - Overall sensitivity: {overall_sensitivity:.3f}")
        if analysis['most_sensitive_param']:
            self.logger.info(f"  - Most sensitive parameter: {analysis['most_sensitive_param']}")
        
        return analysis
    
    def shap_selection(self, X: np.ndarray, y: np.ndarray,
                      model: Optional[object] = None,
                      model_type: str = 'tree',
                      k: int = 20,
                      sample_size: Optional[int] = None,
                      random_state: int = RANDOM_STATE) -> FeatureImportanceResult:
        """
        Select features using SHAP (SHapley Additive exPlanations) values.
        
        Args:
            X: Feature matrix
            y: Target variable
            model: Pre-trained model (if None, trains a new model)
            model_type: Type of model for SHAP explainer ('tree', 'linear', 'kernel')
            k: Number of top features to select (if 0, return all features ranked)
            sample_size: Number of samples to use for SHAP calculation (for efficiency)
            random_state: Random state for reproducibility
            
        Returns:
            FeatureImportanceResult: SHAP-based feature selection results
        """
        start_time = time.time()
        
        self.logger.info(f"Starting SHAP feature importance analysis")
        self.logger.info(f"  - Model type: {model_type}")
        self.logger.info(f"  - Requesting top {k} features" if k > 0 else "  - Ranking all features")
        
        try:
            # Train model if not provided
            if model is None:
                if model_type == 'tree':
                    model = RandomForestRegressor(
                        n_estimators=100,
                        random_state=random_state,
                        n_jobs=-1
                    )
                elif model_type == 'linear':
                    from sklearn.linear_model import LinearRegression
                    model = LinearRegression()
                else:
                    # Default to RandomForest for other types
                    model = RandomForestRegressor(
                        n_estimators=100,
                        random_state=random_state,
                        n_jobs=-1
                    )
                
                model.fit(X, y)
                self.logger.info("Trained new model for SHAP analysis")
            
            # Sample data if specified for efficiency
            if sample_size and sample_size < X.shape[0]:
                np.random.seed(random_state)
                sample_indices = np.random.choice(X.shape[0], sample_size, replace=False)
                X_sample = X[sample_indices]
                self.logger.info(f"Using {sample_size} samples for SHAP calculation")
            else:
                X_sample = X
                sample_indices = np.arange(X.shape[0])
            
            # Create SHAP explainer based on model type
            if model_type == 'tree' or hasattr(model, 'feature_importances_'):
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample)
            elif model_type == 'linear':
                explainer = shap.LinearExplainer(model, X_sample)
                shap_values = explainer.shap_values(X_sample)
            else:
                # Use KernelExplainer as fallback (slower but works with any model)
                explainer = shap.KernelExplainer(model.predict, X_sample[:100])  # Use subset as background
                shap_values = explainer.shap_values(X_sample[:min(100, len(X_sample))])
            
            # Handle different SHAP value formats
            if isinstance(shap_values, list):
                # Multi-output case, take first output
                shap_values = shap_values[0]
            
            # Calculate feature importance as mean absolute SHAP values
            importance_scores = np.mean(np.abs(shap_values), axis=0)
            
            # Handle any NaN or infinite values
            importance_scores = np.nan_to_num(importance_scores, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Sort features by importance
            sorted_indices = np.argsort(importance_scores)[::-1]  # Descending order
            
            # Select top k features if specified
            if k > 0 and k < len(sorted_indices):
                selected_indices = sorted_indices[:k]
            else:
                selected_indices = sorted_indices
            
            execution_time = time.time() - start_time
            
            # Create result object
            result = FeatureImportanceResult(
                method_name='shap',
                feature_indices=sorted_indices.tolist(),
                importance_scores=importance_scores[sorted_indices].tolist(),
                feature_names=[self.feature_names[i] if self.feature_names else f'feature_{i}' 
                              for i in sorted_indices],
                execution_time=execution_time
            )
            
            # Store additional SHAP-specific information
            result.model_type = model_type
            result.shap_values = shap_values.tolist()
            result.sample_size = len(X_sample)
            result.explainer_type = type(explainer).__name__
            
            # Store results
            self.selection_results['shap'] = result
            
            self.logger.info(f"SHAP feature importance analysis completed:")
            self.logger.info(f"  - Explainer type: {result.explainer_type}")
            self.logger.info(f"  - Samples used: {result.sample_size}")
            self.logger.info(f"  - Top {len(selected_indices)} features selected")
            self.logger.info(f"  - Highest SHAP importance: {importance_scores.max():.4f}")
            self.logger.info(f"  - Mean SHAP importance: {importance_scores.mean():.4f}")
            self.logger.info(f"  - Execution time: {execution_time:.2f}s")
            
            return result
            
        except Exception as e:
            self.logger.error(f"SHAP feature importance analysis failed: {str(e)}")
            # Return empty result on failure
            execution_time = time.time() - start_time
            return FeatureImportanceResult(
                method_name='shap',
                feature_indices=[],
                importance_scores=[],
                feature_names=[],
                execution_time=execution_time
            )
    
    def analyze_shap_feature_interactions(self, X: np.ndarray, y: np.ndarray,
                                        model: Optional[object] = None,
                                        top_k: int = 10,
                                        sample_size: int = 100) -> Dict[str, any]:
        """
        Analyze feature interactions using SHAP interaction values.
        
        Args:
            X: Feature matrix
            y: Target variable
            model: Pre-trained model (if None, trains RandomForest)
            top_k: Number of top interactions to analyze
            sample_size: Number of samples for interaction analysis
            
        Returns:
            Dict[str, any]: Feature interaction analysis results
        """
        self.logger.info("Starting SHAP feature interaction analysis")
        
        try:
            # Train model if not provided
            if model is None:
                model = RandomForestRegressor(
                    n_estimators=50,  # Fewer trees for faster interaction calculation
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
                model.fit(X, y)
            
            # Sample data for efficiency
            if sample_size < X.shape[0]:
                np.random.seed(RANDOM_STATE)
                sample_indices = np.random.choice(X.shape[0], sample_size, replace=False)
                X_sample = X[sample_indices]
            else:
                X_sample = X
            
            # Create TreeExplainer for interaction values
            explainer = shap.TreeExplainer(model)
            
            # Calculate SHAP interaction values
            shap_interaction_values = explainer.shap_interaction_values(X_sample)
            
            # Calculate interaction strengths
            n_features = X.shape[1]
            interaction_matrix = np.zeros((n_features, n_features))
            
            for i in range(n_features):
                for j in range(n_features):
                    if i != j:
                        # Mean absolute interaction value
                        interaction_strength = np.mean(np.abs(shap_interaction_values[:, i, j]))
                        interaction_matrix[i, j] = interaction_strength
            
            # Find top interactions
            top_interactions = []
            for i in range(n_features):
                for j in range(i + 1, n_features):
                    interaction_strength = (interaction_matrix[i, j] + interaction_matrix[j, i]) / 2
                    
                    feature_i_name = self.feature_names[i] if self.feature_names else f'feature_{i}'
                    feature_j_name = self.feature_names[j] if self.feature_names else f'feature_{j}'
                    
                    top_interactions.append({
                        'feature_i': feature_i_name,
                        'feature_j': feature_j_name,
                        'feature_i_idx': i,
                        'feature_j_idx': j,
                        'interaction_strength': interaction_strength
                    })
            
            # Sort by interaction strength
            top_interactions.sort(key=lambda x: x['interaction_strength'], reverse=True)
            top_interactions = top_interactions[:top_k]
            
            # Calculate main effects (diagonal of interaction matrix)
            main_effects = []
            for i in range(n_features):
                main_effect = np.mean(np.abs(shap_interaction_values[:, i, i]))
                feature_name = self.feature_names[i] if self.feature_names else f'feature_{i}'
                
                main_effects.append({
                    'feature': feature_name,
                    'feature_idx': i,
                    'main_effect': main_effect
                })
            
            main_effects.sort(key=lambda x: x['main_effect'], reverse=True)
            
            analysis = {
                'top_interactions': top_interactions,
                'main_effects': main_effects[:top_k],
                'interaction_matrix': interaction_matrix.tolist(),
                'sample_size': len(X_sample),
                'total_interactions_analyzed': n_features * (n_features - 1) // 2
            }
            
            self.logger.info(f"SHAP interaction analysis completed:")
            self.logger.info(f"  - Top interaction: {top_interactions[0]['feature_i']} × {top_interactions[0]['feature_j']} ({top_interactions[0]['interaction_strength']:.4f})")
            self.logger.info(f"  - Strongest main effect: {main_effects[0]['feature']} ({main_effects[0]['main_effect']:.4f})")
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"SHAP interaction analysis failed: {str(e)}")
            return {}
    
    def compare_shap_with_other_methods(self, X: np.ndarray, y: np.ndarray,
                                      k: int = 20) -> Dict[str, any]:
        """
        Compare SHAP feature importance with other selection methods.
        
        Args:
            X: Feature matrix
            y: Target variable
            k: Number of top features to compare
            
        Returns:
            Dict[str, any]: Comparison results between SHAP and other methods
        """
        self.logger.info("Comparing SHAP with other feature selection methods")
        
        # Get SHAP results
        shap_result = self.shap_selection(X, y, k=k)
        
        if not shap_result.importance_scores:
            return {}
        
        # Get results from other methods
        methods_results = {}
        
        # Correlation
        try:
            corr_result = self.correlation_selection(X, y, threshold=0.0)
            if corr_result.importance_scores:
                methods_results['correlation'] = corr_result
        except Exception as e:
            self.logger.warning(f"Correlation method failed: {str(e)}")
        
        # Mutual Information
        try:
            mi_result = self.mutual_info_selection(X, y, k=k)
            if mi_result.importance_scores:
                methods_results['mutual_information'] = mi_result
        except Exception as e:
            self.logger.warning(f"Mutual information method failed: {str(e)}")
        
        # LASSO
        try:
            lasso_result = self.lasso_selection(X, y)
            if lasso_result.importance_scores:
                methods_results['lasso'] = lasso_result
        except Exception as e:
            self.logger.warning(f"LASSO method failed: {str(e)}")
        
        # Tree-based (RandomForest)
        try:
            tree_result = self.tree_importance_selection(X, y, 'random_forest', k=k)
            if tree_result.importance_scores:
                methods_results['tree_random_forest'] = tree_result
        except Exception as e:
            self.logger.warning(f"Tree method failed: {str(e)}")
        
        # Compare SHAP with each method
        comparisons = {}
        shap_top_k = set(shap_result.feature_indices[:k])
        
        for method_name, method_result in methods_results.items():
            method_top_k = set(method_result.feature_indices[:k])
            
            # Calculate overlap
            overlap = shap_top_k.intersection(method_top_k)
            shap_only = shap_top_k - method_top_k
            method_only = method_top_k - shap_top_k
            
            # Calculate importance correlation
            shap_scores = np.array(shap_result.importance_scores)
            method_scores = np.array(method_result.importance_scores)
            
            # Align scores by feature index
            aligned_shap = np.zeros(X.shape[1])
            aligned_method = np.zeros(X.shape[1])
            
            for i, idx in enumerate(shap_result.feature_indices):
                aligned_shap[idx] = shap_scores[i]
            for i, idx in enumerate(method_result.feature_indices):
                aligned_method[idx] = method_scores[i]
            
            correlation, _ = pearsonr(aligned_shap, aligned_method)
            if np.isnan(correlation):
                correlation = 0.0
            
            comparisons[method_name] = {
                'overlap_count': len(overlap),
                'overlap_percentage': len(overlap) / k * 100,
                'shap_only': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                             for i in list(shap_only)],
                'method_only': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                               for i in list(method_only)],
                'importance_correlation': correlation
            }
        
        # Overall comparison summary
        if comparisons:
            avg_overlap = np.mean([comp['overlap_percentage'] for comp in comparisons.values()])
            avg_correlation = np.mean([comp['importance_correlation'] for comp in comparisons.values()])
            
            most_similar_method = max(comparisons.items(), 
                                    key=lambda x: x[1]['overlap_percentage'])[0]
            least_similar_method = min(comparisons.items(), 
                                     key=lambda x: x[1]['overlap_percentage'])[0]
        else:
            avg_overlap = 0.0
            avg_correlation = 0.0
            most_similar_method = None
            least_similar_method = None
        
        analysis = {
            'shap_top_features': [self.feature_names[i] if self.feature_names else f'feature_{i}' 
                                 for i in shap_result.feature_indices[:k]],
            'method_comparisons': comparisons,
            'summary': {
                'average_overlap_percentage': avg_overlap,
                'average_importance_correlation': avg_correlation,
                'most_similar_method': most_similar_method,
                'least_similar_method': least_similar_method,
                'methods_compared': len(comparisons)
            }
        }
        
        self.logger.info(f"SHAP method comparison completed:")
        self.logger.info(f"  - Average overlap: {avg_overlap:.1f}%")
        self.logger.info(f"  - Average correlation: {avg_correlation:.3f}")
        if most_similar_method:
            self.logger.info(f"  - Most similar method: {most_similar_method}")
        
        return analysis
    
    def analyze_shap_feature_contributions(self, X: np.ndarray, y: np.ndarray,
                                         model: Optional[object] = None,
                                         sample_size: int = 100) -> Dict[str, any]:
        """
        Analyze detailed SHAP feature contributions and patterns.
        
        Args:
            X: Feature matrix
            y: Target variable
            model: Pre-trained model (if None, trains RandomForest)
            sample_size: Number of samples for detailed analysis
            
        Returns:
            Dict[str, any]: Detailed SHAP contribution analysis
        """
        self.logger.info("Starting detailed SHAP feature contribution analysis")
        
        try:
            # Get SHAP values
            shap_result = self.shap_selection(X, y, model=model, sample_size=sample_size)
            
            if not hasattr(shap_result, 'shap_values') or not shap_result.shap_values:
                return {}
            
            shap_values = np.array(shap_result.shap_values)
            
            # Analyze contribution patterns
            analysis = {
                'contribution_statistics': {},
                'feature_impact_analysis': {},
                'contribution_distribution': {}
            }
            
            # Calculate statistics for each feature
            for i in range(X.shape[1]):
                feature_name = self.feature_names[i] if self.feature_names else f'feature_{i}'
                feature_shap = shap_values[:, i]
                
                # Basic statistics
                analysis['contribution_statistics'][feature_name] = {
                    'mean_contribution': np.mean(feature_shap),
                    'mean_abs_contribution': np.mean(np.abs(feature_shap)),
                    'std_contribution': np.std(feature_shap),
                    'min_contribution': np.min(feature_shap),
                    'max_contribution': np.max(feature_shap),
                    'positive_contributions': (feature_shap > 0).sum(),
                    'negative_contributions': (feature_shap < 0).sum(),
                    'zero_contributions': (feature_shap == 0).sum()
                }
                
                # Impact analysis
                total_abs_contribution = np.sum(np.abs(feature_shap))
                positive_impact = np.sum(feature_shap[feature_shap > 0])
                negative_impact = np.sum(feature_shap[feature_shap < 0])
                
                analysis['feature_impact_analysis'][feature_name] = {
                    'total_abs_impact': total_abs_contribution,
                    'positive_impact': positive_impact,
                    'negative_impact': abs(negative_impact),
                    'net_impact': positive_impact + negative_impact,
                    'impact_ratio': positive_impact / abs(negative_impact) if negative_impact != 0 else float('inf')
                }
                
                # Distribution analysis
                analysis['contribution_distribution'][feature_name] = {
                    'percentile_25': np.percentile(feature_shap, 25),
                    'percentile_50': np.percentile(feature_shap, 50),
                    'percentile_75': np.percentile(feature_shap, 75),
                    'iqr': np.percentile(feature_shap, 75) - np.percentile(feature_shap, 25)
                }
            
            # Overall analysis
            total_abs_shap = np.sum(np.abs(shap_values), axis=1)
            analysis['overall_statistics'] = {
                'mean_total_contribution': np.mean(total_abs_shap),
                'std_total_contribution': np.std(total_abs_shap),
                'sample_size': len(shap_values)
            }
            
            # Identify most impactful features
            feature_impacts = [(name, stats['total_abs_impact']) 
                             for name, stats in analysis['feature_impact_analysis'].items()]
            feature_impacts.sort(key=lambda x: x[1], reverse=True)
            
            analysis['top_impact_features'] = [
                {
                    'feature': name,
                    'total_abs_impact': impact,
                    'impact_percentage': impact / sum(x[1] for x in feature_impacts) * 100
                }
                for name, impact in feature_impacts[:10]
            ]
            
            self.logger.info("Detailed SHAP contribution analysis completed")
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"SHAP contribution analysis failed: {str(e)}")
            return {}
    
    def aggregate_selections(self, selections: Dict[str, List[int]] = None,
                           method: str = 'rank_aggregation',
                           weights: Dict[str, float] = None,
                           k: int = 20) -> FeatureImportanceResult:
        """
        Aggregate feature selections from multiple methods.
        
        Args:
            selections: Dictionary of method names to feature indices (if None, uses stored results)
            method: Aggregation method ('rank_aggregation', 'score_aggregation', 'voting', 'weighted_voting')
            weights: Weights for each method (for weighted methods)
            k: Number of top features to return
            
        Returns:
            FeatureImportanceResult: Aggregated feature selection results
        """
        start_time = time.time()
        
        self.logger.info(f"Starting feature selection aggregation using {method}")
        
        # Use stored results if selections not provided
        if selections is None:
            selections = {}
            for method_name, result in self.selection_results.items():
                if result.feature_indices:
                    selections[method_name] = result.feature_indices
        
        if not selections:
            self.logger.warning("No feature selections available for aggregation")
            return FeatureImportanceResult(
                method_name='aggregated',
                feature_indices=[],
                importance_scores=[],
                feature_names=[],
                execution_time=time.time() - start_time
            )
        
        self.logger.info(f"Aggregating {len(selections)} selection methods: {list(selections.keys())}")
        
        # Determine total number of features
        all_features = set()
        for feature_list in selections.values():
            all_features.update(feature_list)
        n_features = len(all_features)
        
        if n_features == 0:
            self.logger.warning("No features found in selections")
            return FeatureImportanceResult(
                method_name='aggregated',
                feature_indices=[],
                importance_scores=[],
                feature_names=[],
                execution_time=time.time() - start_time
            )
        
        # Apply aggregation method
        if method == 'rank_aggregation':
            aggregated_scores = self._rank_aggregation(selections, n_features)
        elif method == 'score_aggregation':
            aggregated_scores = self._score_aggregation(weights)
        elif method == 'voting':
            aggregated_scores = self._voting_aggregation(selections, n_features)
        elif method == 'weighted_voting':
            aggregated_scores = self._weighted_voting_aggregation(selections, n_features, weights)
        else:
            raise ValueError(f"Invalid aggregation method '{method}'. Must be one of: "
                           "'rank_aggregation', 'score_aggregation', 'voting', 'weighted_voting'")
        
        # Sort features by aggregated scores
        sorted_indices = np.argsort(aggregated_scores)[::-1]  # Descending order
        
        # Select top k features
        if k > 0 and k < len(sorted_indices):
            top_indices = sorted_indices[:k]
        else:
            top_indices = sorted_indices
        
        execution_time = time.time() - start_time
        
        # Create result object
        result = FeatureImportanceResult(
            method_name='aggregated',
            feature_indices=sorted_indices.tolist(),
            importance_scores=aggregated_scores[sorted_indices].tolist(),
            feature_names=[self.feature_names[i] if self.feature_names else f'feature_{i}' 
                          for i in sorted_indices],
            execution_time=execution_time
        )
        
        # Store additional aggregation information
        result.aggregation_method = method
        result.methods_used = list(selections.keys())
        result.n_methods = len(selections)
        result.weights_used = weights
        
        # Store results
        self.selection_results['aggregated'] = result
        
        self.logger.info(f"Feature selection aggregation completed:")
        self.logger.info(f"  - Aggregation method: {method}")
        self.logger.info(f"  - Methods combined: {len(selections)}")
        self.logger.info(f"  - Top {len(top_indices)} features selected")
        self.logger.info(f"  - Execution time: {execution_time:.2f}s")
        
        return result
    
    def _rank_aggregation(self, selections: Dict[str, List[int]], n_features: int) -> np.ndarray:
        """Aggregate using rank-based scoring (Borda count)."""
        scores = np.zeros(n_features)
        
        for method_name, feature_indices in selections.items():
            # Assign scores based on rank (higher rank = higher score)
            for rank, feature_idx in enumerate(feature_indices):
                if feature_idx < n_features:
                    score = len(feature_indices) - rank  # Higher rank gets higher score
                    scores[feature_idx] += score
        
        # Normalize by number of methods
        scores = scores / len(selections)
        
        return scores
    
    def _score_aggregation(self, weights: Dict[str, float] = None) -> np.ndarray:
        """Aggregate using actual importance scores."""
        if not self.selection_results:
            return np.array([])
        
        # Determine feature space size
        max_features = max(len(result.feature_indices) for result in self.selection_results.values() 
                          if result.feature_indices)
        
        aggregated_scores = np.zeros(max_features)
        total_weight = 0
        
        for method_name, result in self.selection_results.items():
            if not result.importance_scores:
                continue
            
            # Get weight for this method
            weight = weights.get(method_name, 1.0) if weights else 1.0
            
            # Normalize scores to [0, 1] range
            scores = np.array(result.importance_scores)
            if scores.max() > 0:
                normalized_scores = scores / scores.max()
            else:
                normalized_scores = scores
            
            # Add weighted scores
            for i, feature_idx in enumerate(result.feature_indices):
                if feature_idx < max_features and i < len(normalized_scores):
                    aggregated_scores[feature_idx] += weight * normalized_scores[i]
            
            total_weight += weight
        
        # Normalize by total weight
        if total_weight > 0:
            aggregated_scores = aggregated_scores / total_weight
        
        return aggregated_scores
    
    def _voting_aggregation(self, selections: Dict[str, List[int]], n_features: int) -> np.ndarray:
        """Aggregate using simple voting (count of selections)."""
        votes = np.zeros(n_features)
        
        for method_name, feature_indices in selections.items():
            for feature_idx in feature_indices:
                if feature_idx < n_features:
                    votes[feature_idx] += 1
        
        return votes
    
    def _weighted_voting_aggregation(self, selections: Dict[str, List[int]], 
                                   n_features: int, weights: Dict[str, float] = None) -> np.ndarray:
        """Aggregate using weighted voting."""
        if weights is None:
            weights = {method: 1.0 for method in selections.keys()}
        
        weighted_votes = np.zeros(n_features)
        
        for method_name, feature_indices in selections.items():
            weight = weights.get(method_name, 1.0)
            for feature_idx in feature_indices:
                if feature_idx < n_features:
                    weighted_votes[feature_idx] += weight
        
        return weighted_votes
    
    def analyze_method_agreement(self, k: int = 20) -> Dict[str, any]:
        """
        Analyze agreement between different feature selection methods.
        
        Args:
            k: Number of top features to analyze for agreement
            
        Returns:
            Dict[str, any]: Method agreement analysis results
        """
        self.logger.info("Analyzing agreement between feature selection methods")
        
        if len(self.selection_results) < 2:
            self.logger.warning("Need at least 2 methods for agreement analysis")
            return {}
        
        # Get top k features from each method
        method_top_features = {}
        for method_name, result in self.selection_results.items():
            if result.feature_indices:
                top_k_indices = set(result.feature_indices[:k])
                method_top_features[method_name] = top_k_indices
        
        if len(method_top_features) < 2:
            return {}
        
        # Calculate pairwise agreements
        pairwise_agreements = {}
        method_names = list(method_top_features.keys())
        
        for i in range(len(method_names)):
            for j in range(i + 1, len(method_names)):
                method_i, method_j = method_names[i], method_names[j]
                set_i, set_j = method_top_features[method_i], method_top_features[method_j]
                
                # Calculate Jaccard similarity
                intersection = len(set_i.intersection(set_j))
                union = len(set_i.union(set_j))
                jaccard = intersection / union if union > 0 else 0
                
                # Calculate overlap percentage
                overlap_pct = intersection / k * 100
                
                pairwise_agreements[f"{method_i}_vs_{method_j}"] = {
                    'intersection_count': intersection,
                    'jaccard_similarity': jaccard,
                    'overlap_percentage': overlap_pct
                }
        
        # Calculate overall consensus
        all_features = set()
        for features in method_top_features.values():
            all_features.update(features)
        
        # Count how many methods selected each feature
        feature_votes = {}
        for feature_idx in all_features:
            votes = sum(1 for features in method_top_features.values() 
                       if feature_idx in features)
            feature_name = self.feature_names[feature_idx] if self.feature_names else f'feature_{feature_idx}'
            feature_votes[feature_name] = {
                'feature_idx': feature_idx,
                'votes': votes,
                'consensus_score': votes / len(method_top_features)
            }
        
        # Find consensus features (selected by majority of methods)
        consensus_threshold = len(method_top_features) / 2
        consensus_features = [
            (name, info) for name, info in feature_votes.items()
            if info['votes'] > consensus_threshold
        ]
        consensus_features.sort(key=lambda x: x[1]['votes'], reverse=True)
        
        # Calculate overall agreement statistics
        jaccard_scores = [agreement['jaccard_similarity'] for agreement in pairwise_agreements.values()]
        overlap_scores = [agreement['overlap_percentage'] for agreement in pairwise_agreements.values()]
        
        analysis = {
            'pairwise_agreements': pairwise_agreements,
            'feature_consensus': feature_votes,
            'consensus_features': [
                {
                    'feature': name,
                    'votes': info['votes'],
                    'consensus_score': info['consensus_score']
                }
                for name, info in consensus_features
            ],
            'agreement_statistics': {
                'mean_jaccard_similarity': np.mean(jaccard_scores) if jaccard_scores else 0,
                'std_jaccard_similarity': np.std(jaccard_scores) if jaccard_scores else 0,
                'mean_overlap_percentage': np.mean(overlap_scores) if overlap_scores else 0,
                'std_overlap_percentage': np.std(overlap_scores) if overlap_scores else 0,
                'n_consensus_features': len(consensus_features),
                'consensus_rate': len(consensus_features) / len(all_features) if all_features else 0
            },
            'methods_analyzed': list(method_top_features.keys()),
            'n_methods': len(method_top_features)
        }
        
        self.logger.info(f"Method agreement analysis completed:")
        self.logger.info(f"  - Methods analyzed: {len(method_top_features)}")
        self.logger.info(f"  - Mean Jaccard similarity: {analysis['agreement_statistics']['mean_jaccard_similarity']:.3f}")
        self.logger.info(f"  - Consensus features: {len(consensus_features)}")
        
        return analysis
    
    def get_robust_feature_ranking(self, k: int = 20, 
                                 min_methods: int = 2,
                                 aggregation_method: str = 'rank_aggregation') -> Dict[str, any]:
        """
        Get robust feature ranking based on agreement across multiple methods.
        
        Args:
            k: Number of top features to return
            min_methods: Minimum number of methods that must select a feature
            aggregation_method: Method for aggregating rankings
            
        Returns:
            Dict[str, any]: Robust feature ranking results
        """
        self.logger.info(f"Computing robust feature ranking with min_methods={min_methods}")
        
        # Get aggregated results
        aggregated_result = self.aggregate_selections(method=aggregation_method, k=0)  # Get all features
        
        if not aggregated_result.feature_indices:
            return {}
        
        # Analyze method agreement
        agreement_analysis = self.analyze_method_agreement(k=k*2)  # Analyze more features for robustness
        
        if not agreement_analysis:
            return {}
        
        # Filter features by minimum method requirement
        feature_consensus = agreement_analysis['feature_consensus']
        robust_features = []
        
        for feature_name, consensus_info in feature_consensus.items():
            if consensus_info['votes'] >= min_methods:
                feature_idx = consensus_info['feature_idx']
                
                # Get aggregated score for this feature
                if feature_idx in aggregated_result.feature_indices:
                    score_idx = aggregated_result.feature_indices.index(feature_idx)
                    aggregated_score = aggregated_result.importance_scores[score_idx]
                else:
                    aggregated_score = 0.0
                
                robust_features.append({
                    'feature': feature_name,
                    'feature_idx': feature_idx,
                    'votes': consensus_info['votes'],
                    'consensus_score': consensus_info['consensus_score'],
                    'aggregated_score': aggregated_score,
                    'robustness_score': consensus_info['consensus_score'] * aggregated_score
                })
        
        # Sort by robustness score (combination of consensus and aggregated importance)
        robust_features.sort(key=lambda x: x['robustness_score'], reverse=True)
        
        # Select top k robust features
        top_robust_features = robust_features[:k]
        
        analysis = {
            'robust_features': top_robust_features,
            'aggregation_method': aggregation_method,
            'min_methods_required': min_methods,
            'total_methods_available': len(self.selection_results),
            'features_meeting_criteria': len(robust_features),
            'robustness_statistics': {
                'mean_consensus_score': np.mean([f['consensus_score'] for f in robust_features]) if robust_features else 0,
                'mean_votes': np.mean([f['votes'] for f in robust_features]) if robust_features else 0,
                'min_votes': min([f['votes'] for f in robust_features]) if robust_features else 0,
                'max_votes': max([f['votes'] for f in robust_features]) if robust_features else 0
            }
        }
        
        self.logger.info(f"Robust feature ranking completed:")
        self.logger.info(f"  - Features meeting criteria: {len(robust_features)}")
        self.logger.info(f"  - Top robust feature: {top_robust_features[0]['feature'] if top_robust_features else 'None'}")
        self.logger.info(f"  - Mean consensus score: {analysis['robustness_statistics']['mean_consensus_score']:.3f}")
        
        return analysis