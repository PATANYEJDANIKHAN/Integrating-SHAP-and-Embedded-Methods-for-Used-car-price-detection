"""Tests for feature selector module."""

import pytest
import pandas as pd
import numpy as np
from car_price_feature_selection.feature_selector import FeatureSelector
from car_price_feature_selection.config import FeatureImportanceResult


class TestFeatureSelector:
    """Test cases for FeatureSelector class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.selector = FeatureSelector(log_level='WARNING')  # Reduce log noise in tests
        
        # Create synthetic data with known correlations
        np.random.seed(42)
        n_samples = 200
        
        # Create features with different correlation strengths to target
        self.X = np.column_stack([
            np.random.normal(0, 1, n_samples),  # feature_0: low correlation
            np.random.normal(0, 1, n_samples) * 2 + 5,  # feature_1: low correlation
            np.random.normal(0, 1, n_samples),  # feature_2: will be correlated with target
            np.random.normal(0, 1, n_samples),  # feature_3: will be highly correlated with target
            np.random.normal(0, 1, n_samples),  # feature_4: will be correlated with feature_3
        ])
        
        # Create target with known correlations
        self.y = (self.X[:, 2] * 0.3 +  # moderate correlation with feature_2
                 self.X[:, 3] * 0.8 +   # high correlation with feature_3
                 np.random.normal(0, 0.5, n_samples))  # noise
        
        # Make feature_4 correlated with feature_3 (multicollinearity)
        self.X[:, 4] = self.X[:, 3] * 0.9 + np.random.normal(0, 0.1, n_samples)
        
        self.feature_names = [f'feature_{i}' for i in range(self.X.shape[1])]
        self.selector.set_feature_names(self.feature_names)
    
    def test_set_feature_names(self):
        """Test setting feature names."""
        selector = FeatureSelector()
        feature_names = ['feat1', 'feat2', 'feat3']
        
        selector.set_feature_names(feature_names)
        
        assert selector.feature_names == feature_names
    
    def test_correlation_selection_pearson(self):
        """Test Pearson correlation-based feature selection."""
        result = self.selector.correlation_selection(self.X, self.y, threshold=0.1, method='pearson')
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'correlation_pearson'
        assert len(result.feature_indices) == self.X.shape[1]
        assert len(result.importance_scores) == self.X.shape[1]
        assert len(result.feature_names) == self.X.shape[1]
        assert result.execution_time > 0
        
        # Check that features are sorted by correlation strength
        scores = result.importance_scores
        assert all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
        
        # Check that feature_3 has high correlation (should be first or second)
        feature_3_idx = result.feature_names.index('feature_3')
        assert feature_3_idx <= 1  # Should be in top 2
    
    def test_correlation_selection_spearman(self):
        """Test Spearman correlation-based feature selection."""
        result = self.selector.correlation_selection(self.X, self.y, threshold=0.1, method='spearman')
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'correlation_spearman'
        assert len(result.feature_indices) == self.X.shape[1]
        assert len(result.importance_scores) == self.X.shape[1]
        
        # Check that features are sorted by correlation strength
        scores = result.importance_scores
        assert all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
    
    def test_correlation_selection_invalid_method(self):
        """Test error handling for invalid correlation method."""
        with pytest.raises(ValueError, match="Invalid correlation method 'invalid'"):
            self.selector.correlation_selection(self.X, self.y, method='invalid')
    
    def test_correlation_selection_with_constant_features(self):
        """Test correlation selection with constant features."""
        # Add a constant feature
        X_with_constant = np.column_stack([self.X, np.ones(len(self.X))])
        feature_names_with_constant = self.feature_names + ['constant_feature']
        
        selector = FeatureSelector()
        selector.set_feature_names(feature_names_with_constant)
        
        result = selector.correlation_selection(X_with_constant, self.y, threshold=0.1)
        
        # Should handle constant feature gracefully (correlation = 0)
        constant_idx = result.feature_names.index('constant_feature')
        constant_score = result.importance_scores[constant_idx]
        assert constant_score == 0.0
    
    def test_detect_multicollinearity(self):
        """Test multicollinearity detection."""
        # feature_3 and feature_4 should be highly correlated
        corr_groups = self.selector.detect_multicollinearity(self.X, threshold=0.8)
        
        # Should detect correlation between feature_3 and feature_4
        assert len(corr_groups) >= 1
        
        # Check that feature_3 and feature_4 are in the same group
        found_group = False
        for group_name, features in corr_groups.items():
            if 'feature_3' in features and 'feature_4' in features:
                found_group = True
                break
        
        assert found_group, "feature_3 and feature_4 should be in the same correlation group"
    
    def test_detect_multicollinearity_no_correlations(self):
        """Test multicollinearity detection when no high correlations exist."""
        # Create uncorrelated features
        np.random.seed(42)
        X_uncorr = np.random.normal(0, 1, (100, 5))
        
        selector = FeatureSelector()
        selector.set_feature_names([f'feature_{i}' for i in range(5)])
        
        corr_groups = selector.detect_multicollinearity(X_uncorr, threshold=0.9)
        
        # Should find no high correlation groups
        assert len(corr_groups) == 0
    
    def test_remove_correlated_features_target_corr(self):
        """Test removal of correlated features using target correlation method."""
        X_filtered, kept_indices = self.selector.remove_correlated_features(
            self.X, self.y, threshold=0.8, selection_method='target_corr'
        )
        
        # Should remove one of the correlated features (feature_3 or feature_4)
        assert X_filtered.shape[1] < self.X.shape[1]
        assert len(kept_indices) == X_filtered.shape[1]
        
        # feature_3 should be kept (higher correlation with target than feature_4)
        feature_3_idx = self.feature_names.index('feature_3')
        feature_4_idx = self.feature_names.index('feature_4')
        
        # One of them should be removed
        assert (feature_3_idx in kept_indices) != (feature_4_idx in kept_indices)
    
    def test_remove_correlated_features_variance(self):
        """Test removal of correlated features using variance method."""
        X_filtered, kept_indices = self.selector.remove_correlated_features(
            self.X, self.y, threshold=0.8, selection_method='variance'
        )
        
        # Should remove one of the correlated features
        assert X_filtered.shape[1] < self.X.shape[1]
        assert len(kept_indices) == X_filtered.shape[1]
        assert X_filtered.shape[0] == self.X.shape[0]  # Same number of samples
    
    def test_get_correlation_matrix_pearson(self):
        """Test Pearson correlation matrix calculation."""
        corr_matrix = self.selector.get_correlation_matrix(self.X, method='pearson')
        
        # Check matrix properties
        assert corr_matrix.shape == (self.X.shape[1], self.X.shape[1])
        assert np.allclose(np.diag(corr_matrix), 1.0)  # Diagonal should be 1
        assert np.allclose(corr_matrix, corr_matrix.T)  # Should be symmetric
        
        # Check that feature_3 and feature_4 are highly correlated
        feature_3_idx = 3
        feature_4_idx = 4
        assert abs(corr_matrix[feature_3_idx, feature_4_idx]) > 0.8
    
    def test_get_correlation_matrix_spearman(self):
        """Test Spearman correlation matrix calculation."""
        corr_matrix = self.selector.get_correlation_matrix(self.X, method='spearman')
        
        # Check matrix properties
        assert corr_matrix.shape == (self.X.shape[1], self.X.shape[1])
        assert np.allclose(np.diag(corr_matrix), 1.0)  # Diagonal should be 1
        assert np.allclose(corr_matrix, corr_matrix.T)  # Should be symmetric
    
    def test_get_correlation_matrix_invalid_method(self):
        """Test error handling for invalid correlation matrix method."""
        with pytest.raises(ValueError, match="Invalid correlation method"):
            self.selector.get_correlation_matrix(self.X, method='invalid')
    
    def test_analyze_feature_correlations(self):
        """Test comprehensive correlation analysis."""
        analysis = self.selector.analyze_feature_correlations(self.X, self.y)
        
        # Check analysis structure
        assert 'target_correlations' in analysis
        assert 'feature_correlation_matrix' in analysis
        assert 'multicollinearity' in analysis
        assert 'summary' in analysis
        
        # Check target correlations
        assert 'pearson' in analysis['target_correlations']
        assert 'spearman' in analysis['target_correlations']
        
        # Check correlation matrices
        assert 'pearson' in analysis['feature_correlation_matrix']
        assert 'spearman' in analysis['feature_correlation_matrix']
        
        # Check multicollinearity analysis
        assert 'high_corr_groups_0.9' in analysis['multicollinearity']
        assert 'high_corr_groups_0.8' in analysis['multicollinearity']
        assert 'high_corr_groups_0.7' in analysis['multicollinearity']
        
        # Check summary statistics
        summary = analysis['summary']
        assert 'max_target_correlation' in summary
        assert 'mean_target_correlation' in summary
        assert 'features_above_0.1' in summary
        assert 'features_above_0.3' in summary
        assert 'features_above_0.5' in summary
        
        # Validate summary values
        assert summary['max_target_correlation'] > 0
        assert summary['mean_target_correlation'] >= 0
        assert isinstance(summary['features_above_0.1'], (int, np.integer))
    
    def test_correlation_selection_stores_results(self):
        """Test that correlation selection stores results internally."""
        result = self.selector.correlation_selection(self.X, self.y, method='pearson')
        
        # Check that results are stored
        assert 'correlation_pearson' in self.selector.selection_results
        stored_result = self.selector.selection_results['correlation_pearson']
        
        assert stored_result.method_name == result.method_name
        assert stored_result.feature_indices == result.feature_indices
        assert stored_result.importance_scores == result.importance_scores
    
    def test_correlation_selection_different_thresholds(self):
        """Test correlation selection with different thresholds."""
        # Test with high threshold
        result_high = self.selector.correlation_selection(self.X, self.y, threshold=0.5)
        
        # Test with low threshold  
        result_low = self.selector.correlation_selection(self.X, self.y, threshold=0.1)
        
        # Both should return same number of features (all features ranked)
        assert len(result_high.feature_indices) == len(result_low.feature_indices)
        
        # But different numbers would be "selected" based on threshold
        high_selected = sum(1 for score in result_high.importance_scores if score >= 0.5)
        low_selected = sum(1 for score in result_low.importance_scores if score >= 0.1)
        
        assert low_selected >= high_selected
    
    def test_feature_selector_without_feature_names(self):
        """Test FeatureSelector functionality without setting feature names."""
        selector = FeatureSelector()
        # Don't set feature names
        
        result = selector.correlation_selection(self.X, self.y, threshold=0.1)
        
        # Should use default feature names
        expected_names = [f'feature_{i}' for i in range(self.X.shape[1])]
        assert result.feature_names == expected_names
    
    def test_mutual_info_selection(self):
        """Test mutual information-based feature selection."""
        result = self.selector.mutual_info_selection(self.X, self.y, k=3)
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'mutual_information'
        assert len(result.feature_indices) == self.X.shape[1]  # All features ranked
        assert len(result.importance_scores) == self.X.shape[1]
        assert len(result.feature_names) == self.X.shape[1]
        assert result.execution_time > 0
        
        # Check that features are sorted by MI score (descending)
        scores = result.importance_scores
        assert all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
        
        # Check that all scores are non-negative
        assert all(score >= 0 for score in scores)
    
    def test_mutual_info_selection_all_features(self):
        """Test mutual information selection returning all features."""
        result = self.selector.mutual_info_selection(self.X, self.y, k=0)
        
        # Should return all features
        assert len(result.feature_indices) == self.X.shape[1]
        assert len(result.importance_scores) == self.X.shape[1]
    
    def test_mutual_info_selection_with_discrete_features(self):
        """Test mutual information selection with discrete feature specification."""
        # Create mixed data with some discrete features
        X_mixed = self.X.copy()
        # Make first feature discrete (integer values)
        X_mixed[:, 0] = np.round(X_mixed[:, 0] * 3).astype(int)
        
        discrete_features = [True, False, False, False, False]
        
        result = self.selector.mutual_info_selection(
            X_mixed, self.y, k=3, discrete_features=discrete_features
        )
        
        # Should complete successfully
        assert isinstance(result, FeatureImportanceResult)
        assert len(result.importance_scores) == X_mixed.shape[1]
    
    def test_detect_discrete_features(self):
        """Test automatic detection of discrete features."""
        # Create mixed data
        np.random.seed(42)
        X_mixed = np.column_stack([
            np.random.randint(0, 5, 100),  # Discrete: few unique integer values
            np.random.normal(0, 1, 100),   # Continuous: many unique values
            np.random.choice([0, 1], 100), # Binary discrete
            np.random.uniform(0, 100, 100) # Continuous: many unique values
        ])
        
        selector = FeatureSelector()
        discrete_mask = selector.detect_discrete_features(X_mixed)
        
        # Should detect first and third features as discrete
        assert discrete_mask[0] == True   # Integer with few unique values
        assert discrete_mask[1] == False  # Continuous normal
        assert discrete_mask[2] == True   # Binary
        assert discrete_mask[3] == False  # Continuous uniform
    
    def test_mutual_info_with_discrete_detection(self):
        """Test mutual information with automatic discrete detection."""
        # Create mixed data
        X_mixed = self.X.copy()
        X_mixed[:, 0] = np.random.randint(0, 3, len(self.X))  # Make discrete
        
        selector = FeatureSelector()
        selector.set_feature_names([f'feature_{i}' for i in range(X_mixed.shape[1])])
        
        result = selector.mutual_info_with_discrete_detection(X_mixed, self.y, k=3)
        
        # Should complete successfully
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'mutual_information'
        assert len(result.importance_scores) == X_mixed.shape[1]
    
    def test_compare_mi_correlation(self):
        """Test comparison between mutual information and correlation methods."""
        comparison = self.selector.compare_mi_correlation(self.X, self.y, k=3)
        
        # Check comparison structure
        assert 'mutual_information' in comparison
        assert 'correlation' in comparison
        assert 'overlap' in comparison
        assert 'differences' in comparison
        
        # Check mutual information results
        mi_results = comparison['mutual_information']
        assert 'top_features' in mi_results
        assert 'scores' in mi_results
        assert len(mi_results['top_features']) == 3
        assert len(mi_results['scores']) == 3
        
        # Check correlation results
        corr_results = comparison['correlation']
        assert 'top_features' in corr_results
        assert 'scores' in corr_results
        assert len(corr_results['top_features']) == 3
        assert len(corr_results['scores']) == 3
        
        # Check overlap analysis
        overlap = comparison['overlap']
        assert 'common_features' in overlap
        assert 'overlap_count' in overlap
        assert 'overlap_percentage' in overlap
        assert 0 <= overlap['overlap_count'] <= 3
        assert 0 <= overlap['overlap_percentage'] <= 100
        
        # Check differences
        differences = comparison['differences']
        assert 'mi_only' in differences
        assert 'correlation_only' in differences
    
    def test_analyze_mutual_information_properties(self):
        """Test analysis of mutual information properties."""
        analysis = self.selector.analyze_mutual_information_properties(self.X, self.y)
        
        # Check analysis structure
        assert 'statistics' in analysis
        assert 'distribution' in analysis
        assert 'feature_ranking' in analysis
        
        # Check statistics
        stats = analysis['statistics']
        assert 'mean' in stats
        assert 'median' in stats
        assert 'std' in stats
        assert 'min' in stats
        assert 'max' in stats
        assert 'range' in stats
        
        # Validate statistics
        assert stats['min'] >= 0  # MI scores should be non-negative
        assert stats['max'] >= stats['min']
        assert stats['range'] == stats['max'] - stats['min']
        
        # Check distribution analysis
        dist = analysis['distribution']
        assert 'zero_scores' in dist
        assert 'low_scores_0.01' in dist
        assert 'medium_scores_0.1' in dist
        assert 'high_scores_0.1' in dist
        
        # Check feature ranking
        ranking = analysis['feature_ranking']
        assert 'top_10_features' in ranking
        assert 'top_10_scores' in ranking
        assert 'bottom_10_features' in ranking
        assert 'bottom_10_scores' in ranking
        
        # Validate ranking lengths (should be min of 10 or total features)
        expected_length = min(10, self.X.shape[1])
        assert len(ranking['top_10_features']) == expected_length
        assert len(ranking['top_10_scores']) == expected_length
    
    def test_mutual_info_selection_error_handling(self):
        """Test error handling in mutual information selection."""
        # Create problematic data (all NaN)
        X_bad = np.full((10, 3), np.nan)
        y_bad = np.full(10, np.nan)
        
        result = self.selector.mutual_info_selection(X_bad, y_bad, k=2)
        
        # Should return empty result on failure
        assert result.method_name == 'mutual_information'
        assert len(result.feature_indices) == 0
        assert len(result.importance_scores) == 0
        assert len(result.feature_names) == 0
        assert result.execution_time > 0
    
    def test_mutual_info_selection_stores_results(self):
        """Test that mutual information selection stores results internally."""
        result = self.selector.mutual_info_selection(self.X, self.y, k=3)
        
        # Check that results are stored
        assert 'mutual_information' in self.selector.selection_results
        stored_result = self.selector.selection_results['mutual_information']
        
        assert stored_result.method_name == result.method_name
        assert stored_result.feature_indices == result.feature_indices
        assert stored_result.importance_scores == result.importance_scores
    
    def test_detect_discrete_features_edge_cases(self):
        """Test discrete feature detection with edge cases."""
        # Test with constant feature
        X_edge = np.column_stack([
            np.ones(100),  # Constant feature
            np.arange(100),  # Sequential integers (should be continuous)
            np.random.choice([1, 2, 3], 100),  # Few unique integers (discrete)
            np.random.normal(0, 1, 100)  # Continuous
        ])
        
        selector = FeatureSelector()
        discrete_mask = selector.detect_discrete_features(X_edge)
        
        # Constant feature should be detected as discrete
        assert discrete_mask[0] == True
        # Sequential integers should be continuous (too many unique values)
        assert discrete_mask[1] == False
        # Few unique integers should be discrete
        assert discrete_mask[2] == True
        # Normal distribution should be continuous
        assert discrete_mask[3] == False
    
    def test_mutual_info_with_small_dataset(self):
        """Test mutual information with small dataset."""
        # Create very small dataset
        X_small = self.X[:20, :3]  # Only 20 samples, 3 features
        y_small = self.y[:20]
        
        selector = FeatureSelector()
        selector.set_feature_names(['feat1', 'feat2', 'feat3'])
        
        result = selector.mutual_info_selection(X_small, y_small, k=2)
        
        # Should handle small dataset gracefully
        assert isinstance(result, FeatureImportanceResult)
        assert len(result.importance_scores) == 3
    
    def test_lasso_selection_with_cv(self):
        """Test LASSO feature selection with cross-validation for alpha."""
        result = self.selector.lasso_selection(self.X, self.y, alpha=None, cv_folds=3)
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'lasso'
        assert len(result.feature_indices) == self.X.shape[1]
        assert len(result.importance_scores) == self.X.shape[1]
        assert len(result.feature_names) == self.X.shape[1]
        assert result.execution_time > 0
        
        # Check that features are sorted by importance (absolute coefficient)
        scores = result.importance_scores
        assert all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
        
        # Check that all scores are non-negative (absolute values)
        assert all(score >= 0 for score in scores)
        
        # Check LASSO-specific attributes
        assert hasattr(result, 'alpha')
        assert hasattr(result, 'selected_features_count')
        assert hasattr(result, 'coefficients')
        assert result.alpha > 0
    
    def test_lasso_selection_with_fixed_alpha(self):
        """Test LASSO feature selection with fixed alpha value."""
        alpha = 0.1
        result = self.selector.lasso_selection(self.X, self.y, alpha=alpha)
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'lasso'
        assert len(result.importance_scores) == self.X.shape[1]
        
        # Check that specified alpha was used
        assert hasattr(result, 'alpha')
        assert result.alpha == alpha
        
        # Check that some features might be zeroed out (LASSO property)
        zero_coefs = sum(1 for score in result.importance_scores if score <= 1e-10)
        assert zero_coefs >= 0  # Could be 0 if alpha is small
    
    def test_lasso_selection_high_alpha(self):
        """Test LASSO with high alpha (should zero out most features)."""
        alpha = 10.0  # Very high regularization
        result = self.selector.lasso_selection(self.X, self.y, alpha=alpha)
        
        # With high alpha, most or all coefficients should be zero
        zero_coefs = sum(1 for score in result.importance_scores if score <= 1e-10)
        assert zero_coefs >= self.X.shape[1] // 2  # At least half should be zero
    
    def test_lasso_selection_stores_results(self):
        """Test that LASSO selection stores results internally."""
        result = self.selector.lasso_selection(self.X, self.y, alpha=0.1)
        
        # Check that results are stored
        assert 'lasso' in self.selector.selection_results
        stored_result = self.selector.selection_results['lasso']
        
        assert stored_result.method_name == result.method_name
        assert stored_result.feature_indices == result.feature_indices
        assert stored_result.importance_scores == result.importance_scores
    
    def test_lasso_path_analysis(self):
        """Test LASSO regularization path analysis."""
        analysis = self.selector.lasso_path_analysis(self.X, self.y, n_alphas=20)
        
        # Check analysis structure
        assert 'alphas' in analysis
        assert 'coefficients_path' in analysis
        assert 'feature_selection_path' in analysis
        assert 'sparsity_path' in analysis
        assert 'key_alphas' in analysis
        
        # Check alphas
        alphas = analysis['alphas']
        assert len(alphas) == 20
        assert all(alpha > 0 for alpha in alphas)
        assert alphas == sorted(alphas, reverse=True)  # Should be in descending order
        
        # Check coefficients path
        coefs_path = analysis['coefficients_path']
        assert len(coefs_path) == 20  # One for each alpha
        assert all(len(coefs) == self.X.shape[1] for coefs in coefs_path)
        
        # Check feature selection path
        selection_path = analysis['feature_selection_path']
        assert len(selection_path) == 20
        for path_point in selection_path:
            assert 'alpha' in path_point
            assert 'selected_features' in path_point
            assert 'n_selected' in path_point
            assert 'sparsity' in path_point
            assert 0 <= path_point['sparsity'] <= 1
        
        # Check key alphas
        key_alphas = analysis['key_alphas']
        assert 'min_alpha' in key_alphas
        assert 'max_alpha' in key_alphas
        assert key_alphas['min_alpha'] <= key_alphas['max_alpha']
    
    def test_compare_lasso_alphas(self):
        """Test comparison of LASSO results across different alphas."""
        alphas = [0.01, 0.1, 1.0]
        comparison = self.selector.compare_lasso_alphas(self.X, self.y, alphas)
        
        # Check comparison structure
        assert 'alphas' in comparison
        assert 'results' in comparison
        assert 'feature_stability' in comparison
        assert 'selection_overlap' in comparison
        
        # Check alphas
        assert comparison['alphas'] == alphas
        
        # Check results for each alpha
        results = comparison['results']
        assert len(results) == len(alphas)
        
        for i, result in enumerate(results):
            assert result['alpha'] == alphas[i]
            assert 'n_selected' in result
            assert 'selected_features' in result
            assert 'max_coefficient' in result
            assert 'mean_coefficient' in result
            assert result['n_selected'] >= 0
        
        # Check that higher alpha generally leads to fewer selected features
        n_selected_values = [r['n_selected'] for r in results]
        # Should generally decrease with increasing alpha (though not strictly)
        assert n_selected_values[0] >= n_selected_values[-1]
        
        # Check feature stability analysis
        if self.feature_names:
            stability = comparison['feature_stability']
            assert len(stability) == len(self.feature_names)
            
            for feature_name, stats in stability.items():
                assert 'selection_count' in stats
                assert 'selection_frequency' in stats
                assert 0 <= stats['selection_count'] <= len(alphas)
                assert 0 <= stats['selection_frequency'] <= 1
    
    def test_lasso_feature_importance_analysis(self):
        """Test detailed LASSO feature importance analysis."""
        analysis = self.selector.lasso_feature_importance_analysis(self.X, self.y, alpha=0.1)
        
        # Check analysis structure
        assert 'coefficient_statistics' in analysis
        assert 'feature_groups' in analysis
        assert 'selection_summary' in analysis
        
        # Check coefficient statistics
        stats = analysis['coefficient_statistics']
        assert 'mean_abs_coef' in stats
        assert 'median_abs_coef' in stats
        assert 'max_abs_coef' in stats
        assert 'std_abs_coef' in stats
        assert 'zero_coefficients' in stats
        assert 'non_zero_coefficients' in stats
        
        # Validate statistics
        assert stats['mean_abs_coef'] >= 0
        assert stats['max_abs_coef'] >= stats['mean_abs_coef']
        assert stats['zero_coefficients'] + stats['non_zero_coefficients'] == self.X.shape[1]
        
        # Check feature groups
        groups = analysis['feature_groups']
        assert 'highly_important' in groups
        assert 'moderately_important' in groups
        assert 'weakly_important' in groups
        assert 'not_selected' in groups
        
        # Check that all features are categorized
        total_categorized = (len(groups['highly_important']) + 
                           len(groups['moderately_important']) + 
                           len(groups['weakly_important']) + 
                           len(groups['not_selected']))
        assert total_categorized == self.X.shape[1]
        
        # Check selection summary
        summary = analysis['selection_summary']
        assert 'total_features' in summary
        assert 'selected_features' in summary
        assert 'selection_rate' in summary
        assert 'alpha_used' in summary
        
        assert summary['total_features'] == self.X.shape[1]
        assert 0 <= summary['selected_features'] <= summary['total_features']
        assert 0 <= summary['selection_rate'] <= 1
    
    def test_lasso_selection_error_handling(self):
        """Test error handling in LASSO selection."""
        # Create problematic data (all constant features)
        X_bad = np.ones((50, 3))  # All constant features
        y_bad = np.random.normal(0, 1, 50)
        
        result = self.selector.lasso_selection(X_bad, y_bad, alpha=0.1)
        
        # Should return empty result on failure
        assert result.method_name == 'lasso'
        assert len(result.feature_indices) == 0
        assert len(result.importance_scores) == 0
        assert len(result.feature_names) == 0
        assert result.execution_time > 0
    
    def test_lasso_with_perfect_correlation(self):
        """Test LASSO with perfectly correlated features."""
        # Create data where one feature is perfect linear combination of others
        X_corr = self.X.copy()
        X_corr[:, -1] = X_corr[:, 0] + X_corr[:, 1]  # Perfect linear combination
        
        selector = FeatureSelector()
        selector.set_feature_names([f'feature_{i}' for i in range(X_corr.shape[1])])
        
        result = selector.lasso_selection(X_corr, self.y, alpha=0.1)
        
        # Should handle multicollinearity gracefully
        assert isinstance(result, FeatureImportanceResult)
        assert len(result.importance_scores) == X_corr.shape[1]
    
    def test_lasso_different_alpha_ranges(self):
        """Test LASSO with different ranges of alpha values."""
        # Test very small alpha (should select most features)
        result_small = self.selector.lasso_selection(self.X, self.y, alpha=1e-6)
        selected_small = sum(1 for score in result_small.importance_scores if score > 1e-10)
        
        # Test medium alpha
        result_medium = self.selector.lasso_selection(self.X, self.y, alpha=0.1)
        selected_medium = sum(1 for score in result_medium.importance_scores if score > 1e-10)
        
        # Test large alpha (should select fewer features)
        result_large = self.selector.lasso_selection(self.X, self.y, alpha=1.0)
        selected_large = sum(1 for score in result_large.importance_scores if score > 1e-10)
        
        # Generally, smaller alpha should select more features
        assert selected_small >= selected_medium >= selected_large
    
    def test_lasso_path_analysis_error_handling(self):
        """Test error handling in LASSO path analysis."""
        # Create problematic data
        X_bad = np.full((10, 3), np.nan)
        y_bad = np.full(10, np.nan)
        
        analysis = self.selector.lasso_path_analysis(X_bad, y_bad)
        
        # Should return empty dict on failure
        assert analysis == {}
    
    def test_tree_importance_selection_random_forest(self):
        """Test RandomForest feature importance selection."""
        result = self.selector.tree_importance_selection(
            self.X, self.y, model_type='random_forest', k=3, n_estimators=10
        )
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'tree_random_forest'
        assert len(result.feature_indices) == self.X.shape[1]
        assert len(result.importance_scores) == self.X.shape[1]
        assert len(result.feature_names) == self.X.shape[1]
        assert result.execution_time > 0
        
        # Check that features are sorted by importance
        scores = result.importance_scores
        assert all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
        
        # Check that all scores are non-negative
        assert all(score >= 0 for score in scores)
        
        # Check tree-specific attributes
        assert hasattr(result, 'model_type')
        assert hasattr(result, 'n_estimators')
        assert hasattr(result, 'model_score')
        assert result.model_type == 'random_forest'
        assert result.n_estimators == 10
    
    def test_tree_importance_selection_xgboost(self):
        """Test XGBoost feature importance selection."""
        result = self.selector.tree_importance_selection(
            self.X, self.y, model_type='xgboost', k=3, n_estimators=10
        )
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'tree_xgboost'
        assert len(result.feature_indices) == self.X.shape[1]
        assert len(result.importance_scores) == self.X.shape[1]
        assert result.model_type == 'xgboost'
        assert result.n_estimators == 10
        
        # Check that features are sorted by importance
        scores = result.importance_scores
        assert all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
        
        # Check that all scores are non-negative
        assert all(score >= 0 for score in scores)
    
    def test_tree_importance_selection_invalid_model(self):
        """Test error handling for invalid tree model type."""
        with pytest.raises(ValueError, match="Invalid model_type 'invalid'"):
            self.selector.tree_importance_selection(self.X, self.y, model_type='invalid')
    
    def test_tree_importance_selection_all_features(self):
        """Test tree importance selection returning all features."""
        result = self.selector.tree_importance_selection(
            self.X, self.y, model_type='random_forest', k=0, n_estimators=10
        )
        
        # Should return all features
        assert len(result.feature_indices) == self.X.shape[1]
        assert len(result.importance_scores) == self.X.shape[1]
    
    def test_tree_importance_selection_stores_results(self):
        """Test that tree importance selection stores results internally."""
        result = self.selector.tree_importance_selection(
            self.X, self.y, model_type='random_forest', k=3, n_estimators=10
        )
        
        # Check that results are stored
        assert 'tree_random_forest' in self.selector.selection_results
        stored_result = self.selector.selection_results['tree_random_forest']
        
        assert stored_result.method_name == result.method_name
        assert stored_result.feature_indices == result.feature_indices
        assert stored_result.importance_scores == result.importance_scores
    
    def test_compare_tree_models(self):
        """Test comparison between RandomForest and XGBoost."""
        comparison = self.selector.compare_tree_models(
            self.X, self.y, k=3, n_estimators=10
        )
        
        # Check comparison structure
        assert 'random_forest' in comparison
        assert 'xgboost' in comparison
        assert 'overlap' in comparison
        assert 'differences' in comparison
        assert 'importance_correlation' in comparison
        
        # Check RandomForest results
        rf_results = comparison['random_forest']
        assert 'top_features' in rf_results
        assert 'scores' in rf_results
        assert 'model_score' in rf_results
        assert len(rf_results['top_features']) == 3
        assert len(rf_results['scores']) == 3
        
        # Check XGBoost results
        xgb_results = comparison['xgboost']
        assert 'top_features' in xgb_results
        assert 'scores' in xgb_results
        assert 'model_score' in xgb_results
        assert len(xgb_results['top_features']) == 3
        assert len(xgb_results['scores']) == 3
        
        # Check overlap analysis
        overlap = comparison['overlap']
        assert 'common_features' in overlap
        assert 'overlap_count' in overlap
        assert 'overlap_percentage' in overlap
        assert 0 <= overlap['overlap_count'] <= 3
        assert 0 <= overlap['overlap_percentage'] <= 100
        
        # Check importance correlation
        assert -1 <= comparison['importance_correlation'] <= 1
    
    def test_analyze_tree_importance_stability(self):
        """Test tree importance stability analysis."""
        analysis = self.selector.analyze_tree_importance_stability(
            self.X, self.y, model_type='random_forest', n_runs=3, k=3
        )
        
        # Check analysis structure
        assert 'stability_summary' in analysis
        assert 'feature_stability' in analysis
        assert 'importance_statistics' in analysis
        assert 'most_stable_features' in analysis
        
        # Check stability summary
        summary = analysis['stability_summary']
        assert summary['n_runs'] == 3
        assert summary['model_type'] == 'random_forest'
        assert summary['k_features'] == 3
        assert 0 <= summary['mean_overlap_rate'] <= 1
        
        # Check feature stability
        stability = analysis['feature_stability']
        assert len(stability) == self.X.shape[1]
        
        for feature_name, stats in stability.items():
            assert 'selection_count' in stats
            assert 'selection_frequency' in stats
            assert 'stability_score' in stats
            assert 0 <= stats['selection_count'] <= 3
            assert 0 <= stats['selection_frequency'] <= 1
        
        # Check importance statistics
        importance_stats = analysis['importance_statistics']
        assert len(importance_stats) == self.X.shape[1]
        
        for feature_name, stats in importance_stats.items():
            assert 'mean_importance' in stats
            assert 'std_importance' in stats
            assert 'min_importance' in stats
            assert 'max_importance' in stats
            assert 'cv_importance' in stats
            assert stats['mean_importance'] >= 0
            assert stats['std_importance'] >= 0
        
        # Check most stable features
        stable_features = analysis['most_stable_features']
        assert len(stable_features) == 3
        
        for feature_info in stable_features:
            assert 'feature' in feature_info
            assert 'selection_frequency' in feature_info
            assert 'mean_importance' in feature_info
            assert 'importance_cv' in feature_info
    
    def test_tree_hyperparameter_sensitivity(self):
        """Test tree hyperparameter sensitivity analysis."""
        # Test with small parameter ranges for speed
        param_ranges = {
            'n_estimators': [5, 10],
            'max_depth': [None, 5]
        }
        
        analysis = self.selector.tree_hyperparameter_sensitivity(
            self.X, self.y, model_type='random_forest', param_ranges=param_ranges
        )
        
        # Check analysis structure
        assert 'model_type' in analysis
        assert 'parameter_sensitivity' in analysis
        assert 'overall_sensitivity' in analysis
        assert 'most_sensitive_param' in analysis
        
        assert analysis['model_type'] == 'random_forest'
        assert 0 <= analysis['overall_sensitivity'] <= 1
        
        # Check parameter sensitivity results
        param_sensitivity = analysis['parameter_sensitivity']
        assert 'n_estimators' in param_sensitivity
        assert 'max_depth' in param_sensitivity
        
        for param_name, results in param_sensitivity.items():
            assert 'param_values' in results
            assert 'results' in results
            assert 'mean_correlation' in results
            assert 'min_correlation' in results
            assert 'sensitivity_score' in results
            
            assert -1 <= results['mean_correlation'] <= 1
            assert -1 <= results['min_correlation'] <= 1
            assert 0 <= results['sensitivity_score'] <= 1
    
    def test_tree_importance_selection_with_kwargs(self):
        """Test tree importance selection with additional parameters."""
        result = self.selector.tree_importance_selection(
            self.X, self.y, 
            model_type='random_forest', 
            k=3, 
            n_estimators=10,
            max_depth=5,
            min_samples_split=5
        )
        
        # Should complete successfully with additional parameters
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'tree_random_forest'
        assert len(result.importance_scores) == self.X.shape[1]
    
    def test_tree_importance_selection_error_handling(self):
        """Test error handling in tree importance selection."""
        # Create problematic data (all NaN)
        X_bad = np.full((10, 3), np.nan)
        y_bad = np.full(10, np.nan)
        
        result = self.selector.tree_importance_selection(
            X_bad, y_bad, model_type='random_forest', k=2, n_estimators=5
        )
        
        # Should return empty result on failure
        assert result.method_name == 'tree_random_forest'
        assert len(result.feature_indices) == 0
        assert len(result.importance_scores) == 0
        assert len(result.feature_names) == 0
        assert result.execution_time > 0
    
    def test_compare_tree_models_error_handling(self):
        """Test error handling in tree model comparison."""
        # Create problematic data
        X_bad = np.full((10, 3), np.nan)
        y_bad = np.full(10, np.nan)
        
        comparison = self.selector.compare_tree_models(X_bad, y_bad, k=2, n_estimators=5)
        
        # Should return empty dict on failure
        assert comparison == {}
    
    def test_tree_importance_different_estimators(self):
        """Test tree importance with different numbers of estimators."""
        # Test with few estimators
        result_few = self.selector.tree_importance_selection(
            self.X, self.y, model_type='random_forest', k=3, n_estimators=5
        )
        
        # Test with more estimators
        result_many = self.selector.tree_importance_selection(
            self.X, self.y, model_type='random_forest', k=3, n_estimators=20
        )
        
        # Both should complete successfully
        assert isinstance(result_few, FeatureImportanceResult)
        assert isinstance(result_many, FeatureImportanceResult)
        assert result_few.n_estimators == 5
        assert result_many.n_estimators == 20
        
        # More estimators might give more stable results, but both should be valid
        assert len(result_few.importance_scores) == len(result_many.importance_scores)
    
    def test_tree_importance_xgboost_specific_params(self):
        """Test XGBoost with XGBoost-specific parameters."""
        result = self.selector.tree_importance_selection(
            self.X, self.y, 
            model_type='xgboost', 
            k=3, 
            n_estimators=10,
            learning_rate=0.1,
            max_depth=3
        )
        
        # Should complete successfully with XGBoost-specific parameters
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'tree_xgboost'
        assert result.model_type == 'xgboost'
    
    def test_shap_selection_with_tree_model(self):
        """Test SHAP feature selection with tree model."""
        result = self.selector.shap_selection(
            self.X, self.y, model_type='tree', k=3, sample_size=50
        )
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'shap'
        assert len(result.feature_indices) == self.X.shape[1]
        assert len(result.importance_scores) == self.X.shape[1]
        assert len(result.feature_names) == self.X.shape[1]
        assert result.execution_time > 0
        
        # Check that features are sorted by importance
        scores = result.importance_scores
        assert all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
        
        # Check that all scores are non-negative (absolute SHAP values)
        assert all(score >= 0 for score in scores)
        
        # Check SHAP-specific attributes
        assert hasattr(result, 'model_type')
        assert hasattr(result, 'shap_values')
        assert hasattr(result, 'sample_size')
        assert hasattr(result, 'explainer_type')
        assert result.model_type == 'tree'
        assert result.sample_size == 50
    
    def test_shap_selection_with_linear_model(self):
        """Test SHAP feature selection with linear model."""
        result = self.selector.shap_selection(
            self.X, self.y, model_type='linear', k=3, sample_size=50
        )
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'shap'
        assert result.model_type == 'linear'
        assert len(result.importance_scores) == self.X.shape[1]
        
        # Check that features are sorted by importance
        scores = result.importance_scores
        assert all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
    
    def test_shap_selection_with_pretrained_model(self):
        """Test SHAP selection with pre-trained model."""
        from sklearn.ensemble import RandomForestRegressor
        
        # Train a model
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(self.X, self.y)
        
        result = self.selector.shap_selection(
            self.X, self.y, model=model, k=3, sample_size=50
        )
        
        # Should complete successfully with pre-trained model
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'shap'
        assert len(result.importance_scores) == self.X.shape[1]
    
    def test_shap_selection_all_features(self):
        """Test SHAP selection returning all features."""
        result = self.selector.shap_selection(
            self.X, self.y, model_type='tree', k=0, sample_size=50
        )
        
        # Should return all features
        assert len(result.feature_indices) == self.X.shape[1]
        assert len(result.importance_scores) == self.X.shape[1]
    
    def test_shap_selection_stores_results(self):
        """Test that SHAP selection stores results internally."""
        result = self.selector.shap_selection(
            self.X, self.y, model_type='tree', k=3, sample_size=50
        )
        
        # Check that results are stored
        assert 'shap' in self.selector.selection_results
        stored_result = self.selector.selection_results['shap']
        
        assert stored_result.method_name == result.method_name
        assert stored_result.feature_indices == result.feature_indices
        assert stored_result.importance_scores == result.importance_scores
    
    def test_analyze_shap_feature_interactions(self):
        """Test SHAP feature interaction analysis."""
        analysis = self.selector.analyze_shap_feature_interactions(
            self.X, self.y, top_k=3, sample_size=50
        )
        
        # Check analysis structure
        assert 'top_interactions' in analysis
        assert 'main_effects' in analysis
        assert 'interaction_matrix' in analysis
        assert 'sample_size' in analysis
        assert 'total_interactions_analyzed' in analysis
        
        # Check top interactions
        top_interactions = analysis['top_interactions']
        assert len(top_interactions) == 3
        
        for interaction in top_interactions:
            assert 'feature_i' in interaction
            assert 'feature_j' in interaction
            assert 'feature_i_idx' in interaction
            assert 'feature_j_idx' in interaction
            assert 'interaction_strength' in interaction
            assert interaction['interaction_strength'] >= 0
        
        # Check main effects
        main_effects = analysis['main_effects']
        assert len(main_effects) == 3
        
        for effect in main_effects:
            assert 'feature' in effect
            assert 'feature_idx' in effect
            assert 'main_effect' in effect
            assert effect['main_effect'] >= 0
        
        # Check interaction matrix
        interaction_matrix = analysis['interaction_matrix']
        assert len(interaction_matrix) == self.X.shape[1]
        assert len(interaction_matrix[0]) == self.X.shape[1]
        
        # Check sample size
        assert analysis['sample_size'] == 50
    
    def test_compare_shap_with_other_methods(self):
        """Test comparison of SHAP with other feature selection methods."""
        comparison = self.selector.compare_shap_with_other_methods(
            self.X, self.y, k=3
        )
        
        # Check comparison structure
        assert 'shap_top_features' in comparison
        assert 'method_comparisons' in comparison
        assert 'summary' in comparison
        
        # Check SHAP top features
        shap_features = comparison['shap_top_features']
        assert len(shap_features) == 3
        
        # Check method comparisons (should have at least some methods)
        method_comparisons = comparison['method_comparisons']
        assert len(method_comparisons) > 0
        
        for method_name, comp_results in method_comparisons.items():
            assert 'overlap_count' in comp_results
            assert 'overlap_percentage' in comp_results
            assert 'shap_only' in comp_results
            assert 'method_only' in comp_results
            assert 'importance_correlation' in comp_results
            
            assert 0 <= comp_results['overlap_count'] <= 3
            assert 0 <= comp_results['overlap_percentage'] <= 100
            assert -1 <= comp_results['importance_correlation'] <= 1
        
        # Check summary
        summary = comparison['summary']
        assert 'average_overlap_percentage' in summary
        assert 'average_importance_correlation' in summary
        assert 'most_similar_method' in summary
        assert 'least_similar_method' in summary
        assert 'methods_compared' in summary
        
        assert 0 <= summary['average_overlap_percentage'] <= 100
        assert -1 <= summary['average_importance_correlation'] <= 1
        assert summary['methods_compared'] == len(method_comparisons)
    
    def test_analyze_shap_feature_contributions(self):
        """Test detailed SHAP feature contribution analysis."""
        analysis = self.selector.analyze_shap_feature_contributions(
            self.X, self.y, sample_size=50
        )
        
        # Check analysis structure
        assert 'contribution_statistics' in analysis
        assert 'feature_impact_analysis' in analysis
        assert 'contribution_distribution' in analysis
        assert 'overall_statistics' in analysis
        assert 'top_impact_features' in analysis
        
        # Check contribution statistics
        contrib_stats = analysis['contribution_statistics']
        assert len(contrib_stats) == self.X.shape[1]
        
        for feature_name, stats in contrib_stats.items():
            assert 'mean_contribution' in stats
            assert 'mean_abs_contribution' in stats
            assert 'std_contribution' in stats
            assert 'min_contribution' in stats
            assert 'max_contribution' in stats
            assert 'positive_contributions' in stats
            assert 'negative_contributions' in stats
            assert 'zero_contributions' in stats
            
            # Validate statistics
            assert stats['mean_abs_contribution'] >= 0
            assert stats['std_contribution'] >= 0
            assert stats['positive_contributions'] >= 0
            assert stats['negative_contributions'] >= 0
            assert stats['zero_contributions'] >= 0
        
        # Check feature impact analysis
        impact_analysis = analysis['feature_impact_analysis']
        assert len(impact_analysis) == self.X.shape[1]
        
        for feature_name, impact in impact_analysis.items():
            assert 'total_abs_impact' in impact
            assert 'positive_impact' in impact
            assert 'negative_impact' in impact
            assert 'net_impact' in impact
            assert 'impact_ratio' in impact
            
            assert impact['total_abs_impact'] >= 0
            assert impact['positive_impact'] >= 0
            assert impact['negative_impact'] >= 0
        
        # Check top impact features
        top_features = analysis['top_impact_features']
        assert len(top_features) <= 10
        
        for feature_info in top_features:
            assert 'feature' in feature_info
            assert 'total_abs_impact' in feature_info
            assert 'impact_percentage' in feature_info
            assert feature_info['total_abs_impact'] >= 0
            assert 0 <= feature_info['impact_percentage'] <= 100
    
    def test_shap_selection_error_handling(self):
        """Test error handling in SHAP selection."""
        # Create problematic data (all constant features)
        X_bad = np.ones((50, 3))  # All constant features
        y_bad = np.random.normal(0, 1, 50)
        
        result = self.selector.shap_selection(
            X_bad, y_bad, model_type='tree', k=2, sample_size=20
        )
        
        # Should return empty result on failure
        assert result.method_name == 'shap'
        assert len(result.feature_indices) == 0
        assert len(result.importance_scores) == 0
        assert len(result.feature_names) == 0
        assert result.execution_time > 0
    
    def test_shap_interaction_analysis_error_handling(self):
        """Test error handling in SHAP interaction analysis."""
        # Create problematic data
        X_bad = np.full((10, 3), np.nan)
        y_bad = np.full(10, np.nan)
        
        analysis = self.selector.analyze_shap_feature_interactions(
            X_bad, y_bad, top_k=2, sample_size=10
        )
        
        # Should return empty dict on failure
        assert analysis == {}
    
    def test_shap_with_small_sample_size(self):
        """Test SHAP with very small sample size."""
        result = self.selector.shap_selection(
            self.X, self.y, model_type='tree', k=3, sample_size=10
        )
        
        # Should handle small sample size gracefully
        assert isinstance(result, FeatureImportanceResult)
        assert result.sample_size == 10
        assert len(result.importance_scores) == self.X.shape[1]
    
    def test_shap_without_sample_size_limit(self):
        """Test SHAP without sample size limitation."""
        result = self.selector.shap_selection(
            self.X, self.y, model_type='tree', k=3, sample_size=None
        )
        
        # Should use all samples
        assert isinstance(result, FeatureImportanceResult)
        assert result.sample_size == len(self.X)
    
    def test_compare_shap_methods_empty_results(self):
        """Test SHAP method comparison when other methods fail."""
        # Create data that might cause other methods to fail
        X_problematic = np.column_stack([
            np.ones(100),  # Constant feature
            self.X[:100, 1:3]  # Some valid features
        ])
        y_problematic = self.y[:100]
        
        selector = FeatureSelector()
        selector.set_feature_names(['constant', 'feature_1', 'feature_2'])
        
        comparison = selector.compare_shap_with_other_methods(
            X_problematic, y_problematic, k=2
        )
        
        # Should handle partial failures gracefully
        assert 'shap_top_features' in comparison
        assert 'method_comparisons' in comparison
        assert 'summary' in comparison
    
    def test_aggregate_selections_rank_aggregation(self):
        """Test feature selection aggregation using rank aggregation."""
        # First run multiple selection methods to populate results
        self.selector.correlation_selection(self.X, self.y, threshold=0.0)
        self.selector.mutual_info_selection(self.X, self.y, k=0)
        self.selector.tree_importance_selection(self.X, self.y, 'random_forest', k=0, n_estimators=10)
        
        # Test rank aggregation
        result = self.selector.aggregate_selections(method='rank_aggregation', k=3)
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'aggregated'
        assert len(result.feature_indices) == self.X.shape[1]
        assert len(result.importance_scores) == self.X.shape[1]
        assert len(result.feature_names) == self.X.shape[1]
        assert result.execution_time > 0
        
        # Check aggregation-specific attributes
        assert hasattr(result, 'aggregation_method')
        assert hasattr(result, 'methods_used')
        assert hasattr(result, 'n_methods')
        assert result.aggregation_method == 'rank_aggregation'
        assert len(result.methods_used) >= 3
        assert result.n_methods >= 3
        
        # Check that features are sorted by aggregated scores
        scores = result.importance_scores
        assert all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
    
    def test_aggregate_selections_score_aggregation(self):
        """Test feature selection aggregation using score aggregation."""
        # Run multiple selection methods
        self.selector.correlation_selection(self.X, self.y, threshold=0.0)
        self.selector.lasso_selection(self.X, self.y, alpha=0.1)
        
        result = self.selector.aggregate_selections(method='score_aggregation', k=3)
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'aggregated'
        assert result.aggregation_method == 'score_aggregation'
        assert len(result.importance_scores) == self.X.shape[1]
    
    def test_aggregate_selections_voting(self):
        """Test feature selection aggregation using voting."""
        # Run multiple selection methods
        self.selector.correlation_selection(self.X, self.y, threshold=0.0)
        self.selector.mutual_info_selection(self.X, self.y, k=0)
        
        result = self.selector.aggregate_selections(method='voting', k=3)
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'aggregated'
        assert result.aggregation_method == 'voting'
        
        # Voting scores should be integers (vote counts)
        scores = result.importance_scores
        assert all(isinstance(score, (int, float)) for score in scores)
    
    def test_aggregate_selections_weighted_voting(self):
        """Test feature selection aggregation using weighted voting."""
        # Run multiple selection methods
        self.selector.correlation_selection(self.X, self.y, threshold=0.0)
        self.selector.tree_importance_selection(self.X, self.y, 'random_forest', k=0, n_estimators=10)
        
        # Define weights
        weights = {
            'correlation_pearson': 2.0,
            'tree_random_forest': 1.0
        }
        
        result = self.selector.aggregate_selections(
            method='weighted_voting', weights=weights, k=3
        )
        
        # Check result structure
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'aggregated'
        assert result.aggregation_method == 'weighted_voting'
        assert hasattr(result, 'weights_used')
        assert result.weights_used == weights
    
    def test_aggregate_selections_custom_selections(self):
        """Test aggregation with custom selection dictionary."""
        # Define custom selections
        custom_selections = {
            'method1': [2, 1, 0, 3, 4],  # feature_2 is top
            'method2': [1, 2, 3, 0, 4],  # feature_1 is top
            'method3': [2, 0, 1, 4, 3]   # feature_2 is top
        }
        
        result = self.selector.aggregate_selections(
            selections=custom_selections, method='voting', k=3
        )
        
        # Check that aggregation worked with custom selections
        assert isinstance(result, FeatureImportanceResult)
        assert result.method_name == 'aggregated'
        assert len(result.methods_used) == 3
        
        # feature_2 should have highest score (appears first in 2/3 methods)
        top_feature_idx = result.feature_indices[0]
        assert top_feature_idx == 2
    
    def test_aggregate_selections_invalid_method(self):
        """Test error handling for invalid aggregation method."""
        # Run a selection method first
        self.selector.correlation_selection(self.X, self.y, threshold=0.0)
        
        with pytest.raises(ValueError, match="Invalid aggregation method 'invalid'"):
            self.selector.aggregate_selections(method='invalid')
    
    def test_aggregate_selections_no_results(self):
        """Test aggregation when no selection results are available."""
        # Clear any existing results
        self.selector.selection_results = {}
        
        result = self.selector.aggregate_selections(method='voting', k=3)
        
        # Should return empty result
        assert result.method_name == 'aggregated'
        assert len(result.feature_indices) == 0
        assert len(result.importance_scores) == 0
        assert len(result.feature_names) == 0
    
    def test_analyze_method_agreement(self):
        """Test analysis of agreement between feature selection methods."""
        # Run multiple selection methods
        self.selector.correlation_selection(self.X, self.y, threshold=0.0)
        self.selector.mutual_info_selection(self.X, self.y, k=0)
        self.selector.lasso_selection(self.X, self.y, alpha=0.1)
        
        analysis = self.selector.analyze_method_agreement(k=3)
        
        # Check analysis structure
        assert 'pairwise_agreements' in analysis
        assert 'feature_consensus' in analysis
        assert 'consensus_features' in analysis
        assert 'agreement_statistics' in analysis
        assert 'methods_analyzed' in analysis
        assert 'n_methods' in analysis
        
        # Check pairwise agreements
        pairwise = analysis['pairwise_agreements']
        assert len(pairwise) > 0
        
        for agreement_key, agreement_data in pairwise.items():
            assert 'intersection_count' in agreement_data
            assert 'jaccard_similarity' in agreement_data
            assert 'overlap_percentage' in agreement_data
            assert 0 <= agreement_data['jaccard_similarity'] <= 1
            assert 0 <= agreement_data['overlap_percentage'] <= 100
        
        # Check feature consensus
        consensus = analysis['feature_consensus']
        assert len(consensus) > 0
        
        for feature_name, consensus_info in consensus.items():
            assert 'feature_idx' in consensus_info
            assert 'votes' in consensus_info
            assert 'consensus_score' in consensus_info
            assert consensus_info['votes'] > 0
            assert 0 <= consensus_info['consensus_score'] <= 1
        
        # Check agreement statistics
        stats = analysis['agreement_statistics']
        assert 'mean_jaccard_similarity' in stats
        assert 'mean_overlap_percentage' in stats
        assert 'n_consensus_features' in stats
        assert 'consensus_rate' in stats
        assert 0 <= stats['mean_jaccard_similarity'] <= 1
        assert 0 <= stats['consensus_rate'] <= 1
        
        # Check methods analyzed
        assert analysis['n_methods'] >= 3
        assert len(analysis['methods_analyzed']) >= 3
    
    def test_get_robust_feature_ranking(self):
        """Test robust feature ranking based on method agreement."""
        # Run multiple selection methods
        self.selector.correlation_selection(self.X, self.y, threshold=0.0)
        self.selector.mutual_info_selection(self.X, self.y, k=0)
        self.selector.tree_importance_selection(self.X, self.y, 'random_forest', k=0, n_estimators=10)
        
        ranking = self.selector.get_robust_feature_ranking(k=3, min_methods=2)
        
        # Check ranking structure
        assert 'robust_features' in ranking
        assert 'aggregation_method' in ranking
        assert 'min_methods_required' in ranking
        assert 'total_methods_available' in ranking
        assert 'features_meeting_criteria' in ranking
        assert 'robustness_statistics' in ranking
        
        # Check robust features
        robust_features = ranking['robust_features']
        assert len(robust_features) <= 3
        
        for feature_info in robust_features:
            assert 'feature' in feature_info
            assert 'feature_idx' in feature_info
            assert 'votes' in feature_info
            assert 'consensus_score' in feature_info
            assert 'aggregated_score' in feature_info
            assert 'robustness_score' in feature_info
            
            # Check that feature meets minimum methods requirement
            assert feature_info['votes'] >= 2
            assert 0 <= feature_info['consensus_score'] <= 1
            assert feature_info['robustness_score'] >= 0
        
        # Check that features are sorted by robustness score
        if len(robust_features) > 1:
            robustness_scores = [f['robustness_score'] for f in robust_features]
            assert all(robustness_scores[i] >= robustness_scores[i+1] 
                      for i in range(len(robustness_scores)-1))
        
        # Check statistics
        stats = ranking['robustness_statistics']
        assert 'mean_consensus_score' in stats
        assert 'mean_votes' in stats
        assert 'min_votes' in stats
        assert 'max_votes' in stats
        
        if robust_features:
            assert stats['min_votes'] >= 2  # Should meet minimum requirement
            assert stats['max_votes'] <= ranking['total_methods_available']
    
    def test_analyze_method_agreement_insufficient_methods(self):
        """Test method agreement analysis with insufficient methods."""
        # Run only one method
        self.selector.correlation_selection(self.X, self.y, threshold=0.0)
        
        analysis = self.selector.analyze_method_agreement(k=3)
        
        # Should return empty dict
        assert analysis == {}
    
    def test_aggregate_selections_stores_results(self):
        """Test that aggregation stores results internally."""
        # Run multiple methods
        self.selector.correlation_selection(self.X, self.y, threshold=0.0)
        self.selector.mutual_info_selection(self.X, self.y, k=0)
        
        result = self.selector.aggregate_selections(method='voting', k=3)
        
        # Check that aggregated results are stored
        assert 'aggregated' in self.selector.selection_results
        stored_result = self.selector.selection_results['aggregated']
        
        assert stored_result.method_name == result.method_name
        assert stored_result.feature_indices == result.feature_indices
        assert stored_result.importance_scores == result.importance_scores
    
    def test_aggregation_with_different_feature_counts(self):
        """Test aggregation when methods return different numbers of features."""
        # Create custom selections with different lengths
        custom_selections = {
            'method1': [0, 1, 2],        # 3 features
            'method2': [1, 0, 2, 3, 4],  # 5 features
            'method3': [2, 1]            # 2 features
        }
        
        result = self.selector.aggregate_selections(
            selections=custom_selections, method='voting', k=3
        )
        
        # Should handle different lengths gracefully
        assert isinstance(result, FeatureImportanceResult)
        assert len(result.feature_indices) == 5  # Should include all unique features
        
        # Features that appear in more methods should have higher scores
        feature_0_idx = result.feature_indices.index(0)
        feature_2_idx = result.feature_indices.index(2)
        
        # Both feature_0 and feature_2 appear in 2 methods, so should have same score
        assert result.importance_scores[feature_0_idx] == result.importance_scores[feature_2_idx]