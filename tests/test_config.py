"""Tests for configuration module."""

import pytest
from car_price_feature_selection.config import AnalysisConfig, setup_logging


class TestAnalysisConfig:
    """Test cases for AnalysisConfig class."""
    
    def test_default_config_creation(self):
        """Test that default configuration can be created successfully."""
        config = AnalysisConfig()
        assert config.missing_value_strategy == 'median'
        assert config.categorical_encoding == 'onehot'
        assert config.scaling_method == 'standard'
        assert config.cv_folds == 5
        assert len(config.hidden_layers) == 3
    
    def test_custom_config_creation(self):
        """Test that custom configuration parameters are set correctly."""
        config = AnalysisConfig(
            missing_value_strategy='mean',
            correlation_threshold=0.2,
            cv_folds=10
        )
        assert config.missing_value_strategy == 'mean'
        assert config.correlation_threshold == 0.2
        assert config.cv_folds == 10
    
    def test_invalid_missing_value_strategy(self):
        """Test that invalid missing value strategy raises ValueError."""
        with pytest.raises(ValueError, match="missing_value_strategy must be one of"):
            AnalysisConfig(missing_value_strategy='invalid')
    
    def test_invalid_categorical_encoding(self):
        """Test that invalid categorical encoding raises ValueError."""
        with pytest.raises(ValueError, match="categorical_encoding must be one of"):
            AnalysisConfig(categorical_encoding='invalid')
    
    def test_invalid_scaling_method(self):
        """Test that invalid scaling method raises ValueError."""
        with pytest.raises(ValueError, match="scaling_method must be one of"):
            AnalysisConfig(scaling_method='invalid')
    
    def test_invalid_correlation_threshold(self):
        """Test that invalid correlation threshold raises ValueError."""
        with pytest.raises(ValueError, match="correlation_threshold must be between 0 and 1"):
            AnalysisConfig(correlation_threshold=1.5)
        
        with pytest.raises(ValueError, match="correlation_threshold must be between 0 and 1"):
            AnalysisConfig(correlation_threshold=-0.1)
    
    def test_invalid_lasso_alpha(self):
        """Test that invalid lasso alpha raises ValueError."""
        with pytest.raises(ValueError, match="lasso_alpha must be positive"):
            AnalysisConfig(lasso_alpha=0)
        
        with pytest.raises(ValueError, match="lasso_alpha must be positive"):
            AnalysisConfig(lasso_alpha=-0.1)
    
    def test_invalid_cv_folds(self):
        """Test that invalid cv_folds raises ValueError."""
        with pytest.raises(ValueError, match="cv_folds must be at least 2"):
            AnalysisConfig(cv_folds=1)
    
    def test_invalid_dropout_rate(self):
        """Test that invalid dropout rate raises ValueError."""
        with pytest.raises(ValueError, match="dropout_rate must be between 0 and 1"):
            AnalysisConfig(dropout_rate=1.0)
        
        with pytest.raises(ValueError, match="dropout_rate must be between 0 and 1"):
            AnalysisConfig(dropout_rate=-0.1)
    
    def test_invalid_learning_rate(self):
        """Test that invalid learning rate raises ValueError."""
        with pytest.raises(ValueError, match="learning_rate must be positive"):
            AnalysisConfig(learning_rate=0)
    
    def test_invalid_feature_subset_sizes(self):
        """Test that invalid feature subset sizes raise ValueError."""
        with pytest.raises(ValueError, match="feature_subset_sizes must contain positive integers"):
            AnalysisConfig(feature_subset_sizes=[])
        
        with pytest.raises(ValueError, match="feature_subset_sizes must contain positive integers"):
            AnalysisConfig(feature_subset_sizes=[5, 0, 10])
    
    def test_invalid_hidden_layers(self):
        """Test that invalid hidden layers raise ValueError."""
        with pytest.raises(ValueError, match="hidden_layers must contain positive integers"):
            AnalysisConfig(hidden_layers=[])
        
        with pytest.raises(ValueError, match="hidden_layers must contain positive integers"):
            AnalysisConfig(hidden_layers=[64, 0, 16])


class TestLoggingSetup:
    """Test cases for logging setup function."""
    
    def test_setup_logging_default(self):
        """Test that logging can be set up with default level."""
        logger = setup_logging()
        assert logger.name == 'car_price_feature_selection'
        assert logger.level == 20  # INFO level
    
    def test_setup_logging_custom_level(self):
        """Test that logging can be set up with custom level."""
        logger = setup_logging('DEBUG')
        assert logger.level == 10  # DEBUG level
        
        logger = setup_logging('WARNING')
        assert logger.level == 30  # WARNING level