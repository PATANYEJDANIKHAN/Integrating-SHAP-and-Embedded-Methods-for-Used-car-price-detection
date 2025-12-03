"""
Configuration classes and constants for the car price feature selection module.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any
import logging


@dataclass
class AnalysisConfig:
    """Configuration for the feature selection analysis."""
    
    # Data preprocessing
    missing_value_strategy: str = 'median'
    categorical_encoding: str = 'onehot'
    scaling_method: str = 'standard'
    
    # Feature selection
    correlation_threshold: float = 0.1
    mutual_info_k: int = 20
    lasso_alpha: float = 0.01
    tree_importance_k: int = 20
    shap_k: int = 20
    
    # Model comparison
    cv_folds: int = 5
    feature_subset_sizes: List[int] = field(default_factory=lambda: [5, 10, 15, 20])
    
    # Neural network
    hidden_layers: List[int] = field(default_factory=lambda: [64, 32, 16])
    dropout_rate: float = 0.2
    learning_rate: float = 0.001
    epochs: int = 100
    batch_size: int = 32
    
    # Output settings
    output_dir: str = 'results'
    save_plots: bool = True
    plot_format: str = 'png'
    plot_dpi: int = 300
    
    # Logging
    log_level: str = 'INFO'
    
    def __post_init__(self):
        """Validate configuration parameters."""
        self._validate_config()
    
    def _validate_config(self):
        """Validate configuration parameters and raise errors for invalid values."""
        # Validate missing value strategy
        valid_missing_strategies = ['drop', 'mean', 'median', 'mode']
        if self.missing_value_strategy not in valid_missing_strategies:
            raise ValueError(f"missing_value_strategy must be one of {valid_missing_strategies}")
        
        # Validate categorical encoding
        valid_encodings = ['onehot', 'label', 'target']
        if self.categorical_encoding not in valid_encodings:
            raise ValueError(f"categorical_encoding must be one of {valid_encodings}")
        
        # Validate scaling method
        valid_scaling = ['standard', 'minmax', 'robust']
        if self.scaling_method not in valid_scaling:
            raise ValueError(f"scaling_method must be one of {valid_scaling}")
        
        # Validate numeric parameters
        if self.correlation_threshold < 0 or self.correlation_threshold > 1:
            raise ValueError("correlation_threshold must be between 0 and 1")
        
        if self.lasso_alpha <= 0:
            raise ValueError("lasso_alpha must be positive")
        
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be at least 2")
        
        if self.dropout_rate < 0 or self.dropout_rate >= 1:
            raise ValueError("dropout_rate must be between 0 and 1")
        
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        
        # Validate lists
        if not self.feature_subset_sizes or any(size <= 0 for size in self.feature_subset_sizes):
            raise ValueError("feature_subset_sizes must contain positive integers")
        
        if not self.hidden_layers or any(size <= 0 for size in self.hidden_layers):
            raise ValueError("hidden_layers must contain positive integers")


@dataclass
class FeatureImportanceResult:
    """Result from a feature importance calculation method."""
    method_name: str
    feature_indices: List[int]
    importance_scores: List[float]
    feature_names: List[str]
    execution_time: float


@dataclass
class ModelPerformanceResult:
    """Result from model performance evaluation."""
    subset_name: str
    feature_count: int
    cv_rmse_mean: float
    cv_rmse_std: float
    cv_mae_mean: float
    cv_mae_std: float
    cv_r2_mean: float
    cv_r2_std: float
    training_time: float


# Constants
RANDOM_STATE = 42
MIN_SAMPLES_FOR_ANALYSIS = 100
MAX_FEATURES_FOR_CORRELATION = 1000

# Logging configuration
def setup_logging(log_level: str = 'INFO') -> logging.Logger:
    """Set up logging configuration."""
    logger = logging.getLogger('car_price_feature_selection')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger