"""
Model comparison module for car price feature selection.

This module implements model training and evaluation on different feature subsets
to compare the effectiveness of various feature selection methods.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Union, Any
import logging
import time
from sklearn.model_selection import KFold, cross_val_score, cross_validate
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from .config import setup_logging, ModelPerformanceResult, RANDOM_STATE


class ModelComparator:
    """Trains and evaluates models on different feature subsets using cross-validation."""
    
    def __init__(self, log_level: str = 'INFO'):
        """Initialize ModelComparator with logging configuration."""
        self.logger = setup_logging(log_level)
        self.feature_names = None
        self.comparison_results = {}  # Store comparison results
        
    def set_feature_names(self, feature_names: List[str]) -> None:
        """Set feature names for the comparator."""
        self.feature_names = feature_names
        self.logger.info(f"Set feature names: {len(feature_names)} features")
    
    def create_feature_subsets(self, feature_rankings: Dict[str, List[int]], 
                             sizes: List[int] = None,
                             strategy: str = 'top_k') -> Dict[str, Dict[str, List[int]]]:
        """
        Create feature subsets based on selection rankings.
        
        Args:
            feature_rankings: Dictionary of method names to ranked feature indices
            sizes: List of subset sizes to create
            strategy: Strategy for subset creation ('top_k', 'threshold', 'percentile')
            
        Returns:
            Dict[str, Dict[str, List[int]]]: Nested dict of method -> size -> feature indices
        """
        if sizes is None:
            sizes = [5, 10, 15, 20]
        
        self.logger.info(f"Creating feature subsets using {strategy} strategy")
        self.logger.info(f"  - Subset sizes: {sizes}")
        self.logger.info(f"  - Methods: {list(feature_rankings.keys())}")
        
        subsets = {}
        
        for method_name, feature_indices in feature_rankings.items():
            subsets[method_name] = {}
            
            for size in sizes:
                if strategy == 'top_k':
                    # Take top k features
                    subset = feature_indices[:min(size, len(feature_indices))]
                elif strategy == 'threshold':
                    # This would require importance scores, not just indices
                    # For now, fall back to top_k
                    subset = feature_indices[:min(size, len(feature_indices))]
                elif strategy == 'percentile':
                    # Take top percentile of features
                    n_features = max(1, int(len(feature_indices) * size / 100))
                    subset = feature_indices[:n_features]
                else:
                    raise ValueError(f"Invalid strategy '{strategy}'. Must be one of: 'top_k', 'threshold', 'percentile'")
                
                subsets[method_name][f'top_{size}'] = subset
        
        # Add a baseline subset with all features
        if feature_rankings:
            all_features = set()
            for indices in feature_rankings.values():
                all_features.update(indices)
            all_features_list = sorted(list(all_features))
            
            for method_name in feature_rankings.keys():
                subsets[method_name]['all_features'] = all_features_list
        
        self.logger.info(f"Created feature subsets for {len(subsets)} methods")
        
        return subsets
    
    def build_keras_model(self, input_dim: int, 
                         architecture: Dict[str, Any] = None) -> tf.keras.Model:
        """
        Build flexible neural network architecture with configurable layers.
        
        Args:
            input_dim: Number of input features
            architecture: Dictionary with architecture parameters
            
        Returns:
            tf.keras.Model: Compiled Keras model
        """
        if architecture is None:
            architecture = {
                'hidden_layers': [64, 32, 16],
                'dropout_rate': 0.2,
                'activation': 'relu',
                'learning_rate': 0.001,
                'batch_norm': False
            }
        
        # Extract architecture parameters
        hidden_layers = architecture.get('hidden_layers', [64, 32, 16])
        dropout_rate = architecture.get('dropout_rate', 0.2)
        activation = architecture.get('activation', 'relu')
        learning_rate = architecture.get('learning_rate', 0.001)
        batch_norm = architecture.get('batch_norm', False)
        
        # Build model
        model = keras.Sequential()
        
        # Input layer
        model.add(layers.Dense(hidden_layers[0], activation=activation, input_dim=input_dim))
        if batch_norm:
            model.add(layers.BatchNormalization())
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate))
        
        # Hidden layers
        for units in hidden_layers[1:]:
            model.add(layers.Dense(units, activation=activation))
            if batch_norm:
                model.add(layers.BatchNormalization())
            if dropout_rate > 0:
                model.add(layers.Dropout(dropout_rate))
        
        # Output layer
        model.add(layers.Dense(1, activation='linear'))
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    def cross_validate_subset(self, X: np.ndarray, y: np.ndarray, 
                            features: List[int],
                            model_type: str = 'keras',
                            cv_folds: int = 5,
                            architecture: Dict[str, Any] = None,
                            random_state: int = RANDOM_STATE) -> Dict[str, float]:
        """
        Perform k-fold cross-validation on a feature subset.
        
        Args:
            X: Full feature matrix
            y: Target variable
            features: List of feature indices to use
            model_type: Type of model ('keras', 'linear', 'random_forest')
            cv_folds: Number of cross-validation folds
            architecture: Model architecture parameters (for keras)
            random_state: Random state for reproducibility
            
        Returns:
            Dict[str, float]: Cross-validation metrics
        """
        if not features:
            return {
                'cv_rmse_mean': float('inf'),
                'cv_rmse_std': 0.0,
                'cv_mae_mean': float('inf'),
                'cv_mae_std': 0.0,
                'cv_r2_mean': -float('inf'),
                'cv_r2_std': 0.0,
                'cv_mape_mean': float('inf'),
                'cv_mape_std': 0.0
            }
        
        # Select features
        X_subset = X[:, features]
        
        if model_type == 'keras':
            return self._cross_validate_keras(X_subset, y, cv_folds, architecture, random_state)
        elif model_type == 'linear':
            return self._cross_validate_sklearn(X_subset, y, LinearRegression(), cv_folds, random_state)
        elif model_type == 'random_forest':
            model = RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)
            return self._cross_validate_sklearn(X_subset, y, model, cv_folds, random_state)
        else:
            raise ValueError(f"Invalid model_type '{model_type}'. Must be one of: 'keras', 'linear', 'random_forest'")
    
    def _cross_validate_sklearn(self, X: np.ndarray, y: np.ndarray, 
                              model: Any, cv_folds: int, random_state: int) -> Dict[str, float]:
        """Cross-validate sklearn models."""
        kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        
        # Define scoring metrics
        scoring = ['neg_mean_squared_error', 'neg_mean_absolute_error', 'r2']
        
        try:
            cv_results = cross_validate(model, X, y, cv=kfold, scoring=scoring, 
                                      return_train_score=False, n_jobs=-1)
            
            # Calculate RMSE from MSE
            rmse_scores = np.sqrt(-cv_results['test_neg_mean_squared_error'])
            mae_scores = -cv_results['test_neg_mean_absolute_error']
            r2_scores = cv_results['test_r2']
            
            # Calculate MAPE manually
            mape_scores = []
            for train_idx, test_idx in kfold.split(X):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                model_copy = type(model)(**model.get_params())
                model_copy.fit(X_train, y_train)
                y_pred = model_copy.predict(X_test)
                
                # Avoid division by zero in MAPE
                mask = y_test != 0
                if mask.sum() > 0:
                    mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100
                else:
                    mape = float('inf')
                mape_scores.append(mape)
            
            mape_scores = np.array(mape_scores)
            
            return {
                'cv_rmse_mean': rmse_scores.mean(),
                'cv_rmse_std': rmse_scores.std(),
                'cv_mae_mean': mae_scores.mean(),
                'cv_mae_std': mae_scores.std(),
                'cv_r2_mean': r2_scores.mean(),
                'cv_r2_std': r2_scores.std(),
                'cv_mape_mean': mape_scores.mean(),
                'cv_mape_std': mape_scores.std()
            }
            
        except Exception as e:
            self.logger.error(f"Cross-validation failed: {str(e)}")
            return {
                'cv_rmse_mean': float('inf'),
                'cv_rmse_std': 0.0,
                'cv_mae_mean': float('inf'),
                'cv_mae_std': 0.0,
                'cv_r2_mean': -float('inf'),
                'cv_r2_std': 0.0,
                'cv_mape_mean': float('inf'),
                'cv_mape_std': 0.0
            }
    
    def _cross_validate_keras(self, X: np.ndarray, y: np.ndarray, 
                            cv_folds: int, architecture: Dict[str, Any], 
                            random_state: int) -> Dict[str, float]:
        """Cross-validate Keras models."""
        kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        
        rmse_scores = []
        mae_scores = []
        r2_scores = []
        mape_scores = []
        
        # Set random seeds for reproducibility
        tf.random.set_seed(random_state)
        np.random.seed(random_state)
        
        for fold, (train_idx, test_idx) in enumerate(kfold.split(X)):
            try:
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                # Build and train model
                model = self.build_keras_model(X.shape[1], architecture)
                
                # Train with early stopping
                early_stopping = keras.callbacks.EarlyStopping(
                    monitor='val_loss', patience=10, restore_best_weights=True
                )
                
                # Suppress training output
                history = model.fit(
                    X_train, y_train,
                    validation_split=0.2,
                    epochs=100,
                    batch_size=32,
                    callbacks=[early_stopping],
                    verbose=0
                )
                
                # Make predictions
                y_pred = model.predict(X_test, verbose=0).flatten()
                
                # Calculate metrics
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                # Calculate MAPE
                mask = y_test != 0
                if mask.sum() > 0:
                    mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100
                else:
                    mape = float('inf')
                
                rmse_scores.append(rmse)
                mae_scores.append(mae)
                r2_scores.append(r2)
                mape_scores.append(mape)
                
                # Clean up
                del model
                tf.keras.backend.clear_session()
                
            except Exception as e:
                self.logger.warning(f"Fold {fold} failed: {str(e)}")
                rmse_scores.append(float('inf'))
                mae_scores.append(float('inf'))
                r2_scores.append(-float('inf'))
                mape_scores.append(float('inf'))
        
        rmse_scores = np.array(rmse_scores)
        mae_scores = np.array(mae_scores)
        r2_scores = np.array(r2_scores)
        mape_scores = np.array(mape_scores)
        
        return {
            'cv_rmse_mean': rmse_scores.mean(),
            'cv_rmse_std': rmse_scores.std(),
            'cv_mae_mean': mae_scores.mean(),
            'cv_mae_std': mae_scores.std(),
            'cv_r2_mean': r2_scores.mean(),
            'cv_r2_std': r2_scores.std(),
            'cv_mape_mean': mape_scores.mean(),
            'cv_mape_std': mape_scores.std()
        }
    
    def compare_all_subsets(self, X: np.ndarray, y: np.ndarray, 
                          subsets: Dict[str, Dict[str, List[int]]],
                          model_type: str = 'keras',
                          cv_folds: int = 5,
                          architecture: Dict[str, Any] = None) -> pd.DataFrame:
        """
        Compare model performance across all feature subsets.
        
        Args:
            X: Feature matrix
            y: Target variable
            subsets: Nested dict of method -> subset_name -> feature indices
            model_type: Type of model to use
            cv_folds: Number of cross-validation folds
            architecture: Model architecture parameters
            
        Returns:
            pd.DataFrame: Comparison results with performance metrics
        """
        self.logger.info(f"Comparing model performance across feature subsets")
        self.logger.info(f"  - Model type: {model_type}")
        self.logger.info(f"  - CV folds: {cv_folds}")
        
        results = []
        total_comparisons = sum(len(method_subsets) for method_subsets in subsets.values())
        comparison_count = 0
        
        for method_name, method_subsets in subsets.items():
            for subset_name, feature_indices in method_subsets.items():
                comparison_count += 1
                self.logger.info(f"  - Progress: {comparison_count}/{total_comparisons} - {method_name}:{subset_name}")
                
                start_time = time.time()
                
                # Perform cross-validation
                cv_results = self.cross_validate_subset(
                    X, y, feature_indices, model_type, cv_folds, architecture
                )
                
                training_time = time.time() - start_time
                
                # Create result record
                result = ModelPerformanceResult(
                    subset_name=f"{method_name}_{subset_name}",
                    feature_count=len(feature_indices),
                    cv_rmse_mean=cv_results['cv_rmse_mean'],
                    cv_rmse_std=cv_results['cv_rmse_std'],
                    cv_mae_mean=cv_results['cv_mae_mean'],
                    cv_mae_std=cv_results['cv_mae_std'],
                    cv_r2_mean=cv_results['cv_r2_mean'],
                    cv_r2_std=cv_results['cv_r2_std'],
                    training_time=training_time
                )
                
                # Add additional metrics
                result.cv_mape_mean = cv_results['cv_mape_mean']
                result.cv_mape_std = cv_results['cv_mape_std']
                result.method_name = method_name
                result.subset_type = subset_name
                result.feature_indices = feature_indices
                
                results.append(result)
        
        # Convert to DataFrame
        results_data = []
        for result in results:
            results_data.append({
                'subset_name': result.subset_name,
                'method_name': result.method_name,
                'subset_type': result.subset_type,
                'feature_count': result.feature_count,
                'cv_rmse_mean': result.cv_rmse_mean,
                'cv_rmse_std': result.cv_rmse_std,
                'cv_mae_mean': result.cv_mae_mean,
                'cv_mae_std': result.cv_mae_std,
                'cv_r2_mean': result.cv_r2_mean,
                'cv_r2_std': result.cv_r2_std,
                'cv_mape_mean': result.cv_mape_mean,
                'cv_mape_std': result.cv_mape_std,
                'training_time': result.training_time
            })
        
        results_df = pd.DataFrame(results_data)
        
        # Store results
        self.comparison_results[f'{model_type}_comparison'] = results_df
        
        self.logger.info(f"Model comparison completed:")
        self.logger.info(f"  - Total comparisons: {len(results_df)}")
        self.logger.info(f"  - Best RMSE: {results_df['cv_rmse_mean'].min():.4f}")
        self.logger.info(f"  - Best R²: {results_df['cv_r2_mean'].max():.4f}")
        
        return results_df