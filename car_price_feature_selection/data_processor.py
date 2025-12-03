"""
Data processing module for car price feature selection.

This module handles data loading, cleaning, and preprocessing operations.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional, Union, Dict
import logging
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
from .config import setup_logging, MIN_SAMPLES_FOR_ANALYSIS


class DataProcessor:
    """Handles data loading, cleaning, and preprocessing operations."""
    
    def __init__(self, log_level: str = 'INFO'):
        """Initialize DataProcessor with logging configuration."""
        self.logger = setup_logging(log_level)
        self.original_columns = None
        self.feature_names = None
        self.encoders = {}  # Store fitted encoders for later use
        self.scalers = {}   # Store fitted scalers for later use
        
    def load_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load dataset from CSV file with comprehensive error handling.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            pd.DataFrame: Loaded dataset
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is invalid or data is insufficient
        """
        file_path = Path(file_path)
        
        # Validate file existence
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
        
        if not file_path.suffix.lower() == '.csv':
            raise ValueError(f"Expected CSV file, got: {file_path.suffix}")
        
        self.logger.info(f"Loading dataset from: {file_path}")
        
        # Try different encodings and delimiters
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
        delimiters = [',', ';', '\t']
        
        df = None
        for encoding in encodings:
            for delimiter in delimiters:
                try:
                    df = pd.read_csv(file_path, encoding=encoding, delimiter=delimiter)
                    # Check if we got reasonable data
                    if len(df.columns) > 1 and len(df) > 0:
                        self.logger.info(f"Successfully loaded with encoding={encoding}, delimiter='{delimiter}'")
                        break
                except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
                    continue
            if df is not None and len(df.columns) > 1:
                break
        
        if df is None or len(df.columns) <= 1:
            raise ValueError(f"Could not parse CSV file with any standard encoding/delimiter combination")
        
        # Validate minimum data requirements
        if len(df) < MIN_SAMPLES_FOR_ANALYSIS:
            raise ValueError(
                f"Dataset has insufficient samples: {len(df)}. "
                f"Minimum required: {MIN_SAMPLES_FOR_ANALYSIS}"
            )
        
        # Store original column information
        self.original_columns = df.columns.tolist()
        
        # Basic data info logging
        self.logger.info(f"Dataset loaded successfully:")
        self.logger.info(f"  - Shape: {df.shape}")
        self.logger.info(f"  - Columns: {len(df.columns)}")
        self.logger.info(f"  - Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Check for obvious issues
        if df.isnull().all().any():
            empty_cols = df.columns[df.isnull().all()].tolist()
            self.logger.warning(f"Found completely empty columns: {empty_cols}")
        
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            self.logger.warning(f"Found {duplicate_count} duplicate rows ({duplicate_count/len(df)*100:.1f}%)")
        
        return df
    
    def validate_target_column(self, df: pd.DataFrame, target_column: str) -> None:
        """
        Validate that the target column exists and is suitable for regression.
        
        Args:
            df: Input dataframe
            target_column: Name of the target column
            
        Raises:
            ValueError: If target column is invalid
        """
        if target_column not in df.columns:
            available_cols = df.columns.tolist()
            raise ValueError(
                f"Target column '{target_column}' not found. "
                f"Available columns: {available_cols}"
            )
        
        target_series = df[target_column]
        
        # Check for sufficient non-null values
        non_null_count = target_series.notna().sum()
        if non_null_count < MIN_SAMPLES_FOR_ANALYSIS:
            raise ValueError(
                f"Target column has insufficient non-null values: {non_null_count}. "
                f"Minimum required: {MIN_SAMPLES_FOR_ANALYSIS}"
            )
        
        # Check if target is numeric
        if not pd.api.types.is_numeric_dtype(target_series):
            # Try to convert to numeric
            try:
                pd.to_numeric(target_series, errors='raise')
            except (ValueError, TypeError):
                raise ValueError(
                    f"Target column '{target_column}' is not numeric and cannot be converted. "
                    f"Regression requires numeric target values."
                )
        
        # Check for reasonable target distribution
        target_clean = target_series.dropna()
        if target_clean.nunique() < 10:
            self.logger.warning(
                f"Target column has only {target_clean.nunique()} unique values. "
                f"Consider if this is appropriate for regression."
            )
        
        # Log target statistics
        self.logger.info(f"Target column '{target_column}' validation passed:")
        self.logger.info(f"  - Non-null values: {non_null_count}")
        self.logger.info(f"  - Unique values: {target_clean.nunique()}")
        self.logger.info(f"  - Range: [{target_clean.min():.2f}, {target_clean.max():.2f}]")
        self.logger.info(f"  - Mean: {target_clean.mean():.2f}, Std: {target_clean.std():.2f}")
    
    def get_column_info(self, df: pd.DataFrame) -> dict:
        """
        Analyze dataframe columns and categorize them by type.
        
        Args:
            df: Input dataframe
            
        Returns:
            dict: Column information with categorization
        """
        info = {
            'numeric_columns': [],
            'categorical_columns': [],
            'datetime_columns': [],
            'text_columns': [],
            'high_cardinality_columns': [],
            'columns_with_missing': []
        }
        
        for col in df.columns:
            series = df[col]
            
            # Check for missing values
            if series.isnull().any():
                info['columns_with_missing'].append(col)
            
            # Categorize by data type
            if pd.api.types.is_numeric_dtype(series):
                info['numeric_columns'].append(col)
            elif pd.api.types.is_datetime64_any_dtype(series):
                info['datetime_columns'].append(col)
            else:
                # Check if it's categorical or text
                unique_count = series.nunique()
                total_count = len(series)
                
                if unique_count / total_count < 0.5:  # Less than 50% unique values
                    info['categorical_columns'].append(col)
                    
                    # Check for high cardinality
                    if unique_count > 50:
                        info['high_cardinality_columns'].append(col)
                else:
                    info['text_columns'].append(col)
        
        # Log column analysis
        self.logger.info("Column analysis completed:")
        for key, cols in info.items():
            if cols:
                self.logger.info(f"  - {key}: {len(cols)} columns")
        
        return info
    
    def suggest_target_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Suggest potential target columns based on naming patterns and data types.
        
        Args:
            df: Input dataframe
            
        Returns:
            List[str]: Suggested target column names
        """
        suggestions = []
        
        # Common price-related column names
        price_patterns = [
            'price', 'cost', 'value', 'amount', 'selling_price', 
            'sale_price', 'market_price', 'retail_price'
        ]
        
        for col in df.columns:
            col_lower = col.lower()
            
            # Check for price-related patterns
            if any(pattern in col_lower for pattern in price_patterns):
                if pd.api.types.is_numeric_dtype(df[col]):
                    suggestions.append(col)
        
        # If no obvious price columns, suggest numeric columns with reasonable ranges
        if not suggestions:
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    series = df[col].dropna()
                    if len(series) > 0 and series.min() >= 0:  # Non-negative values
                        suggestions.append(col)
        
        return suggestions[:5]  # Return top 5 suggestions
    
    def prepare_features_target(self, df: pd.DataFrame, target_column: str) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Separate features and target, ensuring proper data types.
        
        Args:
            df: Input dataframe
            target_column: Name of the target column
            
        Returns:
            Tuple[pd.DataFrame, pd.Series]: Features and target
        """
        # Validate target column
        self.validate_target_column(df, target_column)
        
        # Separate features and target
        features = df.drop(columns=[target_column])
        target = pd.to_numeric(df[target_column], errors='coerce')
        
        # Remove rows where target is null after conversion
        valid_indices = target.notna()
        features = features[valid_indices]
        target = target[valid_indices]
        
        self.logger.info(f"Prepared features and target:")
        self.logger.info(f"  - Features shape: {features.shape}")
        self.logger.info(f"  - Target shape: {target.shape}")
        self.logger.info(f"  - Removed {(~valid_indices).sum()} rows with invalid target values")
        
        return features, target
    
    def analyze_missing_values(self, df: pd.DataFrame) -> Dict[str, dict]:
        """
        Analyze missing value patterns in the dataset.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dict[str, dict]: Missing value analysis results
        """
        missing_info = {}
        
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            
            if missing_count > 0:
                missing_info[col] = {
                    'count': missing_count,
                    'percentage': missing_pct,
                    'dtype': str(df[col].dtype),
                    'unique_values': df[col].nunique(),
                    'sample_values': df[col].dropna().head(5).tolist()
                }
        
        # Log missing value summary
        if missing_info:
            self.logger.info(f"Missing value analysis:")
            self.logger.info(f"  - Columns with missing values: {len(missing_info)}")
            for col, info in missing_info.items():
                self.logger.info(f"  - {col}: {info['count']} ({info['percentage']:.1f}%)")
        else:
            self.logger.info("No missing values found in dataset")
        
        return missing_info
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'median', 
                            threshold: float = 0.5) -> pd.DataFrame:
        """
        Handle missing values using specified strategy.
        
        Args:
            df: Input dataframe
            strategy: Strategy for handling missing values ('drop', 'mean', 'median', 'mode', 'knn')
            threshold: For 'drop' strategy, drop columns with missing % above this threshold
            
        Returns:
            pd.DataFrame: Dataframe with missing values handled
            
        Raises:
            ValueError: If strategy is invalid or results in insufficient data
        """
        valid_strategies = ['drop', 'mean', 'median', 'mode', 'knn']
        if strategy not in valid_strategies:
            raise ValueError(f"Invalid strategy '{strategy}'. Must be one of {valid_strategies}")
        
        df_processed = df.copy()
        original_shape = df_processed.shape
        
        self.logger.info(f"Handling missing values with strategy: {strategy}")
        
        # Analyze missing values first
        missing_info = self.analyze_missing_values(df_processed)
        
        if not missing_info:
            self.logger.info("No missing values to handle")
            return df_processed
        
        if strategy == 'drop':
            df_processed = self._handle_missing_drop(df_processed, threshold)
        elif strategy in ['mean', 'median', 'mode']:
            df_processed = self._handle_missing_impute_simple(df_processed, strategy)
        elif strategy == 'knn':
            df_processed = self._handle_missing_knn(df_processed)
        
        # Validate result
        final_shape = df_processed.shape
        if final_shape[0] < MIN_SAMPLES_FOR_ANALYSIS:
            raise ValueError(
                f"After handling missing values, insufficient samples remain: {final_shape[0]}. "
                f"Minimum required: {MIN_SAMPLES_FOR_ANALYSIS}"
            )
        
        self.logger.info(f"Missing value handling completed:")
        self.logger.info(f"  - Original shape: {original_shape}")
        self.logger.info(f"  - Final shape: {final_shape}")
        self.logger.info(f"  - Rows removed: {original_shape[0] - final_shape[0]}")
        self.logger.info(f"  - Columns removed: {original_shape[1] - final_shape[1]}")
        
        return df_processed
    
    def _handle_missing_drop(self, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
        """Handle missing values by dropping rows/columns."""
        df_result = df.copy()
        
        # Drop columns with high missing percentage
        cols_to_drop = []
        for col in df_result.columns:
            missing_pct = df_result[col].isnull().sum() / len(df_result)
            if missing_pct > threshold:
                cols_to_drop.append(col)
        
        if cols_to_drop:
            df_result = df_result.drop(columns=cols_to_drop)
            self.logger.info(f"Dropped {len(cols_to_drop)} columns with >{threshold*100}% missing: {cols_to_drop}")
        
        # Drop rows with any remaining missing values
        rows_before = len(df_result)
        df_result = df_result.dropna()
        rows_dropped = rows_before - len(df_result)
        
        if rows_dropped > 0:
            self.logger.info(f"Dropped {rows_dropped} rows with missing values")
        
        return df_result
    
    def _handle_missing_impute_simple(self, df: pd.DataFrame, strategy: str) -> pd.DataFrame:
        """Handle missing values using simple imputation strategies."""
        df_result = df.copy()
        
        # Separate numeric and categorical columns
        numeric_cols = df_result.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df_result.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Handle numeric columns
        if numeric_cols:
            numeric_strategy = strategy if strategy in ['mean', 'median'] else 'median'
            imputer = SimpleImputer(strategy=numeric_strategy)
            
            df_result[numeric_cols] = imputer.fit_transform(df_result[numeric_cols])
            self.logger.info(f"Imputed {len(numeric_cols)} numeric columns using {numeric_strategy}")
        
        # Handle categorical columns
        if categorical_cols:
            categorical_strategy = 'most_frequent'  # Mode for categorical
            imputer = SimpleImputer(strategy=categorical_strategy)
            
            df_result[categorical_cols] = imputer.fit_transform(df_result[categorical_cols])
            self.logger.info(f"Imputed {len(categorical_cols)} categorical columns using mode")
        
        return df_result
    
    def _handle_missing_knn(self, df: pd.DataFrame, n_neighbors: int = 5) -> pd.DataFrame:
        """Handle missing values using KNN imputation."""
        df_result = df.copy()
        
        # KNN imputation only works with numeric data
        numeric_cols = df_result.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df_result.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Handle numeric columns with KNN
        if numeric_cols:
            # Check if we have enough data for KNN
            numeric_df = df_result[numeric_cols]
            if len(numeric_df) >= n_neighbors * 2:  # Need sufficient samples for KNN
                imputer = KNNImputer(n_neighbors=n_neighbors)
                df_result[numeric_cols] = imputer.fit_transform(numeric_df)
                self.logger.info(f"Applied KNN imputation to {len(numeric_cols)} numeric columns")
            else:
                # Fall back to median imputation
                imputer = SimpleImputer(strategy='median')
                df_result[numeric_cols] = imputer.fit_transform(numeric_df)
                self.logger.warning(f"Insufficient data for KNN, used median imputation for numeric columns")
        
        # Handle categorical columns with mode
        if categorical_cols:
            imputer = SimpleImputer(strategy='most_frequent')
            df_result[categorical_cols] = imputer.fit_transform(df_result[categorical_cols])
            self.logger.info(f"Applied mode imputation to {len(categorical_cols)} categorical columns")
        
        return df_result
    
    def get_missing_value_recommendations(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Provide recommendations for handling missing values based on data analysis.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dict[str, str]: Recommendations for each column with missing values
        """
        missing_info = self.analyze_missing_values(df)
        recommendations = {}
        
        for col, info in missing_info.items():
            missing_pct = info['percentage']
            dtype = info['dtype']
            unique_values = info['unique_values']
            
            if missing_pct > 70:
                recommendations[col] = "Consider dropping - too many missing values (>70%)"
            elif missing_pct > 30:
                if 'object' in dtype or 'category' in dtype:
                    recommendations[col] = "Use mode imputation or create 'Unknown' category"
                else:
                    recommendations[col] = "Use KNN imputation or consider dropping"
            elif missing_pct > 10:
                if 'object' in dtype or 'category' in dtype:
                    if unique_values < 10:
                        recommendations[col] = "Use mode imputation"
                    else:
                        recommendations[col] = "Consider creating 'Unknown' category"
                else:
                    recommendations[col] = "Use median or KNN imputation"
            else:
                if 'object' in dtype or 'category' in dtype:
                    recommendations[col] = "Use mode imputation"
                else:
                    recommendations[col] = "Use median imputation"
        
        return recommendations
    
    def detect_categorical_columns(self, df: pd.DataFrame, 
                                 max_unique_ratio: float = 0.5,
                                 max_unique_count: int = 50) -> Dict[str, List[str]]:
        """
        Automatically detect categorical columns based on data characteristics.
        
        Args:
            df: Input dataframe
            max_unique_ratio: Maximum ratio of unique values to total values for categorical
            max_unique_count: Maximum number of unique values for categorical
            
        Returns:
            Dict[str, List[str]]: Categorized column names
        """
        column_types = {
            'numeric': [],
            'categorical_low': [],      # Low cardinality categorical
            'categorical_high': [],     # High cardinality categorical  
            'datetime': [],
            'text': []
        }
        
        for col in df.columns:
            series = df[col].dropna()
            
            if len(series) == 0:
                continue
                
            # Check data type
            if pd.api.types.is_numeric_dtype(series):
                # Check if numeric column might actually be categorical
                unique_count = series.nunique()
                if unique_count <= 20 and unique_count / len(series) < 0.1:
                    # Likely categorical (e.g., year, rating)
                    column_types['categorical_low'].append(col)
                else:
                    column_types['numeric'].append(col)
                    
            elif pd.api.types.is_datetime64_any_dtype(series):
                column_types['datetime'].append(col)
                
            else:
                # String/object columns
                unique_count = series.nunique()
                unique_ratio = unique_count / len(series)
                
                if unique_ratio <= max_unique_ratio and unique_count <= max_unique_count:
                    column_types['categorical_low'].append(col)
                elif unique_count <= max_unique_count * 2:  # Moderate cardinality
                    column_types['categorical_high'].append(col)
                else:
                    column_types['text'].append(col)
        
        # Log detection results
        self.logger.info("Categorical column detection completed:")
        for cat_type, cols in column_types.items():
            if cols:
                self.logger.info(f"  - {cat_type}: {len(cols)} columns")
        
        return column_types
    
    def encode_categorical_features(self, df: pd.DataFrame, 
                                  encoding_method: str = 'onehot',
                                  handle_unknown: str = 'ignore',
                                  max_categories: int = 100) -> pd.DataFrame:
        """
        Encode categorical features using specified method.
        
        Args:
            df: Input dataframe
            encoding_method: Method to use ('onehot', 'label', 'target')
            handle_unknown: How to handle unknown categories ('ignore', 'error')
            max_categories: Maximum categories for one-hot encoding
            
        Returns:
            pd.DataFrame: Dataframe with encoded categorical features
            
        Raises:
            ValueError: If encoding method is invalid
        """
        valid_methods = ['onehot', 'label', 'target']
        if encoding_method not in valid_methods:
            raise ValueError(f"Invalid encoding method '{encoding_method}'. Must be one of {valid_methods}")
        
        df_encoded = df.copy()
        
        # Detect categorical columns
        column_types = self.detect_categorical_columns(df_encoded)
        categorical_cols = column_types['categorical_low'] + column_types['categorical_high']
        
        if not categorical_cols:
            self.logger.info("No categorical columns detected for encoding")
            return df_encoded
        
        self.logger.info(f"Encoding {len(categorical_cols)} categorical columns using {encoding_method}")
        
        if encoding_method == 'onehot':
            df_encoded = self._encode_onehot(df_encoded, categorical_cols, handle_unknown, max_categories)
        elif encoding_method == 'label':
            df_encoded = self._encode_label(df_encoded, categorical_cols)
        elif encoding_method == 'target':
            # Target encoding requires target variable, will be implemented when target is available
            self.logger.warning("Target encoding requires target variable. Using label encoding as fallback.")
            df_encoded = self._encode_label(df_encoded, categorical_cols)
        
        return df_encoded
    
    def _encode_onehot(self, df: pd.DataFrame, categorical_cols: List[str], 
                      handle_unknown: str, max_categories: int) -> pd.DataFrame:
        """Apply one-hot encoding to categorical columns."""
        df_result = df.copy()
        
        for col in categorical_cols:
            unique_count = df_result[col].nunique()
            
            # Skip columns with too many categories
            if unique_count > max_categories:
                self.logger.warning(f"Skipping one-hot encoding for '{col}' - too many categories ({unique_count})")
                continue
            
            # Create and fit encoder
            encoder = OneHotEncoder(sparse_output=False, handle_unknown=handle_unknown, dtype=np.int32)
            
            # Reshape for sklearn
            col_data = df_result[col].values.reshape(-1, 1)
            encoded_data = encoder.fit_transform(col_data)
            
            # Create column names
            if hasattr(encoder, 'get_feature_names_out'):
                feature_names = encoder.get_feature_names_out([col])
            else:
                # Fallback for older sklearn versions
                categories = encoder.categories_[0]
                feature_names = [f"{col}_{cat}" for cat in categories]
            
            # Add encoded columns to dataframe
            encoded_df = pd.DataFrame(encoded_data, columns=feature_names, index=df_result.index)
            df_result = pd.concat([df_result, encoded_df], axis=1)
            
            # Remove original column
            df_result = df_result.drop(columns=[col])
            
            # Store encoder for later use
            self.encoders[col] = encoder
            
            self.logger.info(f"One-hot encoded '{col}' into {len(feature_names)} columns")
        
        return df_result
    
    def _encode_label(self, df: pd.DataFrame, categorical_cols: List[str]) -> pd.DataFrame:
        """Apply label encoding to categorical columns."""
        df_result = df.copy()
        
        for col in categorical_cols:
            encoder = LabelEncoder()
            
            # Handle missing values by treating them as a separate category
            col_data = df_result[col].fillna('__MISSING__')
            df_result[col] = encoder.fit_transform(col_data)
            
            # Store encoder for later use
            self.encoders[col] = encoder
            
            self.logger.info(f"Label encoded '{col}' with {len(encoder.classes_)} categories")
        
        return df_result
    
    def encode_categorical_with_target(self, df: pd.DataFrame, target: pd.Series,
                                     categorical_cols: List[str] = None,
                                     smoothing: float = 1.0) -> pd.DataFrame:
        """
        Apply target encoding to categorical columns.
        
        Args:
            df: Input dataframe
            target: Target variable for encoding
            categorical_cols: List of categorical columns (auto-detect if None)
            smoothing: Smoothing parameter for target encoding
            
        Returns:
            pd.DataFrame: Dataframe with target-encoded categorical features
        """
        df_encoded = df.copy()
        
        if categorical_cols is None:
            column_types = self.detect_categorical_columns(df_encoded)
            categorical_cols = column_types['categorical_low'] + column_types['categorical_high']
        
        if not categorical_cols:
            self.logger.info("No categorical columns for target encoding")
            return df_encoded
        
        self.logger.info(f"Applying target encoding to {len(categorical_cols)} columns")
        
        # Calculate global mean for smoothing
        global_mean = target.mean()
        
        for col in categorical_cols:
            # Calculate category means
            category_stats = df_encoded.groupby(col)[target.name].agg(['mean', 'count']).reset_index()
            category_stats.columns = [col, 'target_mean', 'count']
            
            # Apply smoothing
            category_stats['smoothed_mean'] = (
                (category_stats['target_mean'] * category_stats['count'] + global_mean * smoothing) /
                (category_stats['count'] + smoothing)
            )
            
            # Create mapping dictionary
            encoding_map = dict(zip(category_stats[col], category_stats['smoothed_mean']))
            
            # Apply encoding
            df_encoded[col] = df_encoded[col].map(encoding_map).fillna(global_mean)
            
            # Store encoding map
            self.encoders[col] = encoding_map
            
            self.logger.info(f"Target encoded '{col}' with {len(encoding_map)} categories")
        
        return df_encoded
    
    def get_encoding_recommendations(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Provide recommendations for encoding categorical columns.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dict[str, str]: Encoding recommendations for each categorical column
        """
        column_types = self.detect_categorical_columns(df)
        recommendations = {}
        
        # Low cardinality categorical columns
        for col in column_types['categorical_low']:
            unique_count = df[col].nunique()
            if unique_count <= 10:
                recommendations[col] = "One-hot encoding (low cardinality)"
            elif unique_count <= 20:
                recommendations[col] = "One-hot encoding or label encoding"
            else:
                recommendations[col] = "Label encoding or target encoding"
        
        # High cardinality categorical columns
        for col in column_types['categorical_high']:
            unique_count = df[col].nunique()
            if unique_count <= 50:
                recommendations[col] = "Label encoding or target encoding"
            else:
                recommendations[col] = "Target encoding or consider dropping"
        
        # Text columns
        for col in column_types['text']:
            recommendations[col] = "Consider text preprocessing or dropping (high cardinality text)"
        
        return recommendations
    
    def scale_numerical_features(self, df: pd.DataFrame, 
                                method: str = 'standard',
                                exclude_columns: List[str] = None) -> pd.DataFrame:
        """
        Scale numerical features using specified method.
        
        Args:
            df: Input dataframe
            method: Scaling method ('standard', 'minmax', 'robust')
            exclude_columns: Columns to exclude from scaling
            
        Returns:
            pd.DataFrame: Dataframe with scaled numerical features
            
        Raises:
            ValueError: If scaling method is invalid
        """
        valid_methods = ['standard', 'minmax', 'robust']
        if method not in valid_methods:
            raise ValueError(f"Invalid scaling method '{method}'. Must be one of {valid_methods}")
        
        df_scaled = df.copy()
        exclude_columns = exclude_columns or []
        
        # Identify numerical columns
        numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [col for col in numeric_cols if col not in exclude_columns]
        
        if not numeric_cols:
            self.logger.info("No numerical columns found for scaling")
            return df_scaled
        
        self.logger.info(f"Scaling {len(numeric_cols)} numerical columns using {method} scaling")
        
        # Choose scaler based on method
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        
        # Fit and transform numerical columns
        df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])
        
        # Store scaler for later use
        self.scalers[method] = {
            'scaler': scaler,
            'columns': numeric_cols
        }
        
        # Log scaling statistics
        self._log_scaling_stats(df[numeric_cols], df_scaled[numeric_cols], method)
        
        return df_scaled
    
    def _log_scaling_stats(self, original_data: pd.DataFrame, 
                          scaled_data: pd.DataFrame, method: str) -> None:
        """Log statistics about the scaling transformation."""
        self.logger.info(f"Scaling statistics for {method} method:")
        
        for col in original_data.columns:
            orig_mean = original_data[col].mean()
            orig_std = original_data[col].std()
            scaled_mean = scaled_data[col].mean()
            scaled_std = scaled_data[col].std()
            
            self.logger.info(f"  - {col}: mean {orig_mean:.3f}→{scaled_mean:.3f}, "
                           f"std {orig_std:.3f}→{scaled_std:.3f}")
    
    def analyze_feature_distributions(self, df: pd.DataFrame) -> Dict[str, dict]:
        """
        Analyze the distribution of numerical features to recommend scaling methods.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dict[str, dict]: Distribution analysis for each numerical column
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if not numeric_cols:
            self.logger.info("No numerical columns found for distribution analysis")
            return {}
        
        analysis = {}
        
        for col in numeric_cols:
            series = df[col].dropna()
            
            if len(series) == 0:
                continue
            
            # Calculate distribution statistics
            stats = {
                'mean': series.mean(),
                'median': series.median(),
                'std': series.std(),
                'min': series.min(),
                'max': series.max(),
                'range': series.max() - series.min(),
                'skewness': series.skew(),
                'kurtosis': series.kurtosis(),
                'outlier_count': self._count_outliers(series),
                'zero_count': (series == 0).sum(),
                'negative_count': (series < 0).sum()
            }
            
            # Add distribution characteristics
            stats['is_highly_skewed'] = abs(stats['skewness']) > 2
            stats['has_outliers'] = stats['outlier_count'] > len(series) * 0.05  # >5% outliers
            stats['has_wide_range'] = stats['range'] > stats['std'] * 10
            stats['is_mostly_positive'] = stats['negative_count'] < len(series) * 0.1
            
            analysis[col] = stats
        
        # Log analysis summary
        self.logger.info(f"Distribution analysis completed for {len(analysis)} numerical columns")
        
        return analysis
    
    def _count_outliers(self, series: pd.Series, method: str = 'iqr') -> int:
        """Count outliers in a series using specified method."""
        if method == 'iqr':
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            return ((series < lower_bound) | (series > upper_bound)).sum()
        elif method == 'zscore':
            z_scores = np.abs((series - series.mean()) / series.std())
            return (z_scores > 3).sum()
        else:
            return 0
    
    def get_scaling_recommendations(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Provide recommendations for scaling numerical features based on distribution analysis.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dict[str, str]: Scaling recommendations for each numerical column
        """
        analysis = self.analyze_feature_distributions(df)
        recommendations = {}
        
        for col, stats in analysis.items():
            if stats['has_outliers'] and stats['is_highly_skewed']:
                recommendations[col] = "Robust scaling (handles outliers and skewness well)"
            elif stats['has_outliers']:
                recommendations[col] = "Robust scaling (handles outliers)"
            elif stats['has_wide_range'] or stats['range'] > 1000:
                recommendations[col] = "Standard scaling or MinMax scaling (wide range)"
            elif stats['min'] >= 0 and stats['max'] <= 1:
                recommendations[col] = "No scaling needed (already normalized)"
            elif stats['min'] >= 0:
                recommendations[col] = "MinMax scaling (non-negative values)"
            else:
                recommendations[col] = "Standard scaling (general purpose)"
        
        return recommendations
    
    def apply_feature_transformations(self, df: pd.DataFrame, 
                                    target_column: str = None,
                                    missing_strategy: str = 'median',
                                    encoding_method: str = 'onehot',
                                    scaling_method: str = 'standard') -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Apply complete feature transformation pipeline.
        
        Args:
            df: Input dataframe
            target_column: Name of target column (if any)
            missing_strategy: Strategy for handling missing values
            encoding_method: Method for encoding categorical features
            scaling_method: Method for scaling numerical features
            
        Returns:
            Tuple[pd.DataFrame, Optional[pd.Series]]: Transformed features and target
        """
        self.logger.info("Starting complete feature transformation pipeline")
        
        # Separate target if specified
        target = None
        if target_column:
            features, target = self.prepare_features_target(df, target_column)
        else:
            features = df.copy()
        
        # Step 1: Handle missing values
        self.logger.info("Step 1: Handling missing values")
        features = self.handle_missing_values(features, strategy=missing_strategy)
        
        # Step 2: Encode categorical features
        self.logger.info("Step 2: Encoding categorical features")
        if encoding_method == 'target' and target is not None:
            features = self.encode_categorical_with_target(features, target)
        else:
            features = self.encode_categorical_features(features, encoding_method=encoding_method)
        
        # Step 3: Scale numerical features
        self.logger.info("Step 3: Scaling numerical features")
        features = self.scale_numerical_features(features, method=scaling_method)
        
        # Update feature names
        self.feature_names = features.columns.tolist()
        
        self.logger.info("Feature transformation pipeline completed")
        self.logger.info(f"  - Final feature shape: {features.shape}")
        self.logger.info(f"  - Feature count: {len(self.feature_names)}")
        
        return features, target
    
    def get_feature_info_summary(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Get comprehensive summary of feature information and recommendations.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dict[str, any]: Comprehensive feature analysis summary
        """
        summary = {
            'basic_info': {
                'shape': df.shape,
                'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
                'duplicate_rows': df.duplicated().sum()
            },
            'column_types': self.detect_categorical_columns(df),
            'missing_values': self.analyze_missing_values(df),
            'distribution_analysis': self.analyze_feature_distributions(df),
            'recommendations': {
                'missing_values': self.get_missing_value_recommendations(df),
                'encoding': self.get_encoding_recommendations(df),
                'scaling': self.get_scaling_recommendations(df)
            }
        }
        
        return summary