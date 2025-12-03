"""Tests for data processor module."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os
from car_price_feature_selection.data_processor import DataProcessor


class TestDataProcessor:
    """Test cases for DataProcessor class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.processor = DataProcessor(log_level='WARNING')  # Reduce log noise in tests
    
    def create_sample_csv(self, data: dict, file_path: Path, encoding: str = 'utf-8', delimiter: str = ','):
        """Helper method to create sample CSV files."""
        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False, encoding=encoding, sep=delimiter)
        return df
    
    def test_load_data_success(self):
        """Test successful data loading."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "test_data.csv"
            sample_data = {
                'feature1': [1, 2, 3, 4, 5] * 20,  # 100 samples
                'feature2': ['A', 'B', 'C', 'D', 'E'] * 20,
                'price': [1000, 2000, 3000, 4000, 5000] * 20
            }
            expected_df = self.create_sample_csv(sample_data, file_path)
            
            loaded_df = self.processor.load_data(file_path)
            
            assert loaded_df.shape == expected_df.shape
            assert list(loaded_df.columns) == list(expected_df.columns)
            pd.testing.assert_frame_equal(loaded_df, expected_df)
    
    def test_load_data_file_not_found(self):
        """Test error handling for non-existent file."""
        with pytest.raises(FileNotFoundError, match="Dataset file not found"):
            self.processor.load_data("non_existent_file.csv")
    
    def test_load_data_wrong_extension(self):
        """Test error handling for wrong file extension."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "test_data.txt"
            file_path.write_text("some content")
            
            with pytest.raises(ValueError, match="Expected CSV file"):
                self.processor.load_data(file_path)
    
    def test_load_data_insufficient_samples(self):
        """Test error handling for insufficient data samples."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "small_data.csv"
            sample_data = {
                'feature1': [1, 2, 3],  # Only 3 samples, less than minimum
                'price': [1000, 2000, 3000]
            }
            self.create_sample_csv(sample_data, file_path)
            
            with pytest.raises(ValueError, match="Dataset has insufficient samples"):
                self.processor.load_data(file_path)
    
    def test_load_data_different_encodings(self):
        """Test loading data with different encodings."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "encoded_data.csv"
            sample_data = {
                'feature1': [1, 2, 3, 4, 5] * 20,
                'feature2': ['café', 'naïve', 'résumé', 'piñata', 'jalapeño'] * 20,
                'price': [1000, 2000, 3000, 4000, 5000] * 20
            }
            
            # Test with latin-1 encoding
            self.create_sample_csv(sample_data, file_path, encoding='latin-1')
            loaded_df = self.processor.load_data(file_path)
            
            assert loaded_df.shape[0] == 100
            assert 'feature2' in loaded_df.columns
    
    def test_load_data_different_delimiters(self):
        """Test loading data with different delimiters."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "semicolon_data.csv"
            sample_data = {
                'feature1': [1, 2, 3, 4, 5] * 20,
                'feature2': ['A', 'B', 'C', 'D', 'E'] * 20,
                'price': [1000, 2000, 3000, 4000, 5000] * 20
            }
            
            # Test with semicolon delimiter
            self.create_sample_csv(sample_data, file_path, delimiter=';')
            loaded_df = self.processor.load_data(file_path)
            
            assert loaded_df.shape[0] == 100
            assert len(loaded_df.columns) == 3
    
    def test_validate_target_column_success(self):
        """Test successful target column validation."""
        df = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5] * 20,
            'price': [1000, 2000, 3000, 4000, 5000] * 20
        })
        
        # Should not raise any exception
        self.processor.validate_target_column(df, 'price')
    
    def test_validate_target_column_not_found(self):
        """Test error handling for non-existent target column."""
        df = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5] * 20,
            'feature2': ['A', 'B', 'C', 'D', 'E'] * 20
        })
        
        with pytest.raises(ValueError, match="Target column 'price' not found"):
            self.processor.validate_target_column(df, 'price')
    
    def test_validate_target_column_insufficient_values(self):
        """Test error handling for insufficient non-null target values."""
        df = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'price': [1000, None, None, None, None]  # Only 1 non-null value
        })
        
        with pytest.raises(ValueError, match="Target column has insufficient non-null values"):
            self.processor.validate_target_column(df, 'price')
    
    def test_validate_target_column_non_numeric(self):
        """Test error handling for non-numeric target column."""
        df = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5] * 20,
            'price': ['low', 'medium', 'high', 'low', 'medium'] * 20
        })
        
        with pytest.raises(ValueError, match="Target column 'price' is not numeric"):
            self.processor.validate_target_column(df, 'price')
    
    def test_get_column_info(self):
        """Test column information analysis."""
        df = pd.DataFrame({
            'numeric_col': [1, 2, 3, 4, 5] * 20,
            'categorical_col': ['A', 'B', 'C', 'A', 'B'] * 20,
            'high_cardinality_col': [f'item_{i}' for i in range(100)],
            'text_col': [f'unique_text_{i}' for i in range(100)],
            'missing_col': [1, None, 3, None, 5] * 20,
            'datetime_col': pd.date_range('2023-01-01', periods=100)
        })
        
        info = self.processor.get_column_info(df)
        
        assert 'numeric_col' in info['numeric_columns']
        assert 'missing_col' in info['numeric_columns']
        assert 'categorical_col' in info['categorical_columns']
        assert 'high_cardinality_col' in info['high_cardinality_columns']
        assert 'text_col' in info['text_columns']
        assert 'missing_col' in info['columns_with_missing']
        assert 'datetime_col' in info['datetime_columns']
    
    def test_suggest_target_columns(self):
        """Test target column suggestion functionality."""
        df = pd.DataFrame({
            'car_id': [1, 2, 3, 4, 5] * 20,
            'make': ['Toyota', 'Honda', 'Ford', 'BMW', 'Audi'] * 20,
            'selling_price': [15000, 20000, 25000, 30000, 35000] * 20,
            'market_value': [14000, 19000, 24000, 29000, 34000] * 20,
            'year': [2015, 2016, 2017, 2018, 2019] * 20
        })
        
        suggestions = self.processor.suggest_target_columns(df)
        
        assert 'selling_price' in suggestions
        assert 'market_value' in suggestions
        assert len(suggestions) <= 5
    
    def test_prepare_features_target(self):
        """Test features and target preparation."""
        df = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5] * 20,
            'feature2': ['A', 'B', 'C', 'D', 'E'] * 20,
            'price': [1000, 2000, 3000, 4000, 5000] * 20
        })
        
        features, target = self.processor.prepare_features_target(df, 'price')
        
        assert features.shape == (100, 2)
        assert target.shape == (100,)
        assert 'price' not in features.columns
        assert list(features.columns) == ['feature1', 'feature2']
        assert target.dtype in [np.float64, np.int64]
    
    def test_prepare_features_target_with_nulls(self):
        """Test features and target preparation with null values in target."""
        df = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5] * 20,
            'feature2': ['A', 'B', 'C', 'D', 'E'] * 20,
            'price': [1000, None, 3000, 4000, None] * 20
        })
        
        features, target = self.processor.prepare_features_target(df, 'price')
        
        # Should remove rows with null target values
        assert features.shape[0] == target.shape[0]
        assert features.shape[0] < 100  # Some rows removed
        assert target.notna().all()  # No null values in target
    
    def test_analyze_missing_values(self):
        """Test missing value analysis."""
        df = pd.DataFrame({
            'complete_col': [1, 2, 3, 4, 5] * 20,
            'some_missing': [1, None, 3, None, 5] * 20,
            'many_missing': [1] + [None] * 99,
            'categorical_missing': ['A', None, 'C', None, 'E'] * 20
        })
        
        missing_info = self.processor.analyze_missing_values(df)
        
        assert 'complete_col' not in missing_info
        assert 'some_missing' in missing_info
        assert 'many_missing' in missing_info
        assert 'categorical_missing' in missing_info
        
        assert missing_info['some_missing']['percentage'] == 40.0
        assert missing_info['many_missing']['percentage'] == 99.0
        assert missing_info['categorical_missing']['count'] == 40
    
    def test_handle_missing_values_drop_strategy(self):
        """Test missing value handling with drop strategy."""
        df = pd.DataFrame({
            'good_col': [1, 2, 3, 4, 5] * 20,
            'some_missing': [1, None, 3, None, 5] * 20,
            'mostly_missing': [1] + [None] * 99,  # 99% missing
            'target': [100, 200, 300, 400, 500] * 20
        })
        
        result = self.processor.handle_missing_values(df, strategy='drop', threshold=0.5)
        
        # Should drop the mostly_missing column and rows with any missing values
        assert 'mostly_missing' not in result.columns
        assert 'some_missing' in result.columns or len(result) < 100  # Either column dropped or rows dropped
        assert result.isnull().sum().sum() == 0  # No missing values remain
    
    def test_handle_missing_values_median_strategy(self):
        """Test missing value handling with median strategy."""
        df = pd.DataFrame({
            'numeric_col': [1, None, 3, None, 5] * 20,
            'categorical_col': ['A', None, 'C', None, 'E'] * 20,
            'target': [100, 200, 300, 400, 500] * 20
        })
        
        result = self.processor.handle_missing_values(df, strategy='median')
        
        # Should have no missing values
        assert result.isnull().sum().sum() == 0
        assert result.shape[0] == df.shape[0]  # No rows dropped
        
        # Check that numeric column was imputed with median
        original_median = pd.Series([1, 3, 5] * 20).median()
        imputed_values = result['numeric_col'].unique()
        assert original_median in imputed_values
    
    def test_handle_missing_values_mean_strategy(self):
        """Test missing value handling with mean strategy."""
        df = pd.DataFrame({
            'numeric_col': [1, None, 3, None, 5] * 20,
            'categorical_col': ['A', None, 'C', None, 'E'] * 20,
            'target': [100, 200, 300, 400, 500] * 20
        })
        
        result = self.processor.handle_missing_values(df, strategy='mean')
        
        # Should have no missing values
        assert result.isnull().sum().sum() == 0
        assert result.shape[0] == df.shape[0]  # No rows dropped
        
        # Check that numeric column was imputed with mean
        original_mean = pd.Series([1, 3, 5] * 20).mean()
        imputed_values = result['numeric_col'].unique()
        assert original_mean in imputed_values
    
    def test_handle_missing_values_mode_strategy(self):
        """Test missing value handling with mode strategy."""
        df = pd.DataFrame({
            'numeric_col': [1, None, 3, None, 5] * 20,
            'categorical_col': ['A', None, 'A', None, 'A'] * 20,  # 'A' is mode
            'target': [100, 200, 300, 400, 500] * 20
        })
        
        result = self.processor.handle_missing_values(df, strategy='mode')
        
        # Should have no missing values
        assert result.isnull().sum().sum() == 0
        assert result.shape[0] == df.shape[0]  # No rows dropped
        
        # Check that categorical column was imputed with mode
        assert 'A' in result['categorical_col'].values
        # For numeric columns, should use median as fallback
        original_median = pd.Series([1, 3, 5] * 20).median()
        assert original_median in result['numeric_col'].values
    
    def test_handle_missing_values_knn_strategy(self):
        """Test missing value handling with KNN strategy."""
        # Create data with sufficient samples for KNN
        np.random.seed(42)
        df = pd.DataFrame({
            'feature1': np.random.normal(10, 2, 100),
            'feature2': np.random.normal(20, 3, 100),
            'categorical_col': ['A', 'B', 'C'] * 33 + ['A'],
            'target': np.random.normal(100, 10, 100)
        })
        
        # Introduce missing values
        df.loc[::10, 'feature1'] = None  # 10% missing
        df.loc[::15, 'categorical_col'] = None  # ~7% missing
        
        result = self.processor.handle_missing_values(df, strategy='knn')
        
        # Should have no missing values
        assert result.isnull().sum().sum() == 0
        assert result.shape[0] == df.shape[0]  # No rows dropped
        assert result.shape[1] == df.shape[1]  # No columns dropped
    
    def test_handle_missing_values_invalid_strategy(self):
        """Test error handling for invalid missing value strategy."""
        df = pd.DataFrame({
            'feature1': [1, None, 3, None, 5] * 20,
            'target': [100, 200, 300, 400, 500] * 20
        })
        
        with pytest.raises(ValueError, match="Invalid strategy 'invalid'"):
            self.processor.handle_missing_values(df, strategy='invalid')
    
    def test_handle_missing_values_insufficient_data_after_drop(self):
        """Test error handling when insufficient data remains after dropping."""
        # Create small dataset that will become too small after dropping
        df = pd.DataFrame({
            'feature1': [1, None, None, None, None] * 10,  # 80% missing
            'target': [100, 200, 300, 400, 500] * 10
        })
        
        with pytest.raises(ValueError, match="After handling missing values, insufficient samples remain"):
            self.processor.handle_missing_values(df, strategy='drop', threshold=0.1)
    
    def test_get_missing_value_recommendations(self):
        """Test missing value handling recommendations."""
        df = pd.DataFrame({
            'low_missing_numeric': [1, None, 3, 4, 5] * 20,  # 20% missing
            'high_missing_numeric': [1] + [None] * 99,  # 99% missing
            'low_missing_categorical': ['A', None, 'C', 'D', 'E'] * 20,  # 20% missing
            'high_missing_categorical': ['A'] + [None] * 99,  # 99% missing
            'complete_col': [1, 2, 3, 4, 5] * 20
        })
        
        recommendations = self.processor.get_missing_value_recommendations(df)
        
        assert 'complete_col' not in recommendations
        assert 'low_missing_numeric' in recommendations
        assert 'high_missing_numeric' in recommendations
        assert 'low_missing_categorical' in recommendations
        assert 'high_missing_categorical' in recommendations
        
        # Check recommendation content
        assert 'median' in recommendations['low_missing_numeric'].lower()
        assert 'drop' in recommendations['high_missing_numeric'].lower()
        assert 'mode' in recommendations['low_missing_categorical'].lower()
        assert 'drop' in recommendations['high_missing_categorical'].lower()
    
    def test_detect_categorical_columns(self):
        """Test automatic detection of categorical columns."""
        df = pd.DataFrame({
            'numeric_continuous': [1.1, 2.2, 3.3, 4.4, 5.5] * 20,
            'numeric_discrete': [1, 2, 3, 1, 2] * 20,  # Should be detected as categorical
            'categorical_low': ['A', 'B', 'C', 'A', 'B'] * 20,
            'categorical_high': [f'cat_{i%30}' for i in range(100)],  # 30 unique values
            'text_column': [f'unique_text_{i}' for i in range(100)],  # High cardinality text
            'datetime_col': pd.date_range('2023-01-01', periods=100)
        })
        
        column_types = self.processor.detect_categorical_columns(df)
        
        assert 'numeric_continuous' in column_types['numeric']
        assert 'numeric_discrete' in column_types['categorical_low']
        assert 'categorical_low' in column_types['categorical_low']
        assert 'categorical_high' in column_types['categorical_high']
        assert 'text_column' in column_types['text']
        assert 'datetime_col' in column_types['datetime']
    
    def test_encode_categorical_features_onehot(self):
        """Test one-hot encoding of categorical features."""
        df = pd.DataFrame({
            'numeric_col': [1, 2, 3, 4, 5] * 20,
            'categorical_col': ['A', 'B', 'C', 'A', 'B'] * 20,
            'target': [100, 200, 300, 400, 500] * 20
        })
        
        result = self.processor.encode_categorical_features(df, encoding_method='onehot')
        
        # Should have one-hot encoded columns
        assert 'categorical_col' not in result.columns  # Original column removed
        assert any('categorical_col_' in col for col in result.columns)  # One-hot columns added
        assert 'numeric_col' in result.columns  # Numeric column preserved
        assert result.shape[0] == df.shape[0]  # Same number of rows
    
    def test_encode_categorical_features_label(self):
        """Test label encoding of categorical features."""
        df = pd.DataFrame({
            'numeric_col': [1, 2, 3, 4, 5] * 20,
            'categorical_col': ['A', 'B', 'C', 'A', 'B'] * 20,
            'target': [100, 200, 300, 400, 500] * 20
        })
        
        result = self.processor.encode_categorical_features(df, encoding_method='label')
        
        # Should have label encoded the categorical column
        assert 'categorical_col' in result.columns
        assert result['categorical_col'].dtype in [np.int32, np.int64]  # Should be numeric now
        assert result['categorical_col'].nunique() == 3  # A, B, C encoded as 0, 1, 2
        assert result.shape == df.shape  # Same shape
    
    def test_encode_categorical_features_invalid_method(self):
        """Test error handling for invalid encoding method."""
        df = pd.DataFrame({
            'categorical_col': ['A', 'B', 'C'] * 20,
            'target': [100, 200, 300] * 20
        })
        
        with pytest.raises(ValueError, match="Invalid encoding method 'invalid'"):
            self.processor.encode_categorical_features(df, encoding_method='invalid')
    
    def test_encode_categorical_features_no_categorical(self):
        """Test encoding when no categorical columns are detected."""
        df = pd.DataFrame({
            'numeric_col1': [1.1, 2.2, 3.3, 4.4, 5.5] * 20,
            'numeric_col2': [10, 20, 30, 40, 50] * 20,
            'target': [100, 200, 300, 400, 500] * 20
        })
        
        result = self.processor.encode_categorical_features(df, encoding_method='onehot')
        
        # Should return unchanged dataframe
        pd.testing.assert_frame_equal(result, df)
    
    def test_encode_categorical_with_target(self):
        """Test target encoding of categorical features."""
        df = pd.DataFrame({
            'categorical_col': ['A', 'B', 'C', 'A', 'B'] * 20,
            'numeric_col': [1, 2, 3, 4, 5] * 20
        })
        target = pd.Series([100, 200, 300, 150, 250] * 20, name='target')
        
        result = self.processor.encode_categorical_with_target(df, target, ['categorical_col'])
        
        # Should have target encoded the categorical column
        assert 'categorical_col' in result.columns
        assert result['categorical_col'].dtype in [np.float64, np.float32]  # Should be numeric
        assert result.shape == df.shape  # Same shape
        
        # Check that encoding makes sense (categories with higher target values should have higher encodings)
        encoded_values = result.groupby(df['categorical_col'])['categorical_col'].first()
        assert len(encoded_values.unique()) <= 3  # Should have at most 3 unique encoded values
    
    def test_encode_categorical_with_missing_values(self):
        """Test encoding with missing values in categorical columns."""
        df = pd.DataFrame({
            'categorical_col': ['A', None, 'C', 'A', None] * 20,
            'numeric_col': [1, 2, 3, 4, 5] * 20
        })
        
        result = self.processor.encode_categorical_features(df, encoding_method='label')
        
        # Should handle missing values
        assert result['categorical_col'].isnull().sum() == 0  # No missing values after encoding
        assert result.shape == df.shape  # Same shape
    
    def test_encode_high_cardinality_onehot(self):
        """Test one-hot encoding behavior with high cardinality columns."""
        df = pd.DataFrame({
            'high_cardinality': [f'cat_{i}' for i in range(100)],  # 100 unique categories
            'numeric_col': range(100)
        })
        
        # Should skip high cardinality column for one-hot encoding
        result = self.processor.encode_categorical_features(df, encoding_method='onehot', max_categories=50)
        
        # High cardinality column should remain unchanged
        assert 'high_cardinality' in result.columns
        assert result['high_cardinality'].dtype == 'object'  # Still categorical
    
    def test_get_encoding_recommendations(self):
        """Test encoding recommendations for different column types."""
        df = pd.DataFrame({
            'low_cardinality': ['A', 'B', 'C'] * 33 + ['A'],  # 3 unique values
            'medium_cardinality': [f'cat_{i%15}' for i in range(100)],  # 15 unique values
            'high_cardinality': [f'cat_{i%60}' for i in range(100)],  # 60 unique values
            'text_column': [f'unique_text_{i}' for i in range(100)],  # 100 unique values
            'numeric_col': range(100)
        })
        
        recommendations = self.processor.get_encoding_recommendations(df)
        
        assert 'low_cardinality' in recommendations
        assert 'medium_cardinality' in recommendations
        assert 'high_cardinality' in recommendations
        assert 'text_column' in recommendations
        assert 'numeric_col' not in recommendations  # Numeric columns don't need encoding
        
        # Check recommendation content
        assert 'one-hot' in recommendations['low_cardinality'].lower()
        assert 'target' in recommendations['high_cardinality'].lower() or 'label' in recommendations['high_cardinality'].lower()
        assert 'drop' in recommendations['text_column'].lower() or 'text' in recommendations['text_column'].lower()
    
    def test_scale_numerical_features_standard(self):
        """Test standard scaling of numerical features."""
        df = pd.DataFrame({
            'numeric_col1': [1, 2, 3, 4, 5] * 20,
            'numeric_col2': [100, 200, 300, 400, 500] * 20,
            'categorical_col': ['A', 'B', 'C', 'D', 'E'] * 20
        })
        
        result = self.processor.scale_numerical_features(df, method='standard')
        
        # Check that numerical columns are scaled
        assert abs(result['numeric_col1'].mean()) < 1e-10  # Mean should be ~0
        assert abs(result['numeric_col1'].std() - 1.0) < 1e-10  # Std should be ~1
        assert abs(result['numeric_col2'].mean()) < 1e-10  # Mean should be ~0
        assert abs(result['numeric_col2'].std() - 1.0) < 1e-10  # Std should be ~1
        
        # Check that categorical column is unchanged
        pd.testing.assert_series_equal(result['categorical_col'], df['categorical_col'])
    
    def test_scale_numerical_features_minmax(self):
        """Test MinMax scaling of numerical features."""
        df = pd.DataFrame({
            'numeric_col1': [1, 2, 3, 4, 5] * 20,
            'numeric_col2': [100, 200, 300, 400, 500] * 20,
            'categorical_col': ['A', 'B', 'C', 'D', 'E'] * 20
        })
        
        result = self.processor.scale_numerical_features(df, method='minmax')
        
        # Check that numerical columns are scaled to [0, 1]
        assert result['numeric_col1'].min() == 0.0
        assert result['numeric_col1'].max() == 1.0
        assert result['numeric_col2'].min() == 0.0
        assert result['numeric_col2'].max() == 1.0
        
        # Check that categorical column is unchanged
        pd.testing.assert_series_equal(result['categorical_col'], df['categorical_col'])
    
    def test_scale_numerical_features_robust(self):
        """Test robust scaling of numerical features."""
        # Create data with outliers
        df = pd.DataFrame({
            'numeric_col1': [1, 2, 3, 4, 5] * 19 + [100],  # One outlier
            'numeric_col2': [10, 20, 30, 40, 50] * 20,
            'categorical_col': ['A', 'B', 'C', 'D', 'E'] * 20
        })
        
        result = self.processor.scale_numerical_features(df, method='robust')
        
        # Check that scaling was applied (median should be ~0)
        assert abs(result['numeric_col1'].median()) < 0.1  # Median should be ~0
        assert abs(result['numeric_col2'].median()) < 0.1  # Median should be ~0
        
        # Check that categorical column is unchanged
        pd.testing.assert_series_equal(result['categorical_col'], df['categorical_col'])
    
    def test_scale_numerical_features_invalid_method(self):
        """Test error handling for invalid scaling method."""
        df = pd.DataFrame({
            'numeric_col': [1, 2, 3, 4, 5] * 20
        })
        
        with pytest.raises(ValueError, match="Invalid scaling method 'invalid'"):
            self.processor.scale_numerical_features(df, method='invalid')
    
    def test_scale_numerical_features_exclude_columns(self):
        """Test scaling with excluded columns."""
        df = pd.DataFrame({
            'numeric_col1': [1, 2, 3, 4, 5] * 20,
            'numeric_col2': [100, 200, 300, 400, 500] * 20,
            'target': [1000, 2000, 3000, 4000, 5000] * 20
        })
        
        result = self.processor.scale_numerical_features(df, method='standard', 
                                                       exclude_columns=['target'])
        
        # Check that excluded column is unchanged
        pd.testing.assert_series_equal(result['target'], df['target'])
        
        # Check that other columns are scaled
        assert abs(result['numeric_col1'].mean()) < 1e-10
        assert abs(result['numeric_col2'].mean()) < 1e-10
    
    def test_scale_numerical_features_no_numeric_columns(self):
        """Test scaling when no numerical columns are present."""
        df = pd.DataFrame({
            'categorical_col1': ['A', 'B', 'C'] * 20,
            'categorical_col2': ['X', 'Y', 'Z'] * 20
        })
        
        result = self.processor.scale_numerical_features(df, method='standard')
        
        # Should return unchanged dataframe
        pd.testing.assert_frame_equal(result, df)
    
    def test_analyze_feature_distributions(self):
        """Test feature distribution analysis."""
        # Create data with different distribution characteristics
        np.random.seed(42)
        df = pd.DataFrame({
            'normal_col': np.random.normal(0, 1, 100),
            'skewed_col': np.random.exponential(2, 100),  # Right-skewed
            'outlier_col': [1, 2, 3, 4, 5] * 19 + [1000],  # Has outlier
            'wide_range_col': np.random.uniform(0, 10000, 100),
            'categorical_col': ['A', 'B', 'C'] * 33 + ['A']
        })
        
        analysis = self.processor.analyze_feature_distributions(df)
        
        # Should analyze only numerical columns
        assert 'normal_col' in analysis
        assert 'skewed_col' in analysis
        assert 'outlier_col' in analysis
        assert 'wide_range_col' in analysis
        assert 'categorical_col' not in analysis
        
        # Check that analysis includes expected statistics
        for col in ['normal_col', 'skewed_col', 'outlier_col', 'wide_range_col']:
            assert 'mean' in analysis[col]
            assert 'std' in analysis[col]
            assert 'skewness' in analysis[col]
            assert 'outlier_count' in analysis[col]
            assert 'is_highly_skewed' in analysis[col]
            assert 'has_outliers' in analysis[col]
    
    def test_get_scaling_recommendations(self):
        """Test scaling recommendations based on distribution analysis."""
        # Create data with different characteristics
        df = pd.DataFrame({
            'normal_col': [1, 2, 3, 4, 5] * 20,  # Normal distribution
            'outlier_col': [1, 2, 3, 4, 5] * 19 + [1000],  # Has outliers
            'wide_range_col': [1, 1000, 2000, 3000, 4000] * 20,  # Wide range
            'normalized_col': [0.1, 0.2, 0.3, 0.4, 0.5] * 20,  # Already normalized
            'negative_col': [-5, -4, -3, -2, -1] * 20  # Has negative values
        })
        
        recommendations = self.processor.get_scaling_recommendations(df)
        
        assert 'normal_col' in recommendations
        assert 'outlier_col' in recommendations
        assert 'wide_range_col' in recommendations
        assert 'normalized_col' in recommendations
        assert 'negative_col' in recommendations
        
        # Check recommendation content
        assert 'robust' in recommendations['outlier_col'].lower()
        assert 'standard' in recommendations['wide_range_col'].lower() or 'minmax' in recommendations['wide_range_col'].lower()
        assert 'no scaling' in recommendations['normalized_col'].lower()
        assert 'standard' in recommendations['negative_col'].lower()
    
    def test_apply_feature_transformations_complete_pipeline(self):
        """Test complete feature transformation pipeline."""
        df = pd.DataFrame({
            'numeric_col': [1, None, 3, 4, 5] * 20,  # Has missing values
            'categorical_col': ['A', 'B', None, 'A', 'B'] * 20,  # Has missing values
            'target': [100, 200, 300, 400, 500] * 20
        })
        
        features, target = self.processor.apply_feature_transformations(
            df, 
            target_column='target',
            missing_strategy='median',
            encoding_method='label',
            scaling_method='standard'
        )
        
        # Check that transformations were applied
        assert features.isnull().sum().sum() == 0  # No missing values
        assert features['categorical_col'].dtype in [np.int32, np.int64]  # Label encoded
        assert abs(features['numeric_col'].mean()) < 1e-10  # Scaled (mean ~0)
        assert target is not None
        assert len(target) == len(features)
    
    def test_apply_feature_transformations_no_target(self):
        """Test feature transformation pipeline without target column."""
        df = pd.DataFrame({
            'numeric_col': [1, 2, 3, 4, 5] * 20,
            'categorical_col': ['A', 'B', 'C', 'A', 'B'] * 20
        })
        
        features, target = self.processor.apply_feature_transformations(
            df,
            missing_strategy='median',
            encoding_method='onehot',
            scaling_method='minmax'
        )
        
        # Check that transformations were applied
        assert target is None
        assert features.shape[0] == df.shape[0]
        assert any('categorical_col_' in col for col in features.columns)  # One-hot encoded
        assert features.select_dtypes(include=[np.number]).min().min() >= 0  # MinMax scaled
        assert features.select_dtypes(include=[np.number]).max().max() <= 1  # MinMax scaled
    
    def test_get_feature_info_summary(self):
        """Test comprehensive feature information summary."""
        df = pd.DataFrame({
            'numeric_col': [1, None, 3, 4, 5] * 20,
            'categorical_col': ['A', 'B', 'C', 'A', 'B'] * 20,
            'target': [100, 200, 300, 400, 500] * 20
        })
        
        summary = self.processor.get_feature_info_summary(df)
        
        # Check that all expected sections are present
        assert 'basic_info' in summary
        assert 'column_types' in summary
        assert 'missing_values' in summary
        assert 'distribution_analysis' in summary
        assert 'recommendations' in summary
        
        # Check basic info
        assert summary['basic_info']['shape'] == df.shape
        assert 'memory_usage_mb' in summary['basic_info']
        
        # Check recommendations
        assert 'missing_values' in summary['recommendations']
        assert 'encoding' in summary['recommendations']
        assert 'scaling' in summary['recommendations']