"""
Command-line interface for car price feature selection.

This module provides a CLI for running the complete feature selection pipeline
with configurable parameters and progress reporting.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional
import logging

from .config import AnalysisConfig
from .main import CarPriceFeatureSelector


def create_parser() -> argparse.ArgumentParser:
    """Create command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Car Price Feature Selection - Comprehensive feature selection for car price prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  car-price-feature-selection data.csv price

  # With custom output directory
  car-price-feature-selection data.csv price --output results_2024

  # With custom configuration
  car-price-feature-selection data.csv price --cv-folds 10 --feature-sizes 5,10,20

  # Verbose output
  car-price-feature-selection data.csv price --verbose

For more information, visit: https://github.com/your-repo/car-price-feature-selection
        """
    )
    
    # Required arguments
    parser.add_argument(
        'data_path',
        type=str,
        help='Path to the CSV data file'
    )
    
    parser.add_argument(
        'target_column',
        type=str,
        help='Name of the target column (car price)'
    )
    
    # Output options
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='results',
        help='Output directory for results (default: results)'
    )
    
    # Data preprocessing options
    parser.add_argument(
        '--missing-strategy',
        type=str,
        choices=['drop', 'mean', 'median', 'mode'],
        default='median',
        help='Strategy for handling missing values (default: median)'
    )
    
    parser.add_argument(
        '--encoding-method',
        type=str,
        choices=['onehot', 'label', 'target'],
        default='onehot',
        help='Method for encoding categorical features (default: onehot)'
    )
    
    parser.add_argument(
        '--scaling-method',
        type=str,
        choices=['standard', 'minmax', 'robust'],
        default='standard',
        help='Method for scaling numerical features (default: standard)'
    )
    
    # Feature selection options
    parser.add_argument(
        '--correlation-threshold',
        type=float,
        default=0.1,
        help='Minimum correlation threshold for feature selection (default: 0.1)'
    )
    
    parser.add_argument(
        '--mutual-info-k',
        type=int,
        default=20,
        help='Number of top features for mutual information (default: 20)'
    )
    
    parser.add_argument(
        '--lasso-alpha',
        type=float,
        default=0.01,
        help='Alpha parameter for LASSO regularization (default: 0.01)'
    )
    
    parser.add_argument(
        '--tree-importance-k',
        type=int,
        default=20,
        help='Number of top features for tree-based importance (default: 20)'
    )
    
    parser.add_argument(
        '--shap-k',
        type=int,
        default=20,
        help='Number of top features for SHAP analysis (default: 20)'
    )
    
    # Model comparison options
    parser.add_argument(
        '--cv-folds',
        type=int,
        default=5,
        help='Number of cross-validation folds (default: 5)'
    )
    
    parser.add_argument(
        '--feature-sizes',
        type=str,
        default='5,10,15,20',
        help='Comma-separated list of feature subset sizes (default: 5,10,15,20)'
    )
    
    # Neural network options
    parser.add_argument(
        '--hidden-layers',
        type=str,
        default='64,32,16',
        help='Comma-separated list of hidden layer sizes (default: 64,32,16)'
    )
    
    parser.add_argument(
        '--dropout-rate',
        type=float,
        default=0.2,
        help='Dropout rate for neural network (default: 0.2)'
    )
    
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=0.001,
        help='Learning rate for neural network (default: 0.001)'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Maximum number of training epochs (default: 100)'
    )
    
    # Output options
    parser.add_argument(
        '--no-plots',
        action='store_true',
        help='Skip plot generation'
    )
    
    parser.add_argument(
        '--plot-format',
        type=str,
        choices=['png', 'pdf', 'svg'],
        default='png',
        help='Plot format (default: png)'
    )
    
    parser.add_argument(
        '--plot-dpi',
        type=int,
        default=300,
        help='Plot DPI for raster formats (default: 300)'
    )
    
    # Logging options
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Enable quiet mode (errors only)'
    )
    
    parser.add_argument(
        '--log-file',
        type=str,
        help='Path to log file (default: console only)'
    )
    
    # Utility options
    parser.add_argument(
        '--version',
        action='version',
        version='Car Price Feature Selection 1.0.0'
    )
    
    parser.add_argument(
        '--config-file',
        type=str,
        help='Path to configuration file (JSON format)'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show configuration and exit without running analysis'
    )
    
    return parser


def parse_list_argument(arg_value: str, dtype=int):
    """Parse comma-separated list argument."""
    try:
        return [dtype(x.strip()) for x in arg_value.split(',')]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid list format: {arg_value}. Error: {e}")


def setup_logging_from_args(args) -> str:
    """Setup logging based on command-line arguments."""
    if args.quiet:
        log_level = 'ERROR'
    elif args.verbose:
        log_level = 'DEBUG'
    else:
        log_level = 'INFO'
    
    # Configure logging
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    if args.log_file:
        logging.basicConfig(
            level=getattr(logging, log_level),
            format=log_format,
            handlers=[
                logging.FileHandler(args.log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
    else:
        logging.basicConfig(
            level=getattr(logging, log_level),
            format=log_format,
            handlers=[logging.StreamHandler(sys.stdout)]
        )
    
    return log_level


def load_config_from_file(config_path: str) -> dict:
    """Load configuration from JSON file."""
    import json
    
    try:
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        return config_data
    except Exception as e:
        raise ValueError(f"Failed to load configuration file {config_path}: {e}")


def create_config_from_args(args) -> AnalysisConfig:
    """Create AnalysisConfig from command-line arguments."""
    # Parse list arguments
    feature_subset_sizes = parse_list_argument(args.feature_sizes, int)
    hidden_layers = parse_list_argument(args.hidden_layers, int)
    
    # Load base configuration from file if provided
    if args.config_file:
        config_data = load_config_from_file(args.config_file)
        config = AnalysisConfig(**config_data)
    else:
        config = AnalysisConfig()
    
    # Override with command-line arguments
    config.missing_value_strategy = args.missing_strategy
    config.categorical_encoding = args.encoding_method
    config.scaling_method = args.scaling_method
    config.correlation_threshold = args.correlation_threshold
    config.mutual_info_k = args.mutual_info_k
    config.lasso_alpha = args.lasso_alpha
    config.tree_importance_k = args.tree_importance_k
    config.shap_k = args.shap_k
    config.cv_folds = args.cv_folds
    config.feature_subset_sizes = feature_subset_sizes
    config.hidden_layers = hidden_layers
    config.dropout_rate = args.dropout_rate
    config.learning_rate = args.learning_rate
    config.epochs = args.epochs
    config.save_plots = not args.no_plots
    config.plot_format = args.plot_format
    config.plot_dpi = args.plot_dpi
    config.output_dir = args.output
    
    return config


def validate_arguments(args) -> None:
    """Validate command-line arguments."""
    # Check if data file exists
    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {args.data_path}")
    
    if not data_path.suffix.lower() == '.csv':
        raise ValueError(f"Data file must be a CSV file: {args.data_path}")
    
    # Validate numeric arguments
    if args.correlation_threshold < 0 or args.correlation_threshold > 1:
        raise ValueError("Correlation threshold must be between 0 and 1")
    
    if args.lasso_alpha <= 0:
        raise ValueError("LASSO alpha must be positive")
    
    if args.cv_folds < 2:
        raise ValueError("CV folds must be at least 2")
    
    if args.dropout_rate < 0 or args.dropout_rate >= 1:
        raise ValueError("Dropout rate must be between 0 and 1")
    
    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive")
    
    # Validate list arguments
    try:
        feature_sizes = parse_list_argument(args.feature_sizes, int)
        if any(size <= 0 for size in feature_sizes):
            raise ValueError("All feature sizes must be positive")
    except Exception as e:
        raise ValueError(f"Invalid feature sizes: {e}")
    
    try:
        hidden_layers = parse_list_argument(args.hidden_layers, int)
        if any(size <= 0 for size in hidden_layers):
            raise ValueError("All hidden layer sizes must be positive")
    except Exception as e:
        raise ValueError(f"Invalid hidden layers: {e}")


def print_configuration(config: AnalysisConfig, args) -> None:
    """Print configuration summary."""
    print("=" * 60)
    print("CAR PRICE FEATURE SELECTION - CONFIGURATION")
    print("=" * 60)
    print(f"Data file: {args.data_path}")
    print(f"Target column: {args.target_column}")
    print(f"Output directory: {args.output}")
    print()
    print("DATA PREPROCESSING:")
    print(f"  Missing value strategy: {config.missing_value_strategy}")
    print(f"  Categorical encoding: {config.categorical_encoding}")
    print(f"  Scaling method: {config.scaling_method}")
    print()
    print("FEATURE SELECTION:")
    print(f"  Correlation threshold: {config.correlation_threshold}")
    print(f"  Mutual info k: {config.mutual_info_k}")
    print(f"  LASSO alpha: {config.lasso_alpha}")
    print(f"  Tree importance k: {config.tree_importance_k}")
    print(f"  SHAP k: {config.shap_k}")
    print()
    print("MODEL COMPARISON:")
    print(f"  CV folds: {config.cv_folds}")
    print(f"  Feature subset sizes: {config.feature_subset_sizes}")
    print(f"  Hidden layers: {config.hidden_layers}")
    print(f"  Dropout rate: {config.dropout_rate}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Max epochs: {config.epochs}")
    print()
    print("OUTPUT:")
    print(f"  Save plots: {config.save_plots}")
    print(f"  Plot format: {config.plot_format}")
    print(f"  Plot DPI: {config.plot_dpi}")
    print("=" * 60)


def main():
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    try:
        # Setup logging
        log_level = setup_logging_from_args(args)
        
        # Validate arguments
        validate_arguments(args)
        
        # Create configuration
        config = create_config_from_args(args)
        
        # Print configuration
        if not args.quiet:
            print_configuration(config, args)
        
        # Dry run mode
        if args.dry_run:
            print("\nDry run mode - configuration validated successfully.")
            print("Use without --dry-run to execute the analysis.")
            return 0
        
        # Create and run analyzer
        analyzer = CarPriceFeatureSelector(config, log_level)
        
        # Run complete analysis
        results = analyzer.run_complete_analysis(
            args.data_path,
            args.target_column,
            args.output
        )
        
        # Print summary
        if not args.quiet:
            print()
            analyzer.print_summary()
        
        print(f"\n✓ Analysis completed successfully!")
        print(f"Results saved to: {args.output}")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\n⚠ Analysis interrupted by user")
        return 1
        
    except Exception as e:
        print(f"\n✗ Analysis failed: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())