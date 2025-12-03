"""
Car Price Feature Selection Module

A comprehensive feature selection system for used car price prediction
using multiple machine learning techniques and model comparison.
"""

__version__ = "1.0.0"
__author__ = "Car Price Feature Selection Team"

from .main import CarPriceFeatureSelector
from .config import AnalysisConfig, FeatureImportanceResult, ModelPerformanceResult
from .data_processor import DataProcessor
from .feature_selector import FeatureSelector
from .model_comparator import ModelComparator
from .visualizer import Visualizer
from .results_exporter import ResultsExporter

__all__ = [
    "CarPriceFeatureSelector",
    "AnalysisConfig", 
    "FeatureImportanceResult",
    "ModelPerformanceResult",
    "DataProcessor",
    "FeatureSelector", 
    "ModelComparator",
    "Visualizer",
    "ResultsExporter"
]