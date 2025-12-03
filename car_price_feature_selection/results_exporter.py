"""
Results export module for car price feature selection.

This module exports analysis results in multiple formats for downstream use
and sharing with stakeholders.
"""

import pandas as pd
import numpy as np
import json
from typing import List, Dict, Optional, Any
import logging
from pathlib import Path
from datetime import datetime
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils.dataframe import dataframe_to_rows

from .config import setup_logging


class ResultsExporter:
    """Exports analysis results in multiple formats for downstream use."""
    
    def __init__(self, log_level: str = 'INFO'):
        """Initialize ResultsExporter with logging configuration."""
        self.logger = setup_logging(log_level)
        self.export_metadata = {
            'export_timestamp': datetime.now().isoformat(),
            'exporter_version': '1.0.0'
        }
    
    def export_top_features(self, features: List[str], scores: Dict[str, List[float]], 
                          output_path: str, top_k: int = 10) -> None:
        """
        Export top features with importance scores to CSV.
        
        Args:
            features: List of feature names
            scores: Dictionary of method_name -> importance scores
            output_path: Path to save the CSV file
            top_k: Number of top features to export
        """
        self.logger.info(f"Exporting top {top_k} features to {output_path}")
        
        # Prepare data
        export_data = []
        
        for method_name, importance_scores in scores.items():
            # Get top k features for this method
            if len(importance_scores) != len(features):
                self.logger.warning(f"Score length mismatch for {method_name}: {len(importance_scores)} vs {len(features)}")
                continue
            
            # Sort by importance
            sorted_indices = np.argsort(importance_scores)[::-1][:top_k]
            
            for rank, idx in enumerate(sorted_indices, 1):
                if idx < len(features):
                    export_data.append({
                        'rank': rank,
                        'feature_name': features[idx],
                        'method': method_name,
                        'importance_score': importance_scores[idx],
                        'feature_index': idx
                    })
        
        # Create DataFrame and save
        df = pd.DataFrame(export_data)
        
        # Add metadata
        df.attrs['export_timestamp'] = self.export_metadata['export_timestamp']
        df.attrs['top_k'] = top_k
        df.attrs['methods_included'] = list(scores.keys())
        
        try:
            df.to_csv(output_path, index=False)
            self.logger.info(f"Successfully exported {len(df)} feature records to {output_path}")
        except Exception as e:
            self.logger.error(f"Failed to export features to {output_path}: {str(e)}")
            raise
    
    def export_model_results(self, results: pd.DataFrame, output_path: str) -> None:
        """
        Export model performance results to CSV.
        
        Args:
            results: DataFrame with model performance results
            output_path: Path to save the CSV file
        """
        self.logger.info(f"Exporting model results to {output_path}")
        
        if results.empty:
            self.logger.warning("No model results to export")
            return
        
        # Add metadata columns
        results_with_metadata = results.copy()
        results_with_metadata['export_timestamp'] = self.export_metadata['export_timestamp']
        results_with_metadata['exporter_version'] = self.export_metadata['exporter_version']
        
        try:
            results_with_metadata.to_csv(output_path, index=False)
            self.logger.info(f"Successfully exported {len(results_with_metadata)} model results to {output_path}")
        except Exception as e:
            self.logger.error(f"Failed to export model results to {output_path}: {str(e)}")
            raise
    
    def export_comprehensive_results(self, analysis_results: Dict[str, Any], 
                                   output_dir: str,
                                   formats: List[str] = ['json', 'excel']) -> None:
        """
        Export all analysis results in structured formats.
        
        Args:
            analysis_results: Dictionary containing all analysis results
            output_dir: Directory to save the results
            formats: List of formats to export ('json', 'excel', 'csv')
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Exporting comprehensive results to {output_path} in formats: {formats}")
        
        # Add metadata to results
        comprehensive_data = {
            'metadata': self.export_metadata,
            'analysis_results': analysis_results
        }
        
        # Export in requested formats
        for fmt in formats:
            try:
                if fmt == 'json':
                    self._export_json(comprehensive_data, output_path / 'comprehensive_results.json')
                elif fmt == 'excel':
                    self._export_excel(comprehensive_data, output_path / 'comprehensive_results.xlsx')
                elif fmt == 'csv':
                    self._export_csv_collection(comprehensive_data, output_path)
                else:
                    self.logger.warning(f"Unsupported format: {fmt}")
            except Exception as e:
                self.logger.error(f"Failed to export in {fmt} format: {str(e)}")
    
    def _export_json(self, data: Dict[str, Any], output_path: Path) -> None:
        """Export data to JSON format."""
        def json_serializer(obj):
            """Custom JSON serializer for numpy arrays and other objects."""
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, pd.DataFrame):
                return obj.to_dict('records')
            elif hasattr(obj, 'isoformat'):  # datetime objects
                return obj.isoformat()
            else:
                return str(obj)
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=json_serializer)
        
        self.logger.info(f"Exported JSON to {output_path}")
    
    def _export_excel(self, data: Dict[str, Any], output_path: Path) -> None:
        """Export data to Excel format with multiple sheets."""
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            # Export metadata
            metadata_df = pd.DataFrame([data['metadata']]).T
            metadata_df.columns = ['Value']
            metadata_df.to_excel(writer, sheet_name='Metadata')
            
            # Export analysis results
            analysis_results = data['analysis_results']
            
            # Feature importance results
            if 'feature_importance' in analysis_results:
                importance_data = []
                for method, results in analysis_results['feature_importance'].items():
                    if isinstance(results, dict) and 'feature_names' in results and 'scores' in results:
                        for i, (feature, score) in enumerate(zip(results['feature_names'], results['scores'])):
                            importance_data.append({
                                'method': method,
                                'rank': i + 1,
                                'feature_name': feature,
                                'importance_score': score
                            })
                
                if importance_data:
                    importance_df = pd.DataFrame(importance_data)
                    importance_df.to_excel(writer, sheet_name='Feature_Importance', index=False)
            
            # Model performance results
            if 'model_performance' in analysis_results:
                model_results = analysis_results['model_performance']
                if isinstance(model_results, pd.DataFrame):
                    model_results.to_excel(writer, sheet_name='Model_Performance', index=False)
                elif isinstance(model_results, dict):
                    # Convert dict to DataFrame
                    model_df = pd.DataFrame([model_results])
                    model_df.to_excel(writer, sheet_name='Model_Performance', index=False)
            
            # Method agreement results
            if 'method_agreement' in analysis_results:
                agreement_data = analysis_results['method_agreement']
                if isinstance(agreement_data, dict):
                    # Export pairwise agreements
                    if 'pairwise_agreements' in agreement_data:
                        pairwise_data = []
                        for comparison, metrics in agreement_data['pairwise_agreements'].items():
                            pairwise_data.append({
                                'comparison': comparison,
                                **metrics
                            })
                        
                        if pairwise_data:
                            pairwise_df = pd.DataFrame(pairwise_data)
                            pairwise_df.to_excel(writer, sheet_name='Method_Agreement', index=False)
            
            # Format Excel sheets
            self._format_excel_sheets(writer.book)
        
        self.logger.info(f"Exported Excel to {output_path}")
    
    def _format_excel_sheets(self, workbook: openpyxl.Workbook) -> None:
        """Apply formatting to Excel sheets."""
        # Define styles
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        center_alignment = Alignment(horizontal="center")
        
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            
            # Format headers
            for cell in sheet[1]:
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = center_alignment
            
            # Auto-adjust column widths
            for column in sheet.columns:
                max_length = 0
                column_letter = column[0].column_letter
                
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                
                adjusted_width = min(max_length + 2, 50)  # Cap at 50 characters
                sheet.column_dimensions[column_letter].width = adjusted_width
    
    def _export_csv_collection(self, data: Dict[str, Any], output_dir: Path) -> None:
        """Export data as a collection of CSV files."""
        csv_dir = output_dir / 'csv_exports'
        csv_dir.mkdir(exist_ok=True)
        
        analysis_results = data['analysis_results']
        
        # Export feature importance
        if 'feature_importance' in analysis_results:
            importance_data = []
            for method, results in analysis_results['feature_importance'].items():
                if isinstance(results, dict) and 'feature_names' in results and 'scores' in results:
                    for i, (feature, score) in enumerate(zip(results['feature_names'], results['scores'])):
                        importance_data.append({
                            'method': method,
                            'rank': i + 1,
                            'feature_name': feature,
                            'importance_score': score
                        })
            
            if importance_data:
                importance_df = pd.DataFrame(importance_data)
                importance_df.to_csv(csv_dir / 'feature_importance.csv', index=False)
        
        # Export model performance
        if 'model_performance' in analysis_results:
            model_results = analysis_results['model_performance']
            if isinstance(model_results, pd.DataFrame):
                model_results.to_csv(csv_dir / 'model_performance.csv', index=False)
        
        self.logger.info(f"Exported CSV collection to {csv_dir}")
    
    def generate_summary_report(self, analysis_results: Dict[str, Any], 
                              output_path: str,
                              format: str = 'markdown') -> None:
        """
        Generate automated summary report with key findings and recommendations.
        
        Args:
            analysis_results: Dictionary containing all analysis results
            output_path: Path to save the report
            format: Report format ('markdown', 'html')
        """
        self.logger.info(f"Generating {format} summary report to {output_path}")
        
        if format == 'markdown':
            self._generate_markdown_report(analysis_results, output_path)
        elif format == 'html':
            self._generate_html_report(analysis_results, output_path)
        else:
            raise ValueError(f"Unsupported report format: {format}")
    
    def _generate_markdown_report(self, analysis_results: Dict[str, Any], output_path: str) -> None:
        """Generate markdown summary report."""
        report_lines = [
            "# Car Price Feature Selection - Analysis Report",
            "",
            f"**Generated:** {self.export_metadata['export_timestamp']}",
            f"**Version:** {self.export_metadata['exporter_version']}",
            "",
            "## Executive Summary",
            "",
            "This report presents the results of comprehensive feature selection analysis for car price prediction.",
            "",
            "## Key Findings",
            ""
        ]
        
        # Add feature importance findings
        if 'feature_importance' in analysis_results:
            report_lines.extend([
                "### Feature Importance Analysis",
                "",
                "The following methods were used for feature selection:",
                ""
            ])
            
            for method, results in analysis_results['feature_importance'].items():
                if isinstance(results, dict) and 'feature_names' in results:
                    top_features = results['feature_names'][:5]
                    report_lines.append(f"- **{method.replace('_', ' ').title()}**: {', '.join(top_features)}")
            
            report_lines.append("")
        
        # Add model performance findings
        if 'model_performance' in analysis_results:
            report_lines.extend([
                "### Model Performance Analysis",
                "",
                "Cross-validation results show the effectiveness of different feature subsets:",
                ""
            ])
            
            model_results = analysis_results['model_performance']
            if isinstance(model_results, pd.DataFrame) and not model_results.empty:
                best_result = model_results.loc[model_results['cv_r2_mean'].idxmax()]
                report_lines.extend([
                    f"- **Best performing subset**: {best_result['subset_name']}",
                    f"- **R² Score**: {best_result['cv_r2_mean']:.4f}",
                    f"- **RMSE**: {best_result['cv_rmse_mean']:.4f}",
                    f"- **Feature count**: {best_result['feature_count']}",
                    ""
                ])
        
        # Add method agreement findings
        if 'method_agreement' in analysis_results:
            agreement_data = analysis_results['method_agreement']
            if isinstance(agreement_data, dict) and 'agreement_statistics' in agreement_data:
                stats = agreement_data['agreement_statistics']
                report_lines.extend([
                    "### Method Agreement Analysis",
                    "",
                    f"- **Average Jaccard Similarity**: {stats.get('mean_jaccard_similarity', 0):.3f}",
                    f"- **Consensus Features**: {stats.get('n_consensus_features', 0)}",
                    f"- **Consensus Rate**: {stats.get('consensus_rate', 0):.1%}",
                    ""
                ])
        
        # Add recommendations
        report_lines.extend([
            "## Recommendations",
            "",
            "Based on the analysis results, we recommend:",
            "",
            "1. **Feature Selection**: Use the consensus features identified across multiple methods",
            "2. **Model Selection**: Consider the best-performing feature subset for final model training",
            "3. **Validation**: Perform additional validation on unseen data",
            "4. **Monitoring**: Monitor feature importance over time as new data becomes available",
            "",
            "## Technical Details",
            "",
            "For detailed technical information, please refer to the exported data files and visualizations.",
            ""
        ])
        
        # Write report
        try:
            with open(output_path, 'w') as f:
                f.write('\n'.join(report_lines))
            self.logger.info(f"Successfully generated markdown report: {output_path}")
        except Exception as e:
            self.logger.error(f"Failed to generate markdown report: {str(e)}")
            raise
    
    def _generate_html_report(self, analysis_results: Dict[str, Any], output_path: str) -> None:
        """Generate HTML summary report."""
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Car Price Feature Selection - Analysis Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #2c3e50; }}
                h2 {{ color: #34495e; border-bottom: 2px solid #3498db; }}
                h3 {{ color: #7f8c8d; }}
                .metadata {{ background-color: #ecf0f1; padding: 10px; border-radius: 5px; }}
                .finding {{ background-color: #e8f5e8; padding: 10px; margin: 10px 0; border-radius: 5px; }}
                .recommendation {{ background-color: #fff3cd; padding: 10px; margin: 10px 0; border-radius: 5px; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #3498db; color: white; }}
            </style>
        </head>
        <body>
            <h1>Car Price Feature Selection - Analysis Report</h1>
            
            <div class="metadata">
                <strong>Generated:</strong> {self.export_metadata['export_timestamp']}<br>
                <strong>Version:</strong> {self.export_metadata['exporter_version']}
            </div>
            
            <h2>Executive Summary</h2>
            <p>This report presents the results of comprehensive feature selection analysis for car price prediction.</p>
        """
        
        # Add findings sections
        if 'feature_importance' in analysis_results:
            html_content += "<h2>Feature Importance Analysis</h2>"
            for method, results in analysis_results['feature_importance'].items():
                if isinstance(results, dict) and 'feature_names' in results:
                    top_features = results['feature_names'][:5]
                    html_content += f"""
                    <div class="finding">
                        <strong>{method.replace('_', ' ').title()}:</strong> {', '.join(top_features)}
                    </div>
                    """
        
        # Add recommendations
        html_content += """
            <h2>Recommendations</h2>
            <div class="recommendation">
                <ol>
                    <li><strong>Feature Selection:</strong> Use the consensus features identified across multiple methods</li>
                    <li><strong>Model Selection:</strong> Consider the best-performing feature subset for final model training</li>
                    <li><strong>Validation:</strong> Perform additional validation on unseen data</li>
                    <li><strong>Monitoring:</strong> Monitor feature importance over time as new data becomes available</li>
                </ol>
            </div>
            
            <h2>Technical Details</h2>
            <p>For detailed technical information, please refer to the exported data files and visualizations.</p>
        </body>
        </html>
        """
        
        # Write HTML report
        try:
            with open(output_path, 'w') as f:
                f.write(html_content)
            self.logger.info(f"Successfully generated HTML report: {output_path}")
        except Exception as e:
            self.logger.error(f"Failed to generate HTML report: {str(e)}")
            raise
    
    def export_feature_subsets(self, subsets: Dict[str, Dict[str, List[int]]], 
                             feature_names: List[str],
                             output_path: str) -> None:
        """
        Export feature subsets for different methods and sizes.
        
        Args:
            subsets: Nested dict of method -> subset_name -> feature indices
            feature_names: List of all feature names
            output_path: Path to save the CSV file
        """
        self.logger.info(f"Exporting feature subsets to {output_path}")
        
        export_data = []
        
        for method_name, method_subsets in subsets.items():
            for subset_name, feature_indices in method_subsets.items():
                subset_features = [feature_names[i] for i in feature_indices if i < len(feature_names)]
                
                export_data.append({
                    'method': method_name,
                    'subset_name': subset_name,
                    'feature_count': len(feature_indices),
                    'features': ', '.join(subset_features),
                    'feature_indices': ', '.join(map(str, feature_indices))
                })
        
        # Create DataFrame and save
        df = pd.DataFrame(export_data)
        df['export_timestamp'] = self.export_metadata['export_timestamp']
        
        try:
            df.to_csv(output_path, index=False)
            self.logger.info(f"Successfully exported {len(df)} feature subsets to {output_path}")
        except Exception as e:
            self.logger.error(f"Failed to export feature subsets to {output_path}: {str(e)}")
            raise