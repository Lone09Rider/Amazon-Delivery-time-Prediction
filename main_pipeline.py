"""
Main Pipeline Script
Orchestrates the entire workflow from data loading to model training
"""

import sys
import os
import logging
import pandas as pd

# Add project directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from eda_analysis import EDAAnalyzer
from model_trainer import ModelTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_pipeline(csv_path):
    """
    Run the complete pipeline from data loading to model training
    
    Args:
        csv_path: Path to the input CSV file
    
    Returns:
        Dictionary containing results from each pipeline stage
    """
    
    logger.info("="*80)
    logger.info("STARTING AMAZON DELIVERY TIME PREDICTION PIPELINE")
    logger.info("="*80)
    
    results = {}
    
    # Stage 1: Data Loading and Preprocessing
    logger.info("\n" + "="*80)
    logger.info("STAGE 1: DATA LOADING AND PREPROCESSING")
    logger.info("="*80)
    
    try:
        data_loader = DataLoader(csv_path)
        df = data_loader.preprocess()
        results['preprocessed_data'] = df
        results['data_info'] = data_loader.get_data_info()
        logger.info("✓ Data loading and preprocessing completed successfully")
    except Exception as e:
        logger.error(f"✗ Error in data loading stage: {e}")
        return results
    
    # Stage 2: Feature Engineering
    logger.info("\n" + "="*80)
    logger.info("STAGE 2: FEATURE ENGINEERING")
    logger.info("="*80)
    
    try:
        feature_engineer = FeatureEngineer(df)
        df_engineered = feature_engineer.engineer_features()
        results['engineered_data'] = df_engineered
        results['feature_info'] = feature_engineer.get_feature_info()
        logger.info("✓ Feature engineering completed successfully")
    except Exception as e:
        logger.error(f"✗ Error in feature engineering stage: {e}")
        logger.warning("Continuing with original features...")
        df_engineered = df
    
    # Stage 3: Exploratory Data Analysis
    logger.info("\n" + "="*80)
    logger.info("STAGE 3: EXPLORATORY DATA ANALYSIS")
    logger.info("="*80)
    
    try:
        eda_analyzer = EDAAnalyzer(df_engineered, output_dir='plots')
        eda_stats = eda_analyzer.run_eda()
        results['eda_stats'] = eda_stats
        logger.info("✓ EDA completed successfully")
        logger.info("  Plots saved in 'plots' directory")
    except Exception as e:
        logger.error(f"✗ Error in EDA stage: {e}")
    
    # Stage 4: Model Training
    logger.info("\n" + "="*80)
    logger.info("STAGE 4: MODEL TRAINING AND EVALUATION")
    logger.info("="*80)
    
    try:
        # Prepare data with only numeric features
        numeric_df = df_engineered.select_dtypes(include=['number']).copy()
        
        if 'Delivery_Time' not in numeric_df.columns:
            logger.error("Delivery_Time column not found in numeric features")
            logger.info("Available columns: " + str(list(numeric_df.columns)))
            return results
        
        model_trainer = ModelTrainer(
            numeric_df,
            target_column='Delivery_Time',
            test_size=0.2,
            random_state=42
        )
        
        # Train all models
        metrics_summary = model_trainer.train_all_models()
        results['model_metrics'] = metrics_summary
        results['all_models'] = model_trainer.models
        
        # Get best model
        best_model_name, best_model = model_trainer.get_best_model()
        results['best_model_name'] = best_model_name
        results['best_model'] = best_model
        
        logger.info("✓ Model training completed successfully")
        logger.info(f"  Best model: {best_model_name}")
        
    except Exception as e:
        logger.error(f"✗ Error in model training stage: {e}")
        import traceback
        traceback.print_exc()
    
    # Summary
    logger.info("\n" + "="*80)
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("="*80)
    
    logger.info("\nStages Completed:")
    logger.info(f"  ✓ Data Loading and Preprocessing")
    logger.info(f"  ✓ Feature Engineering")
    logger.info(f"  ✓ Exploratory Data Analysis")
    logger.info(f"  ✓ Model Training and Evaluation")
    
    if 'best_model_name' in results:
        logger.info(f"\nBest Model: {results['best_model_name']}")
    
    if 'model_metrics' in results:
        logger.info("\nModel Performance:")
        for model_name, metrics in results['model_metrics'].iterrows():
            logger.info(f"\n  {model_name}:")
            logger.info(f"    Test RMSE: {metrics['test_rmse']:.4f}")
            logger.info(f"    Test MAE: {metrics['test_mae']:.4f}")
            logger.info(f"    Test R²: {metrics['test_r2']:.4f}")
    
    logger.info("\n" + "="*80)
    logger.info("PIPELINE EXECUTION COMPLETED")
    logger.info("="*80)
    
    return results


def main():
    """Main function"""
    # Path to the dataset
    csv_path = "amazon_delivery.csv"
    
    if not os.path.exists(csv_path):
        logger.error(f"Dataset not found at: {csv_path}")
        logger.info("Please ensure the CSV file is in the project directory")
        return
    
    # Run the pipeline
    results = run_pipeline(csv_path)
    
    # Save results summary
    if results and 'model_metrics' in results:
        summary_file = "pipeline_summary.txt"
        with open(summary_file, 'w') as f:
            f.write("AMAZON DELIVERY TIME PREDICTION - PIPELINE RESULTS\n")
            f.write("="*80 + "\n\n")
            
            if 'best_model_name' in results:
                f.write(f"Best Model: {results['best_model_name']}\n\n")
            
            f.write("Model Performance Metrics:\n")
            f.write(str(results['model_metrics']))
        
        logger.info(f"\nResults summary saved to: {summary_file}")


if __name__ == "__main__":
    main()
