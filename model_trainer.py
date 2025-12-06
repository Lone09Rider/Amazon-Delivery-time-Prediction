"""
Model Training Module
Handles training and evaluation of regression models with MLflow tracking
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import mlflow
import mlflow.sklearn
import logging
import pickle
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Class for training and evaluating regression models"""
    
    def __init__(self, df, target_column='Delivery_Time', test_size=0.2, random_state=42):
        """
        Initialize ModelTrainer
        
        Args:
            df: Preprocessed and feature-engineered dataframe
            target_column: Target column name
            test_size: Test set size ratio
            random_state: Random seed for reproducibility
        """
        self.df = df.copy()
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        self.models = {}
        self.predictions = {}
        self.metrics = {}
        
        # Create models directory
        self.models_dir = 'trained_models'
        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir)
    
    def prepare_data(self):
        """Prepare features and target for modeling"""
        logger.info("Preparing data for modeling...")
        
        # Separate features and target
        if self.target_column not in self.df.columns:
            logger.error(f"Target column '{self.target_column}' not found")
            raise ValueError(f"Target column '{self.target_column}' not found")
        
        # Remove non-numeric columns if they exist
        X = self.df.select_dtypes(include=[np.number]).drop(columns=[self.target_column], errors='ignore')
        y = self.df[self.target_column]
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        
        logger.info(f"Training set size: {self.X_train.shape}")
        logger.info(f"Test set size: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_linear_regression(self):
        """Train Linear Regression model"""
        logger.info("Training Linear Regression model...")
        
        with mlflow.start_run(run_name='Linear_Regression'):
            model = LinearRegression()
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            y_pred_train = model.predict(self.X_train)
            y_pred_test = model.predict(self.X_test)
            
            # Calculate metrics
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            train_mae = mean_absolute_error(self.y_train, y_pred_train)
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            train_r2 = r2_score(self.y_train, y_pred_train)
            test_r2 = r2_score(self.y_test, y_pred_test)
            
            # Log parameters and metrics
            mlflow.log_param("model_type", "Linear Regression")
            mlflow.log_metric("train_rmse", train_rmse)
            mlflow.log_metric("test_rmse", test_rmse)
            mlflow.log_metric("train_mae", train_mae)
            mlflow.log_metric("test_mae", test_mae)
            mlflow.log_metric("train_r2", train_r2)
            mlflow.log_metric("test_r2", test_r2)
            
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            self.models['Linear Regression'] = model
            self.predictions['Linear Regression'] = y_pred_test
            self.metrics['Linear Regression'] = {
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_r2': train_r2,
                'test_r2': test_r2
            }
            
            logger.info(f"Linear Regression - Test RMSE: {test_rmse:.4f}, Test R²: {test_r2:.4f}")
        
        return model
    
    def train_random_forest(self, n_estimators=100, max_depth=15, random_state=42):
        """Train Random Forest Regressor model"""
        logger.info("Training Random Forest Regressor model...")
        
        with mlflow.start_run(run_name='Random_Forest'):
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=-1
            )
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            y_pred_train = model.predict(self.X_train)
            y_pred_test = model.predict(self.X_test)
            
            # Calculate metrics
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            train_mae = mean_absolute_error(self.y_train, y_pred_train)
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            train_r2 = r2_score(self.y_train, y_pred_train)
            test_r2 = r2_score(self.y_test, y_pred_test)
            
            # Log parameters and metrics
            mlflow.log_param("model_type", "Random Forest")
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", max_depth)
            mlflow.log_metric("train_rmse", train_rmse)
            mlflow.log_metric("test_rmse", test_rmse)
            mlflow.log_metric("train_mae", train_mae)
            mlflow.log_metric("test_mae", test_mae)
            mlflow.log_metric("train_r2", train_r2)
            mlflow.log_metric("test_r2", test_r2)
            
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            self.models['Random Forest'] = model
            self.predictions['Random Forest'] = y_pred_test
            self.metrics['Random Forest'] = {
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_r2': train_r2,
                'test_r2': test_r2
            }
            
            logger.info(f"Random Forest - Test RMSE: {test_rmse:.4f}, Test R²: {test_r2:.4f}")
        
        return model
    
    def train_gradient_boosting(self, n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42):
        """Train Gradient Boosting Regressor model"""
        logger.info("Training Gradient Boosting Regressor model...")
        
        with mlflow.start_run(run_name='Gradient_Boosting'):
            model = GradientBoostingRegressor(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=random_state
            )
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            y_pred_train = model.predict(self.X_train)
            y_pred_test = model.predict(self.X_test)
            
            # Calculate metrics
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            train_mae = mean_absolute_error(self.y_train, y_pred_train)
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            train_r2 = r2_score(self.y_train, y_pred_train)
            test_r2 = r2_score(self.y_test, y_pred_test)
            
            # Log parameters and metrics
            mlflow.log_param("model_type", "Gradient Boosting")
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("learning_rate", learning_rate)
            mlflow.log_param("max_depth", max_depth)
            mlflow.log_metric("train_rmse", train_rmse)
            mlflow.log_metric("test_rmse", test_rmse)
            mlflow.log_metric("train_mae", train_mae)
            mlflow.log_metric("test_mae", test_mae)
            mlflow.log_metric("train_r2", train_r2)
            mlflow.log_metric("test_r2", test_r2)
            
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            self.models['Gradient Boosting'] = model
            self.predictions['Gradient Boosting'] = y_pred_test
            self.metrics['Gradient Boosting'] = {
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_r2': train_r2,
                'test_r2': test_r2
            }
            
            logger.info(f"Gradient Boosting - Test RMSE: {test_rmse:.4f}, Test R²: {test_r2:.4f}")
        
        return model
    
    def save_models(self):
        """Save trained models to disk"""
        logger.info("Saving trained models...")
        
        for model_name, model in self.models.items():
            filepath = os.path.join(self.models_dir, f'{model_name.replace(" ", "_")}.pkl')
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
            logger.info(f"Model saved: {filepath}")
    
    def get_best_model(self):
        """Get the best model based on test RMSE"""
        best_model_name = min(self.metrics.keys(), 
                             key=lambda x: self.metrics[x]['test_rmse'])
        best_rmse = self.metrics[best_model_name]['test_rmse']
        
        logger.info(f"Best model: {best_model_name} (Test RMSE: {best_rmse:.4f})")
        return best_model_name, self.models[best_model_name]
    
    def get_metrics_summary(self):
        """Get summary of all model metrics"""
        summary_df = pd.DataFrame(self.metrics).T
        logger.info("\nModel Performance Summary:")
        logger.info(summary_df)
        
        return summary_df
    
    def train_all_models(self):
        """Train all models"""
        logger.info("Starting model training pipeline...")
        
        # Set MLflow experiment
        mlflow.set_experiment("Amazon_Delivery_Time_Prediction")
        
        # Prepare data
        self.prepare_data()
        
        # Train models
        self.train_linear_regression()
        self.train_random_forest()
        self.train_gradient_boosting()
        
        # Save models
        self.save_models()
        
        # Get summary
        summary = self.get_metrics_summary()
        
        logger.info("Model training completed successfully")
        return summary


def main():
    """Main function for testing"""
    logger.info("Model Training Module - Ready for use")


if __name__ == "__main__":
    main()
