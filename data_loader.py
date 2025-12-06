"""
Data Loading and Preprocessing Module
Handles loading, cleaning, and preprocessing of the Amazon delivery dataset
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Class to handle data loading and preprocessing"""
    
    def __init__(self, filepath):
        """
        Initialize DataLoader with filepath
        
        Args:
            filepath: Path to the CSV file
        """
        self.filepath = filepath
        self.df = None
        
    def load_data(self):
        """Load dataset from CSV"""
        try:
            self.df = pd.read_csv(self.filepath)
            logger.info(f"Dataset loaded successfully. Shape: {self.df.shape}")
            return self.df
        except FileNotFoundError:
            logger.error(f"File not found: {self.filepath}")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def handle_missing_values(self):
        """Handle missing values in the dataset"""
        logger.info("Handling missing values...")
        
        # Display missing values
        missing_counts = self.df.isnull().sum()
        if missing_counts.sum() > 0:
            logger.info(f"Missing values:\n{missing_counts[missing_counts > 0]}")
        
        # Fill numerical columns with median
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if self.df[col].isnull().sum() > 0:
                self.df[col].fillna(self.df[col].median(), inplace=True)
        
        # Fill categorical columns with mode
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if self.df[col].isnull().sum() > 0:
                self.df[col].fillna(self.df[col].mode()[0], inplace=True)
        
        logger.info("Missing values handled")
        return self.df
    
    def remove_duplicates(self):
        """Remove duplicate rows"""
        initial_shape = self.df.shape[0]
        self.df.drop_duplicates(inplace=True)
        final_shape = self.df.shape[0]
        
        logger.info(f"Duplicates removed: {initial_shape - final_shape} rows")
        return self.df
    
    def standardize_categorical(self):
        """Standardize categorical variables"""
        logger.info("Standardizing categorical variables...")
        
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            # Convert to lowercase and strip whitespace
            self.df[col] = self.df[col].str.lower().str.strip()
            logger.info(f"Standardized {col}. Unique values: {self.df[col].nunique()}")
        
        return self.df
    
    def preprocess(self):
        """Run complete preprocessing pipeline"""
        logger.info("Starting preprocessing pipeline...")
        
        self.load_data()
        self.handle_missing_values()
        self.remove_duplicates()
        self.standardize_categorical()
        
        logger.info("Preprocessing completed successfully")
        return self.df
    
    def get_data_info(self):
        """Get basic information about the dataset"""
        if self.df is None:
            logger.warning("Data not loaded yet")
            return None
        
        info_dict = {
            'shape': self.df.shape,
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'numeric_stats': self.df.describe().to_dict(),
        }
        return info_dict


def main():
    """Main function for testing"""
    # This would be called when you have the actual dataset
    csv_path = "amazon_delivery.csv"
    
    try:
        loader = DataLoader(csv_path)
        df = loader.preprocess()
        
        logger.info("Dataset Summary:")
        logger.info(f"Shape: {df.shape}")
        logger.info(f"\nFirst few rows:\n{df.head()}")
        logger.info(f"\nColumn names: {list(df.columns)}")
        logger.info(f"\nData types:\n{df.dtypes}")
        
        return df
    except Exception as e:
        logger.error(f"Error in main: {e}")
        return None


if __name__ == "__main__":
    main()
