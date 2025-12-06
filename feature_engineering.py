"""
Feature Engineering Module
Handles creation of derived features like distance and time-based variables
"""

import pandas as pd
import numpy as np
from math import radians, cos, sin, asin, sqrt
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Class to handle feature engineering"""
    
    def __init__(self, df):
        """
        Initialize FeatureEngineer with dataframe
        
        Args:
            df: Preprocessed dataframe
        """
        self.df = df.copy()
    
    def haversine_distance(self, lat1, lon1, lat2, lon2):
        """
        Calculate the great circle distance between two points 
        on the earth (specified in decimal degrees)
        
        Returns distance in kilometers
        """
        # Convert decimal degrees to radians
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        
        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        r = 6371  # Radius of earth in kilometers
        
        return c * r
    
    def calculate_distance(self):
        """Calculate distance between store and drop locations"""
        logger.info("Calculating distance between store and drop locations...")
        
        if all(col in self.df.columns for col in ['Store_Latitude', 'Store_Longitude', 
                                                     'Drop_Latitude', 'Drop_Longitude']):
            self.df['Distance_km'] = self.df.apply(
                lambda row: self.haversine_distance(
                    row['Store_Latitude'], 
                    row['Store_Longitude'],
                    row['Drop_Latitude'], 
                    row['Drop_Longitude']
                ), axis=1
            )
            logger.info("Distance calculated successfully")
        else:
            logger.warning("Required latitude/longitude columns not found")
        
        return self.df
    
    def extract_time_features(self):
        """Extract time-based features from datetime columns"""
        logger.info("Extracting time-based features...")
        
        # Convert to datetime if not already
        date_cols = [col for col in self.df.columns if 'Date' in col or 'Time' in col]
        
        for col in date_cols:
            if col != 'Delivery_Time':  # Skip target variable
                try:
                    self.df[col] = pd.to_datetime(self.df[col])
                except:
                    logger.warning(f"Could not convert {col} to datetime")
        
        # Extract features from Order_Date
        if 'Order_Date' in self.df.columns:
            self.df['Order_DayOfWeek'] = self.df['Order_Date'].dt.dayofweek
            self.df['Order_Month'] = self.df['Order_Date'].dt.month
            self.df['Order_Hour'] = self.df['Order_Date'].dt.hour if hasattr(self.df['Order_Date'].dt, 'hour') else 0
        
        # Extract features from Order_Time
        if 'Order_Time' in self.df.columns:
            try:
                self.df['Order_Hour'] = pd.to_datetime(self.df['Order_Time'], format='%H:%M:%S').dt.hour
                self.df['Order_Minute'] = pd.to_datetime(self.df['Order_Time'], format='%H:%M:%S').dt.minute
            except:
                logger.warning("Could not extract hour/minute from Order_Time")
        
        # Extract features from Pickup_Time
        if 'Pickup_Time' in self.df.columns:
            try:
                self.df['Pickup_Hour'] = pd.to_datetime(self.df['Pickup_Time'], format='%H:%M:%S').dt.hour
            except:
                logger.warning("Could not extract hour from Pickup_Time")
        
        logger.info("Time-based features extracted")
        return self.df
    
    def encode_categorical(self):
        """Encode categorical variables"""
        logger.info("Encoding categorical variables...")
        
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        self.encoding_dict = {}
        for col in categorical_cols:
            unique_values = self.df[col].unique()
            self.encoding_dict[col] = {val: idx for idx, val in enumerate(unique_values)}
            self.df[f'{col}_encoded'] = self.df[col].map(self.encoding_dict[col])
        
        logger.info(f"Categorical encoding completed for {len(categorical_cols)} columns")
        return self.df
    
    def scale_features(self):
        """Scale numerical features to 0-1 range"""
        logger.info("Scaling numerical features...")
        
        from sklearn.preprocessing import MinMaxScaler
        
        scaler = MinMaxScaler()
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        self.df[numeric_cols] = scaler.fit_transform(self.df[numeric_cols])
        self.scaler = scaler
        
        logger.info("Features scaled successfully")
        return self.df
    
    def engineer_features(self):
        """Run complete feature engineering pipeline"""
        logger.info("Starting feature engineering pipeline...")
        
        self.calculate_distance()
        self.extract_time_features()
        self.encode_categorical()
        # Don't scale yet if we want to preserve original scales for analysis
        
        logger.info("Feature engineering completed")
        return self.df
    
    def get_feature_info(self):
        """Get information about engineered features"""
        info = {
            'original_shape': len(self.df),
            'columns': list(self.df.columns),
            'num_features': len(self.df.columns),
            'feature_types': self.df.dtypes.to_dict(),
        }
        return info


def main():
    """Main function for testing"""
    # This would be called after data preprocessing
    # For now, this is a placeholder
    logger.info("Feature Engineering Module - Ready for use")


if __name__ == "__main__":
    main()
