"""
EDA and Visualization Module
Handles exploratory data analysis and creating visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class EDAAnalyzer:
    """Class for exploratory data analysis"""
    
    def __init__(self, df, output_dir='plots'):
        """
        Initialize EDAAnalyzer
        
        Args:
            df: Dataframe to analyze
            output_dir: Directory to save plots
        """
        self.df = df
        self.output_dir = output_dir
        
        import os
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def plot_delivery_time_distribution(self):
        """Plot distribution of delivery times"""
        logger.info("Creating delivery time distribution plot...")
        
        if 'Delivery_Time' not in self.df.columns:
            logger.warning("Delivery_Time column not found")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(self.df['Delivery_Time'], bins=30, color='skyblue', edgecolor='black')
        axes[0].set_xlabel('Delivery Time (hours)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Distribution of Delivery Times')
        axes[0].grid(True, alpha=0.3)
        
        # Box plot
        axes[1].boxplot(self.df['Delivery_Time'])
        axes[1].set_ylabel('Delivery Time (hours)')
        axes[1].set_title('Box Plot of Delivery Times')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/delivery_time_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Plot saved: delivery_time_distribution.png")
    
    def plot_weather_impact(self):
        """Plot impact of weather on delivery times"""
        logger.info("Creating weather impact plot...")
        
        if 'Weather' not in self.df.columns or 'Delivery_Time' not in self.df.columns:
            logger.warning("Weather or Delivery_Time column not found")
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        self.df.groupby('Weather')['Delivery_Time'].mean().sort_values().plot(kind='barh', ax=ax, color='coral')
        ax.set_xlabel('Average Delivery Time (hours)')
        ax.set_ylabel('Weather Condition')
        ax.set_title('Impact of Weather on Delivery Times')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/weather_impact.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Plot saved: weather_impact.png")
    
    def plot_traffic_impact(self):
        """Plot impact of traffic on delivery times"""
        logger.info("Creating traffic impact plot...")
        
        if 'Traffic' not in self.df.columns or 'Delivery_Time' not in self.df.columns:
            logger.warning("Traffic or Delivery_Time column not found")
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        self.df.groupby('Traffic')['Delivery_Time'].mean().sort_values().plot(kind='barh', ax=ax, color='lightgreen')
        ax.set_xlabel('Average Delivery Time (hours)')
        ax.set_ylabel('Traffic Condition')
        ax.set_title('Impact of Traffic on Delivery Times')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/traffic_impact.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Plot saved: traffic_impact.png")
    
    def plot_distance_vs_delivery_time(self):
        """Plot relationship between distance and delivery time"""
        logger.info("Creating distance vs delivery time plot...")
        
        if 'Distance_km' not in self.df.columns or 'Delivery_Time' not in self.df.columns:
            logger.warning("Distance_km or Delivery_Time column not found")
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.scatter(self.df['Distance_km'], self.df['Delivery_Time'], alpha=0.5, s=30)
        
        # Add trend line
        z = np.polyfit(self.df['Distance_km'].dropna(), self.df['Delivery_Time'], 1)
        p = np.poly1d(z)
        x_trend = np.linspace(self.df['Distance_km'].min(), self.df['Distance_km'].max(), 100)
        ax.plot(x_trend, p(x_trend), "r--", linewidth=2, label='Trend line')
        
        ax.set_xlabel('Distance (km)')
        ax.set_ylabel('Delivery Time (hours)')
        ax.set_title('Relationship between Distance and Delivery Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/distance_vs_delivery_time.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Plot saved: distance_vs_delivery_time.png")
    
    def plot_category_analysis(self):
        """Plot average delivery time by product category"""
        logger.info("Creating category analysis plot...")
        
        if 'Category' not in self.df.columns or 'Delivery_Time' not in self.df.columns:
            logger.warning("Category or Delivery_Time column not found")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        category_delivery = self.df.groupby('Category')['Delivery_Time'].mean().sort_values(ascending=False)
        category_delivery.plot(kind='bar', ax=ax, color='steelblue')
        
        ax.set_xlabel('Product Category')
        ax.set_ylabel('Average Delivery Time (hours)')
        ax.set_title('Average Delivery Time by Product Category')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/category_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Plot saved: category_analysis.png")
    
    def plot_agent_rating_analysis(self):
        """Plot relationship between agent rating and delivery time"""
        logger.info("Creating agent rating analysis plot...")
        
        if 'Agent_Rating' not in self.df.columns or 'Delivery_Time' not in self.df.columns:
            logger.warning("Agent_Rating or Delivery_Time column not found")
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.scatter(self.df['Agent_Rating'], self.df['Delivery_Time'], alpha=0.5, s=30, color='purple')
        
        ax.set_xlabel('Agent Rating')
        ax.set_ylabel('Delivery Time (hours)')
        ax.set_title('Relationship between Agent Rating and Delivery Time')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/agent_rating_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Plot saved: agent_rating_analysis.png")
    
    def plot_correlation_heatmap(self):
        """Plot correlation heatmap for numerical features"""
        logger.info("Creating correlation heatmap...")
        
        # Select only numeric columns
        numeric_df = self.df.select_dtypes(include=[np.number])
        
        if numeric_df.shape[1] < 2:
            logger.warning("Not enough numeric columns for correlation analysis")
            return
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        correlation_matrix = numeric_df.corr()
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                    center=0, ax=ax, square=True, cbar_kws={'label': 'Correlation'})
        
        ax.set_title('Correlation Matrix of Numerical Features')
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Plot saved: correlation_heatmap.png")
    
    def generate_summary_statistics(self):
        """Generate summary statistics"""
        logger.info("Generating summary statistics...")
        
        stats = {
            'total_records': len(self.df),
            'missing_values': self.df.isnull().sum().to_dict(),
            'numeric_summary': self.df.describe().to_dict(),
            'categorical_summary': {col: self.df[col].value_counts().to_dict() 
                                   for col in self.df.select_dtypes(include=['object']).columns}
        }
        
        return stats
    
    def run_eda(self):
        """Run complete EDA pipeline"""
        logger.info("Starting EDA pipeline...")
        
        self.plot_delivery_time_distribution()
        self.plot_weather_impact()
        self.plot_traffic_impact()
        self.plot_distance_vs_delivery_time()
        self.plot_category_analysis()
        self.plot_agent_rating_analysis()
        self.plot_correlation_heatmap()
        
        stats = self.generate_summary_statistics()
        
        logger.info("EDA completed successfully")
        return stats


def main():
    """Main function for testing"""
    logger.info("EDA Module - Ready for use")


if __name__ == "__main__":
    main()
