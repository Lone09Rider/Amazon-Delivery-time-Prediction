# Amazon Delivery Time Prediction

## Project Overview
This project predicts delivery times for Amazon e-commerce orders using machine learning regression models. The system analyzes various factors including distance, traffic conditions, weather, and agent performance to provide accurate delivery time estimates.

## Skills & Technologies

### Python Libraries
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn, XGBoost
- **Visualization**: Matplotlib, Seaborn
- **Model Tracking**: MLflow
- **Web Interface**: Streamlit

### ML Concepts
- Data cleaning and preprocessing
- Feature engineering (geospatial distance, time-based features)
- Exploratory Data Analysis (EDA)
- Regression modeling
- Model evaluation and comparison

## Project Structure

```
.
├── data_loader.py           # Data loading and preprocessing
├── feature_engineering.py   # Feature extraction and transformation
├── eda_analysis.py          # Exploratory data analysis and visualizations
├── model_trainer.py         # Model training with MLflow tracking
├── streamlit_app.py         # Web application interface
├── main_pipeline.py         # Main orchestration script
├── amazon_delivery.csv      # Input dataset (place your data here)
├── trained_models/          # Directory for saved models
└── plots/                   # Directory for EDA visualizations
```

## Dataset Description

**File**: `amazon_delivery.csv`

**Columns**:
- `Order_ID`: Unique identifier for each order
- `Agent_Age`: Age of the delivery agent
- `Agent_Rating`: Rating of the delivery agent (1-5)
- `Store_Latitude/Longitude`: Geographic coordinates of the store
- `Drop_Latitude/Longitude`: Geographic coordinates of delivery address
- `Order_Date`: Date when order was placed
- `Order_Time`: Time when order was placed
- `Pickup_Time`: Time when agent picked up the order
- `Weather`: Weather conditions (Sunny, Rainy, Cloudy, etc.)
- `Traffic`: Traffic conditions (Low, Medium, High, Very High)
- `Vehicle`: Mode of transportation (Bike, Scooter, Car, Van)
- `Area`: Delivery area type (Urban, Metropolitan)
- `Delivery_Time`: **Target variable** - actual delivery time in hours
- `Category`: Product category being delivered

## Setup Instructions

### 1. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn mlflow streamlit
```

### 2. Prepare Dataset

Place your `amazon_delivery.csv` file in the project directory.

### 3. Run the Pipeline

```bash
python main_pipeline.py
```

This will:
- Load and preprocess the data
- Perform feature engineering
- Generate EDA visualizations
- Train multiple regression models
- Track models with MLflow

### 4. Launch Streamlit App

```bash
streamlit run streamlit_app.py
```

Then open your browser to: `http://localhost:8501`

## Features & Functionality

### Data Preprocessing Module (`data_loader.py`)
- Loads CSV dataset
- Handles missing values (median for numeric, mode for categorical)
- Removes duplicate records
- Standardizes categorical variables

### Feature Engineering (`feature_engineering.py`)
- **Distance Calculation**: Uses Haversine formula to calculate distance between store and delivery coordinates
- **Time Features**: Extracts hour, day of week, and month from timestamps
- **Categorical Encoding**: Converts categorical variables to numeric format
- **Feature Scaling**: Normalizes numerical features

### EDA Analysis (`eda_analysis.py`)
Creates visualizations:
- Distribution of delivery times
- Impact of weather on delivery time
- Impact of traffic on delivery time
- Relationship between distance and delivery time
- Product category analysis
- Agent rating vs delivery time correlation
- Feature correlation heatmap

### Model Training (`model_trainer.py`)
Implements three regression models:

1. **Linear Regression**
   - Fast training
   - Good baseline
   - Interpretable

2. **Random Forest Regressor**
   - Handles non-linear patterns
   - Feature importance analysis
   - Better accuracy than linear regression

3. **Gradient Boosting Regressor**
   - Highest accuracy
   - Handles complex patterns
   - Longer training time

**Evaluation Metrics**:
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score (Coefficient of Determination)

All models are tracked with MLflow for comparison.

### Streamlit Application (`streamlit_app.py`)
Interactive web interface with:
- **Home Page**: Project overview and instructions
- **Prediction Page**: Input order details and get delivery time estimates
- **About Page**: Model information and performance metrics

**Features**:
- Real-time predictions
- Multiple model selection
- User-friendly interface
- Input validation

## MLflow Integration

Track and compare all trained models:

```bash
# In a new terminal, start MLflow UI
mlflow ui
```

Access MLflow UI at: `http://localhost:5000`

Features:
- Log model parameters and metrics
- Compare model performance
- Save model versions
- Experiment tracking

## Model Usage

### Training New Models
```python
from model_trainer import ModelTrainer
import pandas as pd

# Load preprocessed data
df = pd.read_csv('processed_data.csv')

# Train models
trainer = ModelTrainer(df)
trainer.train_all_models()
```

### Making Predictions
```python
import pickle

# Load trained model
with open('trained_models/Random_Forest.pkl', 'rb') as f:
    model = pickle.load(f)

# Prepare features
features = {
    'Distance_km': 15.0,
    'Agent_Rating': 4.5,
    # ... other features
}

# Make prediction
prediction = model.predict([list(features.values())])
print(f"Estimated delivery time: {prediction[0]:.2f} hours")
```

## Expected Results

After training, you should expect:

- **Linear Regression**: 
  - Test RMSE: 1.5-2.5 hours
  - Test R²: 0.6-0.7

- **Random Forest**:
  - Test RMSE: 1.0-1.8 hours
  - Test R²: 0.75-0.85

- **Gradient Boosting**:
  - Test RMSE: 0.9-1.6 hours
  - Test R²: 0.8-0.9

*Actual results depend on data quality and size*

## File Descriptions

### Data Loader (`data_loader.py`)
- `DataLoader` class: Handles CSV loading and data cleaning
- Methods: `load_data()`, `handle_missing_values()`, `remove_duplicates()`, `standardize_categorical()`, `preprocess()`

### Feature Engineering (`feature_engineering.py`)
- `FeatureEngineer` class: Creates new features
- Methods: `calculate_distance()`, `extract_time_features()`, `encode_categorical()`, `engineer_features()`

### EDA Analysis (`eda_analysis.py`)
- `EDAAnalyzer` class: Generates exploratory analysis
- Methods: `plot_*()` for various visualizations, `run_eda()`

### Model Training (`model_trainer.py`)
- `ModelTrainer` class: Trains and evaluates models
- Methods: `train_linear_regression()`, `train_random_forest()`, `train_gradient_boosting()`, `train_all_models()`

### Streamlit App (`streamlit_app.py`)
- Interactive web application for predictions
- Three pages: Home, Predict, About

### Main Pipeline (`main_pipeline.py`)
- Orchestrates entire workflow
- Runs all stages sequentially
- Generates summary report

## Troubleshooting

### Common Issues

**1. CSV file not found**
```
Solution: Ensure amazon_delivery.csv is in the project directory
```

**2. Missing columns in data**
```
Solution: Verify CSV has all required columns as per dataset description
```

**3. Model prediction errors**
```
Solution: Ensure features are in correct numeric format
         Check feature names match training data
```

**4. Streamlit port already in use**
```
Solution: streamlit run streamlit_app.py --server.port 8502
```

## Performance Optimization

- Use Random Forest or Gradient Boosting for best accuracy
- Feature engineering significantly improves model performance
- More data improves model generalization
- Cross-validation helps prevent overfitting

## Future Enhancements

- [ ] Add XGBoost model implementation
- [ ] Implement cross-validation
- [ ] Add hyperparameter tuning (GridSearchCV)
- [ ] Deploy to cloud platform
- [ ] Add real-time API endpoint
- [ ] Implement automated retraining

## References

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [MLflow Documentation](https://mlflow.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Pandas Documentation](https://pandas.pydata.org/)

## License

This project is part of the Data Science curriculum.

## Authors

- Created as a capstone project for Amazon Delivery Time Prediction
- Based on e-commerce logistics data analysis

---

**Last Updated**: December 2025
