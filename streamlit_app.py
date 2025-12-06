"""
Streamlit Web Application
User interface for Amazon Delivery Time Prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import sys

# Add the project directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Page configuration
st.set_page_config(
    page_title="Amazon Delivery Time Prediction",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-title {
        color: #FF9900;
        text-align: center;
        font-size: 40px;
        font-weight: bold;
        margin-bottom: 30px;
    }
    .metric-box {
        background-color: #f0f0f0;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)


def load_model(model_name):
    """Load a trained model from disk"""
    filepath = f'trained_models/{model_name.replace(" ", "_")}.pkl'
    if os.path.exists(filepath):
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    else:
        st.error(f"Model file not found: {filepath}")
        return None


def predict_delivery_time(model, features_dict):
    """Make a prediction using the model"""
    try:
        # Create DataFrame with all features
        features_df = pd.DataFrame([features_dict])
        
        # Ensure all required columns are present in the same order as training
        required_features = [
            'Agent_Age', 'Agent_Rating', 'Store_Latitude', 'Store_Longitude',
            'Drop_Latitude', 'Drop_Longitude', 'Distance_km', 'Order_DayOfWeek',
            'Order_Month', 'Order_Hour', 'Order_Minute', 'Pickup_Hour',
            'Order_ID_encoded', 'Weather_encoded', 'Traffic_encoded',
            'Vehicle_encoded', 'Area_encoded', 'Category_encoded'
        ]
        
        # Ensure all columns exist
        for col in required_features:
            if col not in features_df.columns:
                features_df[col] = 0
        
        # Select only required features in correct order
        features_df = features_df[required_features]
        
        prediction = model.predict(features_df)[0]
        return prediction
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        import traceback
        st.error(traceback.format_exc())
        return None


def main():
    """Main Streamlit application"""
    
    # Title
    st.markdown('<div class="main-title">🚚 Amazon Delivery Time Predictor</div>', 
                unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select a page:",
        ["🏠 Home", "🔮 Predict Delivery Time", "📊 About the Model"]
    )
    
    if page == "🏠 Home":
        show_home_page()
    elif page == "🔮 Predict Delivery Time":
        show_prediction_page()
    elif page == "📊 About the Model":
        show_about_page()


def show_home_page():
    """Display home page"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Welcome!")
        st.write("""
        This application predicts delivery times for Amazon orders based on various factors including:
        
        - **Distance**: Distance between store and delivery location
        - **Agent Details**: Agent age and rating
        - **Weather**: Current weather conditions
        - **Traffic**: Traffic conditions during delivery
        - **Time Factors**: Hour of day, day of week
        - **Vehicle Type**: Mode of transportation
        - **Product Category**: Type of product being delivered
        - **Area Type**: Urban or metropolitan area
        """)
    
    with col2:
        st.header("Key Features")
        st.info("""
        ✓ Real-time predictions\n
        ✓ Multiple ML models\n
        ✓ Easy-to-use interface\n
        ✓ Detailed analysis\n
        ✓ Historical data tracking
        """)
    
    st.markdown("---")
    
    st.header("How to Use")
    st.markdown("""
    1. **Navigate** to "Predict Delivery Time" using the sidebar
    2. **Enter** the order details in the input fields
    3. **Select** your preferred ML model
    4. **Click** "Predict" to get the estimated delivery time
    5. **Review** the prediction results
    """)


def show_prediction_page():
    """Display prediction page"""
    st.header("📋 Enter Order Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Geographic Information")
        distance = st.number_input(
            "Distance (km)",
            min_value=0.0,
            max_value=100.0,
            value=10.0,
            step=0.1
        )
        
        store_lat = st.number_input(
            "Store Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=40.7128,
            step=0.0001
        )
        
        store_lon = st.number_input(
            "Store Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=-74.0060,
            step=0.0001
        )
        
        drop_lat = st.number_input(
            "Drop Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=40.7580,
            step=0.0001
        )
        
        drop_lon = st.number_input(
            "Drop Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=-73.9855,
            step=0.0001
        )
    
    with col2:
        st.subheader("Agent Information")
        agent_age = st.number_input(
            "Agent Age",
            min_value=18,
            max_value=80,
            value=30,
            step=1
        )
        
        agent_rating = st.slider(
            "Agent Rating",
            min_value=1.0,
            max_value=5.0,
            value=4.0,
            step=0.1
        )
        
        st.subheader("Delivery Conditions")
        weather = st.selectbox(
            "Weather Condition",
            ["Sunny", "Rainy", "Cloudy", "Foggy", "Snowy"]
        )
        
        traffic = st.selectbox(
            "Traffic Condition",
            ["Low", "Medium", "High", "Very High"]
        )
        
        vehicle = st.selectbox(
            "Vehicle Type",
            ["Bike", "Scooter", "Car", "Van"]
        )
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("Order Information")
        category = st.selectbox(
            "Product Category",
            ["Electronics", "Clothing", "Food", "Books", "Home", "Sports"]
        )
        
        area = st.selectbox(
            "Area Type",
            ["Urban", "Metropolitan", "Suburban"]
        )
        
        order_hour = st.slider(
            "Order Hour (24-hour format)",
            min_value=0,
            max_value=23,
            value=12,
            step=1
        )
    
    with col4:
        st.subheader("Time Information")
        order_day = st.slider(
            "Order Day of Week (0=Monday, 6=Sunday)",
            min_value=0,
            max_value=6,
            value=3,
            step=1
        )
        
        order_month = st.slider(
            "Order Month (1-12)",
            min_value=1,
            max_value=12,
            value=6,
            step=1
        )
        
        pickup_hour = st.slider(
            "Pickup Hour (24-hour format)",
            min_value=0,
            max_value=23,
            value=13,
            step=1
        )
    
    st.markdown("---")
    
    col_model, col_predict = st.columns([2, 1])
    
    with col_model:
        model_choice = st.selectbox(
            "Select ML Model",
            ["Linear Regression", "Random Forest", "Gradient Boosting"],
            index=1  # Default to Random Forest
        )
    
    with col_predict:
        predict_button = st.button("🔮 Predict Delivery Time", type="primary", use_container_width=True)
    
    if predict_button:
        # Create features dictionary with all required features
        features_dict = {
            'Agent_Age': agent_age,
            'Agent_Rating': agent_rating,
            'Store_Latitude': store_lat,
            'Store_Longitude': store_lon,
            'Drop_Latitude': drop_lat,
            'Drop_Longitude': drop_lon,
            'Distance_km': distance,
            'Order_DayOfWeek': order_day,
            'Order_Month': order_month,
            'Order_Hour': order_hour,
            'Order_Minute': 0,  # Default value if not provided
            'Pickup_Hour': pickup_hour,
            'Order_ID_encoded': 0,  # Default value
            'Weather_encoded': encode_categorical(weather, ['Sunny', 'Rainy', 'Cloudy', 'Foggy', 'Snowy']),
            'Traffic_encoded': encode_categorical(traffic, ['Low', 'Medium', 'High', 'Very High']),
            'Vehicle_encoded': encode_categorical(vehicle, ['Bike', 'Scooter', 'Car', 'Van']),
            'Area_encoded': encode_categorical(area, ['Urban', 'Metropolitan', 'Suburban']),
            'Category_encoded': encode_categorical(category, ['Electronics', 'Clothing', 'Food', 'Books', 'Home', 'Sports']),
        }
        
        # Load model and make prediction
        model = load_model(model_choice)
        if model is not None:
            prediction = predict_delivery_time(model, features_dict)
            
            if prediction is not None:
                st.success("✅ Prediction Complete!")
                
                # Display results
                col_result1, col_result2, col_result3 = st.columns(3)
                
                with col_result1:
                    st.metric(
                        label="Estimated Delivery Time",
                        value=f"{prediction:.2f} hours",
                        delta=None
                    )
                
                with col_result2:
                    st.metric(
                        label="Estimated Minutes",
                        value=f"{(prediction * 60):.0f} min"
                    )
                
                with col_result3:
                    st.metric(
                        label="Model Used",
                        value=model_choice
                    )
                
                # Additional insights
                st.subheader("📊 Delivery Insights")
                col_i1, col_i2, col_i3 = st.columns(3)
                
                with col_i1:
                    st.info(f"**Distance**: {distance:.1f} km")
                
                with col_i2:
                    st.info(f"**Agent Rating**: {agent_rating:.1f}/5.0")
                
                with col_i3:
                    st.info(f"**Weather**: {weather}")


def encode_categorical(value, categories):
    """Encode categorical variable to numeric"""
    try:
        return categories.index(value)
    except ValueError:
        return 0


def show_about_page():
    """Display about page"""
    st.header("📊 About the Model")
    
    st.subheader("Project Overview")
    st.write("""
    This project aims to predict delivery times for e-commerce orders based on various factors
    such as product size, distance, traffic conditions, and shipping method. The model uses
    advanced machine learning techniques to provide accurate delivery time estimates.
    """)
    
    st.subheader("Models Implemented")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("""
        **Linear Regression**
        - Fast training
        - Good for baseline
        - Easy to interpret
        """)
    
    with col2:
        st.info("""
        **Random Forest**
        - Handles non-linearity
        - Feature importance
        - Good accuracy
        """)
    
    with col3:
        st.info("""
        **Gradient Boosting**
        - High accuracy
        - Complex patterns
        - Best performance
        """)
    
    st.subheader("Data Features")
    st.markdown("""
    - **Agent Information**: Age and rating of delivery agent
    - **Geographic Data**: Store and delivery coordinates
    - **Weather Conditions**: Impact on delivery time
    - **Traffic Conditions**: Real-time traffic data
    - **Time Factors**: Hour of day, day of week
    - **Vehicle Type**: Transportation mode
    - **Product Category**: Type of item being delivered
    - **Area Type**: Urban vs Metropolitan
    """)
    
    st.subheader("Model Performance Metrics")
    st.write("""
    Models are evaluated using:
    - **RMSE** (Root Mean Squared Error)
    - **MAE** (Mean Absolute Error)
    - **R² Score** (Coefficient of Determination)
    """)
    
    st.subheader("Technology Stack")
    tech_col1, tech_col2, tech_col3 = st.columns(3)
    
    with tech_col1:
        st.write("**Data Processing**")
        st.write("- Pandas")
        st.write("- NumPy")
    
    with tech_col2:
        st.write("**Machine Learning**")
        st.write("- Scikit-learn")
        st.write("- XGBoost")
    
    with tech_col3:
        st.write("**Deployment**")
        st.write("- Streamlit")
        st.write("- MLflow")


if __name__ == "__main__":
    main()
