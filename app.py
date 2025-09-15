"""
Wine Quality Prediction Streamlit App
Complete ML deployment with interactive web interface
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #722F37;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #8B4513;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #722F37;
    }
    .prediction-result {
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .high-quality {
        background-color: #d4edda;
        color: #155724;
        border: 2px solid #c3e6cb;
    }
    .medium-quality {
        background-color: #fff3cd;
        color: #856404;
        border: 2px solid #ffeaa7;
    }
    .low-quality {
        background-color: #f8d7da;
        color: #721c24;
        border: 2px solid #f5c6cb;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load the wine quality dataset."""
    try:
        df = pd.read_csv('data/wine_quality_dataset.csv')
        return df
    except FileNotFoundError:
        st.error("Dataset not found. Please run the data preparation script first.")
        return None

@st.cache_resource
def load_model():
    """Load the trained model and preprocessing objects."""
    try:
        with open('wine_quality_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('wine_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('model_info.pkl', 'rb') as f:
            model_info = pickle.load(f)
        return model, scaler, model_info
    except FileNotFoundError:
        st.error("Model files not found. Please train the model first.")
        return None, None, None

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🍷 Wine Quality Predictor</h1>', unsafe_allow_html=True)
    st.markdown("**Predict wine quality using machine learning based on physicochemical properties**")
    
    # Load data and model
    df = load_data()
    model, scaler, model_info = load_model()
    
    if df is None or model is None:
        st.stop()
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a section:",
        ["🏠 Home", "📊 Data Exploration", "📈 Visualizations", "🔮 Make Prediction", "📋 Model Performance"]
    )
    
    if page == "🏠 Home":
        show_home_page(df, model_info)
    elif page == "📊 Data Exploration":
        show_data_exploration(df)
    elif page == "📈 Visualizations":
        show_visualizations(df)
    elif page == "🔮 Make Prediction":
        show_prediction_page(model, scaler, model_info)
    elif page == "📋 Model Performance":
        show_model_performance(model_info)

def show_home_page(df, model_info):
    """Display the home page with project overview."""
    
    st.markdown('<h2 class="sub-header">Project Overview</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Samples", f"{len(df):,}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Features", len(df.columns) - 2)  # Exclude quality and wine_type
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        if model_info:
            st.metric("Model Accuracy", f"{model_info['test_accuracy']:.1%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Dataset description
    st.markdown('<h3 class="sub-header">About the Dataset</h3>', unsafe_allow_html=True)
    st.write("""
    This application uses the **Wine Quality Dataset** which contains physicochemical properties 
    of red and white wines along with quality ratings. The dataset includes:
    
    - **11 physicochemical features** (acidity, sugar, alcohol content, etc.)
    - **Quality ratings** from 3 to 9 (expert evaluations)
    - **Wine types** (red and white wines)
    - **6,497 total samples** from Portuguese wines
    """)
    
    # Model information
    if model_info:
        st.markdown('<h3 class="sub-header">Model Information</h3>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Algorithm:** {model_info['model_name']}")
            st.write(f"**Test Accuracy:** {model_info['test_accuracy']:.1%}")
            st.write(f"**Cross-validation Score:** {model_info['cv_score']:.1%}")
        
        with col2:
            st.write("**Quality Categories:**")
            for category in model_info['target_classes']:
                st.write(f"- {category}")
    
    # Instructions
    st.markdown('<h3 class="sub-header">How to Use This App</h3>', unsafe_allow_html=True)
    st.write("""
    1. **📊 Data Exploration**: Explore the dataset structure and statistics
    2. **📈 Visualizations**: View interactive charts and correlations
    3. **🔮 Make Prediction**: Input wine properties to predict quality
    4. **📋 Model Performance**: Review model evaluation metrics
    """)

def show_data_exploration(df):
    """Display data exploration section."""
    
    st.markdown('<h2 class="sub-header">Data Exploration</h2>', unsafe_allow_html=True)
    
    # Dataset overview
    st.markdown("### Dataset Overview")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Dataset Shape:**", df.shape)
        st.write("**Memory Usage:**", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    with col2:
        st.write("**Wine Types:**")
        wine_counts = df['wine_type'].value_counts()
        for wine_type, count in wine_counts.items():
            st.write(f"- {wine_type.title()}: {count:,} samples")
    
    # Data filtering
    st.markdown("### Interactive Data Filtering")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        wine_type_filter = st.selectbox("Wine Type", ["All"] + list(df['wine_type'].unique()))
    
    with col2:
        quality_range = st.slider("Quality Range", 
                                 int(df['quality'].min()), 
                                 int(df['quality'].max()), 
                                 (int(df['quality'].min()), int(df['quality'].max())))
    
    with col3:
        alcohol_range = st.slider("Alcohol Content", 
                                 float(df['alcohol'].min()), 
                                 float(df['alcohol'].max()), 
                                 (float(df['alcohol'].min()), float(df['alcohol'].max())))
    
    # Apply filters
    filtered_df = df.copy()
    
    if wine_type_filter != "All":
        filtered_df = filtered_df[filtered_df['wine_type'] == wine_type_filter]
    
    filtered_df = filtered_df[
        (filtered_df['quality'] >= quality_range[0]) & 
        (filtered_df['quality'] <= quality_range[1])
    ]
    
    filtered_df = filtered_df[
        (filtered_df['alcohol'] >= alcohol_range[0]) & 
        (filtered_df['alcohol'] <= alcohol_range[1])
    ]
    
    st.write(f"**Filtered Dataset:** {len(filtered_df):,} samples")
    
    # Display sample data
    st.markdown("### Sample Data")
    st.dataframe(filtered_df.head(10), use_container_width=True)
    
    # Basic statistics
    st.markdown("### Statistical Summary")
    st.dataframe(filtered_df.describe(), use_container_width=True)
    
    # Missing values check
    st.markdown("### Data Quality Check")
    missing_values = df.isnull().sum()
    if missing_values.sum() == 0:
        st.success("✅ No missing values found in the dataset!")
    else:
        st.warning("⚠️ Missing values detected:")
        st.write(missing_values[missing_values > 0])

def show_visualizations(df):
    """Display interactive visualizations."""
    
    st.markdown('<h2 class="sub-header">Data Visualizations</h2>', unsafe_allow_html=True)
    
    # Quality distribution
    st.markdown("### Wine Quality Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_quality = px.histogram(df, x='quality', color='wine_type', 
                                  title='Quality Distribution by Wine Type',
                                  labels={'quality': 'Quality Rating', 'count': 'Number of Wines'})
        st.plotly_chart(fig_quality, use_container_width=True)
    
    with col2:
        quality_stats = df.groupby('wine_type')['quality'].agg(['mean', 'std', 'count']).round(2)
        st.write("**Quality Statistics by Wine Type:**")
        st.dataframe(quality_stats)
    
    # Feature correlations
    st.markdown("### Feature Correlations")
    
    # Select numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    correlation_matrix = df[numeric_cols].corr()
    
    fig_corr = px.imshow(correlation_matrix, 
                        title='Feature Correlation Heatmap',
                        color_continuous_scale='RdBu_r',
                        aspect='auto')
    fig_corr.update_layout(height=600)
    st.plotly_chart(fig_corr, use_container_width=True)
    
    # Feature distributions
    st.markdown("### Feature Distributions")
    
    feature_to_plot = st.selectbox("Select feature to visualize:", numeric_cols)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_dist = px.histogram(df, x=feature_to_plot, color='wine_type',
                               title=f'{feature_to_plot.title()} Distribution',
                               marginal='box')
        st.plotly_chart(fig_dist, use_container_width=True)
    
    with col2:
        fig_box = px.box(df, x='wine_type', y=feature_to_plot, color='wine_type',
                        title=f'{feature_to_plot.title()} by Wine Type')
        st.plotly_chart(fig_box, use_container_width=True)
    
    # Quality vs Features scatter plot
    st.markdown("### Quality vs Features Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        x_feature = st.selectbox("X-axis feature:", numeric_cols, index=0)
    
    with col2:
        y_feature = st.selectbox("Y-axis feature:", numeric_cols, index=1)
    
    fig_scatter = px.scatter(df, x=x_feature, y=y_feature, color='quality',
                           size='alcohol', hover_data=['wine_type'],
                           title=f'{x_feature.title()} vs {y_feature.title()}',
                           color_continuous_scale='viridis')
    st.plotly_chart(fig_scatter, use_container_width=True)

def show_prediction_page(model, scaler, model_info):
    """Display the prediction interface."""
    
    st.markdown('<h2 class="sub-header">Wine Quality Prediction</h2>', unsafe_allow_html=True)
    st.write("Enter the wine's physicochemical properties to predict its quality category.")
    
    # Input form
    with st.form("prediction_form"):
        st.markdown("### Wine Properties")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            fixed_acidity = st.number_input("Fixed Acidity", min_value=0.0, max_value=20.0, value=7.0, step=0.1)
            volatile_acidity = st.number_input("Volatile Acidity", min_value=0.0, max_value=2.0, value=0.4, step=0.01)
            citric_acid = st.number_input("Citric Acid", min_value=0.0, max_value=2.0, value=0.3, step=0.01)
            residual_sugar = st.number_input("Residual Sugar", min_value=0.0, max_value=50.0, value=2.0, step=0.1)
        
        with col2:
            chlorides = st.number_input("Chlorides", min_value=0.0, max_value=1.0, value=0.08, step=0.001)
            free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
            total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", min_value=0.0, max_value=300.0, value=120.0, step=1.0)
            density = st.number_input("Density", min_value=0.9, max_value=1.1, value=0.996, step=0.001)
        
        with col3:
            ph = st.number_input("pH", min_value=2.0, max_value=5.0, value=3.2, step=0.01)
            sulphates = st.number_input("Sulphates", min_value=0.0, max_value=2.0, value=0.6, step=0.01)
            alcohol = st.number_input("Alcohol Content (%)", min_value=8.0, max_value=16.0, value=10.5, step=0.1)
            wine_type = st.selectbox("Wine Type", ["red", "white"])
        
        submitted = st.form_submit_button("🔮 Predict Quality", use_container_width=True)
        
        if submitted:
            # Prepare input data
            wine_type_encoded = 1 if wine_type == "white" else 0
            
            input_data = np.array([[
                fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
                chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density,
                ph, sulphates, alcohol, wine_type_encoded
            ]])
            
            # Make prediction
            try:
                # Scale the input if needed
                if hasattr(model, 'predict_proba'):
                    # For models that need scaling
                    if any(name in str(type(model)) for name in ['SVC', 'LogisticRegression']):
                        input_scaled = scaler.transform(input_data)
                        prediction = model.predict(input_scaled)[0]
                        probabilities = model.predict_proba(input_scaled)[0]
                    else:
                        prediction = model.predict(input_data)[0]
                        probabilities = model.predict_proba(input_data)[0]
                    
                    # Display prediction
                    st.markdown("### Prediction Result")
                    
                    # Determine styling based on prediction
                    if prediction == "High":
                        style_class = "high-quality"
                        emoji = "🏆"
                    elif prediction == "Medium":
                        style_class = "medium-quality"
                        emoji = "👍"
                    else:
                        style_class = "low-quality"
                        emoji = "📉"
                    
                    st.markdown(f'''
                    <div class="prediction-result {style_class}">
                        {emoji} Predicted Quality: {prediction}
                    </div>
                    ''', unsafe_allow_html=True)
                    
                    # Show confidence scores
                    st.markdown("### Prediction Confidence")
                    
                    confidence_df = pd.DataFrame({
                        'Quality Category': model_info['target_classes'],
                        'Probability': probabilities
                    }).sort_values('Probability', ascending=False)
                    
                    fig_conf = px.bar(confidence_df, x='Quality Category', y='Probability',
                                     title='Prediction Confidence Scores',
                                     color='Probability',
                                     color_continuous_scale='viridis')
                    fig_conf.update_layout(showlegend=False)
                    st.plotly_chart(fig_conf, use_container_width=True)
                    
                    # Feature importance (if available)
                    if hasattr(model, 'feature_importances_'):
                        st.markdown("### Feature Importance for this Prediction")
                        
                        feature_names = model_info['feature_names']
                        importance_df = pd.DataFrame({
                            'Feature': feature_names,
                            'Importance': model.feature_importances_
                        }).sort_values('Importance', ascending=True)
                        
                        fig_imp = px.bar(importance_df, x='Importance', y='Feature',
                                        orientation='h',
                                        title='Feature Importance in Model')
                        st.plotly_chart(fig_imp, use_container_width=True)
                
            except Exception as e:
                st.error(f"Prediction error: {str(e)}")

def show_model_performance(model_info):
    """Display model performance metrics."""
    
    st.markdown('<h2 class="sub-header">Model Performance</h2>', unsafe_allow_html=True)
    
    if model_info:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Model Algorithm", model_info['model_name'])
        
        with col2:
            st.metric("Test Accuracy", f"{model_info['test_accuracy']:.1%}")
        
        with col3:
            st.metric("CV Score", f"{model_info['cv_score']:.1%}")
        
        st.markdown("---")
        
        # Model details
        st.markdown("### Model Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Target Classes:**")
            for i, class_name in enumerate(model_info['target_classes']):
                st.write(f"{i}: {class_name}")
        
        with col2:
            st.write("**Input Features:**")
            for feature in model_info['feature_names']:
                st.write(f"• {feature}")
        
        # Performance interpretation
        st.markdown("### Performance Interpretation")
        
        accuracy = model_info['test_accuracy']
        
        if accuracy >= 0.9:
            st.success("🎉 Excellent model performance! The model achieves very high accuracy.")
        elif accuracy >= 0.8:
            st.info("👍 Good model performance! The model provides reliable predictions.")
        elif accuracy >= 0.7:
            st.warning("⚠️ Moderate model performance. Consider feature engineering or trying different algorithms.")
        else:
            st.error("❌ Poor model performance. The model needs significant improvement.")
        
        # Model usage tips
        st.markdown("### Usage Tips")
        st.write("""
        - **High Quality (7-9)**: Premium wines with excellent characteristics
        - **Medium Quality (5-6)**: Good wines suitable for regular consumption  
        - **Low Quality (3-4)**: Basic wines that may need improvement
        
        **Best Practices:**
        - Ensure input values are within reasonable ranges for wine properties
        - Consider the wine type (red vs white) as it significantly affects quality prediction
        - Use the confidence scores to assess prediction reliability
        """)
    
    else:
        st.error("Model information not available. Please train the model first.")

if __name__ == "__main__":
    main()
