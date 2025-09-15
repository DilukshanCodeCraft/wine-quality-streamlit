"""
Wine Quality Dataset Preparation Script
Downloads and prepares the Wine Quality dataset from UCI ML Repository
"""

import pandas as pd
import numpy as np
import requests
import os

def download_wine_data():
    """Download wine quality datasets from UCI ML Repository."""
    
    # URLs for red and white wine datasets
    red_wine_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    white_wine_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"
    
    print("Downloading Wine Quality datasets...")
    
    try:
        # Download red wine data
        red_wine = pd.read_csv(red_wine_url, sep=';')
        red_wine['wine_type'] = 'red'
        print(f"Red wine data: {red_wine.shape}")
        
        # Download white wine data  
        white_wine = pd.read_csv(white_wine_url, sep=';')
        white_wine['wine_type'] = 'white'
        print(f"White wine data: {white_wine.shape}")
        
        # Combine datasets
        wine_data = pd.concat([red_wine, white_wine], ignore_index=True)
        print(f"Combined dataset: {wine_data.shape}")
        
        # Save combined dataset
        wine_data.to_csv('wine_quality_dataset.csv', index=False)
        print("Dataset saved as 'wine_quality_dataset.csv'")
        
        # Display basic info
        print("\nDataset Overview:")
        print(f"Total samples: {len(wine_data)}")
        print(f"Features: {len(wine_data.columns)-1}")
        print(f"Red wines: {len(red_wine)}")
        print(f"White wines: {len(white_wine)}")
        print(f"Quality range: {wine_data['quality'].min()} - {wine_data['quality'].max()}")
        
        print("\nFeature columns:")
        for col in wine_data.columns:
            print(f"  - {col}")
        
        return wine_data
        
    except Exception as e:
        print(f"Error downloading data: {e}")
        return None

def create_sample_data():
    """Create sample wine data if download fails."""
    print("Creating sample wine data...")
    
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic wine data based on typical ranges
    data = {
        'fixed_acidity': np.random.normal(8.0, 1.5, n_samples),
        'volatile_acidity': np.random.normal(0.4, 0.2, n_samples),
        'citric_acid': np.random.normal(0.3, 0.15, n_samples),
        'residual_sugar': np.random.exponential(2.5, n_samples),
        'chlorides': np.random.normal(0.08, 0.03, n_samples),
        'free_sulfur_dioxide': np.random.normal(30, 15, n_samples),
        'total_sulfur_dioxide': np.random.normal(120, 40, n_samples),
        'density': np.random.normal(0.996, 0.003, n_samples),
        'pH': np.random.normal(3.2, 0.3, n_samples),
        'sulphates': np.random.normal(0.6, 0.2, n_samples),
        'alcohol': np.random.normal(10.5, 1.5, n_samples),
        'wine_type': np.random.choice(['red', 'white'], n_samples)
    }
    
    # Create quality based on some features (simplified relationship)
    quality_score = (
        data['alcohol'] * 0.3 +
        (1 / (data['volatile_acidity'] + 0.1)) * 2 +
        data['citric_acid'] * 3 +
        np.random.normal(0, 0.5, n_samples)
    )
    
    # Normalize to 3-9 range and round
    quality_normalized = np.clip(quality_score, 3, 9)
    data['quality'] = np.round(quality_normalized).astype(int)
    
    wine_data = pd.DataFrame(data)
    wine_data.to_csv('wine_quality_dataset.csv', index=False)
    
    print(f"Sample dataset created: {wine_data.shape}")
    return wine_data

if __name__ == "__main__":
    # Try to download real data, fallback to sample data
    wine_data = download_wine_data()
    
    if wine_data is None:
        print("Download failed, creating sample data...")
        wine_data = create_sample_data()
    
    print("\nData preparation complete!")
    print("Next steps:")
    print("1. Run the Jupyter notebook for EDA and model training")
    print("2. Launch the Streamlit app with: streamlit run app.py")
