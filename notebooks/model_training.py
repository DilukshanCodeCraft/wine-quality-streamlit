"""
Wine Quality Model Training Script
Comprehensive EDA and model training for wine quality prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import warnings
warnings.filterwarnings('ignore')

class WineQualityAnalyzer:
    def __init__(self, data_path='data/wine_quality_dataset.csv'):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load and prepare the wine quality dataset."""
        print("Loading wine quality dataset...")
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset shape: {self.df.shape}")
        print(f"Features: {list(self.df.columns)}")
        return self.df
    
    def exploratory_analysis(self):
        """Perform comprehensive EDA."""
        print("\nExploratory Data Analysis")
        print("=" * 40)
        
        # Basic info
        print("Dataset Info:")
        print(self.df.info())
        
        print("\nBasic Statistics:")
        print(self.df.describe())
        
        print("\nMissing Values:")
        print(self.df.isnull().sum())
        
        print("\nQuality Distribution:")
        print(self.df['quality'].value_counts().sort_index())
        
        print("\nWine Type Distribution:")
        print(self.df['wine_type'].value_counts())
        
        # Create quality categories for classification
        self.df['quality_category'] = pd.cut(self.df['quality'], 
                                           bins=[0, 5, 7, 10], 
                                           labels=['Low', 'Medium', 'High'])
        
        print("\nQuality Categories:")
        print(self.df['quality_category'].value_counts())
        
        return self.df
    
    def prepare_features(self):
        """Prepare features for model training."""
        print("\nFeature Preparation")
        
        # Encode wine type
        le = LabelEncoder()
        self.df['wine_type_encoded'] = le.fit_transform(self.df['wine_type'])
        
        # Select features (exclude target and categorical columns)
        feature_cols = [col for col in self.df.columns 
                       if col not in ['quality', 'quality_category', 'wine_type']]
        
        X = self.df[feature_cols]
        y = self.df['quality_category']
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        print(f"Features: {list(X.columns)}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_models(self):
        """Train multiple ML models."""
        print("\nTraining Models")
        print("=" * 30)
        
        # Define models
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'SVM': SVC(random_state=42, probability=True)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Use scaled data for SVM and Logistic Regression
            if name in ['SVM', 'Logistic Regression']:
                X_train_use = self.X_train_scaled
                X_test_use = self.X_test_scaled
            else:
                X_train_use = self.X_train
                X_test_use = self.X_test
            
            # Train model
            model.fit(X_train_use, self.y_train)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train_use, self.y_train, cv=5)
            
            # Test predictions
            y_pred = model.predict(X_test_use)
            test_accuracy = accuracy_score(self.y_test, y_pred)
            
            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'test_accuracy': test_accuracy,
                'predictions': y_pred
            }
            
            print(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
            print(f"Test Accuracy: {test_accuracy:.4f}")
        
        self.models = results
        return results
    
    def evaluate_best_model(self):
        """Evaluate and select the best model."""
        print("\nModel Evaluation")
        print("=" * 25)
        
        # Find best model based on test accuracy
        best_model_name = max(self.models.keys(), 
                             key=lambda x: self.models[x]['test_accuracy'])
        best_model_info = self.models[best_model_name]
        
        print(f"Best Model: {best_model_name}")
        print(f"Test Accuracy: {best_model_info['test_accuracy']:.4f}")
        
        # Detailed evaluation of best model
        print(f"\nClassification Report for {best_model_name}:")
        print(classification_report(self.y_test, best_model_info['predictions']))
        
        return best_model_name, best_model_info['model']
    
    def save_model(self, model, model_name):
        """Save the trained model and preprocessing objects."""
        print(f"\nSaving {model_name} model...")
        
        # Save model
        with open('wine_quality_model.pkl', 'wb') as f:
            pickle.dump(model, f)
        
        # Save scaler
        with open('wine_scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save feature names
        feature_names = [col for col in self.df.columns 
                        if col not in ['quality', 'quality_category', 'wine_type']]
        
        model_info = {
            'model_name': model_name,
            'feature_names': feature_names,
            'target_classes': ['Low', 'Medium', 'High'],
            'test_accuracy': self.models[model_name]['test_accuracy'],
            'cv_score': self.models[model_name]['cv_mean']
        }
        
        with open('model_info.pkl', 'wb') as f:
            pickle.dump(model_info, f)
        
        print("Model saved successfully!")
        print("Files created:")
        print("  - wine_quality_model.pkl")
        print("  - wine_scaler.pkl") 
        print("  - model_info.pkl")

def main():
    """Main training pipeline."""
    print("Wine Quality Model Training Pipeline")
    print("=" * 50)
    
    # Initialize analyzer
    analyzer = WineQualityAnalyzer()
    
    # Load and analyze data
    analyzer.load_data()
    analyzer.exploratory_analysis()
    
    # Prepare features
    analyzer.prepare_features()
    
    # Train models
    analyzer.train_models()
    
    # Evaluate and save best model
    best_name, best_model = analyzer.evaluate_best_model()
    analyzer.save_model(best_model, best_name)
    
    print("\nTraining pipeline completed!")
    print("Ready to build Streamlit app!")

if __name__ == "__main__":
    main()
