import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

class CrimePredictionModel:
    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.feature_columns = [
            'hour', 'day_of_week', 'month', 'is_weekend', 'is_night',
            'temperature', 'weather_encoded', 'latitude', 'longitude'
        ]
        
    def prepare_features(self, df, fit_encoders=False):
        df = df.copy()
        
        if 'weather' in df.columns:
            if fit_encoders or 'weather' not in self.label_encoders:
                self.label_encoders['weather'] = LabelEncoder()
                df['weather_encoded'] = self.label_encoders['weather'].fit_transform(df['weather'])
            else:
                df['weather_encoded'] = self.label_encoders['weather'].transform(df['weather'])
        
        if 'crime_type' in df.columns:
            if fit_encoders or 'crime_type' not in self.label_encoders:
                self.label_encoders['crime_type'] = LabelEncoder()
                df['crime_type_encoded'] = self.label_encoders['crime_type'].fit_transform(df['crime_type'])
        
        return df
    
    def train(self, historical_data):
        df = self.prepare_features(historical_data, fit_encoders=True)
        
        X = df[self.feature_columns]
        y = df['crime_type_encoded'] if 'crime_type_encoded' in df.columns else df['crime_severity']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='mlogloss'
        )
        
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        return {
            'accuracy': accuracy,
            'train_samples': len(X_train),
            'test_samples': len(X_test)
        }
    
    def predict_risk(self, future_data):
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        df = self.prepare_features(future_data, fit_encoders=False)
        
        X = df[self.feature_columns]
        
        predictions = self.model.predict_proba(X)
        
        risk_scores = predictions.max(axis=1)
        predicted_classes = self.model.predict(X)
        
        df['risk_score'] = risk_scores
        df['predicted_crime_type'] = self.label_encoders['crime_type'].inverse_transform(predicted_classes)
        
        return df
    
    def get_feature_importance(self):
        if self.model is None:
            return None
        
        importance_dict = dict(zip(
            self.feature_columns,
            self.model.feature_importances_
        ))
        
        return pd.DataFrame({
            'feature': list(importance_dict.keys()),
            'importance': list(importance_dict.values())
        }).sort_values('importance', ascending=False)
    
    def save_model(self, filepath='crime_model.pkl'):
        if self.model is None:
            raise ValueError("No model to save")
        
        model_data = {
            'model': self.model,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath='crime_model.pkl'):
        if not os.path.exists(filepath):
            return False
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.label_encoders = model_data['label_encoders']
        self.feature_columns = model_data['feature_columns']
        
        return True
