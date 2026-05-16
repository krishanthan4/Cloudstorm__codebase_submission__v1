import pandas as pd
import os
import logging
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def train_and_predict():
    base_dir = r"C:\Users\Ishara Deshan\.gemini\cloudstorm\scratch\data_storm"
    gold_dir = os.path.join(base_dir, "data", "gold")
    out_dir = base_dir # Final deliverable in root
    
    logging.info("Loading modeling dataset...")
    df = pd.read_parquet(os.path.join(gold_dir, "master_modeling_table.parquet"))
    
    # Target: Historical Max Volume (proxy for observed potential)
    y = df['Historical_Max_Volume']
    
    # Features
    features = [
        'Cooler_Count', 'Outlet_Type', 'Outlet_Size', 
        'POI_Count_2km', 'POI_Edu_2km', 'POI_Health_2km', 
        'POI_Transport_2km', 'POI_Commercial_2km', 'POI_Tourism_2km',
        'Jan_Seasonality_Index', 'Active_Months'
    ]
    
    X = df[features]
    
    # Preprocessing
    categorical_features = ['Outlet_Type', 'Outlet_Size', 'Jan_Seasonality_Index']
    numeric_features = [f for f in features if f not in categorical_features]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
        
    # We use Quantile Regression to estimate the 95th percentile.
    # This solves the "censored demand" problem by predicting the upper envelope
    # of performance for a given set of outlet characteristics.
    model = GradientBoostingRegressor(
        loss='quantile', 
        alpha=0.95, 
        n_estimators=100, 
        max_depth=4, 
        random_state=42
    )
    
    pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('model', model)])
                               
    logging.info("Training Quantile Regression Model (alpha=0.95) - This represents the latent potential...")
    pipeline.fit(X, y)
    
    logging.info("Generating predictions for January 2026...")
    predictions = pipeline.predict(X)
    
    # Business Logic Constraint: The potential cannot be less than what they already achieved.
    # We clip the predictions to be at least the historical maximum.
    final_predictions = np.maximum(predictions, y)
    
    df['Maximum_Monthly_Liters'] = final_predictions
    
    # Prepare Final Submission
    submission = df[['Outlet_ID', 'Maximum_Monthly_Liters']].copy()
    submission['Maximum_Monthly_Liters'] = submission['Maximum_Monthly_Liters'].fillna(0)
    
    # We will name the team "cloudstorm"
    out_file = os.path.join(out_dir, "cloudstorm_predictions.csv")
    submission.to_csv(out_file, index=False)
    logging.info(f"Final predictions saved to {out_file} with shape {submission.shape}")

if __name__ == "__main__":
    train_and_predict()
