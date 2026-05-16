import pandas as pd
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def create_gold_layer():
    base_dir = r"C:\Users\Ishara Deshan\.gemini\cloudstorm\scratch\data_storm"
    silver_dir = os.path.join(base_dir, "data", "silver")
    gold_dir = os.path.join(base_dir, "data", "gold")
    
    logging.info("Loading Silver datasets...")
    txns = pd.read_csv(os.path.join(silver_dir, "transactions_history_final.csv"))
    outlets = pd.read_csv(os.path.join(silver_dir, "outlet_master.csv"))
    pois = pd.read_csv(os.path.join(silver_dir, "outlet_poi_features.csv"))
    seasonality = pd.read_csv(os.path.join(silver_dir, "distributor_seasonality_details.csv"))
    
    # 1. Aggregate Transactions to Monthly Level
    logging.info("Aggregating transactions to monthly level...")
    # Get total volume per outlet, per year-month
    monthly_sales = txns.groupby(['Outlet_ID', 'Year', 'Month'])['Volume_Liters'].sum().reset_index()
    
    # Extract training target features: Historical Max, Avg
    outlet_agg = monthly_sales.groupby('Outlet_ID').agg(
        Historical_Max_Volume=('Volume_Liters', 'max'),
        Historical_Avg_Volume=('Volume_Liters', 'mean'),
        Active_Months=('Month', 'count')
    ).reset_index()
    
    # 2. Add Seasonality for January
    # The seasonality is usually consistent per distributor for a given month across years.
    # We will get the Month=1 seasonality for each distributor.
    jan_seasonality = seasonality[seasonality['Month'] == 1].groupby('Distributor_ID')['Seasonality_Index'].agg(
        lambda x: x.mode()[0] if not x.mode().empty else 'Moderate'
    ).reset_index()
    jan_seasonality.rename(columns={'Seasonality_Index': 'Jan_Seasonality_Index'}, inplace=True)
    
    # But wait, we need to map Distributor_ID to Outlet_ID.
    # An outlet might have multiple distributors in transactions? Usually, an outlet has one primary distributor.
    # Let's find the primary distributor per outlet
    primary_distributor = txns.groupby(['Outlet_ID', 'Distributor_ID']).size().reset_index(name='tx_count')
    primary_distributor = primary_distributor.sort_values('tx_count', ascending=False).drop_duplicates('Outlet_ID')
    primary_distributor = primary_distributor[['Outlet_ID', 'Distributor_ID']]
    
    # 3. Merge everything
    logging.info("Merging features into master table...")
    master = outlets.copy()
    
    # Merge POI features
    master = master.merge(pois.drop(columns=['Latitude', 'Longitude'], errors='ignore'), on='Outlet_ID', how='left')
    
    # Merge Aggregate Sales
    master = master.merge(outlet_agg, on='Outlet_ID', how='left')
    # Fill zeros for outlets with no transactions (though rare if they are active)
    master['Historical_Max_Volume'] = master['Historical_Max_Volume'].fillna(0)
    master['Historical_Avg_Volume'] = master['Historical_Avg_Volume'].fillna(0)
    master['Active_Months'] = master['Active_Months'].fillna(0)
    
    # Merge Primary Distributor and Seasonality
    master = master.merge(primary_distributor, on='Outlet_ID', how='left')
    master = master.merge(jan_seasonality, on='Distributor_ID', how='left')
    
    # Handle Missing Outlet_Size
    master['Outlet_Size'] = master['Outlet_Size'].fillna('Unknown')
    master['Jan_Seasonality_Index'] = master['Jan_Seasonality_Index'].fillna('Moderate')
    
    # 4. Save to Gold
    out_path = os.path.join(gold_dir, "master_modeling_table.parquet")
    # For training data, we also want to prepare a dataset of all outlet-month combinations.
    # But wait, our goal is to predict the MAXIMUM latent volume potential.
    # We can train our model on Historical_Max_Volume as the proxy target for "uncapped" or "least capped" demand.
    # Wait, the prompt says "estimate the latent maximum monthly volume potential... The historical volume is censored... The actual demand is at least what was sold."
    # If we use Historical_Max_Volume as the target for a 90th percentile regression, we are predicting the upper envelope of the best months.
    
    master.to_parquet(out_path, index=False)
    logging.info(f"Saved Gold master table to {out_path} with shape {master.shape}")
    
    # Let's also create a dataset for actual modeling if we want to model at the month level.
    # But predicting max potential directly using historical max as a baseline is much cleaner.
    
if __name__ == "__main__":
    create_gold_layer()
