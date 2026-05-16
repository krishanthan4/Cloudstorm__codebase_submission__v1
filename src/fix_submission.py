import pandas as pd
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def fix_submission():
    base_dir = r"C:\Users\Ishara Deshan\.gemini\cloudstorm\scratch\data_storm"
    pred_path = os.path.join(base_dir, "cloudstorm_predictions.csv")
    bronze_outlets = os.path.join(base_dir, "data", "bronze", "outlet_master.csv")
    
    preds = pd.read_csv(pred_path)
    all_outlets = pd.read_csv(bronze_outlets)
    
    missing_outlets = all_outlets[~all_outlets['Outlet_ID'].isin(preds['Outlet_ID'])].copy()
    
    if not missing_outlets.empty:
        logging.info(f"Found {len(missing_outlets)} outlets missing from predictions. Imputing...")
        
        # Calculate median prediction per outlet type
        temp_merge = all_outlets.merge(preds, on='Outlet_ID', how='inner')
        median_potentials = temp_merge.groupby('Outlet_Type')['Maximum_Monthly_Liters'].median().to_dict()
        
        # Global median as fallback
        global_median = preds['Maximum_Monthly_Liters'].median()
        
        # Assign potential
        missing_outlets['Maximum_Monthly_Liters'] = missing_outlets['Outlet_Type'].map(median_potentials).fillna(global_median)
        
        # Append
        missing_preds = missing_outlets[['Outlet_ID', 'Maximum_Monthly_Liters']]
        final_preds = pd.concat([preds, missing_preds], ignore_index=True)
        
        final_preds.to_csv(pred_path, index=False)
        logging.info(f"Fixed predictions saved. New shape: {final_preds.shape}")
    else:
        logging.info("No missing outlets found.")

if __name__ == "__main__":
    fix_submission()
