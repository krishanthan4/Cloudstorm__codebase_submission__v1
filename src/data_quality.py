import pandas as pd
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class DataLakehouse:
    def __init__(self, bronze_dir, silver_dir, quarantine_dir):
        self.bronze_dir = bronze_dir
        self.silver_dir = silver_dir
        self.quarantine_dir = quarantine_dir

    def read_bronze(self, filename):
        return pd.read_csv(os.path.join(self.bronze_dir, filename))

    def write_silver(self, df, filename):
        path = os.path.join(self.silver_dir, filename)
        df.to_csv(path, index=False)
        logging.info(f"Written {len(df)} records to {path}")

    def write_quarantine(self, df, filename):
        if not df.empty:
            path = os.path.join(self.quarantine_dir, filename)
            df.to_csv(path, index=False)
            logging.info(f"Quarantined {len(df)} records to {path}")

def check_nulls(df, cols, reason):
    mask = df[cols].isnull().any(axis=1)
    failed = df[mask].copy()
    failed['failure_reason'] = reason
    passed = df[~mask].copy()
    return passed, failed

def check_duplicates(df, subset, reason):
    mask = df.duplicated(subset=subset, keep='first')
    failed = df[mask].copy()
    failed['failure_reason'] = reason
    passed = df[~mask].copy()
    return passed, failed

def check_range(df, col, min_val, max_val, reason):
    mask = (df[col] >= min_val) & (df[col] <= max_val)
    failed = df[~mask].copy()
    failed['failure_reason'] = reason
    passed = df[mask].copy()
    return passed, failed

def check_referential_integrity(df_fact, col_fact, df_dim, col_dim, reason):
    valid_keys = set(df_dim[col_dim])
    mask = df_fact[col_fact].isin(valid_keys)
    failed = df_fact[~mask].copy()
    failed['failure_reason'] = reason
    passed = df_fact[mask].copy()
    return passed, failed

def process_data_quality():
    base_dir = r"C:\Users\Ishara Deshan\.gemini\cloudstorm\scratch\data_storm"
    dl = DataLakehouse(
        os.path.join(base_dir, "data", "bronze"),
        os.path.join(base_dir, "data", "silver"),
        os.path.join(base_dir, "data", "silver", "quarantine")
    )

    # 1. Process Holiday List
    logging.info("Processing holiday_list...")
    holidays = dl.read_bronze("holiday_list.csv")
    holidays, f1 = check_nulls(holidays, ['Date', 'Holiday_Name'], "Null Holiday or Date")
    holidays, f2 = check_duplicates(holidays, ['Date', 'Holiday_Name'], "Duplicate Holiday")
    dl.write_silver(holidays, "holiday_list.csv")
    dl.write_quarantine(pd.concat([f1, f2]), "holiday_list_quarantine.csv")

    # 2. Process Seasonality
    logging.info("Processing distributor_seasonality_details...")
    seasonality = dl.read_bronze("distributor_seasonality_details.csv")
    seasonality, f1 = check_nulls(seasonality, seasonality.columns, "Null in Seasonality")
    seasonality, f2 = check_duplicates(seasonality, ['Distributor_ID', 'Year', 'Month'], "Duplicate Seasonality")
    dl.write_silver(seasonality, "distributor_seasonality_details.csv")
    dl.write_quarantine(pd.concat([f1, f2]), "distributor_seasonality_quarantine.csv")

    # 3. Process Outlet Coordinates
    logging.info("Processing outlet_coordinates...")
    coords = dl.read_bronze("outlet_coordinates.csv")
    coords, f1 = check_nulls(coords, ['Outlet_ID', 'Latitude', 'Longitude'], "Null coordinates")
    coords, f2 = check_duplicates(coords, ['Outlet_ID'], "Duplicate coordinates")
    dl.write_silver(coords, "outlet_coordinates.csv")
    dl.write_quarantine(pd.concat([f1, f2]), "outlet_coordinates_quarantine.csv")

    # 4. Process Outlet Master
    logging.info("Processing outlet_master...")
    outlets = dl.read_bronze("outlet_master.csv")
    outlets['Outlet_Type'] = outlets['Outlet_Type'].replace({'Grocry': 'Grocery'}) # Minor cleaning
    outlets, f1 = check_duplicates(outlets, ['Outlet_ID'], "Duplicate Outlet")
    # For Outlet Size, we know 196 are missing. If we quarantine them, their transactions might fail referential integrity.
    # The requirement says "Records failing checks must be quarantined into a separate rejected records store... they must not be silently dropped".
    # We will quarantine them.
    outlets, f2 = check_nulls(outlets, ['Outlet_Size', 'Cooler_Count', 'Outlet_Type'], "Null in Master")
    dl.write_silver(outlets, "outlet_master.csv")
    dl.write_quarantine(pd.concat([f1, f2]), "outlet_master_quarantine.csv")

    # 5. Process Transactions
    logging.info("Processing transactions_history_final...")
    txns = dl.read_bronze("transactions_history_final.csv")
    txns, f1 = check_nulls(txns, txns.columns, "Null in Transactions")
    txns, f2 = check_duplicates(txns, txns.columns, "Duplicate Transactions")
    txns, f3 = check_range(txns, 'Volume_Liters', 0.0001, 1000000, "Negative or Zero Volume")
    txns, f4 = check_range(txns, 'Total_Bill_Value', 0.0001, 10000000, "Negative or Zero Bill Value")
    txns, f5 = check_referential_integrity(txns, 'Outlet_ID', outlets, 'Outlet_ID', "Invalid Outlet_ID")
    txns, f6 = check_range(txns, 'Month', 1, 12, "Invalid Month")
    txns, f7 = check_range(txns, 'Year', 2023, 2026, "Invalid Year")

    dl.write_silver(txns, "transactions_history_final.csv")
    dl.write_quarantine(pd.concat([f1, f2, f3, f4, f5, f6, f7]), "transactions_quarantine.csv")

    logging.info("Data Quality Processing Complete!")

if __name__ == "__main__":
    process_data_quality()
