import pandas as pd
import os
import json

base_dir = r"C:\Users\Ishara Deshan\.gemini\cloudstorm\scratch\data_storm\data\bronze"

def explore_data():
    files = [
        "holiday_list.csv",
        "outlet_master.csv",
        "outlet_coordinates.csv",
        "transactions_history_final.csv",
        "distributor_seasonality_details.csv"
    ]
    
    print("--- DATASET DESCRIPTION ---")
    try:
        desc = pd.read_excel(os.path.join(base_dir, "1. dataset_description.xlsx"), sheet_name=None)
        for sheet, df in desc.items():
            print(f"Sheet: {sheet}")
            print(df.head(10).to_string())
            print("\n")
    except Exception as e:
        print(f"Failed to read dataset description: {e}")

    for file in files:
        print(f"\n=========================================")
        print(f"FILE: {file}")
        try:
            df = pd.read_csv(os.path.join(base_dir, file))
            print(f"Shape: {df.shape}")
            print("\nColumns:")
            print(df.dtypes)
            print("\nHead:")
            print(df.head(3).to_string())
            print("\nMissing Values:")
            print(df.isnull().sum())
            if file == "transactions_history_final.csv":
                print("\nTransaction describe:")
                print(df.describe().to_string())
        except Exception as e:
            print(f"Error reading {file}: {e}")

if __name__ == "__main__":
    explore_data()
