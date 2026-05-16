# Data Storm v7.0 - CloudStorm

This repository contains the end-to-end Lakehouse pipeline and analytical modeling framework designed to estimate the latent maximum monthly volume potential for 20,000 traditional retail outlets. 

## Architecture & Structure
This project strictly adheres to a robust **Bronze -> Silver -> Gold** Data Lakehouse architecture:
- **`data/bronze/`**: The ingestion layer for raw, unmodified CSV/Excel files.
- **`data/silver/`**: The validated layer. Contains cleaned datasets. Any records failing Data Quality (DQ) checks are isolated in `data/silver/quarantine/`.
- **`data/gold/`**: The enriched layer. Contains the final `master_modeling_table.parquet` used for model training.
- **`src/`**: Modular Python scripts containing the execution pipeline logic.

---

## Prerequisites & Setup

Ensure you have **Python 3.10 or higher** installed on your system.

Install the required Python dependencies by running the following command in your terminal:
```bash
pip install pandas scikit-learn scipy requests pyarrow openpyxl numpy
```

---

## Execution Instructions (Step-by-Step)

To guarantee exact reproducibility, the scripts must be executed sequentially from the root directory of this project.

### Step 0: Data Ingestion
Before running the pipeline, ensure that all raw datasets provided for the hackathon are placed directly inside the `data/bronze/` directory. Required files:
- `transactions_history_final.csv`
- `outlet_master.csv`
- `outlet_coordinates.csv`
- `distributor_seasonality_details.csv`
- `holiday_list.csv`

### Step 1: Data Forensics and Quality (Silver Layer)
Run the forensics engine to sanitize the raw data:
```bash
python src/data_quality.py
```
**What this does:** 
Reads raw data from Bronze, applies rigorous Data Engineering (DE) checks (nulls, duplicates, strict range boundaries, referential integrity), and routes failed/anomalous records to the `data/silver/quarantine/` zone. Clean data is saved to `data/silver/`.

### Step 2: External Data Acquisition (POI Scraping)
Run the geospatial scraper:
```bash
python src/poi_scraper.py
```
**What this does:** 
Calls the OpenStreetMap Overpass API to acquire geospatial signals (Schools, Hospitals, Transit, Commercial areas) across Sri Lanka. It utilizes a highly optimized `cKDTree` spatial join to map and count POIs within a 2-kilometer radius of every outlet coordinate. Results are saved to Silver.

### Step 3: Feature Engineering (Gold Layer)
Generate the master dataset:
```bash
python src/feature_engineering.py
```
**What this does:** 
Merges historical transaction aggregates, spatial POI counts, master dimensions, and seasonality indices into a single, enriched `master_modeling_table.parquet` in the Gold directory.

### Step 4: Model Training and Prediction
Train the model and generate initial predictions:
```bash
python src/model_training.py
```
**What this does:** 
To account for left-censored demand, this script trains a **Quantile Regression Model** (Gradient Boosting Regressor with alpha=0.95) to predict the upper envelope (latent potential) rather than the mean. It enforces the strict business logic that an outlet's potential cannot be lower than its historical maximum. 

### Step 5: Final Submission Formatting
Format the final deliverables:
```bash
python src/fix_submission.py
```
**What this does:** 
Ensures the final prediction CSV strictly adheres to the required 20,000 outlet format by gracefully imputing the latent potentials for the 196 quarantined outlets based on their respective `Outlet_Type` cohort median potentials.

---

## Final Deliverable
Upon successful completion of Step 5, the final predicted dataset will be generated in the root folder as:
**`cloudstorm_predictions.csv`**
