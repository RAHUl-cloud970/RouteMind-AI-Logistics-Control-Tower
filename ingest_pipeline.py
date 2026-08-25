from prefect import task, flow
import pandas as pd
import duckdb
import os

# Uses the same ROUTEMIND_DB_PATH env var as main.py and download_real_data.py
# so every part of the pipeline reads/writes the same database file.
DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "routemind_analytics.duckdb")
DB_PATH = os.environ.get("ROUTEMIND_DB_PATH", DEFAULT_DB_PATH)
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "online_retail_II.xlsx")

@task(name="Extract Raw Logistics Data", retries=2, retry_delay_seconds=5)
def extract_data(file_path: str) -> pd.DataFrame:
    """Raw file se data read karta hai."""
    print(f"Reading data from {file_path}...")
    if file_path.endswith('.xlsx'):
        # engine='openpyxl' add kiya for better excel support
        df = pd.read_excel(file_path, engine='openpyxl')
    else:
        df = pd.read_csv(file_path)
    return df

@task(name="Clean & Format Data")
def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic column formatting aur cleaning."""
    # Standardize column names for dbt/SQL
    df.columns = [col.lower().replace(" ", "_").replace("/", "_") for col in df.columns]
    # Drop rows without critical IDs
    if 'customer_id' in df.columns and 'invoice' in df.columns:
        df = df.dropna(subset=['customer_id', 'invoice'])
    return df

@task(name="Load into DuckDB Raw Layer")
def load_to_duckdb(df: pd.DataFrame, db_path: str):
    """DuckDB ke raw schema mein data store karta hai."""
    # Folder check
    db_dir = os.path.dirname(db_path)
    if not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)
        
    conn = duckdb.connect(db_path)
    conn.execute("CREATE SCHEMA IF NOT EXISTS raw;")
    conn.register("temp_df", df)
    
    # Table name matches what downstream dbt models expect.
    conn.execute("CREATE OR REPLACE TABLE raw.raw_retail_data AS SELECT * FROM temp_df;")
    
    conn.close()
    print(f"✅ Data successfully loaded into DuckDB at: {db_path}")

@flow(name="Logistics Raw Ingestion Flow")
def logistics_ingestion_flow():
    raw_df = extract_data(CSV_PATH)
    cleaned_df = transform_data(raw_df)
    load_to_duckdb(cleaned_df, DB_PATH)

if __name__ == "__main__":
    logistics_ingestion_flow()