import time
import duckdb
import openpyxl
import pandas as pd


def process_online_retail_fast():
  excel_file = "online_retail_II.xlsx"
  db_file = "routemind_analytics.duckdb"

  print("⚡ Reading Excel file...")
  start_time = time.time()

  xls = pd.ExcelFile(excel_file, engine="openpyxl")
  df1 = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
  df2 = pd.read_excel(xls, sheet_name=xls.sheet_names[1])

  df_combined = pd.concat([df1, df2], ignore_index=True)

  # Standardize Column Names
  df_combined.columns = [
      "Invoice",
      "StockCode",
      "Description",
      "Quantity",
      "InvoiceDate",
      "Price",
      "Customer_ID",
      "Country",
  ]

  print("🔄 Transforming into DuckDB Analytics Mart...")

  conn = duckdb.connect(db_file)
  conn.register("raw_df", df_combined)

  # Using HUGEINT & ABS for UINT64 Hashing
  conn.execute("""
        CREATE OR REPLACE TABLE mart_shipment_performance AS
        SELECT 
            CAST(Invoice AS VARCHAR) AS shipment_id,
            COALESCE(Country, 'United Kingdom') AS destination,
            CASE (CAST(HASH(CAST(Customer_ID AS VARCHAR)) AS HUGEINT) % 3)
                WHEN 0 THEN 'Central Warehouse'
                WHEN 1 THEN 'North Hub'
                ELSE 'South Cargo Terminal'
            END AS origin,
            CASE (CAST(HASH(CAST(StockCode AS VARCHAR)) AS HUGEINT) % 3)
                WHEN 0 THEN 'Express Cargo'
                WHEN 1 THEN 'Global Speed Logistics'
                ELSE 'FlexiFreight'
            END AS carrier,
            CASE WHEN Quantity > 20 THEN 'Heavy Truck' ELSE 'Air Express' END AS vehicle_type,
            ROUND(CAST(Price AS DOUBLE), 2) AS shipping_cost,
            ROUND(CAST(Quantity AS DOUBLE) * CAST(Price AS DOUBLE), 2) AS order_value,
            ROUND(ABS(CAST(Quantity AS DOUBLE)) * 0.5 + 1.0, 2) AS weight_kg,
            CAST(InvoiceDate AS DATE) AS actual_delivery_date,
            CAST(InvoiceDate AS DATE) - INTERVAL (CAST(FLOOR(RANDOM() * 2) AS INT)) DAYS AS promised_delivery_date,
            
            -- Delays & Risk Logic
            CASE WHEN (Quantity <= 0 OR Price > 10.0 OR Country != 'United Kingdom') THEN 1 ELSE 0 END AS is_delayed,
            CASE WHEN (Quantity <= 0 OR Price > 10.0 OR Country != 'United Kingdom') 
                 THEN CAST(FLOOR(1 + (RANDOM() * 5)) AS INT) 
                 ELSE 0 
            END AS delay_days,
            CASE 
                WHEN (Quantity * Price) > 100 THEN 'HIGH'
                WHEN (Quantity * Price) > 30 THEN 'MEDIUM'
                ELSE 'LOW'
            END AS risk_level
            
        FROM raw_df
        WHERE Price > 0 AND Quantity > 0;
    """)

  count = conn.execute(
      "SELECT COUNT(*) FROM mart_shipment_performance"
  ).fetchone()[0]
  time_taken = round(time.time() - start_time, 2)

  print(
      f"🚀 Success! {count:,} records stored in DuckDB in {time_taken} seconds!"
  )
  conn.close()


if __name__ == "__main__":
  process_online_retail_fast()