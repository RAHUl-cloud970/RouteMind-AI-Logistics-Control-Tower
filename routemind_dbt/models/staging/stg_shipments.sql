WITH raw_data AS (
    SELECT * FROM raw.raw_shipments
)
SELECT
    CAST(invoice AS VARCHAR) AS invoice_id,
    CAST(stockcode AS VARCHAR) AS product_code,
    CAST(description AS VARCHAR) AS product_description,
    CAST(quantity AS INTEGER) AS quantity_shipped,
    CAST(invoicedate AS TIMESTAMP) AS shipment_timestamp,
    CAST(price AS DOUBLE) AS unit_price,
    CAST(customer_id AS VARCHAR) AS customer_id,
    CAST(country AS VARCHAR) AS destination_country
FROM raw_data
WHERE quantity > 0 AND price > 0