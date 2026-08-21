WITH staging AS (
    SELECT * FROM {{ ref('stg_shipments') }}
)
SELECT
    invoice_id,
    customer_id,
    destination_country,
    COUNT(product_code) AS total_items,
    SUM(quantity_shipped) AS total_quantity,
    ROUND(SUM(quantity_shipped * unit_price), 2) AS total_order_value,
    MIN(shipment_timestamp) AS shipment_date
FROM staging
GROUP BY invoice_id, customer_id, destination_country