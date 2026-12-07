# Data Setup

## Required Files

This project uses the **Olist Brazilian E-Commerce Public Dataset**.

**License:** CC BY-NC-SA 4.0 (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International)  
**Source:** https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

### Download Instructions

1. Download the dataset from Kaggle (requires Kaggle account)
2. Extract the following CSV files to `data/raw/`:

   - `olist_orders_dataset.csv`
   - `olist_order_items_dataset.csv`
   - `olist_products_dataset.csv`
   - `olist_customers_dataset.csv`
   - `olist_sellers_dataset.csv`
   - `olist_geolocation_dataset.csv`

### Required Files Summary

```
data/raw/
├── olist_orders_dataset.csv
├── olist_order_items_dataset.csv
├── olist_products_dataset.csv
├── olist_customers_dataset.csv
├── olist_sellers_dataset.csv
└── olist_geolocation_dataset.csv
```

The data preparation script will check for these files and report which are missing.

## Dataset Overview

The Olist dataset contains real Brazilian e-commerce orders from 2016-2018. We use:

- **Orders:** order IDs, purchase timestamps, estimated and actual delivery dates
- **Order Items:** product, seller, freight value
- **Products:** product categories
- **Customers:** customer location (zip prefix)
- **Sellers:** seller location (zip prefix)
- **Geolocation:** latitude/longitude by zip code prefix

## Target Definition

**late_delivery = 1** if the order was delivered after the estimated delivery date, otherwise 0.

Only orders with `order_status = 'delivered'` are included to ensure we have clean labels.

## Features Used

All features are known at the time of order placement:

- `distance_km`: Haversine distance from customer to seller (using geolocation data)
- `estimated_delivery_days`: Days from purchase to estimated delivery
- `items_count`: Number of items in the order
- `freight_value`: Total freight/shipping cost
- `product_category`: Product category name
- `customer_state`: Customer's state (BR state code)
- `order_weekday`: Day of week the order was placed (0=Monday, 6=Sunday)

## Leakage Prevention

The following columns are **forbidden** in the model, as they are only known after delivery:

- `order_delivered_customer_date`
- `order_delivered_carrier_date`
- `review_score`
- `review_creation_date`
- `shipping_limit_date`

The leakage test validates that none of these appear in model features.
