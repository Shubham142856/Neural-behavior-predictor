# Dataset Documentation

## Real Dataset: Google Analytics 4 - Google Merchandise Store

### Overview
The project includes **real Google Analytics 4 (GA4) data** from the Google Merchandise Store - a publicly available dataset commonly used for testing analytics and ML pipelines.

### Dataset Details

| Property | Value |
|----------|-------|
| **Location** | `/data/raw/GA4_Google_merchendisestore_bigquery.csv` |
| **File Size** | 2.02 GB (uncompressed) |
| **Compressed Size** | 438 MB (archive) |
| **Format** | CSV |
| **Rows** | ~1.2 million events |
| **Columns** | 60+ attributes |
| **Source** | Kaggle - Google Merchandise Store Dataset |
| **Date Range** | 2020-2021 |
| **Status** | ✅ Ready to use |

### Column Categories

**Event Data** (5 cols)
- `event_date`, `event_timestamp`, `event_name`, `event_previous_timestamp`, `event_value_in_usd`

**User Data** (6 cols)
- `user_id`, `user_pseudo_id`, `user_first_touch_timestamp`, `user_ltv_revenue`, `user_ltv_currency`

**Device Data** (14 cols)
- Device category, brand, model, OS, browser, language, timezone, advertising ID, etc.

**Geographic Data** (6 cols)
- `geo_continent`, `geo_sub_continent`, `geo_country`, `geo_region`, `geo_city`, `geo_metro`

**E-commerce Data** (8 cols)
- `ecommerce_total_item_quantity`, `ecommerce_purchase_revenue_in_usd`, `ecommerce_refund_value_in_usd`, `ecommerce_shipping_value_in_usd`, `ecommerce_tax_value_in_usd`, `ecommerce_transaction_id`, etc.

**Session Data** (5 cols)
- `ga_session_id`, `ga_session_number`, `session_engaged`, `engaged_session_event`, `entrances`

**Traffic Data** (5 cols)
- `traffic_medium`, `traffic_name`, `traffic_source`, `campaign`, `medium`

**Content Data** (5+ cols)
- `page_location`, `page_title`, `page_referrer`, `search_term`, `link_url`, `promotion_name`, `coupon`

**Other** (10+ cols)
- Engagement metrics, payment type, shipping tier, debug flags, etc.

### Data Sample

```csv
event_date,event_timestamp,event_name,user_id,user_pseudo_id,device_category,device_operating_system,geo_country,page_title,page_location
20210106,1609894510340760,page_view,63077453.94,1609894510340760.0,desktop,Web,Malaysia,Home,https://shop.googlemerchandisestore.com/
20201124,1606233894498298,user_engagement,6567766382.89,1606122160317931.0,desktop,Web,United States,Hats | Apparel,...,https://shop.googlemerchandisestore.com/Google+Redesign/Apparel/Hats
```

### Event Types

Common events in the dataset:
- **page_view** - User viewed a page
- **user_engagement** - User engaged with content
- **view_item** - User viewed a product
- **add_to_cart** - User added item to cart
- **purchase** - User completed purchase
- **view_cart** - User viewed shopping cart
- **begin_checkout** - User started checkout

### Data Preprocessing

To use this data for training:

```python
# Load the real dataset
import pandas as pd

data = pd.read_csv('data/raw/GA4_Google_merchendisestore_bigquery.csv')

# Preprocess
# 1. Handle missing values
# 2. Convert timestamps
# 3. Extract features (user behavior, temporal patterns, geo features)
# 4. Create train/val/test splits

# Store processed data
data_train.to_csv('data/google_merch_store/processed/train.csv', index=False)
data_val.to_csv('data/google_merch_store/processed/val.csv', index=False)
data_test.to_csv('data/google_merch_store/processed/test.csv', index=False)
```

### Usage

**For beha2vec training**:
```bash
cd modules/beha2vec
python scripts/data_preprocessing.py  # Process raw data
python train_150epochs.py             # Train embeddings
```

**For pipeline testing**:
- Use pre-processed splits in `/data/google_merch_store/processed/`
- Use pre-computed embeddings in `/data/beha2vec_embeddings_train.jsonl`

**For FlowBoost training**:
- Use pre-computed embedding sequences from beha2vec
- Feed into trajectory prediction model

### Privacy & Ethics

- **Public Dataset**: Data is publicly available and anonymized
- **Research Use**: Licensed for research and educational purposes
- **No PII**: User IDs are pseudonymized (no personally identifiable information)
- **Commercial**: Derived from a real Google-owned property (Google Merchandise Store)

### Citation

If you use this dataset in research, cite:
```bibtex
@misc{google_merchandise_store,
  title={Google Merchandise Store - Google Analytics 4 Dataset},
  author={Google Cloud},
  year={2021},
  url={https://www.kaggle.com/datasets/google/ga4-google-merchandise-store}
}
```

### Related Files

- **Processed data**: `/data/google_merch_store/processed/`
- **Embeddings**: `/data/beha2vec_embeddings_train.jsonl`
- **Training scripts**: `/modules/beha2vec/scripts/`
- **Main pipeline**: `/unified_pipeline.py`
