# Data

The course competition data is **not distributed** in this repository.

To re-run the pipeline, place these files here:

| File | Description |
|---|---|
| `airbnb_train_x.csv` | ~92,000 training listings, ~60 raw columns (structured, geospatial, and 10 free-text fields) |
| `airbnb_train_y.csv` | Training labels: `perfect_rating_score` (YES/NO, ~30% YES) |
| `airbnb_test_x.csv` | ~10,000 test listings (no labels; competition scoring) |

The data derives from public Airbnb listing information (similar to [Inside Airbnb](http://insideairbnb.com/) snapshots) and was provided for BUDT758D at UMD Smith. Columns include price/fees, host attributes, availability, location (lat/lon, zipcode, market), amenities/features lists, and free-text fields such as `description`, `house_rules`, `host_about`, and `neighborhood_overview`.
