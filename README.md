# Smart Parking Analytics + AI Forecasting

Dự án Data Engineering tích hợp AI cho bài toán bãi đỗ xe:
- Thống kê số lượng xe, người dùng, tỷ lệ nam/nữ, doanh thu.
- Xây Data Warehouse theo Star Schema.
- Dự báo mức độ occupancy 24h tới + phát hiện bất thường.
- Hiển thị dashboard phục vụ vận hành.

## 1) Development Phases

### Phase 0 - Business & KPI Definition
- Xác định KPI chính: total events, active users, revenue, hourly occupancy, peak-hour pressure.
- Xác định đầu ra AI: occupancy forecast và anomaly risk.

### Phase 1 - Data Ingestion (Raw Layer)
- Sinh/simulate dữ liệu đa nguồn: `users`, `vehicles`, `parking_events`.
- Lưu raw CSV trong `data/raw`.

### Phase 2 - ETL/ELT + Warehouse Modeling
- Build Star Schema:
  - Dimension: `dim_user`, `dim_vehicle`, `dim_time`
  - Fact: `fact_parking`
- Build marts phục vụ dashboard:
  - `mart_daily_kpi`
  - `mart_gender_kpi`
  - `mart_hourly_occupancy`

### Phase 3 - AI/ML Flow
- Train forecast model: `RandomForestRegressor` cho occupancy theo giờ.
- Train anomaly model: `IsolationForest` để cảnh báo giờ bất thường.
- Lưu model vào `models/`.

### Phase 4 - Dashboard & Decision Layer
- Dashboard Streamlit:
  - KPI tổng quan
  - Trend doanh thu/người dùng/occupancy
  - Biểu đồ tỷ lệ nam/nữ
  - Dự báo 24h + danh sách giờ rủi ro

### Phase 5 - Optimization & Interview Packaging
- Tối ưu truy vấn DuckDB/SQL.
- Đo MAE và tính ổn định pipeline.
- Chuẩn bị script demo 10 phút.

## 2) Project Structure

```bash
.
├── data/
│   ├── raw/
│   ├── processed/
│   └── warehouse/
├── models/
├── src/
│   ├── main.py
│   ├── pipeline/
│   │   ├── config.py
│   │   ├── generate_data.py
│   │   └── etl.py
│   ├── ml/
│   │   └── train_forecast.py
│   └── dashboard/
│       └── app.py
├── requirements.txt
└── README.md
```

## 3) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 4) Run Pipeline End-to-End

```bash
python -m src.main
```

Kết quả:
- Raw data được tạo tại `data/raw`
- Warehouse tại `data/warehouse/parking_warehouse.duckdb`
- Model tại `models/`

## 5) Run Dashboard

```bash
streamlit run src/dashboard/app.py
```

## 6) Suggested Interview Demo Flow (10 phút)

1. Chạy pipeline `python -m src.main`.
2. Mở dashboard và trình bày KPI vận hành.
3. Giải thích Star Schema và mart.
4. Giải thích feature engineering cho forecast.
5. Trình bày MAE + anomaly hours + hướng mở rộng realtime Kafka/Spark.

## 7) Next Upgrades (Optional)

- Thay dữ liệu giả lập bằng dữ liệu camera + OCR biển số.
- Thêm Kafka + Spark Structured Streaming cho near real-time.
- Thêm dbt tests / Great Expectations cho data quality.
- Deploy dashboard + scheduled training bằng Airflow.
