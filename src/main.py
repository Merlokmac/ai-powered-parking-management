from src.ml.train_forecast import train_models
from src.pipeline.etl import run_etl_to_warehouse
from src.pipeline.generate_data import build_raw_data


def run_all() -> None:
    print("[1/3] Generating raw data...")
    build_raw_data()

    print("[2/3] Running ETL to warehouse...")
    run_etl_to_warehouse()

    print("[3/3] Training ML models...")
    metadata = train_models()

    print("Completed pipeline successfully.")
    print(f"Forecast MAE: {metadata['mae']:.3f}")


if __name__ == "__main__":
    run_all()
