import os
import pandas as pd

def load_all_data(data_dir="data"):
    """
    Load and concatenate all .parquet files in the specified directory.
    """
    parquet_files = sorted([
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.endswith(".parquet")
    ])
    
    if not parquet_files:
        raise FileNotFoundError("No .parquet files found in the data directory.")

    print(f"📂 Found {len(parquet_files)} parquet files.")
    
    dfs = []
    for f in parquet_files:
        print(f"📥 Loading: {f}")
        df = pd.read_parquet(f)
        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)
    print(f"✅ Loaded total records: {len(full_df)}")
    return full_df
