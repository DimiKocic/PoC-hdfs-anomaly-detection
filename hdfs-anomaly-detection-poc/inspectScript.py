import pandas as pd
from pathlib import Path

BASE = Path("/Users/Dimitrije/Downloads/HDFS_v1")

structured = pd.read_csv(BASE / "hdfs_structured.csv")
prefix = pd.read_csv(BASE / "prefix_dataset.csv")

print("\n=== Structured dataset ===")
print("Shape:", structured.shape)
print("Columns:", structured.columns.tolist())
print(structured.head())

print("\n=== Prefix dataset ===")
print("Shape:", prefix.shape)
print("Columns:", prefix.columns.tolist())
print(prefix.head())
