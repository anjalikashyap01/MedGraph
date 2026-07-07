import pandas as pd
import os
from config import RAW_DATA_PATH

data_path = RAW_DATA_PATH

print("Loading dataset...")
df = pd.read_csv(data_path, sep=',')
print(f"Dataset loaded. Total rows/edges: {len(df)}")
print("\nUnique node types for X:")
print(df['x_type'].value_counts())
print("\nUnique node types for Y:")
print(df['y_type'].value_counts())
print("\nUnique relations:")
print(df['relation'].value_counts())
