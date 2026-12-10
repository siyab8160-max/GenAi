import pandas as pd
from pathlib import Path

path = Path(__file__).parent / "sample pdf" / "DSA_Tree_Tracker.xlsx"
df = pd.read_excel(path)
print(df)
sheets = pd.read_excel(path , sheet_name=None)
print(sheets.keys())
