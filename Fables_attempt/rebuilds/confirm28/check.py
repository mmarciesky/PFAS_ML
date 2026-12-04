import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
t = pd.read_csv(os.path.join(HERE, "CONFIRM_TABLE.csv"))
print("rows:", len(t), "endpoints:", t.endpoint.nunique())
print(t.arm_kind.value_counts().to_string())
print("\ncolumns:", ", ".join(t.columns))
print("\nNOT_MEASURABLE cells:",
      int((t == "NOT_MEASURABLE_ON_THIS_SPLIT").sum().sum()))
