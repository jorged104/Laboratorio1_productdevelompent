import pandas as pd
import sys
import yaml
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
params = yaml.safe_load(open("params.yml"))
df = pd.read_csv(params["dataset_path"])

df = df.drop_duplicates()
df = df.fillna(df.median(numeric_only=True))
df = pd.get_dummies(df, drop_first=True)

df.to_csv("data/processed.csv", index=False)
print("Datos preprocesados guardados en data/processed.csv")
