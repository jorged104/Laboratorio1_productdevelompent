
import pandas as pd
import numpy as np
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def create_dataset_v1():
    from sklearn.datasets import fetch_california_housing
    
    housing = fetch_california_housing()
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df['MedHouseVal'] = housing.target
    
    df.to_csv('data/dataset_v1.csv', index=False)
    print(f"✓ Dataset v1 creado: {df.shape}")
    return df

def create_dataset_v2(df_v1):
    df = df_v1.copy()
    n_samples = len(df)
    
    n_duplicates = int(n_samples * 0.05)
    duplicate_indices = np.random.choice(n_samples, n_duplicates, replace=False)
    df_duplicates = df.iloc[duplicate_indices].copy()
    df = pd.concat([df, df_duplicates], ignore_index=True)
    for col in df.columns[:-1]:
        null_indices = np.random.choice(len(df), int(len(df) * 0.02), replace=False)
        df.loc[null_indices, col] = np.nan
    
    df.to_csv('data/dataset_v2.csv', index=False)
    print(f"✓ Dataset v2 creado (con problemas para limpiar): {df.shape}")
    print(f"  - Duplicados: {df.duplicated().sum()}")
    print(f"  - Nulos: {df.isnull().sum().sum()}")
    return df

def create_dataset_v3(df_v1):
    df = df_v1.copy()
    df_augmented = df.copy()
    for col in df.columns[:-1]:
        noise = np.random.normal(0, df[col].std() * 0.1, len(df))
        df_augmented[col] = df[col] + noise
    
    df_v3 = pd.concat([df, df_augmented], ignore_index=True)
    df_v3.to_csv('data/dataset_v3.csv', index=False)
    print(f"✓ Dataset v3 creado (ampliado): {df_v3.shape}")
    return df_v3

def create_dataset_v4(df_v1):
    df = df_v1.copy()
    df['RoomsPerHousehold'] = df['AveRooms'] / df['AveOccup']
    df['BedroomsPerRoom'] = df['AveBedrms'] / df['AveRooms']
    df['PopulationPerHousehold'] = df['Population'] / df['AveOccup']
    df['LogPopulation'] = np.log1p(df['Population'])
    df['LogMedInc'] = np.log1p(df['MedInc'])
    
    df = df.drop(columns=['Population', 'MedInc'])
    
    df.to_csv('data/dataset_v4.csv', index=False)
    print(f"✓ Dataset v4 creado (con transformaciones): {df.shape}")
    print(f"  Nuevas columnas: {[c for c in df.columns if c not in df_v1.columns]}")
    return df

def main():
    
    print("V1: Dataset original")
    df_v1 = create_dataset_v1()
    
    print("\n" + "="*60 + "\n")
    
    print("V2: Dataset con datos sucios")
    df_v2 = create_dataset_v2(df_v1)
    
    print("\n" + "="*60 + "\n")

    print("V3: Dataset ampliado")
    df_v3 = create_dataset_v3(df_v1)
    
    print("\n" + "="*60 + "\n")

    print("V4: Dataset con feature engineering")
    df_v4 = create_dataset_v4(df_v1)
    
    print("\n" + "="*60)
    print("✅ Todas las versiones del dataset han sido creadas")
    print("="*60)

if __name__ == "__main__":
    main()