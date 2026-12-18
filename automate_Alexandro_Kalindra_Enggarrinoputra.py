"""
automate_Nama-siswa.py
Script otomatisasi data preprocessing untuk dataset Telco Customer Churn.
Dikonversi dari tahapan manual pada Eksperimen_Nama-siswa.ipynb
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_data(raw_path: str) -> pd.DataFrame:
    """Memuat dataset mentah dari path CSV."""
    df = pd.read_csv(raw_path)
    return df


def preprocess_data(df: pd.DataFrame):
    """
    Melakukan seluruh tahapan preprocessing:
    1. Menangani TotalCharges kosong
    2. Menghapus kolom tidak relevan
    3. Menghapus duplikat
    4. Encoding target
    5. One-hot encoding fitur kategorikal
    6. Standarisasi fitur numerik
    7. Split train-test
    """
    df = df.copy()

    # 1. Tangani TotalCharges string kosong -> numerik -> isi 0
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # 2. Hapus kolom tidak relevan
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])

    # 3. Hapus duplikat
    df = df.drop_duplicates()

    # 4. Encoding target
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # 5. One-hot encoding fitur kategorikal
    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    # 6. Standarisasi fitur numerik
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])

    # 7. Split train-test
    X = df_encoded.drop(columns=['Churn'])
    y = df_encoded['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_df = X_train.copy()
    train_df['Churn'] = y_train
    test_df = X_test.copy()
    test_df['Churn'] = y_test

    return train_df, test_df


def save_data(train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str = "Telco_Customer_Churn_preprocessing"):
    """Menyimpan hasil preprocessing ke folder output."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "telco_churn_preprocessing_train.csv")
    test_path = os.path.join(output_dir, "telco_churn_preprocessing_test.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Train data disimpan di: {train_path}")
    print(f"Test data disimpan di: {test_path}")


def main():
    raw_path = "Telco_Customer_Churn_raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"

    print("Memuat dataset mentah...")
    df = load_data(raw_path)

    print("Melakukan preprocessing...")
    train_df, test_df = preprocess_data(df)

    print("Menyimpan hasil preprocessing...")
    save_data(train_df, test_df)

    print("Preprocessing selesai.")


if __name__ == "__main__":
    main()
    
# Contoh Output:
# Memuat dataset mentah...
# Melakukan preprocessing...
# Menyimpan hasil preprocessing...
# Train data disimpan di: Telco_Customer_Churn_preprocessing\telco_churn_preprocessing_train.csv
# Test data disimpan di: Telco_Customer_Churn_preprocessing\telco_churn_preprocessing_test.csv
# Preprocessing selesai.  