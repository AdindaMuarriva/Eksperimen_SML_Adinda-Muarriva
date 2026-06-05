import pandas as pd
import os

from sklearn.preprocessing import StandardScaler


def preprocess_data(
        output_path="heart_preprocessing.csv"
):
    """
    Fungsi preprocessing dataset heart disease
    """

    print("Membaca dataset...")
    base_dir = os.path.dirname(os.path.abspath(__file__))

    dataset_path = os.path.join(
        base_dir,
        "..",
        "heart_raw.csv"
    )

    df = pd.read_csv(dataset_path)

    print(f"Ukuran awal dataset: {df.shape}")

    # Hapus duplikasi
    df = df.drop_duplicates()

    print(f"Ukuran setelah hapus duplikasi: {df.shape}")

    # Pisahkan fitur dan target
    X = df.drop("target", axis=1)
    y = df["target"]

    # Scaling
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # Kembalikan ke dataframe
    X_scaled = pd.DataFrame(
        X_scaled,
        columns=X.columns
    )

    # Gabungkan kembali dengan target
    processed_df = pd.concat(
        [X_scaled, y.reset_index(drop=True)],
        axis=1
    )

    # Simpan hasil preprocessing
    processed_df.to_csv(
        output_path,
        index=False
    )

    print(f"Dataset berhasil disimpan ke {output_path}")

    return processed_df


if __name__ == "__main__":
    preprocess_data()   