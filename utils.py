import os
import uuid
import numpy as np
import pandas as pd

UPLOAD_DIR = "uploads"
EXPORT_DIR = "exports"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EXPORT_DIR, exist_ok=True)


def save_upload(file):
    file_id = str(uuid.uuid4())[:8]
    filename = f"{file_id}_{file.filename}"
    path = os.path.abspath(os.path.join(UPLOAD_DIR, filename))
    file.save(path)
    return path


def execute_wrangling(code: str, input_path: str):
    df_original = pd.read_csv(input_path)
    df = df_original.copy()

    exec_env = {
        "pd": pd,
        "np": np,
        "df": df,
        "SimpleImputer": __import__(
            'sklearn.impute', fromlist=['SimpleImputer']
        ).SimpleImputer
    }

    try:
        exec(code, exec_env)
        cleaned_df = exec_env.get('df')

        if cleaned_df is None:
            return None, "DataFrame was lost during execution."

        # STRICT COLUMN + DATA PROTECTION
        for col in df_original.columns:

            if col not in cleaned_df.columns:
                return None, f"Column '{col}' was dropped unexpectedly."

            before = df_original[col].notna().sum()
            after = cleaned_df[col].notna().sum()

            if after < before * 0.7:
                return None, f"Data loss detected in column '{col}' (before={before}, after={after})"

        # VALIDATION LOGS
        if cleaned_df.shape == df_original.shape and cleaned_df.equals(df_original):
            print(" No changes detected.")
        else:
            print(f"Rows: {len(df_original)} → {len(cleaned_df)}")

        # SAVE
        output_filename = f"cleaned_{os.path.basename(input_path)}"
        output_path = os.path.join(EXPORT_DIR, output_filename)
        cleaned_df.to_csv(output_path, index=False)

        return os.path.abspath(output_path), None

    except Exception as e:
        import traceback
        print("exec() FAILED:\n", traceback.format_exc())
        return None, str(e)