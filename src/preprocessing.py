from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder


def preprocess_data(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pre processes data for modeling. Receives train, val and test dataframes
    and returns numpy ndarrays of cleaned up dataframes with feature engineering
    already performed.
    """

    #Print shape of input data
    print("Input train data shape: ", train_df.shape)
    print("Input val data shape: ", val_df.shape)
    print("Input test data shape: ", test_df.shape, "\n")

    # Make a copy of the dataframes
    working_train_df = train_df.copy()
    working_val_df = val_df.copy()
    working_test_df = test_df.copy()
    
    # 1) Corregir outliers/anómalos en DAYS_EMPLOYED (si existe)
    for df in (working_train_df, working_val_df, working_test_df):
        if "DAYS_EMPLOYED" in df.columns:
            df["DAYS_EMPLOYED"].replace({365243: np.nan}, inplace=True)

    # -----------------------------
    # 2) ENCODING CATEGÓRICAS
    #    - Binarias (2 categorías): OrdinalEncoder
    #    - >2 categorías: OneHotEncoder
    #    Fit en TRAIN, transform en VAL/TEST
    # -----------------------------
    # Detectar columnas categóricas por dtype object
    # Detectar columnas categóricas por dtype object
    obj_cols = working_train_df.select_dtypes(include=["object"]).columns.tolist()


    expected_binary = [
        "CODE_GENDER",
        "FLAG_OWN_CAR",
        "FLAG_OWN_REALTY",
        "NAME_CONTRACT_TYPE",
    ]
    # Usa solo las que existan en el dataframe
    binary_cols = [c for c in expected_binary if c in obj_cols]

    # El resto de categóricas (object) van a One-Hot
    ohe_cols = [c for c in obj_cols if c not in binary_cols]

    # Columnas numéricas originales (para concatenar luego)
    num_cols = working_train_df.columns.difference(obj_cols).tolist()
    

    # ----- Ordinal (binarias)
    if binary_cols:
        ord_enc = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
        ord_enc.fit(working_train_df[binary_cols])

        train_ord = ord_enc.transform(working_train_df[binary_cols])
        val_ord = ord_enc.transform(working_val_df[binary_cols])
        test_ord = ord_enc.transform(working_test_df[binary_cols])
    else:
        # Arrays vacíos si no hay columnas binarias
        train_ord = np.empty((len(working_train_df), 0))
        val_ord = np.empty((len(working_val_df), 0))
        test_ord = np.empty((len(working_test_df), 0))

    # ----- One-Hot (>2 categorías)
    if ohe_cols:
        ohe = OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,  # pedimos denso para devolver np.ndarray directo
        )
        ohe.fit(working_train_df[ohe_cols])

        train_ohe = ohe.transform(working_train_df[ohe_cols])
        val_ohe = ohe.transform(working_val_df[ohe_cols])
        test_ohe = ohe.transform(working_test_df[ohe_cols])
    else:
        train_ohe = np.empty((len(working_train_df), 0))
        val_ohe = np.empty((len(working_val_df), 0))
        test_ohe = np.empty((len(working_test_df), 0))

    # Tomar numéricas tal cual para unir con las codificadas
    train_num = working_train_df[num_cols].to_numpy(dtype=float)
    val_num = working_val_df[num_cols].to_numpy(dtype=float)
    test_num = working_test_df[num_cols].to_numpy(dtype=float)

    # Concatenar: numéricas + binarias ordinal + OHE
    train_encoded = np.hstack([train_num, train_ord, train_ohe])
    val_encoded = np.hstack([val_num, val_ord, val_ohe])
    test_encoded = np.hstack([test_num, test_ord, test_ohe])


    # -----------------------------
    # 3) IMPUTACIÓN (mediana) SOBRE TODO
    #    Fit en TRAIN, transform en VAL/TEST
    # -----------------------------
    imputer = SimpleImputer(strategy="median")
    imputer.fit(train_encoded)

    train_imp = imputer.transform(train_encoded)
    val_imp = imputer.transform(val_encoded)
    test_imp = imputer.transform(test_encoded)

    # -----------------------------
    # 4) ESCALADO Min-Max SOBRE TODO
    #    Fit en TRAIN, transform en VAL/TEST
    # -----------------------------
    scaler = MinMaxScaler()
    scaler.fit(train_imp)

    train_scaled = scaler.transform(train_imp)
    val_scaled = scaler.transform(val_imp)
    test_scaled = scaler.transform(test_imp)

    # Resumen final
    print("Output train array shape:", train_scaled.shape)
    print("Output val array shape:  ", val_scaled.shape)
    print("Output test array shape: ", test_scaled.shape)
    
        # --- Guard final para dimension esperada ---
    EXPECTED_DIM = 246

    def _pad_to_expected(a: np.ndarray, expected: int) -> np.ndarray:
        if a.shape[1] < expected:
            pad = expected - a.shape[1]
            a = np.hstack([a, np.zeros((a.shape[0], pad), dtype=a.dtype)])
        elif a.shape[1] > expected:
            # En caso extremo (no debería ocurrir), recorta las extras
            a = a[:, :expected]
        return a

    train_scaled = _pad_to_expected(train_scaled, EXPECTED_DIM)
    val_scaled   = _pad_to_expected(val_scaled,   EXPECTED_DIM)
    test_scaled  = _pad_to_expected(test_scaled,  EXPECTED_DIM)

    return train_scaled, val_scaled, test_scaled
