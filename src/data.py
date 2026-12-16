import os
import re
import pandas as pd
import numpy as np
from pathlib import Path
import warnings

# Ignore pandas fragmentation warnings for large datasets
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)


def _sanitize_feature_names(df):
    """Sanitize column names so LightGBM/XGBoost/SHAP handle all features cleanly."""
    clean_cols = []
    seen = {}
    for col in df.columns:
        sanitized = re.sub(r'[^A-Za-z0-9_]+', '_', str(col)).strip('_')
        if not sanitized:
            sanitized = 'col'
        if sanitized in seen:
            seen[sanitized] += 1
            sanitized = f"{sanitized}_{seen[sanitized]}"
        else:
            seen[sanitized] = 0
        clean_cols.append(sanitized)
    df.columns = clean_cols
    return df

# Define Paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_KIVA_DIR = BASE_DIR / 'data' / 'raw' / 'kiva'
RAW_KIVA_PATH = RAW_KIVA_DIR / 'kiva_loans.csv'
RAW_KIVA_MPI_PATH = RAW_KIVA_DIR / 'kiva_mpi_region_locations.csv'
RAW_KIVA_THEME_IDS_PATH = RAW_KIVA_DIR / 'loan_theme_ids.csv'
RAW_KIVA_THEMES_REGION_PATH = RAW_KIVA_DIR / 'loan_themes_by_region.csv'

RAW_HC_PATH = BASE_DIR / 'data' / 'raw' / 'home_credit' / 'application_train.csv'
PROCESSED_DIR = BASE_DIR / 'data' / 'processed'
TABLES_DIR = BASE_DIR / 'reports' / 'tables'


def _audit_record(records, dataset, table, check, value):
    records.append({
        'Dataset': dataset,
        'Source Table': table,
        'Quality Check': check,
        'Result': str(value),
    })


def process_kiva(save_audit=True):
    """
    Step 1: Multi-table Kiva data cleaning & integration.
    Merges kiva_loans.csv with:
      - kiva_mpi_region_locations.csv (regional & country MPI, world_region)
      - loan_theme_ids.csv (Loan Theme ID, Loan Theme Type)
      - loan_themes_by_region.csv (rural_pct, forkiva aggregated by partner/theme/country)
    """
    print("=" * 60)
    print("STEP 1: Processing KIVA dataset (4-Table Integration)")
    print("=" * 60)

    if not RAW_KIVA_PATH.exists():
        print(f"ERROR: Kiva dataset not found at {RAW_KIVA_PATH}")
        return None

    audit_records = []
    df = pd.read_csv(RAW_KIVA_PATH)
    print(f"[load_kiva] kiva_loans.csv shape: {df.shape}")
    _audit_record(audit_records, 'Kiva', 'kiva_loans.csv', 'Raw rows x cols', f"{df.shape[0]} x {df.shape[1]}")
    _audit_record(audit_records, 'Kiva', 'kiva_loans.csv', 'Duplicate loan IDs', int(df['id'].duplicated().sum()))
    _audit_record(audit_records, 'Kiva', 'kiva_loans.csv', 'Missing borrower_genders', int(df['borrower_genders'].isna().sum()))
    _audit_record(audit_records, 'Kiva', 'kiva_loans.csv', 'Non-positive loan_amount', int((df['loan_amount'] <= 0).sum()))

    # 1. Protected Attribute (Gender)
    # Keep strictly single-borrower 'female' and 'male' (drop mixed groups & nulls)
    df = df.dropna(subset=['borrower_genders'])
    initial_rows = len(df)
    df = df[df['borrower_genders'].isin(['female', 'male'])].copy()
    dropped_rows = initial_rows - len(df)
    print(f"[clean_kiva] Dropped {dropped_rows} rows (ambiguous/group borrower_genders)")
    _audit_record(audit_records, 'Kiva', 'kiva_loans.csv', 'Dropped multi/ambiguous gender rows', dropped_rows)

    # Convert to binary: Male = 1, Female = 0
    df['gender'] = df['borrower_genders'].map({'male': 1, 'female': 0}).astype(np.int8)

    # 2. Target Variable (1 = fully funded / repaid proxy, 0 = not fully funded)
    df['target'] = (df['funded_amount'] >= df['loan_amount']).astype(np.int8)
    print("[clean_kiva] Target distribution:")
    print(df['target'].value_counts())

    # 3. Merge secondary Kiva tables (Step 1 multi-table checks)
    # 3a. loan_theme_ids.csv -> brings Loan Theme ID & Loan Theme Type
    if RAW_KIVA_THEME_IDS_PATH.exists():
        tids = pd.read_csv(RAW_KIVA_THEME_IDS_PATH)[['id', 'Loan Theme ID', 'Loan Theme Type']].drop_duplicates('id')
        _audit_record(audit_records, 'Kiva', 'loan_theme_ids.csv', 'Unique loan IDs', int(tids['id'].nunique()))
        df = df.merge(tids, on='id', how='left')
        match_rate = df['Loan Theme Type'].notna().mean()
        print(f"[merge_kiva] loan_theme_ids.csv match rate: {match_rate:.4f}")
        _audit_record(audit_records, 'Kiva', 'loan_theme_ids.csv', 'Loan Theme Type match rate', f"{match_rate:.2%}")
    else:
        print("[merge_kiva] loan_theme_ids.csv not found, skipping.")

    # 3b. kiva_mpi_region_locations.csv -> brings MPI & world_region
    if RAW_KIVA_MPI_PATH.exists():
        mpi_raw = pd.read_csv(RAW_KIVA_MPI_PATH)
        null_mpi_rows = int(mpi_raw['MPI'].isna().sum())
        _audit_record(audit_records, 'Kiva', 'kiva_mpi_region_locations.csv', 'Raw rows with missing MPI', f"{null_mpi_rows}/{len(mpi_raw)}")

        mpi_clean = mpi_raw.dropna(subset=['country', 'MPI']).copy()
        mpi_reg = (
            mpi_clean.dropna(subset=['region'])
            .groupby(['country', 'region'], as_index=False)
            .agg({'MPI': 'mean', 'world_region': 'first'})
        )
        mpi_ctry = (
            mpi_clean.groupby('country', as_index=False)
            .agg({'MPI': 'mean', 'world_region': 'first'})
            .rename(columns={'MPI': 'country_MPI', 'world_region': 'country_world_region'})
        )
        df = df.merge(mpi_reg, on=['country', 'region'], how='left')
        df = df.merge(mpi_ctry, on='country', how='left')
        df['MPI'] = df['MPI'].fillna(df['country_MPI'])
        df['world_region'] = df['world_region'].fillna(df['country_world_region'])
        df = df.drop(columns=['country_MPI', 'country_world_region'])
        mpi_rate = df['MPI'].notna().mean()
        print(f"[merge_kiva] kiva_mpi_region_locations.csv MPI match rate: {mpi_rate:.4f}")
        _audit_record(audit_records, 'Kiva', 'kiva_mpi_region_locations.csv', 'Final MPI coverage', f"{mpi_rate:.2%}")
    else:
        print("[merge_kiva] kiva_mpi_region_locations.csv not found, skipping.")

    # 3c. loan_themes_by_region.csv -> brings rural_pct & forkiva_rate
    if RAW_KIVA_THEMES_REGION_PATH.exists() and 'Loan Theme ID' in df.columns:
        treg = pd.read_csv(RAW_KIVA_THEMES_REGION_PATH)
        _audit_record(audit_records, 'Kiva', 'loan_themes_by_region.csv', 'Missing rural_pct', int(treg['rural_pct'].isna().sum()))
        treg['is_forkiva'] = (treg['forkiva'] == 'Yes').astype(float)
        treg_agg = (
            treg.groupby(['Partner ID', 'Loan Theme ID', 'country'], as_index=False)
            .agg({'rural_pct': 'mean', 'is_forkiva': 'mean'})
            .rename(columns={'is_forkiva': 'forkiva_rate'})
        )
        df = df.merge(
            treg_agg,
            left_on=['partner_id', 'Loan Theme ID', 'country'],
            right_on=['Partner ID', 'Loan Theme ID', 'country'],
            how='left',
        )
        if 'Partner ID' in df.columns:
            df = df.drop(columns=['Partner ID'])
        rural_rate = df['rural_pct'].notna().mean()
        print(f"[merge_kiva] loan_themes_by_region.csv rural_pct match rate: {rural_rate:.4f}")
        _audit_record(audit_records, 'Kiva', 'loan_themes_by_region.csv', 'Final rural_pct coverage', f"{rural_rate:.2%}")

    # 4. Drop ID, temporal, redundant, and target-leaking columns
    # Note: lender_count is post-posting funding leakage; partner_id is an arbitrary ID;
    # country_code duplicates country 1:1.
    cols_to_drop = [
        'id', 'borrower_genders', 'funded_amount', 'lender_count',
        'partner_id', 'country_code', 'date', 'posted_time',
        'disbursed_time', 'funded_time', 'tags', 'use', 'Loan Theme ID',
    ]
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    _audit_record(audit_records, 'Kiva', 'Cleaned', 'Dropped post-posting/ID/duplicate cols', 'lender_count, partner_id, country_code, funded_amount, timestamps')

    # 5. Handle Missing Values
    num_cols = df.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns
    cat_cols = df.select_dtypes(include=['object', 'category', 'string']).columns

    for col in num_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        df[col] = df[col].fillna('Unknown')

    # 6. Handle High Cardinality & One-Hot Encoding
    # Preserve top categories for Loan Theme Type & activity instead of dropping them
    for col, top_k in [('Loan Theme Type', 20), ('activity', 30)]:
        if col in df.columns and df[col].nunique() > top_k:
            top_vals = df[col].value_counts().nlargest(top_k).index
            df[col] = df[col].where(df[col].isin(top_vals), other='Other')
            _audit_record(audit_records, 'Kiva', 'Merged', f'Grouped {col} into top {top_k} + Other', f"{top_k + 1} categories")

    cat_cols = df.select_dtypes(include=['object', 'category', 'string']).columns
    for col in list(cat_cols):
        nunique = df[col].nunique()
        if nunique > 100:
            print(f"[clean_kiva] Dropping high-cardinality column: {col} ({nunique} unique)")
            _audit_record(audit_records, 'Kiva', 'Merged', f'Dropped high-cardinality col ({col})', f"{nunique} unique")
            df = df.drop(columns=[col])

    cat_cols = df.select_dtypes(include=['object', 'category', 'string']).columns
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(np.int8)
    df = _sanitize_feature_names(df)

    print(f"[clean_kiva] Final shape: {df.shape}")
    _audit_record(audit_records, 'Kiva', 'kiva_clean.parquet', 'Final processed shape', f"{df.shape[0]} x {df.shape[1]}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / 'kiva_clean.parquet'
    df.to_parquet(out_path, index=False)
    print(f"[save_kiva] Saved to: {out_path}")

    if save_audit:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        audit_df = pd.DataFrame(audit_records)
        audit_df.to_csv(TABLES_DIR / 'kiva_data_quality_audit.csv', index=False)
        print(f"[audit_kiva] Saved quality audit to: {TABLES_DIR / 'kiva_data_quality_audit.csv'}")

    return df


def process_home_credit(save_audit=True):
    """
    Step 7 Data Prep: Home Credit Default Risk cleaning & feature engineering.
    """
    print("\n" + "=" * 60)
    print("STEP 2: Processing HOME CREDIT dataset")
    print("=" * 60)
    print(f"[load_hc] Loading: {RAW_HC_PATH.name}")

    if not RAW_HC_PATH.exists():
        print(f"ERROR: Home Credit dataset not found at {RAW_HC_PATH}")
        return None

    audit_records = []
    df = pd.read_csv(RAW_HC_PATH)
    print(f"[load_hc] Shape: {df.shape}")
    _audit_record(audit_records, 'Home Credit', 'application_train.csv', 'Raw rows x cols', f"{df.shape[0]} x {df.shape[1]}")

    # 1. Protected Attribute (Gender)
    initial_rows = len(df)
    df = df[df['CODE_GENDER'].isin(['M', 'F'])].copy()
    dropped_rows = initial_rows - len(df)
    print(f"[clean_hc] Dropped {dropped_rows} rows (ambiguous gender XNA)")
    _audit_record(audit_records, 'Home Credit', 'application_train.csv', 'Dropped XNA gender rows', dropped_rows)

    df['gender'] = df['CODE_GENDER'].map({'M': 1, 'F': 0}).astype(np.int8)

    # 2. Target Variable (In Home Credit, 1=Default -> invert so 1=Repaid, 0=Default)
    df['target'] = (1 - df['TARGET']).astype(np.int8)
    print("[clean_hc] Target distribution (1=Repaid, 0=Default):")
    print(df['target'].value_counts())

    # 3. Domain Anomaly Fix & Ratios (DAYS_EMPLOYED == 365243 is a known placeholder)
    anom_count = int((df['DAYS_EMPLOYED'] == 365243).sum())
    df['DAYS_EMPLOYED_ANOM'] = (df['DAYS_EMPLOYED'] == 365243).astype(np.int8)
    df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace({365243: np.nan})
    print(f"[clean_hc] Fixed {anom_count} DAYS_EMPLOYED==365243 anomaly rows")
    _audit_record(audit_records, 'Home Credit', 'application_train.csv', 'DAYS_EMPLOYED==365243 anomalies fixed', anom_count)

    df['CREDIT_INCOME_RATIO'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL'].replace(0, np.nan)
    df['ANNUITY_INCOME_RATIO'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL'].replace(0, np.nan)
    df['CREDIT_TERM'] = df['AMT_ANNUITY'] / df['AMT_CREDIT'].replace(0, np.nan)
    df['DAYS_EMPLOYED_RATIO'] = df['DAYS_EMPLOYED'] / df['DAYS_BIRTH'].replace(0, np.nan)

    # 4. Drop ID and raw target/gender columns
    cols_to_drop = ['SK_ID_CURR', 'CODE_GENDER', 'TARGET']
    df = df.drop(columns=cols_to_drop)

    # 5. Handle Missing Values
    num_cols = df.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns
    cat_cols = df.select_dtypes(include=['object', 'category', 'string']).columns

    for col in num_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        df[col] = df[col].fillna('Unknown')

    # 6. Handle High Cardinality & One-Hot Encoding
    for col in list(cat_cols):
        nunique = df[col].nunique()
        if nunique > 100:
            print(f"[clean_hc] Dropping high-cardinality column: {col} ({nunique} unique)")
            df = df.drop(columns=[col])

    cat_cols = df.select_dtypes(include=['object', 'category', 'string']).columns
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(np.int8)
    df = _sanitize_feature_names(df)

    print(f"[clean_hc] Final shape: {df.shape}")
    _audit_record(audit_records, 'Home Credit', 'home_credit_clean.parquet', 'Final processed shape', f"{df.shape[0]} x {df.shape[1]}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / 'home_credit_clean.parquet'
    df.to_parquet(out_path, index=False)
    print(f"[save_hc] Saved to: {out_path}")

    if save_audit:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        audit_df = pd.DataFrame(audit_records)
        audit_df.to_csv(TABLES_DIR / 'home_credit_data_quality_audit.csv', index=False)
        print(f"[audit_hc] Saved quality audit to: {TABLES_DIR / 'home_credit_data_quality_audit.csv'}")

    return df


def undersample_training_data(X_train, y_train, sensitive_train, random_state=42):
    """
    Balances the training split (50% target=1, 50% target=0) via random
    undersampling of the majority class without modifying validation or test sets.
    """
    y_arr = np.asarray(y_train)
    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) < 2 or counts[0] == counts[1]:
        return X_train.copy(), y_train.copy(), sensitive_train.copy()

    min_class = classes[np.argmin(counts)]
    maj_class = classes[np.argmax(counts)]
    n_min = int(counts.min())

    idx_min = np.where(y_arr == min_class)[0]
    idx_maj = np.where(y_arr == maj_class)[0]

    rng = np.random.default_rng(random_state)
    idx_maj_sampled = rng.choice(idx_maj, size=n_min, replace=False)
    balanced_idx = rng.permutation(np.concatenate([idx_min, idx_maj_sampled]))

    X_bal = X_train.iloc[balanced_idx].reset_index(drop=True)
    y_bal = y_train.iloc[balanced_idx].reset_index(drop=True)
    A_bal = sensitive_train.iloc[balanced_idx].reset_index(drop=True)
    return X_bal, y_bal, A_bal


if __name__ == "__main__":
    process_kiva()
    process_home_credit()
    print("\nALL DONE! Check data/processed/ and reports/tables/ folders.")
