# ============================================================
# Robust Federated Autism Biomarker Discovery with Tests
# ============================================================

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import pytest
from pathlib import Path

# ---------------- Configuration ----------------
DATA_PATH = "autism1.csv.csv"   # your dataset
NUM_CLIENTS = 3
ROUNDS = 5
TEST_SIZE = 0.25
DP_NOISE_STD = 0.01
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------- Helpers ----------------
def find_target_column(columns):
    candidates = [
        'target', 'class/asd', 'class_asd', 'class', 'asd', 'autism', 'result', 'label',
        'Class/ASD', 'Class_ASD', 'Class', 'ClassASD'
    ]
    cols_lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    for c in columns:
        low = c.lower()
        if 'class' in low and 'asd' in low:
            return c
        if 'autis' in low or 'asd' == low or re.search(r'\bclass\b', low) and 'asd' in low:
            return c
    return None

def convert_to_binary_target(series):
    def map_val(x):
        if pd.isna(x):
            return np.nan
        s = str(x).strip().lower()
        if re.fullmatch(r'[-+]?\d+(\.0+)?', s):
            try:
                v = float(s)
                return 1 if v != 0 else 0
            except:
                pass
        if s in {'yes', 'y', 'true', 't', '1', 'positive', 'autism', 'autistic'}:
            return 1
        if s in {'no', 'n', 'false', 'f', '0', 'negative', 'not', 'not autism', 'no aut'}:
            return 0
        if s == 'asd':
            return 1
        if s in {'td', 'typical', 'typical_development'}:
            return 0
        if 'yes' in s:
            return 1
        if 'no' in s:
            return 0
        return np.nan
    return series.map(map_val)

def drop_identifier_columns(df):
    drop_patterns = [
        r'reporter', r'id$', r'^sample', r'sample id', r'subject', r'accession',
        r'^gsm', r'geo', r'run', r'^unnamed'
    ]
    to_drop = []
    for c in df.columns:
        low = c.lower()
        for pat in drop_patterns:
            if re.search(pat, low):
                to_drop.append(c)
                break
    return df.drop(columns=[c for c in to_drop if c in df.columns], errors='ignore')

# ---------------- Data preparation ----------------
def load_and_prepare(path):
    df = pd.read_csv(path)
    print("Loaded file:", path)
    print("Columns found ({}):".format(len(df.columns)))
    print(df.columns.tolist())

    tgt = find_target_column(df.columns.tolist())
    if tgt is None:
        print("\nERROR: Could not find an obvious target column.")
        for c in df.columns:
            if 'aut' in c.lower() or 'class' in c.lower() or 'label' in c.lower() or 'result' in c.lower():
                tgt = c
                print("Fallback selected column:", tgt)
                break
        if tgt is None:
            raise ValueError("No target-like column found. Rename your label column to 'Class/ASD' or 'Target' and re-run.")

    print("\nUsing target column:", tgt)
    df['Target'] = convert_to_binary_target(df[tgt])
    num_na = df['Target'].isna().sum()
    if num_na > 0:
        print(f"Warning: {num_na} rows had ambiguous target values and were dropped.")
        df = df[df['Target'].notna()].copy()
    df['Target'] = df['Target'].astype(int)

    if tgt != 'Target':
        df = df.drop(columns=[tgt])
    df = drop_identifier_columns(df)

    cat_cols = [c for c in df.columns if df[c].dtype == 'object' and c != 'Target']
    if cat_cols:
        print("Encoding categorical columns:", cat_cols)
        for c in cat_cols:
            df[c] = LabelEncoder().fit_transform(df[c].astype(str))

    print("\nClass distribution (Target):")
    print(df['Target'].value_counts())
    print("\nPrepared dataset shape:", df.shape)
    return df

# ---------------- Split into clients ----------------
def split_clients(df, n_clients=3):
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    clients = np.array_split(df_shuffled, n_clients)
    feature_cols = [c for c in df.columns if c != 'Target']
    return clients, feature_cols

# ---------------- Local training ----------------
def train_local_model(df, feature_cols):
    X = df[feature_cols].values
    y = df['Target'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=42)
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(penalty='l1', solver='saga', max_iter=2000)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    try:
        auc = roc_auc_score(y_test, y_prob)
    except:
        auc = float('nan')

    return {'coef': model.coef_.ravel(), 'intercept': model.intercept_, 'acc': acc, 'auc': auc}

# ---------------- Federated averaging ----------------
def average_models(models, dp_noise_std=0.0):
    coefs = np.array([m['coef'] for m in models])
    inters = np.array([m['intercept'] for m in models])
    avg_coef = np.mean(coefs, axis=0)
    avg_inter = np.mean(inters, axis=0)
    if dp_noise_std > 0:
        avg_coef += np.random.normal(0, dp_noise_std, size=avg_coef.shape)
        avg_inter += np.random.normal(0, dp_noise_std, size=avg_inter.shape)
    return avg_coef, avg_inter

# ---------------- Federated loop ----------------
def run_federated(clients, features, rounds=ROUNDS):
    global_coef = np.zeros(len(features))
    global_inter = np.zeros(1)
    history = []
    for r in range(rounds):
        print(f"\n=== Round {r+1} ===")
        local_models = []
        for i, df in enumerate(clients):
            res = train_local_model(df, features)
            local_models.append(res)
            print(f"Client {i+1} -> acc: {res['acc']:.3f}, auc: {res['auc']:.3f}, nonzero: {np.sum(res['coef']!=0)}")
        avg_coef, avg_inter = average_models(local_models, dp_noise_std=DP_NOISE_STD)

        pooled = pd.concat(clients).sample(frac=1, random_state=42)
        X_pool = pooled[features].values
        y_pool = pooled['Target'].values
        pooled_scaler = StandardScaler().fit(X_pool)
        X_pool_s = pooled_scaler.transform(X_pool)
        logits = X_pool_s.dot(avg_coef) + avg_inter
        probs = 1 / (1 + np.exp(-logits))
        preds = (probs >= 0.5).astype(int)

        global_acc = accuracy_score(y_pool, preds)
        try:
            global_auc = roc_auc_score(y_pool, probs)
        except:
            global_auc = float('nan')

        print(f"Global pooled -> acc: {global_acc:.3f}, auc: {global_auc:.3f}")
        history.append({'round': r+1, 'global_acc': global_acc, 'global_auc': global_auc})

        global_coef = avg_coef.copy()
        global_inter = avg_inter.copy()

    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(RESULTS_DIR, 'federated_history.csv'), index=False)

    weights_df = pd.DataFrame({'feature': features, 'weight': global_coef})
    weights_df = weights_df.sort_values(by='weight', key=lambda s: s.abs(), ascending=False)
    weights_df.to_csv(os.path.join(RESULTS_DIR, 'global_weights.csv'), index=False)

    print("\nSaved results to", RESULTS_DIR)
    print("Top features by absolute weight:\n", weights_df.head(10))
    return history_df, weights_df

# ---------------- Plotting ----------------
def plot_results(history_df):
    plt.figure(figsize=(8,5))
    plt.plot(history_df['round'], history_df['global_acc'], marker='o', label='Accuracy')
    plt.plot(history_df['round'], history_df['global_auc'], marker='s', label='AUC')
    plt.title('Federated Model Performance Across Rounds')
    plt.xlabel('Round')
    plt.ylabel('Score')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'performance_plot.png'))
    plt.show()

# ---------------- Main Execution ----------------
if __name__ == "__main__":
    # 1. Load & prepare dataset
    df = load_and_prepare(DATA_PATH)

    # 2. Split clients
    clients, feature_cols = split_clients(df, NUM_CLIENTS)

    # 3. Run federated learning
    history_df, weights_df = run_federated(clients, feature_cols, rounds=ROUNDS)

    # 4. Plot results
    plot_results(history_df)

    print("\n=== Automated Testing on Real Dataset ===")
    # Run a basic functional test on the real dataset
    assert 'Target' in df.columns
    assert len(clients) == NUM_CLIENTS
    assert not history_df.empty
    assert not weights_df.empty
    print("All tests passed successfully ✅")
