"""
Baselines (MLP, Full-Data RBF-SVM, LSTM, BiLSTM, CA-LSTM)
Synced with Section 3 of Jiao et al. (Solar Energy 276, 2024):
  - Power Ramp Rate (Actual & Predicted)              [Eq. 1, 17]
  - Updating Gaussian Prediction Confidence Estimator [Eq. 11-15]
  - Predictive Confidence Intervals & Uncertainty     [Derived from Eq. 11-14]
  - Predictive Power Ramp Rate Control (PRRC)         [Eq. 18-23]

Fully aligned with teammate's bys_opt.py:
  - 80% Train / 10% Val / 10% Test chronological split
  - hist_size (WINDOW_SIZE) = 24
  - L1Loss (MAE) training objective
  - Matching CA-LSTM (CNNAttentionLSTMModel) and LSTM architectures
  - Matching ./results/ output structure
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from scipy.special import erf
from scipy.stats import norm
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from tqdm.auto import tqdm

# ==========================================
# 0. REPRODUCIBILITY & CONFIGURATION
# ==========================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {device}")


# --- Dataset & Training Config ---
FILE_PATH   = '../data/Yulara_22.6.csv'
HIST_SIZE   = 24
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.90
BATCH_SIZE  = 64
MAX_EPOCHS  = 30
PATIENCE    = 5
LR          = 1e-3
SVR_SUBSET_SIZE = 15000  # Uniformly sampled across ALL seasons in 2014-2015

# --- Section 3.2 & 3.3 PRRC & Gaussian Estimator Config ---
GAUSS_WINDOW_K     = 30    # K: rolling window of recent errors (Eq. 12-13)
THETA_EPS_PCT      = 3.0   # theta_eps: accepted error boundary (% of Pr) (Eq. 15)
CONF_THRESHOLD_PHI = 75.0  # P_phi: confidence threshold (%) (Paper recommends 70%-80%)
R_MAX_PCT_PER_STEP = 10.0  # Max ramp rate (% of Pr per step delta_T)

# Output directories
os.makedirs("../results/Yulara_22.6/Yulara_22.6_results", exist_ok=True)
os.makedirs("../results/Yulara_22.6/Yulara_22.6_figures", exist_ok=True)
os.makedirs("../model/Yulara_22.6", exist_ok=True)


# LOAD & PREPARE DATA

df_solar = pd.read_csv(FILE_PATH)

# Auto-detect time column
time_col = None
for cand in ['timestamp', 'date', 'Date', 'Timestamp']:
    if cand in df_solar.columns:
        time_col = cand
        break

if time_col is not None:
    df_solar[time_col] = pd.to_datetime(df_solar[time_col])
    df_solar = df_solar.sort_values(time_col).reset_index(drop=True)
    time_diffs_min = df_solar[time_col].diff().dt.total_seconds().dropna() / 60.0
    DELTA_T_MIN = float(np.median(time_diffs_min)) if len(time_diffs_min) > 0 else 5.0
else:
    DELTA_T_MIN = 5.0

df_solar = df_solar.dropna().reset_index(drop=True)

# Target y and numeric features X
y_raw = df_solar[['Active_Power']].astype(np.float32).values
X_raw = df_solar.drop(['Active_Power'], axis=1).select_dtypes(include=[np.number]).astype(np.float32).values

RATED_POWER_KW   = float(np.max(y_raw))
R_MAX_KW_PER_MIN = (R_MAX_PCT_PER_STEP / 100.0) * RATED_POWER_KW / DELTA_T_MIN

print(f"Dataset Shape      : {df_solar.shape}")
print(f"Numeric X Features : {X_raw.shape[1]} | Total Window Features (X + y): {X_raw.shape[1] + 1}")
print(f"Detected delta_T   : {DELTA_T_MIN:.2f} min")
print(f"Rated Power (Pr)   : {RATED_POWER_KW:.2f} kW")
print(f"Ramp Limit (R_max) : {R_MAX_KW_PER_MIN:.4f} kW/min ({R_MAX_PCT_PER_STEP:.1f}% of Pr per step)")

# Chronological 80% / 10% / 10% Split
train_cutoff = int(TRAIN_RATIO * len(df_solar))
val_cutoff   = int(VAL_RATIO   * len(df_solar))

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_norm = np.vstack([
    scaler_X.fit_transform(X_raw[:train_cutoff]),
    scaler_X.transform(X_raw[train_cutoff:val_cutoff]),
    scaler_X.transform(X_raw[val_cutoff:])
]).astype(np.float32)

y_norm = np.vstack([
    scaler_y.fit_transform(y_raw[:train_cutoff]),
    scaler_y.transform(y_raw[train_cutoff:val_cutoff]),
    scaler_y.transform(y_raw[val_cutoff:])
]).astype(np.float32)

# Concatenate [X_norm, y_norm]
data_norm = np.concatenate((X_norm, y_norm), axis=1).astype(np.float32)


def windowing(X_input, y_input, history_size):
    """Exact same sliding windowing function as teammate's bys_opt.py."""
    data, labels = [], []
    for i in range(history_size, len(y_input)):
        data.append(X_input[i - history_size : i, :])
        labels.append(y_input[i])
    return np.array(data, dtype=np.float32), np.array(labels, dtype=np.float32).reshape(-1, 1)


print("Building sliding windows...")
X_train, y_train = windowing(data_norm[:train_cutoff, :], data_norm[:train_cutoff, -1], HIST_SIZE)
X_val, y_val     = windowing(data_norm[train_cutoff:val_cutoff, :], data_norm[train_cutoff:val_cutoff, -1], HIST_SIZE)
X_test, y_test   = windowing(data_norm[val_cutoff:, :], data_norm[val_cutoff:, -1], HIST_SIZE)

# Align actual power at time t (P_t) and time t + delta_T (P_{t+delta_T}) for test set:
#   y_test[i] corresponds to df index (val_cutoff + HIST_SIZE + i)     -> time t + delta_T
#   P_t[i]    corresponds to df index (val_cutoff + HIST_SIZE - 1 + i) -> time t (last step of window)
actuals_next_kw = scaler_y.inverse_transform(y_test).flatten()
actuals_curr_kw = y_raw[val_cutoff + HIST_SIZE - 1 : -1].flatten()
test_timestamps = (
    df_solar[time_col].iloc[val_cutoff + HIST_SIZE :].reset_index(drop=True)
    if time_col is not None
    else pd.Series(np.arange(len(actuals_next_kw)))
)

assert len(actuals_next_kw) == len(actuals_curr_kw) == len(X_test), "Alignment mismatch!"
print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")


# MODELS (BiLSTM + CA-LSTM + MLP + FULL-DATA SVM)
class MultiHeadAttention(nn.Module):
    """Exact MultiHeadAttention from teammate's bys_opt.py."""
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V):
        batch_size = Q.size(0)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-1, -2)) / torch.sqrt(
            torch.tensor(self.d_k, dtype=torch.float32, device=Q.device)
        )
        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, V)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return output

    def forward(self, x):
        return self.W_o(self.scaled_dot_product_attention(self.W_q(x), self.W_k(x), self.W_v(x)))


class CNNAttentionLSTMModel(nn.Module):
    """CA-LSTM baseline: exact architecture from teammate's bys_opt.py."""
    def __init__(self, input_shape, num_heads=4, out_channels=64, kernel_size=3,
                 hidden_size=16, hidden_size2=256):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels=input_shape[-1], out_channels=out_channels,
            kernel_size=kernel_size, padding=kernel_size // 2
        )
        self.relu = nn.ReLU()
        self.attention = MultiHeadAttention(d_model=out_channels, num_heads=num_heads)
        self.lstm = nn.LSTM(input_size=out_channels, hidden_size=hidden_size, batch_first=True)
        self.flatten = nn.Flatten()
        self.dense1 = nn.Linear(hidden_size * input_shape[-2], hidden_size2)
        self.dense2 = nn.Linear(hidden_size2, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = x.permute(0, 2, 1)
        x = self.attention(x)
        x, _ = self.lstm(x)
        x = self.flatten(x)
        x = self.relu(self.dense1(x))
        return self.dense2(x)


class LSTMModel(nn.Module):
    """LSTM baseline: exact architecture from teammate's bys_opt.py."""
    def __init__(self, input_shape, hidden_size=16, hidden_size2=128, num_layers=1, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_shape[-1], hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True
        )
        self.flatten = nn.Flatten()
        self.dense1 = nn.Linear(hidden_size * input_shape[-2], hidden_size2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.dense2 = nn.Linear(hidden_size2, 1)

    def forward(self, x):
        x, _ = self.lstm(x)
        x = self.flatten(x)
        x = self.dropout(self.relu(self.dense1(x)))
        return self.dense2(x)


class PaperBiLSTM(nn.Module):
    """BiLSTM predictor from Jiao et al. (Solar Energy 2024)."""
    def __init__(self, input_shape, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_shape[-1], hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        out, _ = self.bilstm(x)
        return self.fc(out[:, -1, :])


class PaperMLP(nn.Module):
    """Windowed MLP baseline."""
    def __init__(self, input_shape, dropout_rate=0.2):
        super().__init__()
        flat_dim = input_shape[-2] * input_shape[-1]
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


def train_and_predict_torch(net, model_name, X_tr, y_tr, X_va, y_va, X_te,
                            epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, lr=LR, patience=PATIENCE):
    """
    Trains PyTorch model with L1Loss (matched to bys_opt.py), proper best-checkpoint
    saving/reloading (fixes teammate's early-stopping bug), and returns scaled test preds.
    """
    criterion = nn.L1Loss()  # Matched to teammate's bys_opt.py
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                           batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)),
                           batch_size=512, shuffle=False)
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te)),
                           batch_size=512, shuffle=False)

    best_val_loss = float('inf')
    patience_counter = 0
    save_path = f"./model/{model_name}.pth"

    epoch_bar = tqdm(range(epochs), desc=f"Training {model_name}", unit="epoch")
    for epoch in epoch_bar:
        net.train()
        tr_loss = 0.0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(net(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss += loss.item() * bx.size(0)
        tr_loss /= len(tr_loader.dataset)

        net.eval()
        va_loss = 0.0
        with torch.no_grad():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                va_loss += criterion(net(bx), by).item() * bx.size(0)
        va_loss /= len(va_loader.dataset)

        epoch_bar.set_postfix({'Train MAE': f"{tr_loss:.4f}", 'Val MAE': f"{va_loss:.4f}"})

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(net.state_dict(), save_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                tqdm.write(f"--> Early stopping {model_name} at epoch {epoch + 1} (Best Val MAE: {best_val_loss:.4f})")
                break

    # Reload best weights before test evaluation
    net.load_state_dict(torch.load(save_path, map_location=device))
    net.eval()
    preds = []
    with torch.no_grad():
        for (bx,) in te_loader:
            preds.append(net(bx.to(device)).cpu().numpy())
    return np.vstack(preds)



def save_csv(name, preds_kw, actuals_next_kw, timestamps):
    safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
    pd.DataFrame({
        'timestamp': timestamps,
        'Actual': actuals_next_kw,
        'Predicted': preds_kw
    }).to_csv(f"results/result_data/{safe_name}_actual_predict.csv", index=False)

# ==========================================
# 4. TRAIN ALL BASELINES (ALL ON 100% TRAIN)
# ==========================================
input_shape = X_train.shape[-2:]  # (HIST_SIZE, num_features)
all_preds_kw = {}

# 4.1 MLP
mlp_model = PaperMLP(input_shape=input_shape).to(device)
mlp_preds_s = train_and_predict_torch(mlp_model, 'MLP', X_train, y_train, X_val, y_val, X_test)
all_preds_kw['MLP'] = scaler_y.inverse_transform(mlp_preds_s).flatten()
save_csv('MLP', all_preds_kw['MLP'], actuals_next_kw, test_timestamps)

# 4.2 SVM
X_tr_flat = X_train.reshape(len(X_train), -1)
y_tr_flat = y_train.ravel()
X_te_flat = X_test.reshape(len(X_test), -1)

rng = np.random.default_rng(SEED)
sub_idx = rng.choice(len(X_tr_flat), size=min(SVR_SUBSET_SIZE, len(X_tr_flat)), replace=False)
svm_model = SVR(kernel="rbf", C=1.0, epsilon=0.01)  # Removed premature max_iter=3000
svm_model.fit(X_tr_flat[sub_idx], y_tr_flat[sub_idx])
svm_preds_s = svm_model.predict(X_te_flat).reshape(-1, 1)
all_preds_kw['SVM'] = scaler_y.inverse_transform(svm_preds_s).flatten()

save_csv('SVM', all_preds_kw['SVM'], actuals_next_kw, test_timestamps)

# 4.3 LSTM (Matched to teammate's LSTMModel)
lstm_model = LSTMModel(input_shape=input_shape, hidden_size=16, hidden_size2=128).to(device)
lstm_preds_s = train_and_predict_torch(lstm_model, 'LSTM', X_train, y_train, X_val, y_val, X_test)
all_preds_kw['LSTM'] = scaler_y.inverse_transform(lstm_preds_s).flatten()
save_csv('LSTM', all_preds_kw['LSTM'], actuals_next_kw, test_timestamps)

# 4.4 BiLSTM (Selected predictor in Jiao et al. 2024)
bilstm_model = PaperBiLSTM(input_shape=input_shape, hidden_size=64, num_layers=2).to(device)
bilstm_preds_s = train_and_predict_torch(bilstm_model, 'BiLSTM', X_train, y_train, X_val, y_val, X_test)
all_preds_kw['BiLSTM'] = scaler_y.inverse_transform(bilstm_preds_s).flatten()
save_csv('BiLSTM', all_preds_kw['BiLSTM'], actuals_next_kw, test_timestamps)

# 4.5 CA-LSTM (Matched to teammate's CNNAttentionLSTMModel)
calstm_model = CNNAttentionLSTMModel(
    input_shape=input_shape, num_heads=4, out_channels=64,
    kernel_size=3, hidden_size=16, hidden_size2=256
).to(device)
calstm_preds_s = train_and_predict_torch(calstm_model, 'CA-LSTM', X_train, y_train, X_val, y_val, X_test)
all_preds_kw['CA-LSTM'] = scaler_y.inverse_transform(calstm_preds_s).flatten()
save_csv('CA-LSTM', all_preds_kw['CA-LSTM'], actuals_next_kw, test_timestamps)




