# -*- coding: utf-8 -*-
"""
Strictly Paper-Only Evaluation & PRRC Simulation from Saved Prediction CSVs
Implements ONLY what is in Jiao et al. (Solar Energy 276, 2024):
  - Eq. (1)  : Actual Power Ramp Rate R_r
  - Eq. (11) : Relative Forecasting Error theta (%)
  - Eq. (12) : Rolling Gaussian Mean mu_theta
  - Eq. (13) : Rolling Gaussian Std Dev sigma_theta
  - Eq. (14)-(15): Gaussian PDF & Confidence Probability p_{|theta|<theta_eps}
  - Eq. (17) : Predicted Power Ramp Rate R_r^pre
  - Eq. (18)-(23): Predictive PRRC (MPPT, APC, P_phi=0%, P_phi=75%, P_phi=95%)
  - Reproduces Paper Tables 1, 3, 4 and Figures 6, 10, 12, 16.
"""

import os
import glob
import numpy as np
import pandas as pd
from scipy.special import erf
from scipy.stats import norm
import matplotlib.pyplot as plt

# ==========================================
# 0. CONFIGURATION (MATCHES TRAINING SCRIPT)
# ==========================================
FILE_PATH   = '../data/Trina.csv'
CSV_DIR     = '../results/Trina/Trina_results'
FIGURES_DIR = '../results/Trina/Trina_figures'
os.makedirs(CSV_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

HIST_SIZE   = 24
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.90

# Paper Section 3.2 & 3.3 Parameters
GAUSS_WINDOW_K     = 30    # K: rolling window of recent errors (Eq. 12-13)
THETA_EPS_PCT      = 3.0   # theta_eps: accepted error boundary (% of Pr) (Eq. 15)
CONF_THRESHOLD_PHI = 75.0  # P_phi: recommended 70%-80% (Section 4.2)
R_MAX_PCT_PER_STEP = 10.0  # Max ramp rate (% of Pr per step delta_T)

# ==========================================
# 1. RECOVER EXACT TIMESTAMPS, Pr, & P_t
#    (Same dropna & split as training script)
# ==========================================
print("Loading dataset metadata for exact P_t and timestamp alignment...")
df_solar = pd.read_csv(FILE_PATH)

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
y_raw = df_solar['Active_Power'].astype(np.float64).values

RATED_POWER_KW   = float(np.max(y_raw))
R_MAX_KW_PER_MIN = (R_MAX_PCT_PER_STEP / 100.0) * RATED_POWER_KW / DELTA_T_MIN

val_cutoff = int(VAL_RATIO * len(df_solar))

# Index alignment:
#   actuals_curr_kw[i] = P_t            at index (val_cutoff + HIST_SIZE - 1 + i)
#   actuals_next_kw[i] = P_{t+delta_T}  at index (val_cutoff + HIST_SIZE + i)
actuals_curr_kw = y_raw[val_cutoff + HIST_SIZE - 1 : -1]
actuals_next_kw = y_raw[val_cutoff + HIST_SIZE :]

test_timestamps = (
    df_solar[time_col].iloc[val_cutoff + HIST_SIZE :].reset_index(drop=True)
    if time_col is not None
    else pd.Series(np.arange(len(actuals_next_kw)))
)
prrc_timestamps = (
    df_solar[time_col].iloc[val_cutoff + HIST_SIZE - 1 : -1].reset_index(drop=True)
    if time_col is not None
    else test_timestamps - 1
)

print(f"Test Samples       : {len(actuals_next_kw)}")
print(f"Detected delta_T   : {DELTA_T_MIN:.2f} min")
print(f"Rated Power (Pr)   : {RATED_POWER_KW:.2f} kW")
print(f"Ramp Limit (R_max) : {R_MAX_KW_PER_MIN:.4f} kW/min ({R_MAX_PCT_PER_STEP:.1f}% of Pr per step)")

# ==========================================
# 2. LOAD YOUR SAVED *_actual_predict.csv BiLSTM_predictions_vs_real.csv
# ==========================================
csv_files = sorted(glob.glob(os.path.join(CSV_DIR, "*_predictions_vs_real.csv")))
if not csv_files:
    raise FileNotFoundError(f"No *_predictions_vs_real.csv files found in {CSV_DIR}/")

all_preds_kw = {}
for path in csv_files:
    model_name = os.path.basename(path).replace("_predictions_vs_real.csv", "")
    df_pred = pd.read_csv(path)
    assert len(df_pred) == len(actuals_next_kw), (
        f"Length mismatch in {path}: {len(df_pred)} vs {len(actuals_next_kw)}"
    )
    assert np.allclose(df_pred['target_y'].values, actuals_next_kw, atol=1e-2), (
        f"Target mismatch in {path}! Check HIST_SIZE / VAL_RATIO / FILE_PATH."
    )
    all_preds_kw[model_name] = df_pred['predicted_y'].astype(np.float64).values
    print(f"Loaded: {model_name} ({len(df_pred)} predictions)")

# ==========================================
# 3. PAPER-ONLY GAUSSIAN CONFIDENCE & PRRC
# ==========================================
class PaperGaussianPRRC:
    """Strictly implements Section 2 & Section 3 of Jiao et al. (Solar Energy 2024)."""

    def __init__(self, rated_power_kw, delta_t_min, r_max_kw_per_min,
                 window_K=30, theta_eps_pct=3.0, conf_threshold_phi=75.0):
        self.Pr = float(rated_power_kw)
        self.dt = float(delta_t_min)
        self.r_max = float(r_max_kw_per_min)
        self.K = int(window_K)
        self.theta_eps = float(theta_eps_pct)
        self.P_phi = float(conf_threshold_phi)

    @staticmethod
    def _exact_interval_prob_pct(mu: float, sigma: float, theta_eps: float) -> float:
        """Exact two-sided integral of Eq. (15): P(-theta_eps < theta < +theta_eps) * 100%."""
        if sigma < 1e-8:
            return 100.0 if abs(mu) < theta_eps else 0.0
        denom = sigma * np.sqrt(2.0)
        p = 0.5 * (erf((theta_eps - mu) / denom) + erf((theta_eps + mu) / denom))
        return float(np.clip(p * 100.0, 0.0, 100.0))

    def compute_confidence_and_ramps(self, p_curr_kw, p_next_actual_kw, y_pred_next_kw):
        N = len(p_next_actual_kw)
        mu_theta    = np.zeros(N, dtype=np.float64)
        sigma_theta = np.zeros(N, dtype=np.float64)
        conf_prob   = np.zeros(N, dtype=np.float64)

        # Eq. (11): relative forecasting errors (% of Pr)
        theta_pct = ((y_pred_next_kw - p_next_actual_kw) / self.Pr) * 100.0

        for k in range(N):
            # Strictly causal: use only past realized errors [k-K ... k-1]
            if k == 0:
                mu_k, sig_k, conf_k = 0.0, 0.0, 100.0
            else:
                hist = theta_pct[max(0, k - self.K) : k]
                mu_k   = float(np.mean(hist))                                      # Eq. (12)
                sig_k  = float(np.sqrt(np.mean((hist - mu_k) ** 2)))               # Eq. (13)
                conf_k = self._exact_interval_prob_pct(mu_k, sig_k, self.theta_eps) # Eq. (15)

            mu_theta[k]    = mu_k
            sigma_theta[k] = sig_k
            conf_prob[k]   = conf_k

        # Ramp Rates: Actual (Eq. 1) and Predicted (Eq. 17)
        actual_rr_kw_min  = (p_next_actual_kw - p_curr_kw) / self.dt
        pred_rr_kw_min    = (y_pred_next_kw - p_curr_kw) / self.dt
        actual_rr_pct_min = (actual_rr_kw_min / self.Pr) * 100.0
        pred_rr_pct_min   = (pred_rr_kw_min / self.Pr) * 100.0

        return {
            'actual_curr_kw':    p_curr_kw,
            'actual_next_kw':    p_next_actual_kw,
            'pred_next_kw':      y_pred_next_kw,
            'theta_error_pct':   theta_pct,
            'mu_theta_pct':      mu_theta,
            'sigma_theta_pct':   sigma_theta,
            'confidence_pct':    conf_prob,
            'actual_rr_kw_min':  actual_rr_kw_min,
            'pred_rr_kw_min':    pred_rr_kw_min,
            'actual_rr_pct_min': actual_rr_pct_min,
            'pred_rr_pct_min':   pred_rr_pct_min,
        }

    def simulate_prrc(self, p_avail_kw, y_pred_next_kw, conf_prob_pct,
                      mode='proposed', conf_threshold=None):
        """
        Power-level simulation of MPPT, APC, and Predictive PRRC (Eq. 18-23).
        p_avail_kw[t]     = P_t (current available power)
        y_pred_next_kw[t] = Y_t (forecast for t + delta_T)
        conf_prob_pct[t]  = p_{|theta|<theta_eps} known at time t
        """
        if conf_threshold is None:
            conf_threshold = self.P_phi

        N = len(p_avail_kw)
        p_out = np.zeros(N, dtype=np.float64)
        p_out[0] = p_avail_kw[0]
        max_step_kw = self.r_max * self.dt

        for t in range(1, N):
            p_prev  = p_out[t - 1]
            p_avail = p_avail_kw[t]

            if mode == 'mppt':
                p_out[t] = p_avail
            elif mode == 'apc':
                rr_cand = (p_avail - p_prev) / self.dt
                p_out[t] = min(p_avail, p_prev + max_step_kw) if rr_cand > self.r_max else p_avail
            elif mode == 'proposed':
                r_pre = (y_pred_next_kw[t] - p_avail) / self.dt   # Eq. (17)
                rr_up = (p_avail - p_prev) / self.dt              # Eq. (1)
                if (r_pre < -self.r_max) and (conf_prob_pct[t] > conf_threshold):
                    # Eq. (18) & (21): advance ramp-down curtailment
                    p_out[t] = np.clip(p_prev - max_step_kw, 0.0, p_avail)
                elif rr_up > self.r_max:
                    # Eq. (22): ramp-up curtailment
                    p_out[t] = min(p_avail, p_prev + max_step_kw)
                else:
                    # Eq. (23): normal MPPT
                    p_out[t] = p_avail
            else:
                raise ValueError(f"Unknown PRRC mode: {mode}")

        reg_rr = np.zeros(N, dtype=np.float64)
        reg_rr[1:] = (p_out[1:] - p_out[:-1]) / self.dt
        epv_kwh = float(np.sum(p_out) * (self.dt / 60.0))

        tol = 1e-6
        return {
            'p_reg_kw':       p_out,
            'reg_rr_kw_min':  reg_rr,
            'epv_kwh':        epv_kwh,
            'ramp_up_viol':   int(np.sum(reg_rr > (self.r_max + tol))),
            'ramp_down_viol': int(np.sum(reg_rr < -(self.r_max + tol))),
        }


# ==========================================
# 4. RUN EVALUATION (TABLES 1, 3, 4)
# ==========================================
prrc_engine = PaperGaussianPRRC(
    rated_power_kw=RATED_POWER_KW,
    delta_t_min=DELTA_T_MIN,
    r_max_kw_per_min=R_MAX_KW_PER_MIN,
    window_K=GAUSS_WINDOW_K,
    theta_eps_pct=THETA_EPS_PCT,
    conf_threshold_phi=CONF_THRESHOLD_PHI,
)

active_mask = actuals_next_kw > (0.05 * RATED_POWER_KW)

mppt_res = prrc_engine.simulate_prrc(actuals_curr_kw, actuals_next_kw, np.full_like(actuals_curr_kw, 100.0), mode='mppt')
apc_res  = prrc_engine.simulate_prrc(actuals_curr_kw, actuals_next_kw, np.full_like(actuals_curr_kw, 100.0), mode='apc')

table1_forecast = {}
table4_prrc = {
    'MPPT (Unregulated)': {
        'Epv (kWh)': mppt_res['epv_kwh'],
        'Ramp-Up Violations': mppt_res['ramp_up_viol'],
        'Ramp-Down Violations': mppt_res['ramp_down_viol'],
    },
    'APC PRRC': {
        'Epv (kWh)': apc_res['epv_kwh'],
        'Ramp-Up Violations': apc_res['ramp_up_viol'],
        'Ramp-Down Violations': apc_res['ramp_down_viol'],
    }
}
table3_thresholds = {}
model_outputs = {}

for name, preds_kw in all_preds_kw.items():
    # Paper Table 1 metrics: MAE, RMSE, MAPE (Eq. 24-26) + Ramp Rate MAE
    mae  = float(np.mean(np.abs(actuals_next_kw - preds_kw)))
    rmse = float(np.sqrt(np.mean((actuals_next_kw - preds_kw) ** 2)))
    mape = float(np.mean(np.abs((actuals_next_kw[active_mask] - preds_kw[active_mask]) / actuals_next_kw[active_mask])) * 100.0)

    out = prrc_engine.compute_confidence_and_ramps(actuals_curr_kw, actuals_next_kw, preds_kw)
    rr_mae = float(np.mean(np.abs(out['actual_rr_kw_min'] - out['pred_rr_kw_min'])))

    # Paper Table 3 & 4: test P_phi = 0% (no estimator), 75% (proposed), 95% (too strict)
    prrc_phi0  = prrc_engine.simulate_prrc(actuals_curr_kw, preds_kw, out['confidence_pct'], mode='proposed', conf_threshold=0.0)
    prrc_phi75 = prrc_engine.simulate_prrc(actuals_curr_kw, preds_kw, out['confidence_pct'], mode='proposed', conf_threshold=CONF_THRESHOLD_PHI)
    prrc_phi95 = prrc_engine.simulate_prrc(actuals_curr_kw, preds_kw, out['confidence_pct'], mode='proposed', conf_threshold=95.0)

    out['prrc_phi0']  = prrc_phi0
    out['prrc_phi75'] = prrc_phi75
    out['prrc_phi95'] = prrc_phi95
    model_outputs[name] = out

    table1_forecast[name] = {
        'MAE (kW)': mae,
        'RMSE (kW)': rmse,
        'MAPE (%)': mape,
        'RR MAE (kW/min)': rr_mae,
        'Mean Confidence (%)': float(np.mean(out['confidence_pct'][active_mask])),
    }

    table4_prrc[f'{name} PRRC (P_phi=0%)'] = {
        'Epv (kWh)': prrc_phi0['epv_kwh'],
        'Ramp-Up Violations': prrc_phi0['ramp_up_viol'],
        'Ramp-Down Violations': prrc_phi0['ramp_down_viol'],
    }
    table4_prrc[f'{name} PRRC (P_phi={CONF_THRESHOLD_PHI:.0f}%)'] = {
        'Epv (kWh)': prrc_phi75['epv_kwh'],
        'Ramp-Up Violations': prrc_phi75['ramp_up_viol'],
        'Ramp-Down Violations': prrc_phi75['ramp_down_viol'],
    }

    table3_thresholds[name] = {
        'MPPT Epv (kWh)': mppt_res['epv_kwh'],
        'P_phi=0% Epv (kWh)': prrc_phi0['epv_kwh'],
        'P_phi=0% Down Viol': prrc_phi0['ramp_down_viol'],
        f'P_phi={CONF_THRESHOLD_PHI:.0f}% Epv (kWh)': prrc_phi75['epv_kwh'],
        f'P_phi={CONF_THRESHOLD_PHI:.0f}% Down Viol': prrc_phi75['ramp_down_viol'],
        'P_phi=95% Epv (kWh)': prrc_phi95['epv_kwh'],
        'P_phi=95% Down Viol': prrc_phi95['ramp_down_viol'],
    }

    # Export clean 3-column CSV (timestamp, predicted_y, target_y)
    pd.DataFrame({
        'timestamp':   test_timestamps.values,
        'predicted_y': preds_kw,
        'target_y':    actuals_next_kw,
    }).to_csv(os.path.join(CSV_DIR, f"{name}_predictions_vs_real.csv"), index=False)

    # Export paper-only PRRC + Gaussian confidence CSV
    pd.DataFrame({
        'timestamp':                test_timestamps.values,
        'actual_power_kw':          out['actual_next_kw'],
        'predicted_power_kw':       out['pred_next_kw'],
        'relative_error_theta_pct': out['theta_error_pct'],
        'rolling_mu_theta_pct':     out['mu_theta_pct'],
        'rolling_sigma_theta_pct':  out['sigma_theta_pct'],
        'gaussian_confidence_pct':  out['confidence_pct'],
        'actual_ramp_rate_kw_min':  out['actual_rr_kw_min'],
        'pred_ramp_rate_kw_min':    out['pred_rr_kw_min'],
        'prrc_timestamp':           prrc_timestamps.values,
        'prrc_reg_power_kw':        prrc_phi75['p_reg_kw'],
        'prrc_reg_rr_kw_min':       prrc_phi75['reg_rr_kw_min'],
    }).to_csv(os.path.join(CSV_DIR, f"{name}_paper_prrc_confidence.csv"), index=False)

df_t1 = pd.DataFrame(table1_forecast).T
df_t3 = pd.DataFrame(table3_thresholds).T
df_t4 = pd.DataFrame(table4_prrc).T

print("\n=====================================================================")
print("   TABLE 1: Forecasting & Ramp Rate Accuracy (Paper Metrics)")
print("=====================================================================")
print(df_t1.round(4).to_string())

print("\n=====================================================================")
print("   TABLE 3: Sensitivity to Confidence Threshold P_phi (0%, 75%, 95%)")
print("=====================================================================")
print(df_t3.round(2).to_string())

print("\n=====================================================================")
print("   TABLE 4: PRRC Comparison (MPPT vs APC vs Proposed PRRC)")
print("=====================================================================")
print(df_t4.round(2).to_string())

df_t1.to_csv(os.path.join(CSV_DIR, "PAPER_TABLE1_forecast.csv"))
df_t3.to_csv(os.path.join(CSV_DIR, "PAPER_TABLE3_thresholds.csv"))
df_t4.to_csv(os.path.join(CSV_DIR, "PAPER_TABLE4_prrc.csv"))

# ==========================================
# 5. PAPER FIGURES (Figs. 6, 10, 12, 16)
# ==========================================
best_model = df_t1['RMSE (kW)'].idxmin()
best_out = model_outputs[best_model]
print(f"\nGenerating paper-only figures for best model: {best_model}")

samples_per_day = int(round((24 * 60) / DELTA_T_MIN))
plot_len = min(samples_per_day * 2, len(actuals_next_kw))

start_idx = 2880  # Skip forward to find a cloudy day
sl = slice(start_idx, start_idx + plot_len)

x_axis = np.arange(plot_len)

# Fig. 10: Predictions vs Labels
plt.figure(figsize=(14, 5))
plt.plot(x_axis, best_out['actual_next_kw'][sl], label='Labels (Actual)', color='black', lw=1.6)
plt.plot(x_axis, best_out['pred_next_kw'][sl], label=f'Predictions ({best_model})', color='crimson', ls='--', lw=1.3)
plt.xlabel(f'Time Steps ({DELTA_T_MIN:.0f} min/step)')
plt.ylabel('Power (kW)')
plt.title(f'Fig. 10 Reproduction: Solar Power Forecasting ({best_model})')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "Fig10_Forecast_vs_Labels.png"), dpi=200)
plt.close()

# Fig. 6: Prediction Error Histogram & Gaussian PDF
day_err = best_out['theta_error_pct'][active_mask]
mu_all, sig_all = np.mean(day_err), np.std(day_err)
x_pdf = np.linspace(mu_all - 4 * sig_all, mu_all + 4 * sig_all, 400)
y_pdf = norm.pdf(x_pdf, mu_all, sig_all)

plt.figure(figsize=(8, 5))
plt.hist(day_err, bins=60, density=True, alpha=0.6, color='steelblue', edgecolor='white', label='Empirical Errors')
plt.plot(x_pdf, y_pdf, color='crimson', lw=2.2, label=rf'Gaussian $\mathcal{{N}}(\mu={mu_all:.2f}\%, \sigma={sig_all:.2f}\%)$')
plt.axvline(-THETA_EPS_PCT, color='darkgreen', ls='--', lw=1.5, label=rf'$\pm\theta_\varepsilon = \pm{THETA_EPS_PCT}\%$')
plt.axvline(+THETA_EPS_PCT, color='darkgreen', ls='--', lw=1.5)
mask_in = (x_pdf >= -THETA_EPS_PCT) & (x_pdf <= THETA_EPS_PCT)
plt.fill_between(x_pdf[mask_in], y_pdf[mask_in], color='gold', alpha=0.35, label=r'$p_{|\theta|<\theta_\varepsilon}$')
plt.xlabel(r'Prediction Error $\theta$ (% of $P_r$)'); plt.ylabel('Probability Density')
plt.title(f'Fig. 6 Reproduction: Prediction Error Distribution ({best_model})')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "Fig6_Gaussian_PDF.png"), dpi=200)
plt.close()

# Fig. 12 & 16: PRRC Power & Ramp Rate Comparison
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
axes[0].plot(x_axis, mppt_res['p_reg_kw'][sl], label='MPPT (Unregulated)', color='black', lw=1.5)
axes[0].plot(x_axis, apc_res['p_reg_kw'][sl], label='APC PRRC', color='royalblue', ls=':', lw=1.4)
axes[0].plot(x_axis, best_out['prrc_phi0']['p_reg_kw'][sl],
             label=f'{best_model} PRRC ($P_\\varphi=0\\%$)', color='darkorange', ls='--', lw=1.3)
axes[0].plot(x_axis, best_out['prrc_phi75']['p_reg_kw'][sl],
             label=f'{best_model} Proposed PRRC ($P_\\varphi={CONF_THRESHOLD_PHI:.0f}\\%$)', color='crimson', lw=1.5)
axes[0].set_ylabel('Regulated Power (kW)')
axes[0].set_title(f'Fig. 12/16 Reproduction: PRRC Power & Ramp Rate ({best_model})')
axes[0].legend(loc='upper right', ncol=2); axes[0].grid(True, alpha=0.3)

axes[1].plot(x_axis, mppt_res['reg_rr_kw_min'][sl], label='MPPT Ramp Rate', color='black', alpha=0.7, lw=1.2)
axes[1].plot(x_axis, best_out['prrc_phi75']['reg_rr_kw_min'][sl],
             label=f'Proposed PRRC Ramp Rate ($P_\\varphi={CONF_THRESHOLD_PHI:.0f}\\%$)', color='crimson', lw=1.4)
axes[1].axhline(+R_MAX_KW_PER_MIN, color='red', ls='--', lw=1.4, label=rf'$\pm R_r^{{\max}} = \pm{R_MAX_KW_PER_MIN:.2f}$ kW/min')
axes[1].axhline(-R_MAX_KW_PER_MIN, color='red', ls='--', lw=1.4)
axes[1].set_ylabel('Ramp Rate (kW/min)'); axes[1].set_xlabel(f'Time Steps ({DELTA_T_MIN:.0f} min/step)')
axes[1].legend(loc='upper right', ncol=2); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "Fig12_16_PRRC_Comparison.png"), dpi=200)
plt.close()

print(f"\nDone! Paper-only tables, CSVs, and figures saved to {CSV_DIR}/ and {FIGURES_DIR}/")