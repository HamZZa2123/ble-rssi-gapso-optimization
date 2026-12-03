import glob
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.stats import skew, kurtosis
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

def kalman_1d(signal, Q=0.05, R=4.0):
    x_est, P = signal[0], 1.0
    filtered = []
    for z in signal:
        P = P + Q
        K = P / (P + R)
        x_est = x_est + K * (z - x_est)
        P = (1 - K) * P
        filtered.append(x_est)
    return np.array(filtered)

def load_and_extract_features(csv_pattern="*.csv", window_size=32, step_size=8):
    unique_datasets = {}
    for f in sorted(glob.glob(csv_pattern)):
        df = pd.read_csv(f)
        if len(df) > 0:
            df['Ortam'] = df['Ortam'].astype(str).str.replace(',', '').str.strip()
            key = (df['Ortam'].iloc[0], int(df['Oturum'].iloc[0]), float(df['Gercek_Mesafe_m'].iloc[0]))
            if key not in unique_datasets or len(df) > len(unique_datasets[key]):
                unique_datasets[key] = df
    full_df = pd.concat(list(unique_datasets.values()), ignore_index=True)

    rows = []
    for (ortam, oturum, mesafe), group in full_df.groupby(['Ortam', 'Oturum', 'Gercek_Mesafe_m']):
        rssi_seq = group['RSSI_dBm'].values.astype(float)
        ts_seq = group['Timestamp_ms'].values.astype(float)
        kf_seq = kalman_1d(rssi_seq)

        for start in range(0, len(rssi_seq) - window_size + 1, step_size):
            win = rssi_seq[start:start+window_size]
            kf_win = kf_seq[start:start+window_size]
            dt_win = np.diff(ts_seq[start:start+window_size])
            mean_dt = np.mean(dt_win) if len(dt_win) > 0 else 150.0
            fs = 1000.0 / max(mean_dt, 10.0)

            f_mean, f_std = np.mean(win), np.std(win)
            win_ac = win - f_mean
            fft_mag = np.abs(rfft(win_ac))
            freqs = rfftfreq(window_size, d=1.0/fs)
            dom_idx = np.argmax(fft_mag[1:]) + 1 if len(fft_mag) > 1 else 0

            rows.append({
                'Ortam': ortam, 'NLOS_Label': 1 if ortam == 'B' else 0,
                'Oturum': oturum, 'Mesafe': mesafe,
                'f_mean': f_mean, 'f_std': f_std, 'f_min': np.min(win), 'f_max': np.max(win),
                'f_med': np.median(win), 'f_iqr': np.percentile(win, 75) - np.percentile(win, 25),
                'f_skew': float(skew(win)) if f_std > 1e-6 else 0.0,
                'f_kurt': float(kurtosis(win)) if f_std > 1e-6 else 0.0,
                'f_kf_mean': np.mean(kf_win), 'f_dt_mean': mean_dt,
                'spec_energy': np.sum(fft_mag**2) / window_size,
                'dom_freq': freqs[dom_idx], 'dom_mag': fft_mag[dom_idx],
                'spec_centroid': np.sum(freqs * fft_mag) / (np.sum(fft_mag) + 1e-8)
            })
    return pd.DataFrame(rows)

def run_experiments():
    feat_df = load_and_extract_features("*.csv")
    all_cols = ['f_mean', 'f_std', 'f_min', 'f_max', 'f_med', 'f_iqr', 'f_skew', 'f_kurt',
                'f_kf_mean', 'f_dt_mean', 'spec_energy', 'dom_freq', 'dom_mag', 'spec_centroid']

    tr_idx, te_idx = [], []
    for (_, oturum, _), grp in feat_df.groupby(['Ortam', 'Oturum', 'Mesafe']):
        if oturum == 2:
            te_idx.extend(grp.index.tolist())
        else:
            split_pt = int(len(grp) * 0.7)
            tr_idx.extend(grp.index[:split_pt].tolist())
            te_idx.extend(grp.index[split_pt:].tolist())

    X_tr, y_tr = feat_df.loc[tr_idx, all_cols].values, feat_df.loc[tr_idx, 'Mesafe'].values
    X_te, y_te = feat_df.loc[te_idx, all_cols].values, feat_df.loc[te_idx, 'Mesafe'].values

    np.random.seed(42)
    N_F = len(all_cols)
    DIM = N_F + 3

    def fitness(vec):
        mask = vec[:N_F] > 0.5
        if np.sum(mask) == 0:
            mask[0] = True
        n_est = int(np.clip(round(30 + vec[14] * 220), 30, 250))
        m_dep = int(np.clip(round(2 + vec[15] * 6), 2, 8))
        lr = float(np.clip(0.01 + vec[16] * 0.29, 0.01, 0.30))
        val_m = (np.arange(len(X_tr)) % 4 == 0)
        m = GradientBoostingRegressor(n_estimators=n_est, max_depth=m_dep, learning_rate=lr, random_state=42)
        m.fit(X_tr[~val_m][:, mask], y_tr[~val_m])
        mae = mean_absolute_error(y_tr[val_m], m.predict(X_tr[val_m][:, mask]))
        return mae + 0.01 * (np.sum(mask) / N_F), mask, (n_est, m_dep, lr)

    pos = np.random.rand(16, DIM)
    vel = np.random.uniform(-0.1, 0.1, (16, DIM))
    pbest, pbest_f = pos.copy(), np.full(16, 1e9)
    gbest, gbest_f = None, 1e9

    for _ in range(25):
        for i in range(16):
            f, _, _ = fitness(pos[i])
            if f < pbest_f[i]:
                pbest_f[i], pbest[i] = f, pos[i].copy()
            if f < gbest_f:
                gbest_f, gbest = f, pos[i].copy()
        r1, r2 = np.random.rand(16, DIM), np.random.rand(16, DIM)
        vel = np.clip(0.7 * vel + 1.5 * r1 * (pbest - pos) + 1.5 * r2 * (gbest - pos), -0.25, 0.25)
        pos = np.clip(pos + vel, 0, 1)

    _, best_mask, (n_e, m_d, lr_b) = fitness(gbest)
    final_m = GradientBoostingRegressor(n_estimators=n_e, max_depth=m_d, learning_rate=lr_b, random_state=42)
    final_m.fit(X_tr[:, best_mask], y_tr)
    preds = final_m.predict(X_te[:, best_mask])
    print(f"PSO En İyi Test MAE: {mean_absolute_error(y_te, preds):.4f} m | RMSE: {np.sqrt(mean_squared_error(y_te, preds)):.4f} m")

if __name__ == "__main__":
    run_experiments()
