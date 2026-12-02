"""
KAMP 3번 과제 - 1장(데이터 이해 및 진단)용 EDA 표와 그림. 모델이 필요 없다.

산출물 (Kamp/eda/)
  eda_summary.csv          파일별 행 수, 결측, 중복, 샘플링 간격, 기간
  burst_stats.csv          버스트 수와 길이 분포 (정상/이상)
  channel_stats.csv        채널별 기초통계 (정상 학습 / 정상 테스트 / 이상)
  fig1_burst_length.png    버스트 길이 분포
  fig2_operating_state.png 정상 20,000행의 채널별 롤링 표준편차 (조용한/활발한 운전 구간, 학습/검증/테스트 경계)
  fig3_waveforms.png       조용한 구간 / 활발한 구간 / 이상 버스트의 원신호 예시
  fig4_feature_dist.png    모델 입력 5개 피처의 분포 비교 (정상 학습 / 정상 테스트 / 이상)

사용법:  python src/kamp_eda.py
"""
import os, sys, glob, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--scripts_dir", default=HERE)
ap.add_argument("--data_dir", default=os.path.join(os.path.dirname(HERE), "data"))
ap.add_argument("--orig_outlier", default=None)
ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(HERE), "outputs", "eda"))
args, _ = ap.parse_known_args()
sys.path.insert(0, args.scripts_dir)
os.makedirs(args.out_dir, exist_ok=True)

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import kamp_v7_experiments as k7
import kamp_common as kc

orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
n = pd.read_csv(os.path.join(args.data_dir, "press_data_normal.csv"), index_col=0)
a = kc.read_orig_outlier(orig)
Xn, Xa, bid_n, bid_a = k7.load(args.data_dir, orig)
CH = k7.USE_COL
P = lambda x: os.path.join(args.out_dir, x)

# ---------------- 표 1: 파일 요약 ----------------
rows = []
for name, df in [("normal", n), ("anomaly(original ms timestamps)", a)]:
    ts = pd.to_datetime(df.TimeStamp)
    dt = ts.diff().dt.total_seconds().dropna()
    rows.append(dict(file=name, rows=len(df), columns=", ".join(df.columns), missing_cells=int(df.isna().sum().sum()),
                     duplicated_rows=int(df.duplicated().sum()), duplicated_timestamps=int(ts.duplicated().sum()),
                     start=str(ts.iloc[0]), end=str(ts.iloc[-1]), median_dt_s=round(float(dt.median()), 4),
                     max_dt_s=round(float(dt.max()), 2), gaps_over_0p15s=int((dt > k7.GAP).sum())))
pd.DataFrame(rows).to_csv(P("eda_summary.csv"), index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).T.to_string())

# ---------------- 표 2: 버스트 길이 ----------------
ln, la = np.bincount(bid_n), np.bincount(bid_a)
bs = pd.DataFrame([dict(file=nm, bursts=len(l), min=l.min(), p25=np.percentile(l, 25), median=np.median(l),
                        p75=np.percentile(l, 75), max=l.max(), shorter_than_window=int((l < k7.SEQ).sum()))
                   for nm, l in [("normal", ln), ("anomaly", la)]]).round(1)
bs.to_csv(P("burst_stats.csv"), index=False)
print("\n버스트 길이 (행). window=%d 이므로 그보다 짧은 버스트는 윈도우가 만들어지지 않음" % k7.SEQ)
print(bs.to_string(index=False))

# ---------------- 표 3: 채널 기초통계 ----------------
sets = {"normal_train": Xn[:k7.TRAIN_END], "normal_test": Xn[k7.TEST_N[0]:k7.TEST_N[1] + 1], "anomaly": Xa}
cs = []
for sn, X in sets.items():
    for i, f in enumerate(k7.ALL_FEAT):
        cs.append(dict(set=sn, feature=f, mean=X[:, i].mean(), std=X[:, i].std(), min=X[:, i].min(),
                       p01=np.percentile(X[:, i], 1), median=np.median(X[:, i]),
                       p99=np.percentile(X[:, i], 99), max=X[:, i].max()))
pd.DataFrame(cs).round(4).to_csv(P("channel_stats.csv"), index=False)

# ---------------- 그림 1: 버스트 길이 ----------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for x, l, t in [(ax[0], ln, "normal"), (ax[1], la, "anomaly")]:
    x.hist(l, bins=30, color="tab:blue" if t == "normal" else "tab:red")
    x.axvline(k7.SEQ, c="k", ls="--", lw=1, label=f"window = {k7.SEQ} rows")
    x.set_title(f"{t}: burst length (n={len(l)})")
    x.set_xlabel("rows per burst (gap > 0.15 s splits bursts)")
    x.legend()
plt.tight_layout()
plt.savefig(P("fig1_burst_length.png"), dpi=150)
plt.close()

# ---------------- 그림 2: 운전 상태 (롤링 표준편차) ----------------
raw = n[CH].values.astype(float)
w = 200
fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
for i, ax in enumerate(axes):
    rs = pd.Series(raw[:, i]).rolling(w).std()
    ax.plot(rs.values, lw=0.8)
    ax.axvspan(k7.QUIET[0], k7.QUIET[1], alpha=0.12, color="tab:green", label="quiet state")
    for xv, lb in [(k7.TRAIN_END, "train|val"), (k7.VAL_N[1], "val|test")]:
        ax.axvline(xv, c="k", ls="--", lw=0.8)
    ax.set_ylabel(f"{CH[i]}\nrolling std")
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("normal file row  (dashed: train|val at 15000, val|test at 15898)")
plt.tight_layout()
plt.savefig(P("fig2_operating_state.png"), dpi=150)
plt.close()

# ---------------- 그림 3: 파형 예시 ----------------
def pick(bid, lo, hi, df, target_len=35):
    cand = []
    for b in np.unique(bid):
        idx = np.where(bid == b)[0]
        if idx[0] >= lo and idx[-1] <= hi and len(idx) >= k7.SEQ:
            cand.append((abs(len(idx) - target_len), idx))
    return sorted(cand, key=lambda t: t[0])[0][1] if cand else None

ex = [("normal - quiet state", pick(bid_n, k7.TEST_N[0], k7.QUIET[1], n), n),
      ("normal - active state", pick(bid_n, k7.QUIET[1] + 1, k7.TEST_N[1], n), n),
      ("anomaly", pick(bid_a, 0, len(a), a), a)]
fig, axes = plt.subplots(3, 3, figsize=(12, 7))
for c, (title, idx, df) in enumerate(ex):
    for r in range(3):
        ax = axes[r, c]
        if idx is not None:
            ax.plot(np.arange(len(idx)), df[CH[r]].values[idx], ".-", ms=3, lw=0.8)
        if r == 0:
            ax.set_title(title)
        if c == 0:
            ax.set_ylabel(CH[r])
        if r == 2:
            ax.set_xlabel("row in burst (10 Hz)")
plt.tight_layout()
plt.savefig(P("fig3_waveforms.png"), dpi=150)
plt.close()

# ---------------- 그림 4: 피처 분포 ----------------
fig, axes = plt.subplots(1, len(k7.ALL_FEAT), figsize=(3.2 * len(k7.ALL_FEAT), 3.2))
for i, ax in enumerate(axes):
    lo = min(X[:, i].min() for X in sets.values()); hi = max(np.percentile(X[:, i], 99.5) for X in sets.values())
    bins = np.linspace(lo, hi, 50)
    for sn, X in sets.items():
        ax.hist(np.clip(X[:, i], lo, hi), bins=bins, histtype="step", density=True, label=sn)
    ax.set_title(k7.ALL_FEAT[i], fontsize=9)
    ax.set_yscale("log")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(P("fig4_feature_dist.png"), dpi=150)
plt.close()

print("\n완료:", args.out_dir)
for fn in sorted(os.listdir(args.out_dir)):
    print(" -", fn)
