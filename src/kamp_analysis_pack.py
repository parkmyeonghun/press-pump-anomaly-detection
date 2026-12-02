"""
KAMP 3번 과제 - 학습 없이 저장된 최종 모델(final/)만으로 뽑는 분석 묶음

산출물 (final/analysis/)
  test_predictions.csv            [제출용] 테스트 윈도우별 점수·임곗값·경보 (대표 시드 + 시드별 점수/경보)
  table_model_comparison_Q995.csv [2장] 전 모델 동일조건(Q995, 3시드, 이상 라벨 미사용) 비교표 + 최종 모델
  a0_feature_profile.csv          [1장] 정상 vs 이상 피처 분포 비교 (합성 이상 강도 설정 참고용)
  a2_anomaly_trace.csv/.png       [3장] 실제 이상 이벤트 600행 전체의 점수/임곗값 추이 (조기탐지 근거)
  a2_anomaly_bursts.csv           [3장] 이상 버스트별 첫 초과·첫 경보 시점
  b3_state_table.csv              [3장] 운전 상태별(조용한/활발한/경계) 점수 분포와 오경보율
  b4_sensitivity.csv              [3장] 임곗값 규칙 x 지속성 K 민감도 (오경보/탐지/지연)
  c3_channel_contrib.csv/.png     [3·4장] 정상/오경보/실제 이상별 채널(센서) 기여도
  inference_benchmark.json        [4장] 추론 시간, 모델 크기

사용법 (Colab)
  python src/kamp_analysis_pack.py
  (제출 패키지 루트에서 실행하면 인자 없이 동작)
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kamp_common as kc

ap = argparse.ArgumentParser()
kc.add_common_args(ap)
ap.add_argument("--v7_dir", default=os.path.join(kc.ROOT, "outputs", "baselines"))
ap.add_argument("--out_dir", default=None)
args, _ = ap.parse_known_args()
OUT = args.out_dir or os.path.join(args.final_dir, "analysis")
os.makedirs(OUT, exist_ok=True)

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ctx = kc.load_context(args)
k7, S, cfg, K, tf = ctx.k7, ctx.S, ctx.cfg, ctx.K, ctx.tf
HZ, NF, FEAT = k7.HZ, k7.NF, list(k7.ALL_FEAT)
seeds, thr, PRIMARY = ctx.seeds, ctx.thr, ctx.primary
y_t, row_t, b_t = S["y_t"], S["row_t"], S["b_t"]
print(f"시드 {seeds} / K={K} / 대표 시드 {PRIMARY} / 스케일러 재현 차이 {ctx.scaler_diff:.2e}")


def P(x):  # 경로 편의
    return os.path.join(OUT, x)


# ---------------------------------------------------------------------
# 0. 모델 점수 계산 (테스트 + 이상 전체 + 정상 15000행 이후 전체)
# ---------------------------------------------------------------------
Wvn, Wtn, Wta = (ctx.prep(S[k]) for k in ["Wvn", "Wtn", "Wta"])
Wn_all, Rn_all = k7.windows(ctx.Xn, ctx.bid_n, k7.TRAIN_END, len(ctx.Xn))
Wa_all, Ra_all = k7.windows(ctx.Xa, ctx.bid_a, 0, len(ctx.Xa))
Wn_all, Wa_all = ctx.prep(Wn_all), ctx.prep(Wa_all)
bn_all, ba_all = ctx.bid_n[Rn_all], ctx.bid_a[Ra_all]

E = {}   # E[seed][name] = (N, NF) 채널별 오차
for s in seeds:
    m = ctx.models[s]
    E[s] = dict(vn=ctx.ch_err(m, Wvn), tn=ctx.ch_err(m, Wtn), ta=ctx.ch_err(m, Wta),
                n_all=ctx.ch_err(m, Wn_all), a_all=ctx.ch_err(m, Wa_all))
sc = {s: {k: v.mean(axis=1) for k, v in E[s].items()} for s in seeds}

# 재로딩 검증: 저장된 점수와 모델을 다시 불러 계산한 점수가 같은지
for s in seeds:
    z = np.load(os.path.join(args.final_dir, f"scores_seed{s}.npz"))
    stored = np.r_[z["s_tn"], z["s_ta"]]
    now = np.r_[sc[s]["tn"], sc[s]["ta"]]
    print(f"[재로딩 검증] seed{s}: 저장 점수 대비 최대 상대차이 {np.max(np.abs(stored - now) / (np.abs(stored) + 1e-12)):.2e}")


def alarm(seed, score, b, row, k=None):
    return k7.persistence(score > thr[seed], b, row, K if k is None else k)


# ---------------------------------------------------------------------
# 1. [제출용] 테스트 예측결과 CSV
# ---------------------------------------------------------------------
ts_n, ts_a = ctx.n_raw.TimeStamp.values, ctx.ao_raw.TimeStamp.values
st_t = [ts_n[r] if y == 0 else ts_a[r] for r, y in zip(row_t, y_t)]
bid_label = [f"N{b}" if y == 0 else f"A{b - 100000}" for b, y in zip(b_t, y_t)]
pred = pd.DataFrame({"set": np.where(y_t == 0, "normal", "anomaly"), "source_row": row_t,
                     "timestamp": st_t, "burst_id": bid_label, "label": y_t})
for s in [PRIMARY] + [x for x in seeds if x != PRIMARY]:
    z = np.load(os.path.join(args.final_dir, f"scores_seed{s}.npz"))
    score = np.r_[z["s_tn"], z["s_ta"]]
    al = alarm(s, score, b_t, row_t)
    if s == PRIMARY:
        pred["score"] = score
        pred["threshold"] = thr[s]
        pred["score_over_threshold"] = (score / thr[s]).round(4)
        pred["raw_exceed"] = (score > thr[s]).astype(int)
        pred[f"alarm_K{K}"] = al
    else:
        pred[f"score_seed{s}"] = score
        pred[f"alarm_K{K}_seed{s}"] = al
pred.to_csv(P("test_predictions.csv"), index=False, encoding="utf-8-sig")
print(f"\n[1] test_predictions.csv  {len(pred)}행 (정상 {int((y_t == 0).sum())} / 이상 {int((y_t == 1).sum())})")

# ---------------------------------------------------------------------
# 2. [2장] 모델 비교표 (Q995, jitter05_scale, mean, 시드 0~2)
# ---------------------------------------------------------------------
v7csv = os.path.join(args.v7_dir, "v7_results.csv")
cmp_rows = []
agg = dict(n_seeds=("seed", "nunique"), auc_pr=("auc_pr", "mean"), roc_auc=("roc_auc", "mean"),
           normal_bursts_alarmed=("normal_bursts_alarmed", "mean"), normal_bursts=("normal_bursts", "first"),
           FP_quiet=("FP_quiet", "mean"), anom_detected=("anom_bursts_detected", "mean"),
           anom_bursts=("anom_bursts", "first"), delay_s=("delay_mean_s", "mean"), f1=("f1", "mean"))
if os.path.exists(v7csv):
    d = pd.read_csv(v7csv)
    d = d[d.seed.isin([0, 1, 2]) & (d.thr_mode == "Q995") & (d.score_mode == "mean")
          & d.aug.isin(["jitter05_scale", "-"]) & d.K.isin(sorted({1, 2, K}))]
    g = d.groupby(["model", "K"]).agg(**agg).reset_index()
    g["source"] = "v7 run (Q995)"
    cmp_rows.append(g)
    gb = pd.read_csv(v7csv)
    gb = gb[(gb.model == "LSTM_AE") & (gb.aug == "none") & (gb.score_mode == "last")
            & (gb.thr_mode == "PR_eq") & (gb.K == 1) & gb.seed.isin([0, 1, 2])]
    if len(gb):
        g2 = gb.groupby(["model", "K"]).agg(**agg).reset_index()
        g2["model"] = "LSTM_AE (guidebook-like: last score, PR_eq, no aug)"
        g2["source"] = "v7 run (uses anomaly labels for thr)"
        cmp_rows.append(g2)
else:
    print(f"[2] {v7csv} 없음 - 모델 비교표에서 v7 결과는 건너뜀")
fe = pd.read_csv(os.path.join(args.final_dir, "final_eval.csv"))
fe = fe[fe.K.isin(sorted({1, 2, K}))]
g3 = fe.groupby("K").agg(**agg).reset_index()
g3["model"] = "CNN_AE (final run, saved weights)"
g3["source"] = "final run (Q995)"
cmp_rows.append(g3)
cmp = pd.concat(cmp_rows, ignore_index=True)
cmp = cmp[["model", "K", "source", "n_seeds", "auc_pr", "roc_auc", "normal_bursts_alarmed", "normal_bursts",
           "FP_quiet", "anom_detected", "anom_bursts", "delay_s", "f1"]].round(3)
cmp.to_csv(P("table_model_comparison_Q995.csv"), index=False, encoding="utf-8-sig")
print("\n[2] 모델 비교표 (K=%d)" % K)
print(cmp[cmp.K == K].sort_values("auc_pr", ascending=False).to_string(index=False))

# ---------------------------------------------------------------------
# 3. [1장] 정상 vs 이상 피처 프로필 (합성 이상 강도 설정 참고용)
# ---------------------------------------------------------------------
groups = {"normal_train(0-14999)": ctx.Xn[:k7.TRAIN_END], "normal_test": ctx.Xn[k7.TEST_N[0]:k7.TEST_N[1] + 1],
          "anomaly(all 600)": ctx.Xa}
rows = []
for gname, X in groups.items():
    for i, f in enumerate(FEAT):
        rows.append(dict(group=gname, feature=f, mean=X[:, i].mean(), std=X[:, i].std(),
                         p01=np.percentile(X[:, i], 1), p99=np.percentile(X[:, i], 99)))
prof = pd.DataFrame(rows)
piv = prof.pivot(index="feature", columns="group", values="std")
prof["std_ratio_anom_vs_train"] = prof.apply(
    lambda r: r["std"] / (piv.loc[r["feature"], "normal_train(0-14999)"] + 1e-12), axis=1)
prof.round(5).to_csv(P("a0_feature_profile.csv"), index=False, encoding="utf-8-sig")
print("\n[3] 이상 데이터 std / 정상 학습 std (피처별)")
print(prof[prof.group.str.startswith("anomaly")][["feature", "mean", "std", "std_ratio_anom_vs_train"]]
      .round(3).to_string(index=False))

# ---------------------------------------------------------------------
# 4. [3장] A2: 실제 이상 이벤트 600행 전체 점수 추이
# ---------------------------------------------------------------------
split = np.where((Ra_all >= k7.VAL_A[0]) & (Ra_all <= k7.VAL_A[1]), "val",
                 np.where((Ra_all >= k7.TEST_A[0]) & (Ra_all <= k7.TEST_A[1]), "test", "unused"))
tr = pd.DataFrame({"row": Ra_all, "burst": ba_all, "split": split})
for s in seeds:
    tr[f"ratio_seed{s}"] = (sc[s]["a_all"] / thr[s]).round(4)
tr.to_csv(P("a2_anomaly_trace.csv"), index=False)
brow = []
for s in seeds:
    raw = sc[s]["a_all"] > thr[s]
    al = alarm(s, sc[s]["a_all"], ba_all, Ra_all)
    for b in np.unique(ba_all):
        m = ba_all == b
        r = sc[s]["a_all"][m] / thr[s]
        fi = np.where(raw[m])[0]
        fa = np.where(al[m] == 1)[0]
        brow.append(dict(seed=s, burst=int(b), row_start=int(Ra_all[m].min()), row_end=int(Ra_all[m].max()),
                         split=split[m][0], n_win=int(m.sum()), ratio_min=r.min(), ratio_median=np.median(r),
                         ratio_max=r.max(), first_exceed_win=int(fi[0]) if len(fi) else -1,
                         first_alarm_win=int(fa[0]) if len(fa) else -1,
                         detected=int(len(fa) > 0)))
bt = pd.DataFrame(brow).round(3)
bt.to_csv(P("a2_anomaly_bursts.csv"), index=False)
print(f"\n[4] 이상 버스트 {bt.burst.nunique()}개 (seed{PRIMARY}, K={K}) - 요약")
print(bt[bt.seed == PRIMARY].drop(columns="seed").to_string(index=False))

fig, ax = plt.subplots(figsize=(13, 4))
for s in seeds:
    ax.semilogy(Ra_all, sc[s]["a_all"] / thr[s], ".-", ms=3, lw=0.8, label=f"seed{s}")
ax.axhline(1, ls="--", c="k", lw=1, label="threshold (Q995)")
ax.axvspan(k7.VAL_A[0], k7.VAL_A[1], alpha=0.08, color="tab:orange", label="validation part")
ax.axvspan(k7.TEST_A[0], k7.TEST_A[1], alpha=0.08, color="tab:red", label="test part")
chg = np.where(np.diff(ba_all) != 0)[0]
for i in chg:
    ax.axvline(Ra_all[i] + 0.5, c="gray", lw=0.4)
ax.set_xlabel("anomaly file row (window end)")
ax.set_ylabel("score / threshold (log)")
ax.legend(ncol=5, fontsize=8)
plt.tight_layout()
plt.savefig(P("a2_anomaly_trace.png"), dpi=150)
plt.close()

# ---------------------------------------------------------------------
# 5. [3장] B3: 운전 상태별 오경보율
# ---------------------------------------------------------------------


def state_of(r):
    if abs(r - 18755) <= 60:
        return "boundary (18695-18815)"
    if r <= 15643:
        return "val_active (15019-15643)"
    if r <= 15898:
        return "val_quiet (15644-15898)"
    if r <= 18755:
        return "test_quiet (15899-18755)"
    return "test_active (18756-19898)"


st = np.array([state_of(r) for r in Rn_all])
rows = []
for s in seeds:
    ratio = sc[s]["n_all"] / thr[s]
    al = alarm(s, sc[s]["n_all"], bn_all, Rn_all)
    for name in ["val_active (15019-15643)", "val_quiet (15644-15898)", "test_quiet (15899-18755)",
                 "boundary (18695-18815)", "test_active (18756-19898)"]:
        m = st == name
        if not m.any():
            continue
        rows.append(dict(seed=s, state=name, n_win=int(m.sum()), n_bursts=len(np.unique(bn_all[m])),
                         ratio_median=np.median(ratio[m]), ratio_p95=np.percentile(ratio[m], 95),
                         ratio_max=ratio[m].max(), raw_exceed_rate=float((ratio[m] > 1).mean()),
                         alarm_windows=int(al[m].sum()),
                         alarmed_bursts=len(np.unique(bn_all[m & (al == 1)]))))
b3 = pd.DataFrame(rows)
b3.round(4).to_csv(P("b3_state_table.csv"), index=False, encoding="utf-8-sig")
print(f"\n[5] 운전 상태별 (3시드 평균, K={K}) - val_*는 임곗값 산정에 쓰인 구간이라 참고용")
print(b3.groupby("state", sort=False)[["n_win", "n_bursts", "ratio_median", "ratio_p95", "ratio_max",
                                       "raw_exceed_rate", "alarmed_bursts"]].mean().round(3).to_string())

# ---------------------------------------------------------------------
# 6. [3장] B4: 임곗값 규칙 x K 민감도 (분석용 - 선택용 아님)
# ---------------------------------------------------------------------
rows = []
qmask = (y_t == 0) & (row_t >= k7.QUIET[0]) & (row_t <= k7.QUIET[1])
for s in seeds:
    s_t = np.r_[sc[s]["tn"], sc[s]["ta"]]
    vn = sc[s]["vn"]
    rules = {"Q99": np.quantile(vn, 0.99), "Q995": np.quantile(vn, 0.995),
             "Q999": np.quantile(vn, 0.999), "val_max": vn.max()}
    for rn, th in rules.items():
        for k in k7.KS:
            p = k7.persistence(s_t > th, b_t, row_t, k)
            na, nn, da, dn, dl = kc.burst_eval(p, y_t, b_t, row_t, HZ)
            rows.append(dict(seed=s, rule=rn, K=k, normal_alarmed=na, normal_bursts=nn, anom_detected=da,
                             anom_bursts=dn, delay_s=dl, FP_quiet=int(p[qmask].sum())))
b4 = pd.DataFrame(rows)
b4.to_csv(P("b4_sensitivity.csv"), index=False)
print("\n[6] 임곗값 규칙 x K : 오경보 정상 버스트 수 (3시드 평균)")
print(b4.pivot_table(index="rule", columns="K", values="normal_alarmed", aggfunc="mean").round(2).to_string())
print("    탐지된 이상 버스트 수 (3시드 평균, 5가 만점)")
print(b4.pivot_table(index="rule", columns="K", values="anom_detected", aggfunc="mean").round(2).to_string())
print("    평균 지연(초)")
print(b4.pivot_table(index="rule", columns="K", values="delay_s", aggfunc="mean").round(2).to_string())

# ---------------------------------------------------------------------
# 7. [3·4장] C3: 채널(센서)별 기여도
# ---------------------------------------------------------------------
rows = []
for s in seeds:
    ctn, cta = E[s]["tn"], E[s]["ta"]
    stn, sta = sc[s]["tn"], sc[s]["ta"]
    al_t = alarm(s, np.r_[stn, sta], b_t, row_t)
    al_n = al_t[y_t == 0]
    grp = {"normal (below thr)": ctn[stn <= thr[s]],
           f"false alarm (K={K} windows)": ctn[al_n == 1],
           "real anomaly (test)": cta}
    base = np.median(ctn[stn <= thr[s]], axis=0) + 1e-12
    for gname, C in grp.items():
        if len(C) == 0:
            continue
        share = (C / C.sum(axis=1, keepdims=True)).mean(axis=0)
        rel = np.median(C, axis=0) / base
        for i, f in enumerate(FEAT):
            rows.append(dict(seed=s, group=gname, channel=f, share=share[i], x_normal_median=rel[i],
                             n_windows=len(C)))
c3 = pd.DataFrame(rows)
c3.round(4).to_csv(P("c3_channel_contrib.csv"), index=False, encoding="utf-8-sig")
tab = c3.groupby(["group", "channel"], sort=False)[["share", "x_normal_median"]].mean().round(3)
print("\n[7] 채널 기여도 (3시드 평균) - share=오차 비중, x_normal_median=정상 중앙값 대비 배수")
print(tab.to_string())
fig, ax = plt.subplots(figsize=(8, 3.8))
sh = c3.groupby(["group", "channel"], sort=False).share.mean().unstack()[FEAT]
sh.plot.bar(ax=ax, width=0.8)
ax.set_ylabel("share of reconstruction error")
ax.set_xlabel("")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(P("c3_channel_contrib.png"), dpi=150)
plt.close()

# ---------------------------------------------------------------------
# 8. [4장] 추론 시간과 모델 크기 (대표 시드)
# ---------------------------------------------------------------------
model = ctx.models[PRIMARY]
f = tf.function(lambda x: model(x, training=False))
x1 = tf.constant(Wtn[:1])
for _ in range(30):
    f(x1).numpy()
t0 = time.perf_counter()
for _ in range(300):
    f(x1).numpy()
t_single = (time.perf_counter() - t0) / 300
xb = tf.constant(Wtn[:512])
f(xb).numpy()
t0 = time.perf_counter()
for _ in range(10):
    f(xb).numpy()
t_batch = (time.perf_counter() - t0) / 10
mp = os.path.join(args.final_dir, cfg["seeds"][str(PRIMARY)]["model_file"])
bench = dict(device="GPU" if tf.config.list_physical_devices("GPU") else "CPU",
             params=int(model.count_params()), model_file_kb=round(os.path.getsize(mp) / 1024, 1),
             ms_per_window_single=round(t_single * 1e3, 3),
             windows_per_sec_batch=round(len(xb) / t_batch, 0),
             window_interval_ms=1000.0 / HZ,
             realtime_margin_x=round((1000.0 / HZ) / (t_single * 1e3), 1))
json.dump(bench, open(P("inference_benchmark.json"), "w"), indent=2)
print("\n[8] 추론 벤치마크:", bench)

print("\n완료. 산출물:", OUT)
for fn in sorted(os.listdir(OUT)):
    print(" -", fn)
