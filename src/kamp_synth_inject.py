"""
KAMP 3번 과제 - 합성 이상 주입 검증 (미탐지·오경보 발생조건 분석)

정상 테스트 버스트의 '원신호'에 이상을 주입한 뒤 피처를 다시 계산하고(Vib_Corr, Curr_P2P가 원신호에서 계산되므로)
저장된 최종 모델과 고정된 규칙(Q995 임곗값, K)으로 탐지 여부와 지연을 측정한다. 모델은 재학습하지 않는다.

이상 유형 4종 (유압펌프 모터의 상·하부 진동, 전류에 대응)
  vib_amp    상·하부 진동 진폭 x(1+a)                  마모·불균형 계열
  vib_spike  상부 진동에 3행마다 +-b x std 충격         캐비테이션·충격 계열
  curr_shift 전류에 +d x std 오프셋                     모터 부하 증가 계열
  vib_phase  하부 진동을 t행 지연 (상·하부 위상 어긋남)  정렬 불량 계열 (Vib_Corr에 영향)
  vib_atten  상·하부 진동 진폭 x(1-a)  (a=1은 센서 단선)  진폭이 줄어드는 방향의 이상 - 재구성 오차는 작아지기 쉬움
  curr_atten 전류 진폭 x(1-a)                          부하 상실·전류 센서 이상
강도 5단계 x 지속시간 3종(5행/20행/버스트 끝까지) x 구간 2종(조용한/활발한) x 시드

주입은 버스트 시작 20행째부터 시작한다 (앞 20행은 정상 윈도우로 남겨 오경보 기준선 확인).
탐지 = 주입 구간과 겹치는 윈도우 중 K연속 초과가 한 번이라도 발생. 지연 = (첫 경보 윈도우 끝 행 - 주입 시작 행)/10Hz.

산출물 (final/synth/)
  synth_results.csv         시드 x 유형 x 강도 x 지속 x 구간 x K 별 전체 결과
  synth_summary.csv         시드 평균
  synth_min_detectable.csv  유형·구간·지속·K별 탐지율 90% 이상이 되는 최소 강도 (미탐지 조건 표)
  synth_baseline.csv        주입 없는 같은 버스트의 오경보율 (기준선)
  synth_detection_curves.png

사용법:  python src/kamp_synth_inject.py
"""
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kamp_common as kc

ap = argparse.ArgumentParser()
kc.add_common_args(ap)
ap.add_argument("--out_dir", default=None)
ap.add_argument("--max_bursts", type=int, default=None, help="구간별 최대 버스트 수 (빠른 동작 확인용)")
args, _ = ap.parse_known_args()
OUT = args.out_dir or os.path.join(args.final_dir, "synth")
os.makedirs(OUT, exist_ok=True)

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ctx = kc.load_context(args)
k7, K, seeds, thr = ctx.k7, ctx.K, ctx.seeds, ctx.thr
SEQ, HZ = k7.SEQ, k7.HZ
START = 20                      # 주입 시작 오프셋(버스트 내 행)
KS_REPORT = sorted({1, 2, K, 5})
LEVELS = {"vib_amp": [0.1, 0.25, 0.5, 1.0, 2.0],
          "vib_spike": [1, 2, 4, 8, 16],
          "curr_shift": [0.25, 0.5, 1, 2, 4],
          "vib_phase": [1, 2, 3, 4, 5],
          "vib_atten": [0.25, 0.5, 0.75, 0.9, 1.0],
          "curr_atten": [0.25, 0.5, 0.75, 0.9, 1.0]}
DURS = [5, 20, "rest"]

CI = list(k7.ALL_FEAT).index("AI2_Current")
Wvn_ = ctx.prep(ctx.S["Wvn"])
GATE = {s_: float(ctx.ch_err(ctx.models[s_], Wvn_)[:, CI].max()) for s_ in seeds}   # 정상 검증 전류 오차 최댓값 (라벨 미사용)

raw = ctx.n_raw[k7.USE_COL].values.astype(float)           # 부호 있는 원신호 (피처 계산용)
sd = raw[:k7.TRAIN_END].std(axis=0)
bid = ctx.bid_n

# 테스트 구간 정상 버스트 (경계를 걸친 버스트는 제외)
bursts = {"quiet": [], "active": []}
for b in np.unique(bid[k7.TEST_N[0]:k7.TEST_N[1] + 1]):
    idx = np.where(bid == b)[0]
    s0, e0 = idx[0], idx[-1]
    if s0 < k7.TEST_N[0] or e0 > k7.TEST_N[1]:
        continue
    if e0 <= k7.QUIET[1]:
        bursts["quiet"].append((s0, e0))
    elif s0 > k7.QUIET[1]:
        bursts["active"].append((s0, e0))
if args.max_bursts:
    bursts = {r: v[:args.max_bursts] for r, v in bursts.items()}
print({r: len(v) for r, v in bursts.items()}, "버스트 (테스트 구간, 길이>=%d만 사용)" % (START + 5))


def inject(xb, typ, lvl, s, e):
    x = xb.copy()
    if typ == "vib_amp":
        x[s:e, 0] *= (1 + lvl)
        x[s:e, 1] *= (1 + lvl)
    elif typ == "vib_spike":
        idx = np.arange(s, e, 3)
        x[idx, 0] += np.where(np.arange(len(idx)) % 2 == 0, 1, -1) * lvl * sd[0]
    elif typ == "curr_shift":
        x[s:e, 2] += lvl * sd[2]
    elif typ == "vib_atten":
        x[s:e, 0] *= (1 - lvl)
        x[s:e, 1] *= (1 - lvl)
    elif typ == "curr_atten":
        x[s:e, 2] *= (1 - lvl)
    elif typ == "vib_phase":
        lag = int(lvl)
        x[s:e, 1] = xb[s - lag:e - lag, 1]
    return x


def burst_windows(xb, typ, lvl, s, e):
    """원신호 -> 피처 재계산 -> 버스트 내 윈도우 (N, SEQ, NF)와 윈도우 끝 행(버스트 상대)"""
    xb = xb if typ is None else inject(xb, typ, lvl, s, e)
    df = pd.DataFrame(xb, columns=k7.USE_COL)
    fe = k7.feature_engineering(df, np.zeros(len(df), dtype=int))
    fe[k7.USE_COL] = fe[k7.USE_COL].abs()
    X = fe[k7.ALL_FEAT].values
    L = len(X)
    W = np.stack([X[i:i + SEQ] for i in range(L - SEQ + 1)]).astype(np.float32)
    return W, np.arange(SEQ - 1, L)


def evaluate(region, typ, lvl, dur):
    """한 조건의 모든 버스트 윈도우를 모아 시드별 점수 -> 경보 -> 탐지/지연 집계"""
    Ws, bi, jr = [], [], []
    for n, (s0, e0) in enumerate(bursts[region]):
        xb = raw[s0:e0 + 1]
        L = len(xb)
        e = L if dur == "rest" else START + int(dur)
        if L < START + 5 or L < e:
            continue
        W, j = burst_windows(xb, typ, lvl, START, e)
        Ws.append(W); bi.append(np.full(len(j), n)); jr.append(j)
    if not Ws:
        return []
    W = ctx.prep(np.concatenate(Ws))
    b_arr, j_arr = np.concatenate(bi), np.concatenate(jr)
    ends = {n: None for n in np.unique(b_arr)}
    for n in ends:
        L = len(raw[bursts[region][n][0]:bursts[region][n][1] + 1])
        ends[n] = L if dur == "rest" else START + int(dur)
    e_arr = np.array([ends[n] for n in b_arr])
    over = (j_arr >= START) & (j_arr - (SEQ - 1) <= e_arr - 1)       # 주입 구간과 겹치는 윈도우
    out = []
    for s in seeds:
        ch = ctx.ch_err(ctx.models[s], W)
        score = ch.mean(axis=1)
        cur_ok = ch[:, CI] > GATE[s]
        for k in KS_REPORT:
            al = k7.persistence(score > thr[s], b_arr, j_arr, k)
            alg = k7.persistence((score > thr[s]) & cur_ok, b_arr, j_arr, k)   # 전류 확인된 경보 (2단계)
            det, detg, delays, peaks = 0, 0, [], []
            for n in np.unique(b_arr):
                m = (b_arr == n) & over
                hit = np.where(al[m] == 1)[0]
                peaks.append(float(score[m].max() / thr[s]))
                if len(hit):
                    det += 1
                    delays.append((j_arr[m][hit[0]] - START) / HZ)
                detg += int((alg[m] == 1).any())
            nb = len(np.unique(b_arr))
            out.append(dict(seed=s, type=typ, level=lvl, duration=dur, region=region, K=k, n_bursts=nb,
                            detected=det, rate=det / nb, rate_current_confirmed=detg / nb,
                            delay_mean_s=float(np.mean(delays)) if delays else np.nan,
                            peak_ratio_median=float(np.median(peaks))))
    return out


t0 = time.time()
base = []
for region in bursts:           # 기준선: 주입 없음
    for r in evaluate(region, None, 0, "rest"):
        r["alarmed_rate"] = r.pop("rate")
        base.append(r)
pd.DataFrame(base).drop(columns=["type", "level", "duration", "detected", "delay_mean_s"]).round(3).to_csv(
    os.path.join(OUT, "synth_baseline.csv"), index=False)
b0 = pd.DataFrame(base)
print("\n[기준선] 주입 없음 - 윈도우 겹침 구간에서의 오경보 버스트 비율 (3시드 평균)")
print(b0.groupby(["region", "K"]).alarmed_rate.mean().unstack().round(3).to_string())

rows = []
for typ, lvls in LEVELS.items():
    for lvl in lvls:
        for dur in DURS:
            for region in bursts:
                rows += evaluate(region, typ, lvl, dur)
    print(f"  {typ} 완료 ({time.time() - t0:.0f}s)", flush=True)
res = pd.DataFrame(rows)
res.round(4).to_csv(os.path.join(OUT, "synth_results.csv"), index=False)
sm = (res.groupby(["type", "level", "duration", "region", "K"])
      .agg(n_bursts=("n_bursts", "first"), rate=("rate", "mean"), rate_min_seed=("rate", "min"),
           rate_current_confirmed=("rate_current_confirmed", "mean"),
           delay_s=("delay_mean_s", "mean"), peak_ratio_median=("peak_ratio_median", "mean")).reset_index())
sm.round(3).to_csv(os.path.join(OUT, "synth_summary.csv"), index=False)

# 최소 탐지 강도 표
md = []
for (typ, dur, region, k), g in sm.groupby(["type", "duration", "region", "K"]):
    ok = g[g.rate >= 0.9].sort_values("level")
    md.append(dict(type=typ, duration=dur, region=region, K=k,
                   min_level_rate90=ok.level.iloc[0] if len(ok) else "not detected",
                   max_rate=g.rate.max()))
md = pd.DataFrame(md)
md.round(3).to_csv(os.path.join(OUT, "synth_min_detectable.csv"), index=False)
print(f"\n[최소 탐지 강도] 탐지율 90% 이상이 되는 가장 낮은 강도 (K={K}). 강도 단위: 위 LEVELS 참고")
print(md[md.K == K].pivot_table(index=["type", "duration"], columns="region", values="min_level_rate90",
                                aggfunc="first").to_string())
print(f"\n[탐지율] K={K}, 3시드 평균 (행=유형/강도, 열=구간/지속)")
pt = sm[sm.K == K].pivot_table(index=["type", "level"], columns=["region", "duration"], values="rate")
print(pt.round(2).to_string())
print(f"\n[2단계 확인] K={K}: 유형별 탐지율 - 전체 경보(rate) vs 전류 확인된 경보(rate_current_confirmed), 지속 'rest', 강도 최대 2단계 평균")
g2 = sm[(sm.K == K) & (sm.duration == "rest")].copy()
g2["lvl_rank"] = g2.groupby(["type", "region"])["level"].rank()
print(g2[g2.lvl_rank >= 4].groupby(["type", "region"])[["rate", "rate_current_confirmed"]].mean().round(2).to_string())
print(f"\n[K 영향] 지속 5행 주입의 평균 탐지율 (모든 유형·강도 평균)")
print(sm[sm.duration == 5].groupby("K").rate.mean().round(3).to_string())

fig, axes = plt.subplots(1, len(LEVELS), figsize=(4 * len(LEVELS), 3.6), sharey=True)
col = {"quiet": "tab:blue", "active": "tab:red"}
ls = {5: ":", 20: "--", "rest": "-"}
for ax, typ in zip(axes, LEVELS):
    for region in bursts:
        for dur in DURS:
            g = sm[(sm.type == typ) & (sm.K == K) & (sm.region == region) & (sm.duration == dur)].sort_values("level")
            if len(g):
                ax.plot(range(len(g)), g.rate, ls[dur], c=col[region], marker="o", ms=3,
                        label=f"{region}/{dur}")
    ax.set_xticks(range(len(LEVELS[typ])))
    ax.set_xticklabels(LEVELS[typ])
    ax.set_title(typ)
    ax.set_xlabel("strength")
axes[0].set_ylabel(f"detection rate (K={K})")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "synth_detection_curves.png"), dpi=150)
print("\n완료:", OUT)
