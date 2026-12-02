"""
KAMP 3번 과제 - D2단계: 합성 이상 주입 (블록 CV 폴드 모델, 10행 vs 20행, 학습 없음)

사전 고정 (실행 전, 10/3 11:00)
  - 주입 대상: 각 폴드의 평가용 정상 버스트(그 폴드 모델이 학습·보정에 쓰지 않은 버스트) 중 길이 >= 25행
    → 같은 버스트·같은 주입을 10행·20행 모델에 똑같이 적용
  - 판정: 그 폴드 모델 + 그 폴드 임곗값(보정 Q995), K=1 (주 결과와 동일). 모델·임곗값 재학습 없음
  - [점 주입] 기존 kamp_synth_inject.py와 같은 유형 6종 x 강도 5단계 x 지속 3종(5행/20행/버스트 끝까지)
      주입은 버스트 20행째부터. 탐지 = 주입 구간과 겹치는 윈도우 중 하나라도 임곗값 초과
      지연 = (첫 경보 윈도우 끝 행 - 주입 시작 행 + 1) / 10Hz   (기존 스크립트는 +1 없이 계산)
      기준선 = 주입 없이 같은 겹침 구간에서 경보가 난 비율 (탐지율은 이 값과 함께 읽는다)
  - [램프 주입] 폴드 안에서 시간순으로 연속된 판정 가능 사이클(길이 >= 20) 15개에 강도를 사이클마다 키워 주입
      (사이클 i의 강도 = i x 단계, 사이클 전체에 주입). 시작점은 10사이클 간격. 대조군 none(강도 0) 포함
      보고: 첫 경보 사이클, 그때의 강도, 첫 '긴급'(연속 2사이클 경보) 사이클, 첫 사이클 시작부터 경보까지 시간
  - 집계: 시드 평균(시드별 최솟값 병기), 운전 상태(일반/조용/활발)별 + 전체

실행 (GPU 권장):
  python kamp_step2c_synth.py --data_dir <기본> --orig_outlier <outlier csv> --step0_dir <step0> \
      --dirs <step1_w10> <step1> --out_dir /kaggle/working/step2c
"""
import os, sys, glob, json, argparse, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
HERE = os.path.dirname(os.path.abspath(__file__))
HZ = 10.0
START = 20
LEVELS = {"vib_amp": [0.1, 0.25, 0.5, 1.0, 2.0],
          "vib_spike": [1, 2, 4, 8, 16],
          "curr_shift": [0.25, 0.5, 1, 2, 4],
          "vib_phase": [1, 2, 3, 4, 5],
          "vib_atten": [0.25, 0.5, 0.75, 0.9, 1.0],
          "curr_atten": [0.25, 0.5, 0.75, 0.9, 1.0]}
DURS = [5, 20, "rest"]
RAMP_STEP = {"none": 0.0, "vib_amp": 0.1, "vib_atten": 0.06, "curr_shift": 0.2, "vib_spike": 1.0}
N_RAMP, ANCHOR_EVERY, RAMP_MIN_LEN = 15, 10, 20
GROUP = {"train_zone": "general", "pre_quiet": "general", "quiet": "quiet", "active": "active"}


def inject(xb, typ, lvl, s, e, sd):
    """kamp_synth_inject.py와 같은 정의"""
    x = xb.copy()
    if typ is None or typ == "none" or lvl == 0:
        return x
    if typ == "vib_amp":
        x[s:e, 0] *= (1 + lvl); x[s:e, 1] *= (1 + lvl)
    elif typ == "vib_spike":
        idx = np.arange(s, e, 3)
        x[idx, 0] += np.where(np.arange(len(idx)) % 2 == 0, 1, -1) * lvl * sd[0]
    elif typ == "curr_shift":
        x[s:e, 2] += lvl * sd[2]
    elif typ == "vib_atten":
        x[s:e, 0] *= (1 - lvl); x[s:e, 1] *= (1 - lvl)
    elif typ == "curr_atten":
        x[s:e, 2] *= (1 - lvl)
    elif typ == "vib_phase":
        lag = int(lvl)
        x[s:e, 1] = xb[s - lag:e - lag, 1]
    return x


def main():
    ap = argparse.ArgumentParser()
    root = os.path.join(os.path.dirname(HERE), "outputs")
    ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(HERE), "src"))
    ap.add_argument("--data_dir", default=os.path.join(os.path.dirname(HERE), "data"))
    ap.add_argument("--orig_outlier", default=None)
    ap.add_argument("--step0_dir", default=f"{root}/step0")
    ap.add_argument("--dirs", nargs="+", default=[f"{root}/step1_w10", f"{root}/step1"])
    ap.add_argument("--out_dir", default=f"{root}/step2c")
    ap.add_argument("--max_bursts", type=int, default=None, help="폴드별 점 주입 버스트 수 제한 (동작 확인용)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.insert(0, args.scripts_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    import kamp_v7_experiments as k7
    USE, FEAT = list(k7.USE_COL), list(k7.ALL_FEAT)

    def feats(xb):
        fe = k7.feature_engineering(pd.DataFrame(xb, columns=USE), np.zeros(len(xb), dtype=int))
        fe[USE] = fe[USE].abs()
        return fe[FEAT].values.astype(np.float32)

    # ---- 데이터
    ncsv = pd.read_csv(os.path.join(args.data_dir, "press_data_normal.csv"))
    raw = ncsv[USE].values.astype(float)
    ts = pd.to_datetime(ncsv.TimeStamp)
    sd = raw.std(axis=0)                       # 정상 전체 표준편차 (라벨 미사용)
    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    bt["purged"] = bt.purged.astype(str).str.lower().eq("true")
    nbt = bt[(bt.file == "normal") & ~bt.purged].sort_values("start").copy()
    nbt["group"] = nbt.state.map(GROUP)
    orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
    Xn, _, _, _ = k7.load(args.data_dir, orig)
    chk = max(float(np.abs(feats(raw[r.start:r.end + 1]) - Xn[r.start:r.end + 1]).max()) for r in nbt.head(20).itertuples())
    print(f"[점검] 버스트 단위 피처 재계산 vs k7.load 최대 차이 = {chk:.2e} (0에 가까워야 함)")
    if chk > 1e-4:
        raise SystemExit("피처 재계산이 1단계와 다릅니다. 중단.")

    # ---- 창 설정별 정보
    W_CFG = []
    for d in args.dirs:
        cfg = json.load(open(os.path.join(d, "step1_config.json"), encoding="utf-8"))
        S = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(d, "scores", "CNN_AE_*.csv"))])
        thr = S.groupby(["seed", "fold"]).thr_q995.first().to_dict()
        W_CFG.append(dict(dir=d, seq=int(cfg.get("seq", 20)), thr=thr,
                          seeds=sorted(S.seed.unique()), folds=sorted(S.fold.unique())))
    folds = W_CFG[0]["folds"]
    print("윈도우 설정:", [(w["seq"], len(w["seeds"])) for w in W_CFG])

    point_rows, ramp_rows = [], []
    t0 = time.time()
    for k in folds:
        blk = nbt[nbt.block == k]
        # ---- 점 주입 입력 (원신호 → 주입 → 피처), 모든 윈도우 설정이 공유
        pb = blk[blk.length >= START + 5]
        if args.max_bursts:
            pb = pb.head(args.max_bursts)
        conds = [(None, 0.0, "rest")] + [(t, l, d) for t, ls in LEVELS.items() for l in ls for d in DURS]
        P = []          # (cond_idx, burst row, e_inj, X)
        for r in pb.itertuples():
            xb = raw[r.start:r.end + 1]
            L = len(xb)
            for ci, (t, l, d) in enumerate(conds):
                e = L if d == "rest" else START + int(d)
                if L < e:
                    continue
                P.append((ci, r, e, feats(inject(xb, t, l, START, e, sd))))
        # ---- 램프 입력
        seqb = blk[blk.length >= RAMP_MIN_LEN].reset_index(drop=True)
        anchors = list(range(0, len(seqb) - N_RAMP + 1, ANCHOR_EVERY))
        R = []          # (type, anchor, cycle, burst row, level, X)
        for typ, step in RAMP_STEP.items():
            for a in anchors:
                for i in range(N_RAMP):
                    r = seqb.iloc[a + i]
                    lvl = min(step * (i + 1), 1.0) if typ == "vib_atten" else step * (i + 1)
                    xb = raw[r.start:r.end + 1]
                    R.append((typ, a, i + 1, r, lvl, feats(inject(xb, typ, lvl, 0, len(xb), sd))))
        print(f"폴드 {k}: 점 주입 {len(pb)}버스트 x {len(conds)}조건, 램프 시작점 {len(anchors)}개 "
              f"({time.time() - t0:.0f}s)", flush=True)

        for wc in W_CFG:
            SEQ = wc["seq"]

            def windows(X):
                n = len(X) - SEQ + 1
                if n <= 0:
                    return np.zeros((0, SEQ, X.shape[1]), np.float32), np.zeros(0, int)
                return np.stack([X[i:i + SEQ] for i in range(n)]), np.arange(SEQ - 1, len(X))
            pw = [windows(p[3]) for p in P]
            rw = [windows(q[5]) for q in R]
            allW = np.concatenate([w for w, _ in pw] + [w for w, _ in rw])
            cuts = np.cumsum([0] + [len(w) for w, _ in pw] + [len(w) for w, _ in rw])
            for sd_ in wc["seeds"]:
                pre = os.path.join(wc["dir"], "models", f"CNN_AE_s{sd_}_f{k}")
                model = tf.keras.models.load_model(pre + ".keras", compile=False)
                sc = np.load(pre + "_scaler.npz")
                dmin, rng = sc["data_min"], sc["data_max"] - sc["data_min"]
                rng = np.where(rng == 0, 1.0, rng)
                Wt = np.clip((allW - dmin) / rng, -1, 3).astype(np.float32)
                score = np.square(Wt - model.predict(Wt, batch_size=2048, verbose=0)).mean(axis=(1, 2))
                thr = wc["thr"][(sd_, k)]
                for n, (ci, r, e, _) in enumerate(P):
                    s, j = score[cuts[n]:cuts[n + 1]], pw[n][1]
                    over = (j >= START) & (j - SEQ + 1 <= e - 1)
                    so, jo = s[over], j[over]
                    hit = np.where(so > thr)[0]
                    t, l, d = conds[ci]
                    point_rows.append(dict(seq=SEQ, seed=sd_, fold=k, burst_id=r.burst_id, group=r.group,
                                           type=t or "none", level=l, duration=str(d), detected=len(hit) > 0,
                                           delay_s=(jo[hit[0]] - START + 1) / HZ if len(hit) else np.nan,
                                           peak_ratio=float(so.max() / thr) if len(so) else np.nan))
                off = len(P)
                for n, (typ, a, i, r, lvl, _) in enumerate(R):
                    s, j = score[cuts[off + n]:cuts[off + n + 1]], rw[n][1]
                    hit = np.where(s > thr)[0]
                    ramp_rows.append(dict(seq=SEQ, seed=sd_, fold=k, type=typ, anchor=a, cycle=i,
                                          burst_id=r.burst_id, group=r.group, level=lvl, alarm=len(hit) > 0,
                                          t_cycle_start=ts.iloc[r.start], alarm_in_cycle_s=(j[hit[0]] + 1) / HZ if len(hit) else np.nan))
                tf.keras.backend.clear_session()
            print(f"  윈도우 {SEQ}행 완료 ({time.time() - t0:.0f}s)", flush=True)

    PR = pd.DataFrame(point_rows)
    PR["level"] = PR.level.astype(float)
    PR.to_csv(os.path.join(args.out_dir, "synth_point_bursts.csv"), index=False)
    RR = pd.DataFrame(ramp_rows)
    RR.to_csv(os.path.join(args.out_dir, "synth_ramp_cycles.csv"), index=False)

    # ================================================================ 점 주입 요약
    PR2 = pd.concat([PR, PR.assign(group="all")])
    per_seed = PR2.groupby(["seq", "type", "level", "duration", "group", "seed"]).agg(
        n=("detected", "size"), rate=("detected", "mean"), delay=("delay_s", "median"))
    sm = per_seed.groupby(["seq", "type", "level", "duration", "group"]).agg(
        n_bursts=("n", "first"), rate=("rate", "mean"), rate_min_seed=("rate", "min"), delay_s=("delay", "median")).reset_index()
    sm.to_csv(os.path.join(args.out_dir, "synth_point_summary.csv"), index=False)

    base = sm[sm.type == "none"]
    print("\n" + "=" * 30, "[기준선] 주입 없음 - 같은 겹침 구간의 경보 비율 (탐지율은 이 값과 함께 읽을 것)")
    print(base.pivot_table(index="group", columns="seq", values="rate").round(3).to_string())

    s_all = sm[(sm.group == "all") & (sm.type != "none")]
    print("\n" + "=" * 30, "[탐지율] 전체 상태, 시드 평균 (열 = 윈도우 행수 / 지속)")
    print(s_all.pivot_table(index=["type", "level"], columns=["seq", "duration"], values="rate").sort_index().round(2).to_string())

    print("\n" + "=" * 30, "[지연] 탐지된 버스트의 주입 시작부터 첫 경보까지(초) 중앙값, 지속 rest")
    print(s_all[s_all.duration == "rest"].pivot_table(index=["type", "level"], columns="seq", values="delay_s").sort_index().round(2).to_string())

    md = []
    for (q, t, d, g), gg in sm[sm.type != "none"].groupby(["seq", "type", "duration", "group"]):
        ok = gg[gg.rate >= 0.9].sort_values("level")
        md.append(dict(seq=q, type=t, duration=d, group=g,
                       min_level_rate90=ok.level.iloc[0] if len(ok) else "미탐지", max_rate=round(gg.rate.max(), 2)))
    md = pd.DataFrame(md)
    md.to_csv(os.path.join(args.out_dir, "synth_min_detectable.csv"), index=False)
    print("\n" + "=" * 30, "[최소 탐지 강도] 탐지율 90% 이상이 되는 가장 낮은 강도 (지속 rest)")
    print(md[md.duration == "rest"].pivot_table(index=["type", "group"], columns="seq",
                                                values="min_level_rate90", aggfunc="first").to_string())

    print("\n" + "=" * 30, "[운전 상태별] 감쇠·진폭 유형 탐지율 (지속 rest)")
    sub = sm[sm.type.isin(["vib_atten", "vib_amp", "curr_atten"]) & (sm.duration == "rest") & (sm.group != "all")]
    print(sub.pivot_table(index=["type", "level"], columns=["seq", "group"], values="rate").sort_index().round(2).to_string())
    print("상태별 버스트 수:", PR[(PR.type == "none")].groupby(["seq", "group"]).burst_id.nunique().to_dict())

    # ================================================================ 램프 요약
    trials = []
    for (q, sd_, k, t, a), g in RR.groupby(["seq", "seed", "fold", "type", "anchor"]):
        g = g.sort_values("cycle")
        al = g.alarm.to_numpy()
        urg = np.r_[False, al[1:] & al[:-1]]
        t0c = g.t_cycle_start.iloc[0]

        def when(i):
            row = g.iloc[i]
            return (pd.Timestamp(row.t_cycle_start) - pd.Timestamp(t0c)).total_seconds() + row.alarm_in_cycle_s
        fi = int(np.argmax(al)) if al.any() else None
        ui = int(np.argmax(urg)) if urg.any() else None
        trials.append(dict(seq=q, seed=sd_, fold=k, type=t, anchor=a,
                           first_cycle=fi + 1 if fi is not None else np.nan,
                           level_at_first=g.level.iloc[fi] if fi is not None else np.nan,
                           time_to_first_s=when(fi) if fi is not None else np.nan,
                           urgent_cycle=ui + 1 if ui is not None else np.nan,
                           level_at_urgent=g.level.iloc[ui] if ui is not None else np.nan,
                           time_to_urgent_s=when(ui) if ui is not None else np.nan))
    T = pd.DataFrame(trials)
    T.to_csv(os.path.join(args.out_dir, "synth_ramp_trials.csv"), index=False)
    rs = T.groupby(["type", "seq"]).agg(
        trials=("anchor", "size"),
        detected_within15=("first_cycle", lambda x: x.notna().mean()),
        first_cycle_med=("first_cycle", "median"), level_at_first_med=("level_at_first", "median"),
        time_to_first_s_med=("time_to_first_s", "median"),
        urgent_within15=("urgent_cycle", lambda x: x.notna().mean()),
        urgent_cycle_med=("urgent_cycle", "median"), level_at_urgent_med=("level_at_urgent", "median"),
        time_to_urgent_s_med=("time_to_urgent_s", "median")).reset_index()
    rs.to_csv(os.path.join(args.out_dir, "synth_ramp_summary.csv"), index=False)
    print("\n" + "=" * 30, f"[램프] 사이클마다 강도 증가 (단계: {RAMP_STEP}), {N_RAMP}사이클")
    print("  none = 대조군(주입 없음): 15사이클 안에 우연히 경보가 날 확률")
    print(rs.round(2).to_string(index=False))
    print(f"\n저장 완료: {args.out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
