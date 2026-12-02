"""
KAMP 3번 과제 - 0단계 데이터 점검 (모델 없음)
  0-1 버스트 테이블 / 0-2 최소 버스트 길이(정상만) / 0-3 수집일 혼동 점검(수준 통계만)
  0-5 블록 정의 / 0-6 사이클 특징 계산(고정 목록)
실행: python kamp_step0_check.py --data_dir data
원칙: 이상 데이터는 길이·수준 통계만 출력한다. 모든 선택값(L_min, 블록)은 정상 데이터만으로 정한다.
"""
import os, sys, glob, json, argparse, warnings
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CH = ["AI0_Vibration", "AI1_Vibration", "AI2_Current"]
TAGS = ["v0", "v1", "cur"]
# 정상 데이터 행 구간 (신호에서 직접 정의한 운전 상태). 15,000~15,643은 상태 미정의라 별도 표기.
ZONES = [(0, 14999, "train_zone"), (15000, 15643, "pre_quiet"),
         (15644, 18755, "quiet"), (18756, 10**9, "active")]
PREFIX_L = [3, 5, 8, 10, 12, 15, 20]


# ---------------------------------------------------------------- 특징 (0-6, 고정 목록)
def burst_feats(x):
    """x: (n, 3) 부호 있는 원신호. 버스트(또는 그 앞부분) 하나의 특징 dict."""
    n = len(x)
    f = {}
    for j, c in enumerate(TAGS):
        s = x[:, j].astype(float)
        rms = float(np.sqrt(np.mean(s ** 2)))
        ma = float(np.max(np.abs(s)))
        sd = float(s.std())
        f[f"{c}_mean"] = float(s.mean())
        f[f"{c}_std"] = sd
        f[f"{c}_rms"] = rms
        f[f"{c}_p2p"] = float(s.max() - s.min())
        f[f"{c}_maxabs"] = ma
        f[f"{c}_kurt"] = float(kurtosis(s, fisher=True, bias=True)) if (n >= 4 and sd > 0) else np.nan
        f[f"{c}_crest"] = ma / rms if rms > 0 else np.nan
    a, b = x[:, 0].astype(float), x[:, 1].astype(float)
    f["vib_corr"] = float(np.corrcoef(a, b)[0, 1]) if (n >= 3 and a.std() > 0 and b.std() > 0) else np.nan
    cur = x[:, 2].astype(float)
    if n >= 4:
        h = n // 2
        r1, r2 = np.sqrt(np.mean(cur[:h] ** 2)), np.sqrt(np.mean(cur[h:] ** 2))
        f["cur_half_ratio"] = float(r2 / r1) if r1 > 0 else np.nan
        f["cur_slope"] = float(np.polyfit(np.arange(n), cur, 1)[0])
    else:
        f["cur_half_ratio"] = np.nan
        f["cur_slope"] = np.nan
    return f


# ---------------------------------------------------------------- 로딩 보조
def read_csv_any(path):
    if path.endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(path) as z:
            name = [x for x in z.namelist() if x.lower().endswith("outlier_data.csv")][0]
            with z.open(name) as f:
                return pd.read_csv(f, index_col=0)
    return pd.read_csv(path, index_col=0)


def find_time(df):
    """인덱스나 열에서 시각을 찾아 Series(datetime)로 반환. 없으면 None."""
    cands = [("__index__", df.index)] + [(c, df[c]) for c in df.columns if c not in CH + ["Equipment_state"]]
    for name, v in cands:
        if pd.api.types.is_numeric_dtype(v) and name == "__index__":
            continue
        try:
            t = pd.to_datetime(pd.Series(v).astype(str), errors="coerce")
            if t.notna().mean() > 0.99:
                return t.reset_index(drop=True), name
        except Exception:
            pass
    return None, None


def bursts_from_ids(bid):
    """행별 버스트 id → [(id, start, end)] (등장 순서). 연속성 검사 포함."""
    bid = np.asarray(bid)
    change = np.r_[True, bid[1:] != bid[:-1]]
    starts = np.where(change)[0]
    ends = np.r_[starts[1:] - 1, len(bid) - 1]
    ids = bid[starts]
    if len(set(ids.tolist())) != len(ids):
        raise RuntimeError("같은 버스트 id가 떨어진 위치에 다시 나타납니다. bid 정의를 확인하세요.")
    return list(zip(ids.tolist(), starts.tolist(), ends.tolist()))


def zone_of(r):
    for a, b, name in ZONES:
        if a <= r <= b:
            return name
    return "unknown"


def first_L_with(stab, thr):
    for L in PREFIX_L:
        if stab.get(L, -1) >= thr:
            return L
    return None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(HERE), "src"))
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--orig_outlier", default=None)
    ap.add_argument("--out_dir", default="outputs/step0")
    ap.add_argument("--n_blocks", type=int, default=5)
    ap.add_argument("--gap_bursts", type=int, default=4, help="블록 경계마다 버리는 버스트 수 (양쪽에 절반씩)")
    ap.add_argument("--stab_thr", type=float, default=0.8, help="L_min 결정용 Spearman 기준 (사전 고정)")
    ap.add_argument("--min_long", type=int, default=30, help="prefix 안정성 계산에 쓰는 정상 버스트 최소 길이")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.insert(0, args.scripts_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import kamp_v7_experiments as k7

    orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
    Xn, Xa, bid_n, bid_a = k7.load(args.data_dir, orig)
    bid_n, bid_a = np.asarray(bid_n), np.asarray(bid_a)

    # 원신호(부호 있음): k7 출력은 abs 처리됐을 수 있어 원본 CSV를 쓴다
    n_raw = pd.read_csv(os.path.join(args.data_dir, "press_data_normal.csv"), index_col=0)
    a_raw, a_src = None, None
    for p in [os.path.join(args.data_dir, "outlier_data.csv"), orig]:
        if os.path.exists(p):
            d = read_csv_any(p)
            if len(d) == len(bid_a) and all(c in d.columns for c in CH):
                a_raw, a_src = d, p
                break
    assert len(n_raw) == len(bid_n), f"정상 행 수 불일치: csv {len(n_raw)} vs bid {len(bid_n)}"
    assert a_raw is not None, f"이상 원본에서 bid 길이({len(bid_a)})와 같은 파일을 찾지 못했습니다"
    n_raw = n_raw.reset_index(drop=False)
    a_raw = a_raw.reset_index(drop=False)

    # 정렬 확인: k7 출력 채널의 절댓값과 원본 절댓값 비교
    def align_check(X, raw):
        try:
            Xd = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=list(k7.ALL_FEAT))
            return float(np.nanmax(np.abs(np.abs(Xd[CH].to_numpy(float)) - np.abs(raw[CH].to_numpy(float)))))
        except Exception as e:
            return f"확인 불가({type(e).__name__})"
    print("[정렬 확인] k7 채널 vs 원본 |abs 차이| 최대 — 정상:", align_check(Xn, n_raw), "/ 이상:", align_check(Xa, a_raw))

    # ------------------------------------------------ 0-1 버스트 테이블
    rows = []
    for fname, raw, bid in [("normal", n_raw, bid_n), ("anomaly", a_raw, bid_a)]:
        t, tname = find_time(raw)
        B = bursts_from_ids(bid)
        prev_end = None
        for i, (b, s, e) in enumerate(B):
            gap = np.nan
            if t is not None and prev_end is not None:
                gap = (t.iloc[s] - t.iloc[prev_end]).total_seconds()
            zs, ze = (zone_of(s), zone_of(e)) if fname == "normal" else ("anomaly", "anomaly")
            rows.append(dict(file=fname, burst_id=b, order=i, start=s, end=e, length=e - s + 1,
                             gap_before_s=gap, state=zs, crosses_state=(zs != ze)))
            prev_end = e
        print(f"[0-1] {fname}: 버스트 {len(B)}개, 시각 열 = {tname}")
    bt = pd.DataFrame(rows)
    nb, ab = bt[bt.file == "normal"], bt[bt.file == "anomaly"]
    print(f"[0-1] 정상 {len(nb)}버스트 (기대 599), 20행 미만 {int((nb.length < 20).sum())} (기대 147)")
    print(f"[0-1] 이상 {len(ab)}버스트 (기대 21), 20행 미만 {int((ab.length < 20).sum())} (기대 8)")
    print(f"[0-1] 상태 경계를 걸친 정상 버스트: {int(nb.crosses_state.sum())}개")

    # ------------------------------------------------ 0-6 특징 (전체 버스트)
    feats = []
    for _, r in bt.iterrows():
        raw = n_raw if r.file == "normal" else a_raw
        x = raw.loc[r.start:r.end, CH].to_numpy(float)
        feats.append(dict(file=r.file, burst_id=r.burst_id, length=r.length, **burst_feats(x)))
    ft = pd.DataFrame(feats)
    FEAT_COLS = [c for c in ft.columns if c not in ("file", "burst_id", "length")]

    # ------------------------------------------------ 0-2 prefix 안정성 (정상만)
    long_n = nb[nb.length >= args.min_long]
    full = {r.burst_id: burst_feats(n_raw.loc[r.start:r.end, CH].to_numpy(float)) for _, r in long_n.iterrows()}
    stab_rows = []
    for L in PREFIX_L:
        pre = {r.burst_id: burst_feats(n_raw.loc[r.start:r.start + L - 1, CH].to_numpy(float))
               for _, r in long_n.iterrows()}
        for zone, g in long_n.groupby("state"):
            if len(g) < 15:
                continue
            for fc in FEAT_COLS:
                a = np.array([pre[b][fc] for b in g.burst_id])
                c = np.array([full[b][fc] for b in g.burst_id])
                ok = np.isfinite(a) & np.isfinite(c)
                rho = spearmanr(a[ok], c[ok]).correlation if ok.sum() >= 10 else np.nan
                stab_rows.append(dict(L=L, zone=zone, feature=fc, n=int(ok.sum()), spearman=rho))
    st = pd.DataFrame(stab_rows)
    piv = st.groupby(["feature", "L"]).spearman.median().unstack("L")   # 상태별 상관의 중앙값
    overall = piv.median(axis=0)                                        # 특징 전체 중앙값
    L_min = first_L_with(overall.to_dict(), args.stab_thr)
    print("\n[0-2] prefix-전체 Spearman (상태 내, 특징 중앙값):")
    print(overall.round(3).to_string())
    print(f"[0-2] 사전 규칙(중앙값 >= {args.stab_thr})에 따른 L_min = {L_min}")
    weak = piv[piv[L_min] < args.stab_thr].index.tolist() if L_min else []
    if weak:
        print(f"[0-2] L_min에서 기준 미달 특징: {weak}")
    print("[0-2] 정상 판정 가능 버스트 수 (길이 >= L):",
          {L: int((nb.length >= L).sum()) for L in PREFIX_L})
    if L_min:
        print(f"[0-2] L_min={L_min} 기준 판정 가능: 정상 {int((nb.length >= L_min).sum())}/{len(nb)}, "
              f"이상 {int((ab.length >= L_min).sum())}/{len(ab)}")

    # ------------------------------------------------ 0-5 블록 (정상만, 시간순 연속)
    order = nb.sort_values("start").index.to_numpy()
    splits = np.array_split(order, args.n_blocks)
    bt["block"], bt["purged"] = -1, False
    for k, idx in enumerate(splits):
        bt.loc[idx, "block"] = k
    h1, h2 = args.gap_bursts - args.gap_bursts // 2, args.gap_bursts // 2
    for k in range(args.n_blocks - 1):
        if h1:
            bt.loc[splits[k][-h1:], "purged"] = True
        if h2:
            bt.loc[splits[k + 1][:h2], "purged"] = True
    Lj = L_min or 20
    if L_min is None:
        print(f"[0-2] 경고: 기준({args.stab_thr})을 넘는 L이 없어 판정 기준을 임시로 20행으로 둡니다. "
              "prefix_stability_pivot.csv에서 특징별로 확인하세요.")
    bt["judgeable"] = bt.length >= Lj
    nbb = bt[(bt.file == "normal")]
    comp = (nbb[~nbb.purged].groupby(["block", "state"]).size().unstack(fill_value=0))
    comp["total"] = comp.sum(axis=1)
    comp["judgeable"] = nbb[~nbb.purged & nbb.judgeable].groupby("block").size()
    comp["row_range"] = nbb.groupby("block").apply(lambda g: f"{g.start.min()}~{g.end.max()}")
    print(f"\n[0-5] 블록 구성 (경계 버림 {int(nbb.purged.sum())}개 제외):")
    print(comp.to_string())

    # ------------------------------------------------ 0-3 수준 통계 (혼동 점검, 이상은 수준만)
    ft2 = ft.merge(bt[["file", "burst_id", "state"]], on=["file", "burst_id"])
    lev_cols = [f"{c}_{s}" for c in TAGS for s in ("mean", "rms")]
    lev = ft2.groupby("state").agg(
        n=("length", "size"), len_med=("length", "median"),
        len_q1=("length", lambda x: x.quantile(.25)), len_q3=("length", lambda x: x.quantile(.75)),
        pct_lt20=("length", lambda x: round(100 * (x < 20).mean(), 1)),
        **{c: (c, "median") for c in lev_cols})
    print("\n[0-3] 상태별 수준 (버스트 특징의 중앙값):")
    print(lev.round(3).to_string())

    # 그림: 버스트 순서별 채널 RMS (정상은 상태별 색, 이상은 오른쪽에 이어 붙임)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    xs_n = np.arange(len(nb))
    xs_a = len(nb) + 20 + np.arange(len(ab))
    colors = dict(train_zone="tab:blue", pre_quiet="tab:gray", quiet="tab:green", active="tab:orange")
    fn = ft2[ft2.file == "normal"].reset_index(drop=True)
    fa = ft2[ft2.file == "anomaly"].reset_index(drop=True)
    for ax, c in zip(axes, TAGS):
        for stt, col in colors.items():
            m = fn.state == stt
            ax.scatter(xs_n[m], fn.loc[m, f"{c}_rms"], s=4, c=col, label=stt)
        ax.scatter(xs_a, fa[f"{c}_rms"], s=8, c="tab:red", label="anomaly")
        ax.set_ylabel(f"{c} RMS")
    axes[0].legend(markerscale=3, ncol=5, fontsize=8)
    axes[-1].set_xlabel("burst order (normal | anomaly)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig_step0_level.png"), dpi=130)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bins = np.arange(0, 52, 2)
    ax.hist(nb.length, bins=bins, alpha=.6, density=True, label="normal")
    ax.hist(ab.length, bins=bins, alpha=.6, density=True, label="anomaly")
    ax.axvline(20, ls="--", c="k", lw=1)
    if L_min:
        ax.axvline(L_min, ls=":", c="r", lw=1)
    ax.set_xlabel("burst length (rows)"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig_step0_length.png"), dpi=130)

    # ------------------------------------------------ 저장
    bt.to_csv(os.path.join(args.out_dir, "burst_table.csv"), index=False)
    ft.to_csv(os.path.join(args.out_dir, "burst_features.csv"), index=False)
    st.to_csv(os.path.join(args.out_dir, "prefix_stability.csv"), index=False)
    piv.to_csv(os.path.join(args.out_dir, "prefix_stability_pivot.csv"))
    comp.to_csv(os.path.join(args.out_dir, "block_composition.csv"))
    lev.to_csv(os.path.join(args.out_dir, "level_summary.csv"))
    summary = dict(n_normal=len(nb), n_anomaly=len(ab), L_min=L_min, stab_thr=args.stab_thr,
                   n_blocks=args.n_blocks, gap_bursts=args.gap_bursts,
                   purged=int(nbb.purged.sum()), anomaly_source=os.path.basename(a_src),
                   features=FEAT_COLS)
    json.dump(summary, open(os.path.join(args.out_dir, "step0_summary.json"), "w"), ensure_ascii=False, indent=2)
    print(f"\n저장 완료: {args.out_dir}")


if __name__ == "__main__":
    main()
