"""
KAMP 3번 과제 - 분석 스크립트 공통 모듈
최종 모델(final/)과 전처리 파이프라인(kamp_v7_experiments.py)을 불러와 분석 스크립트들이 같은 환경을 쓰도록 한다.
"""
import os, sys, json, glob, zipfile
from types import SimpleNamespace
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)          # 제출 패키지 루트 (src/의 상위 폴더)


def add_common_args(ap):
    ap.add_argument("--scripts_dir", default=HERE, help="kamp_v7_experiments.py가 있는 폴더 (기본: 이 파일과 같은 폴더)")
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--orig_outlier", default=None, help="미지정 시 data_dir 안의 zip 자동 탐색")
    ap.add_argument("--final_dir", default=os.path.join(ROOT, "outputs", "final"))
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="미지정 시 final_config.json의 전체 시드")


def read_orig_outlier(path):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = [x for x in z.namelist() if x.lower().endswith("outlier_data.csv")][0]
            with z.open(name) as f:
                return pd.read_csv(f, index_col=0)
    return pd.read_csv(path, index_col=0)


def load_context(args):
    """데이터, 분할, 스케일러, 저장된 모델, 최종 규칙을 한 번에 불러온다."""
    sys.path.insert(0, args.scripts_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler
    import kamp_v7_experiments as k7

    orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
    cfg = json.load(open(os.path.join(args.final_dir, "final_config.json"), encoding="utf-8"))
    Xn, Xa, bid_n, bid_a = k7.load(args.data_dir, orig)
    n_raw = pd.read_csv(os.path.join(args.data_dir, "press_data_normal.csv"), index_col=0)
    ao_raw = read_orig_outlier(orig)
    S = k7.build_splits(Xn, Xa, bid_n, bid_a)
    NF = k7.NF
    assert list(k7.ALL_FEAT) == list(cfg["features"]), "final_config의 피처와 현재 코드의 피처가 다릅니다"

    mm = MinMaxScaler().fit(S["W_tr"].reshape(-1, NF))
    sc = np.load(os.path.join(args.final_dir, "scaler.npz"))
    scaler_diff = float(np.abs(mm.data_max_ - sc["data_max"]).max() + np.abs(mm.data_min_ - sc["data_min"]).max())
    clip = tuple(cfg["clip"])

    def prep(W):
        return np.clip(mm.transform(W.reshape(-1, NF)).reshape(W.shape), *clip).astype(np.float32)

    seeds = args.seeds or sorted(int(s) for s in cfg["seeds"])
    models = {s: tf.keras.models.load_model(os.path.join(args.final_dir, cfg["seeds"][str(s)]["model_file"]))
              for s in seeds}
    thr = {s: float(cfg["seeds"][str(s)]["thr"]) for s in seeds}

    def ch_err(model, W):
        """윈도우별·채널별 평균 재구성오차 (N, NF). 윈도우 점수는 이것의 채널 평균."""
        pred = model.predict(W, batch_size=512, verbose=0)
        return np.square(W - pred).mean(axis=1)

    return SimpleNamespace(tf=tf, k7=k7, cfg=cfg, Xn=Xn, Xa=Xa, bid_n=bid_n, bid_a=bid_a,
                           n_raw=n_raw, ao_raw=ao_raw, S=S, mm=mm, prep=prep, models=models,
                           thr=thr, seeds=seeds, ch_err=ch_err, scaler_diff=scaler_diff,
                           K=int(cfg["K_final"]), primary=int(cfg["primary_seed"]))


def burst_eval(pred, y_t, b_t, row_t, hz):
    """윈도우 경보(pred)를 버스트 단위로 집계. (오경보 정상 버스트 수, 전체 정상 버스트 수, 탐지 이상 버스트 수,
    전체 이상 버스트 수, 평균 지연(초))"""
    bdf = pd.DataFrame({"b": b_t, "y": y_t, "p": pred, "row": row_t})
    g = bdf.groupby("b").agg(y=("y", "first"), p=("p", "max"))
    nb, ab = g[g.y == 0], g[g.y == 1]
    delays = []
    for _, grp in bdf[bdf.y == 1].groupby("b"):
        hit = grp[grp.p == 1]
        if len(hit):
            delays.append((hit.row.min() - grp.row.min()) / hz)
    return (int(nb.p.sum()), len(nb), int(ab.p.sum()), len(ab),
            float(np.mean(delays)) if delays else np.nan)
