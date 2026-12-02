"""
KAMP 소성가공 예지보전 - v7 종합 실험 (AI 모델 5종 x 정상데이터 증강 x 다중 시드)

[v6까지 확정된 틀 - 그대로 유지]
  - 버스트(수집 조각) 경계를 넘지 않는 20행 윈도우
  - 버스트별로 계산한 물리 피처: Vib_Corr(상·하부 진동 상관), Curr_P2P(전류 peak-to-peak)
  - 모든 모델은 정상 데이터만으로 학습. 이상 라벨은 임곗값 선정(검증셋)에만 사용
  - 평가: 윈도우 단위 + 버스트 단위(정상 버스트 오경보 / 이상 버스트 탐지) + 지속성 규칙 K 스윕

[v7에서 추가]
  AI 모델 5종 (모두 재구성 기반, 정상만 학습)
    1. CNN_AE   : 1D-CNN 오토인코더 (v6 최고 성능)
    2. LSTM_AE  : 가이드북 계열 LSTM 오토인코더
    3. TCN_AE   : dilated convolution 기반 시간 합성곱 오토인코더 (병목 5x8)
    4. LSTM_VAE : 확률적 LSTM 오토인코더 (평가 시 z=mu 사용)
    5. USAD     : 두 디코더의 적대적 학습 오토인코더 (Audibert et al., KDD 2020)
    +  ENSEMBLE : 위 5개 점수를 검증 정상 분포 기준 robust-z로 맞춘 뒤 평균

  얕은 기준 모델 (증강 무관, 시드별 1회, 몇 초)
    Stat3Sigma, PCA_SPE, IsolationForest,
    kNN_Dist (정상 윈도우와의 최근접 거리 = matrix profile AB-join과 같은 발상)

  정상 데이터 증강 (딥러닝 학습 입력에만 적용, 목표값은 원본 = denoising 방식)
    none            : 증강 없음
    jitter05        : 피처별 표준편차의 5% 가우시안 노이즈
    jitter10        : 피처별 표준편차의 10% 가우시안 노이즈
    jitter05_scale  : jitter05 + 윈도우·피처별 진폭 스케일 N(1, 0.05)
    * 이상 데이터는 증강하지 않음 (이상 이벤트 1건을 부풀리면 같은 사건을 학습·평가에 쓰는 셈)
    * 시간축 워핑은 Vib_Corr(타이밍 민감)를 깨뜨려서 제외

  평가 확장
    - 점수 방식 2종: last(마지막 시점 오차, 가이드북 방식) / mean(윈도우 전체 평균 오차)
    - 임곗값 2종: PR_eq(검증셋 정밀도=재현율 교점, 가이드북 방식)
                 Q995(검증 정상 점수의 99.5 분위수 - 이상 라벨을 전혀 쓰지 않음)
    - 임곗값 무관 지표: AUC-PR, ROC-AUC
    - 조기탐지 지연: 이상 버스트에서 판정 가능 시점부터 첫 경보까지 걸린 시간(초)
    - 지속성 K = 1,2,3,4,5,6,8

[이어돌리기]
  모델별 점수를 scores/ 폴더에 저장하므로, 중간에 끊겨도 같은 명령을 다시 실행하면
  끝난 조합은 건너뛰고 이어서 돈다. 결과는 매 모델마다 v7_results.csv에 누적된다.

사용법 (Colab, GPU 런타임)
  python src/kamp_v7_experiments.py --data_dir data \
      --orig_outlier "data/Dataset_소성가공 예지보전 AI 데이터셋-원본.zip" \
      --out_dir outputs/baselines \
      --seeds 0 1 2 --augs none jitter05 jitter10 jitter05_scale

  빠른 동작 확인:  --seeds 0 --augs none --epochs 2 --usad_epochs 2 --out_dir outputs/v7_test
"""
import os, argparse, time, zipfile, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn import metrics
tf.get_logger().setLevel("ERROR")

USE_COL = ["AI0_Vibration", "AI1_Vibration", "AI2_Current"]
NEW_FEAT = ["Vib_Corr", "Curr_P2P"]
ALL_FEAT = USE_COL + NEW_FEAT
NF = len(ALL_FEAT)
SEQ, GAP, HZ = 20, 0.15, 10.0
QUIET = (15644, 18755)
TRAIN_END = 15000
VAL_N, TEST_N = (15019, 15898), (15899, 19898)
VAL_A, TEST_A = (19, 318), (319, 498)
KS = (1, 2, 3, 4, 5, 6, 8)
DL_MODELS = ["CNN_AE", "LSTM_AE", "TCN_AE", "LSTM_VAE", "USAD"]
SHALLOW_MODELS = ["Stat3Sigma", "PCA_SPE", "IsolationForest", "kNN_Dist"]
AUG_CONFIGS = {
    "none":           dict(jitter=0.00, scale=0.00),
    "jitter05":       dict(jitter=0.05, scale=0.00),
    "jitter10":       dict(jitter=0.10, scale=0.00),
    "jitter05_scale": dict(jitter=0.05, scale=0.05),
}


# =====================================================================
# 1. 데이터 로드 & 버스트 인식 피처 (v5/v6과 동일)
# =====================================================================

def burst_ids(ts):
    d = pd.to_datetime(ts).diff().dt.total_seconds().fillna(0).values
    return np.cumsum(d > GAP)


def _per_burst(values, bid, fn):
    """버스트별로 fn(Series)->Series 를 적용해 원래 순서의 배열로 돌려준다."""
    out = np.zeros(len(bid), dtype=float)
    for b in np.unique(bid):
        idx = np.where(bid == b)[0]
        out[idx] = fn(*[pd.Series(v[idx]) for v in values]).fillna(0.0).values
    return out


def feature_engineering(df, bid, window=10):
    out = df.copy()
    a, b, c = df.AI0_Vibration.values, df.AI1_Vibration.values, df.AI2_Current.values
    out["Vib_Corr"] = _per_burst([a, b], bid, lambda x, y: x.rolling(window, min_periods=1).corr(y))
    out["Curr_P2P"] = _per_burst([c], bid, lambda x: x.rolling(window, min_periods=1).max()
                                 - x.rolling(window, min_periods=1).min())
    return out


def load(data_dir, orig_outlier_path):
    n = pd.read_csv(os.path.join(data_dir, "press_data_normal.csv"), index_col=0)
    a = pd.read_csv(os.path.join(data_dir, "outlier_data.csv"), index_col=0)
    if orig_outlier_path.endswith(".zip"):
        with zipfile.ZipFile(orig_outlier_path) as z:
            name = [x for x in z.namelist() if x.lower().endswith("outlier_data.csv")][0]
            with z.open(name) as f:
                ao = pd.read_csv(f, index_col=0)
    else:
        ao = pd.read_csv(orig_outlier_path, index_col=0)
    assert len(a) == len(ao) and np.allclose(a[USE_COL].values, ao[USE_COL].values), \
        "원본과 대회용 이상 데이터의 센서값이 다릅니다"
    bid_n, bid_a = burst_ids(n.TimeStamp), burst_ids(ao.TimeStamp)
    n_fe, a_fe = feature_engineering(n, bid_n), feature_engineering(a, bid_a)
    n_fe[USE_COL] = n_fe[USE_COL].abs()
    a_fe[USE_COL] = a_fe[USE_COL].abs()
    return n_fe[ALL_FEAT].values, a_fe[ALL_FEAT].values, bid_n, bid_a


def windows(X, bid, start, stop):
    Xs, rows = [], []
    for i in range(start, stop - SEQ + 1):
        j = i + SEQ - 1
        if bid[i] != bid[j]:
            continue
        Xs.append(X[i:i + SEQ]); rows.append(j)
    return np.array(Xs, dtype=np.float32), np.array(rows)


def build_splits(Xn, Xa, bid_n, bid_a):
    W_tr, _ = windows(Xn, bid_n, 0, TRAIN_END)
    Wn, Rn = windows(Xn, bid_n, TRAIN_END, len(Xn))
    Wa, Ra = windows(Xa, bid_a, 0, len(Xa))

    def pick(W, R, lo, hi):
        m = (R >= lo) & (R <= hi)
        return W[m], R[m]
    Wvn, _ = pick(Wn, Rn, *VAL_N)
    Wva, _ = pick(Wa, Ra, *VAL_A)
    Wtn, Rtn = pick(Wn, Rn, *TEST_N)
    Wta, Rta = pick(Wa, Ra, *TEST_A)
    y_t = np.r_[np.zeros(len(Wtn)), np.ones(len(Wta))].astype(int)
    row_t = np.r_[Rtn, Rta]
    b_t = np.r_[bid_n[Rtn], bid_a[Rta] + 100000]
    return dict(W_tr=W_tr, Wvn=Wvn, Wva=Wva, Wtn=Wtn, Wta=Wta,
                y_t=y_t, row_t=row_t, b_t=b_t)


# =====================================================================
# 2. 평가 (임곗값 2종 x 지속성 K 스윕, 버스트 단위, 조기탐지 지연)
# =====================================================================

def thr_pr_eq(s_vn, s_va):
    y = np.r_[np.zeros(len(s_vn)), np.ones(len(s_va))]
    p, r, th = metrics.precision_recall_curve(y, np.r_[s_vn, s_va])
    eq = [i for i, (x, z) in enumerate(zip(p, r)) if x == z]
    idx = eq[0] if eq else int(np.argmin(np.abs(p - r)))
    return float(th[min(idx, len(th) - 1)])


def thr_q995(s_vn, s_va):
    return float(np.quantile(s_vn, 0.995))


THR_MODES = {"PR_eq": thr_pr_eq, "Q995": thr_q995}


def persistence(raw, b_t, row_t, K):
    """같은 버스트 안에서 연속 K개 윈도우가 모두 임곗값을 넘을 때만 경보."""
    raw = raw.astype(int)
    if K == 1:
        return raw
    out = np.zeros(len(raw), dtype=int)
    order = np.lexsort((row_t, b_t))
    rb, rr = b_t[order], raw[order]
    run = 0
    for i in range(len(order)):
        if i > 0 and rb[i] != rb[i - 1]:
            run = 0
        run = run + 1 if rr[i] else 0
        out[order[i]] = 1 if run >= K else 0
    return out


def evaluate_scores(score_t, s_vn, s_va, S):
    y_t, b_t, row_t = S["y_t"], S["b_t"], S["row_t"]
    base = dict(auc_pr=round(metrics.average_precision_score(y_t, score_t), 4),
                roc_auc=round(metrics.roc_auc_score(y_t, score_t), 4))
    qmask = (y_t == 0) & (row_t >= QUIET[0]) & (row_t <= QUIET[1])
    out = []
    for tname, tfn in THR_MODES.items():
        thr = tfn(s_vn, s_va)
        raw = score_t > thr
        for K in KS:
            pred = persistence(raw, b_t, row_t, K)
            tp = int(((y_t == 1) & (pred == 1)).sum()); fp = int(((y_t == 0) & (pred == 1)).sum())
            fn = int(((y_t == 1) & (pred == 0)).sum()); tn = int(((y_t == 0) & (pred == 0)).sum())
            bdf = pd.DataFrame({"b": b_t, "y": y_t, "p": pred, "row": row_t})
            g = bdf.groupby("b").agg(y=("y", "first"), p=("p", "max"))
            nb, ab = g[g.y == 0], g[g.y == 1]
            delays = []
            for _, grp in bdf[bdf.y == 1].groupby("b"):
                hit = grp[grp.p == 1]
                if len(hit):
                    delays.append((hit.row.min() - grp.row.min()) / HZ)
            out.append(dict(**base, thr_mode=tname, thr=thr, K=K,
                            TN=tn, FP=fp, FN=fn, TP=tp,
                            precision=round(tp / (tp + fp), 4) if tp + fp else 0.0,
                            recall=round(tp / (tp + fn), 4) if tp + fn else 0.0,
                            f1=round(2 * tp / (2 * tp + fp + fn), 4) if 2 * tp + fp + fn else 0.0,
                            FP_quiet=int(pred[qmask].sum()),
                            normal_bursts=len(nb), normal_bursts_alarmed=int(nb.p.sum()),
                            anom_bursts=len(ab), anom_bursts_detected=int(ab.p.sum()),
                            delay_mean_s=round(float(np.mean(delays)), 2) if delays else np.nan,
                            delay_max_s=round(float(np.max(delays)), 2) if delays else np.nan))
    return out


# =====================================================================
# 3. 얕은 기준 모델
# =====================================================================

def shallow_scores(name, S, seed):
    W_tr = S["W_tr"]
    if name == "Stat3Sigma":
        mu = W_tr.reshape(-1, NF).mean(0); sd = W_tr.reshape(-1, NF).std(0) + 1e-8
        f = lambda W: np.abs((W - mu) / sd).max(axis=(1, 2))
    else:
        ss = StandardScaler().fit(W_tr.reshape(-1, NF))
        tr = lambda W: ss.transform(W.reshape(-1, NF)).reshape(len(W), -1)
        Xtr = tr(W_tr)
        if name == "PCA_SPE":
            pca = PCA(n_components=0.9, random_state=seed).fit(Xtr)
            f = lambda W: np.mean((tr(W) - pca.inverse_transform(pca.transform(tr(W)))) ** 2, axis=1)
        elif name == "IsolationForest":
            iso = IsolationForest(n_estimators=300, random_state=seed).fit(Xtr)
            f = lambda W: -iso.score_samples(tr(W))
        elif name == "kNN_Dist":
            nn = NearestNeighbors(n_neighbors=5).fit(Xtr)
            f = lambda W: nn.kneighbors(tr(W))[0].mean(axis=1)
        else:
            raise ValueError(name)
    return {"mean": {k: f(S[k]) for k in ["Wvn", "Wva", "Wtn", "Wta"]}}


# =====================================================================
# 4. 딥러닝 모델 5종
# =====================================================================

def build_cnn_ae():
    return keras.Sequential([
        layers.Input((SEQ, NF)),
        layers.Conv1D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling1D(2, padding="same"),
        layers.Conv1D(16, 3, activation="relu", padding="same"),
        layers.UpSampling1D(2),
        layers.Conv1D(32, 3, activation="relu", padding="same"),
        layers.Conv1D(NF, 3, activation="linear", padding="same")])


def build_lstm_ae():
    return keras.Sequential([
        layers.Input((SEQ, NF)),
        layers.LSTM(64, return_sequences=True), layers.LSTM(32),
        layers.RepeatVector(SEQ),
        layers.LSTM(32, return_sequences=True), layers.LSTM(64, return_sequences=True),
        layers.TimeDistributed(layers.Dense(NF))])


def build_tcn_ae():
    inp = layers.Input((SEQ, NF))
    x = inp
    for d in (1, 2, 4):
        x = layers.Conv1D(32, 3, padding="same", dilation_rate=d, activation="relu")(x)
    x = layers.AveragePooling1D(2)(x)                 # 20 -> 10
    x = layers.Conv1D(16, 3, padding="same", activation="relu")(x)
    x = layers.AveragePooling1D(2)(x)                 # 10 -> 5
    z = layers.Conv1D(8, 1, activation="relu")(x)     # 병목 5 x 8 = 40 (< 입력 100)
    x = layers.UpSampling1D(2)(z)
    x = layers.Conv1D(16, 3, padding="same", activation="relu")(x)
    x = layers.UpSampling1D(2)(x)
    for d in (4, 2, 1):
        x = layers.Conv1D(32, 3, padding="same", dilation_rate=d, activation="relu")(x)
    out = layers.Conv1D(NF, 1)(x)
    return keras.Model(inp, out)


class LSTMVAE(keras.Model):
    def __init__(self, latent=8, beta=1e-3):
        super().__init__()
        self.beta = beta
        self.e1 = layers.LSTM(64, return_sequences=True)
        self.e2 = layers.LSTM(32)
        self.mu = layers.Dense(latent)
        self.lv = layers.Dense(latent)
        self.rep = layers.RepeatVector(SEQ)
        self.d1 = layers.LSTM(32, return_sequences=True)
        self.d2 = layers.LSTM(64, return_sequences=True)
        self.dec_out = layers.TimeDistributed(layers.Dense(NF))

    def encode(self, x, training=False):
        h = self.e2(self.e1(x, training=training), training=training)
        return self.mu(h), self.lv(h)

    def decode(self, z, training=False):
        return self.dec_out(self.d2(self.d1(self.rep(z), training=training), training=training))

    def call(self, x, training=False):
        mu, _ = self.encode(x, training)
        return self.decode(mu, training)

    def train_step(self, data):
        x, y = data
        with tf.GradientTape() as tape:
            mu, lv = self.encode(x, True)
            z = mu + tf.exp(0.5 * lv) * tf.random.normal(tf.shape(mu))
            rec = self.decode(z, True)
            rl = tf.reduce_mean(tf.square(y - rec))
            kl = -0.5 * tf.reduce_mean(1 + lv - tf.square(mu) - tf.exp(lv))
            loss = rl + self.beta * kl
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return {"loss": loss, "rec": rl, "kl": kl}

    def test_step(self, data):
        x, y = data
        rec = self(x, training=False)
        return {"loss": tf.reduce_mean(tf.square(y - rec))}


def make_augment(cfg, feat_std):
    jit, sc = cfg["jitter"], cfg["scale"]
    fstd = tf.constant(feat_std.reshape(1, 1, NF), dtype=tf.float32)

    def aug(x):
        if jit > 0:
            x = x + tf.random.normal(tf.shape(x)) * (jit * fstd)
        if sc > 0:
            x = x * (1.0 + sc * tf.random.normal((tf.shape(x)[0], 1, NF)))
        return x
    return aug


def make_dataset(W, aug, batch, seed):
    ds = tf.data.Dataset.from_tensor_slices(W)
    ds = ds.shuffle(len(W), seed=seed, reshuffle_each_iteration=True).batch(batch)
    return ds.map(lambda x: (aug(x), x), num_parallel_calls=tf.data.AUTOTUNE).prefetch(2)


def recon_scores(recon, W):
    err = np.square(W - recon)                        # (N, SEQ, NF)
    return err[:, -1, :].mean(axis=1), err.mean(axis=(1, 2))


def train_keras_ae(kind, Wtr, Wvn, aug, args, seed):
    if kind == "CNN_AE":
        m = build_cnn_ae()
    elif kind == "LSTM_AE":
        m = build_lstm_ae()
    elif kind == "TCN_AE":
        m = build_tcn_ae()
    elif kind == "LSTM_VAE":
        m = LSTMVAE()
        m(Wtr[:2])                                    # build
    else:
        raise ValueError(kind)
    if kind == "LSTM_VAE":
        m.compile(optimizer=optimizers.Adam(1e-3))
    else:
        m.compile(optimizer=optimizers.Adam(1e-3), loss="mse")
    cb = [ReduceLROnPlateau(monitor="val_loss", factor=0.7, patience=50, verbose=0),
          EarlyStopping(monitor="val_loss", min_delta=1e-6, patience=args.patience,
                        mode="min", restore_best_weights=True)]
    h = m.fit(make_dataset(Wtr, aug, args.batch, seed), epochs=args.epochs,
              validation_data=(Wvn, Wvn), callbacks=cb, verbose=0)
    pred = lambda W: m.predict(W, batch_size=512, verbose=0)
    return pred, len(h.history["loss"]), float(min(h.history["val_loss"]))


class USAD:
    """Audibert et al. (KDD 2020). 윈도우를 펼친 벡터에 대해 E, D1, D2를 적대적으로 학습."""

    def __init__(self, in_dim, latent=16):
        h1, h2 = max(in_dim // 2, latent), max(in_dim // 4, latent)
        self.E = keras.Sequential([layers.Input((in_dim,)), layers.Dense(h1, activation="relu"),
                                   layers.Dense(h2, activation="relu"),
                                   layers.Dense(latent, activation="relu")])

        def dec():
            return keras.Sequential([layers.Input((latent,)), layers.Dense(h2, activation="relu"),
                                     layers.Dense(h1, activation="relu"),
                                     layers.Dense(in_dim, activation="sigmoid")])
        self.D1, self.D2 = dec(), dec()
        self.v1 = self.E.trainable_variables + self.D1.trainable_variables
        self.v2 = self.E.trainable_variables + self.D2.trainable_variables
        self.o1, self.o2 = optimizers.Adam(1e-3), optimizers.Adam(1e-3)
        self.o1.build(self.v1); self.o2.build(self.v2)
        self._step = tf.function(self._step_impl)

    def _step_impl(self, xin, x, n):
        with tf.GradientTape(persistent=True) as tape:
            z = self.E(xin, training=True)
            w1, w2 = self.D1(z, training=True), self.D2(z, training=True)
            w3 = self.D2(self.E(w1, training=True), training=True)
            e1 = tf.reduce_mean(tf.square(x - w1))
            e2 = tf.reduce_mean(tf.square(x - w2))
            e3 = tf.reduce_mean(tf.square(x - w3))
            l1 = e1 / n + (1 - 1 / n) * e3
            l2 = e2 / n - (1 - 1 / n) * e3
        self.o1.apply_gradients(zip(tape.gradient(l1, self.v1), self.v1))
        self.o2.apply_gradients(zip(tape.gradient(l2, self.v2), self.v2))
        del tape
        return l1, l2

    def step(self, xin, x, n):
        return self._step(xin, x, n)

    def parts(self, X):
        w1 = self.D1(self.E(X, training=False), training=False)
        w3 = self.D2(self.E(w1, training=False), training=False)
        return w1.numpy(), w3.numpy()

    def weights(self):
        return [self.E.get_weights(), self.D1.get_weights(), self.D2.get_weights()]

    def set(self, w):
        self.E.set_weights(w[0]); self.D1.set_weights(w[1]); self.D2.set_weights(w[2])


def train_usad(Wtr, Wvn, aug, args, seed):
    D = SEQ * NF
    m = USAD(D)
    flat = lambda W: W.reshape(len(W), D)
    ds = make_dataset(Wtr, aug, args.batch, seed)
    Xvn = flat(Wvn)
    best, best_w, wait, ep = np.inf, m.weights(), 0, 0
    for ep in range(1, args.usad_epochs + 1):
        n = tf.constant(float(ep))
        for xin, x in ds:
            m.step(tf.reshape(xin, (-1, D)), tf.reshape(x, (-1, D)), n)
        w1, w3 = m.parts(Xvn)
        val = 0.5 * np.mean((Xvn - w1) ** 2) + 0.5 * np.mean((Xvn - w3) ** 2)
        if val < best - 1e-7:
            best, best_w, wait = val, m.weights(), 0
        else:
            wait += 1
            if wait >= args.usad_patience:
                break
    m.set(best_w)

    def score(W):
        X = flat(W)
        w1, w3 = m.parts(X)
        e = (0.5 * np.square(X - w1) + 0.5 * np.square(X - w3)).reshape(len(W), SEQ, NF)
        return e[:, -1, :].mean(axis=1), e.mean(axis=(1, 2))
    return score, ep, float(best)


def dl_scores(kind, S, mm, aug_cfg, feat_std, args, seed):
    tf.keras.utils.set_random_seed(seed)
    tr = lambda W: np.clip(mm.transform(W.reshape(-1, NF)).reshape(W.shape), -1, 3).astype(np.float32)
    Wtr, Wvn, Wva, Wtn, Wta = (tr(S[k]) for k in ["W_tr", "Wvn", "Wva", "Wtn", "Wta"])
    aug = make_augment(aug_cfg, feat_std)
    if kind == "USAD":
        score_fn, ep, best = train_usad(Wtr, Wvn, aug, args, seed)
    else:
        pred, ep, best = train_keras_ae(kind, Wtr, Wvn, aug, args, seed)
        score_fn = lambda W: recon_scores(pred(W), W)
    res = {"last": {}, "mean": {}}
    for k, W in zip(["Wvn", "Wva", "Wtn", "Wta"], [Wvn, Wva, Wtn, Wta]):
        l, m = score_fn(W)
        res["last"][k], res["mean"][k] = l, m
    return res, ep, best


# =====================================================================
# 5. 앙상블 (5개 AI 모델 점수를 검증 정상 분포 기준 robust-z로 정규화 후 평균)
# =====================================================================

def robust_z(s, ref):
    med = np.median(ref)
    iqr = np.subtract(*np.percentile(ref, [75, 25])) + 1e-12
    return (s - med) / iqr


def ensemble_scores(members):
    out = {}
    for mode in members[0]:
        agg = {k: [] for k in ["Wvn", "Wva", "Wtn", "Wta"]}
        for sc in members:
            ref = sc[mode]["Wvn"]
            for k in agg:
                agg[k].append(robust_z(sc[mode][k], ref))
        out[mode] = {k: np.mean(v, axis=0) for k, v in agg.items()}
    return out


# =====================================================================
# 6. 실행 루프 (이어돌리기 지원)
# =====================================================================

def save_scores(path, sc):
    np.savez_compressed(path, **{f"{m}__{k}": v for m, d in sc.items() for k, v in d.items()})


def load_scores(path):
    z = np.load(path)
    out = {}
    for key in z.files:
        m, k = key.split("__")
        out.setdefault(m, {})[k] = z[key]
    return out


def record(rows_path, meta, sc, S):
    rows = []
    for mode, d in sc.items():
        s_t = np.r_[d["Wtn"], d["Wta"]]
        for r in evaluate_scores(s_t, d["Wvn"], d["Wva"], S):
            rows.append(dict(**meta, score_mode=mode, **r))
    df = pd.DataFrame(rows)
    df.to_csv(rows_path, mode="a", header=not os.path.exists(rows_path), index=False)
    return df


def summarize(rows_path, out_dir):
    """모델x증강x점수방식x임곗값 조합별로 시드를 모아 요약.
    핵심 지표: 정상 버스트 오경보 0 + 이상 버스트 전부 탐지를 처음 달성하는 K (best_K)와
    그걸 몇 개 시드에서 달성했는지(robust)."""
    df = pd.read_csv(rows_path)
    keys = ["model", "aug", "score_mode", "thr_mode"]
    ok = df[(df.normal_bursts_alarmed == 0) & (df.anom_bursts_detected == df.anom_bursts)]
    bestK = ok.groupby(keys + ["seed"]).K.min().rename("best_K").reset_index()
    k1 = df[df.K == 1]
    agg = k1.groupby(keys).agg(n_seeds=("seed", "nunique"),
                               auc_pr=("auc_pr", "mean"), auc_pr_std=("auc_pr", "std"),
                               roc_auc=("roc_auc", "mean"),
                               f1_K1=("f1", "mean"), f1_K1_std=("f1", "std"),
                               FP_bursts_K1=("normal_bursts_alarmed", "mean")).reset_index()
    bk = bestK.groupby(keys).agg(seeds_perfect=("seed", "nunique"),
                                 best_K_median=("best_K", "median"),
                                 best_K_max=("best_K", "max")).reset_index()
    at = df.merge(bestK, on=keys + ["seed"])
    at = at[at.K == at.best_K].groupby(keys).agg(f1_at_bestK=("f1", "mean"),
                                                 delay_at_bestK_s=("delay_mean_s", "mean")).reset_index()
    k3 = df[df.K == 3].groupby(keys).agg(FP_bursts_K3=("normal_bursts_alarmed", "mean"),
                                        det_bursts_K3=("anom_bursts_detected", "mean"),
                                        f1_K3=("f1", "mean")).reset_index()
    s = agg.merge(bk, on=keys, how="left").merge(at, on=keys, how="left").merge(k3, on=keys, how="left")
    s["seeds_perfect"] = s.seeds_perfect.fillna(0).astype(int)
    s["robust"] = s.seeds_perfect / s.n_seeds
    s = s.sort_values(["robust", "best_K_max", "auc_pr"], ascending=[False, True, False]).round(4)
    s.to_csv(os.path.join(out_dir, "v7_summary.csv"), index=False)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--orig_outlier", required=True, help="원본 KAMP zip 또는 그 안의 outlier_data.csv")
    ap.add_argument("--out_dir", default="outputs/baselines")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--augs", nargs="+", default=list(AUG_CONFIGS), choices=list(AUG_CONFIGS))
    ap.add_argument("--models", nargs="+", default=DL_MODELS, choices=DL_MODELS)
    ap.add_argument("--no_shallow", action="store_true")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=80)
    ap.add_argument("--usad_epochs", type=int, default=250)
    ap.add_argument("--usad_patience", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    args, _ = ap.parse_known_args()

    os.makedirs(os.path.join(args.out_dir, "scores"), exist_ok=True)
    rows_path = os.path.join(args.out_dir, "v7_results.csv")
    log_path = os.path.join(args.out_dir, "v7_train_log.csv")
    print("GPU:", tf.config.list_physical_devices("GPU"))

    Xn, Xa, bid_n, bid_a = load(args.data_dir, args.orig_outlier)
    S = build_splits(Xn, Xa, bid_n, bid_a)
    print(f"train {len(S['W_tr'])} / valid N {len(S['Wvn'])} A {len(S['Wva'])} / "
          f"test N {len(S['Wtn'])} A {len(S['Wta'])}")
    mm = MinMaxScaler().fit(S["W_tr"].reshape(-1, NF))
    feat_std = mm.transform(S["W_tr"].reshape(-1, NF)).std(axis=0)

    total = len(args.seeds) * (len(args.augs) * (len(args.models) + 1)
                               + (0 if args.no_shallow else len(SHALLOW_MODELS)))
    done, t_start = 0, time.time()
    cols = ["model", "aug", "score_mode", "thr_mode", "n_seeds", "seeds_perfect", "best_K_max",
            "auc_pr", "f1_K1", "FP_bursts_K1", "FP_bursts_K3", "det_bursts_K3",
            "f1_at_bestK", "delay_at_bestK_s"]

    for seed in args.seeds:
        if not args.no_shallow:
            for name in SHALLOW_MODELS:
                path = os.path.join(args.out_dir, "scores", f"s{seed}_shallow_{name}.npz")
                done += 1
                if os.path.exists(path):
                    continue
                t0 = time.time()
                sc = shallow_scores(name, S, seed)
                record(rows_path, dict(seed=seed, aug="-", model=name), sc, S)
                save_scores(path, sc)
                print(f"[{done}/{total}] seed{seed} {name:16s} {time.time() - t0:6.1f}s")

        for aug_name in args.augs:
            members = []
            for kind in args.models:
                path = os.path.join(args.out_dir, "scores", f"s{seed}_{aug_name}_{kind}.npz")
                done += 1
                if os.path.exists(path):
                    members.append(load_scores(path))
                    continue
                t0 = time.time()
                sc, ep, best = dl_scores(kind, S, mm, AUG_CONFIGS[aug_name], feat_std, args, seed)
                df = record(rows_path, dict(seed=seed, aug=aug_name, model=kind), sc, S)
                save_scores(path, sc)
                members.append(sc)
                el = time.time() - t0
                pd.DataFrame([dict(seed=seed, aug=aug_name, model=kind, epochs_run=ep,
                                   best_val=best, sec=round(el, 1))]).to_csv(
                    log_path, mode="a", header=not os.path.exists(log_path), index=False)
                r = df[(df.K == 3) & (df.thr_mode == "PR_eq") & (df.score_mode == "last")].iloc[0]
                print(f"[{done}/{total}] seed{seed} {aug_name:14s} {kind:9s} ep={ep:3d} {el:6.0f}s | "
                      f"AUC-PR {r.auc_pr:.3f} | K=3 오경보버스트 {r.normal_bursts_alarmed:2d}/{r.normal_bursts} "
                      f"탐지 {r.anom_bursts_detected}/{r.anom_bursts} F1 {r.f1:.3f}", flush=True)

            path = os.path.join(args.out_dir, "scores", f"s{seed}_{aug_name}_ENSEMBLE.npz")
            done += 1
            if not os.path.exists(path) and len(members) == len(args.models) and len(members) > 1:
                sc = ensemble_scores(members)
                record(rows_path, dict(seed=seed, aug=aug_name, model="ENSEMBLE"), sc, S)
                save_scores(path, sc)
                print(f"[{done}/{total}] seed{seed} {aug_name:14s} ENSEMBLE 완료")

        s = summarize(rows_path, args.out_dir)
        print(f"\n=== seed {seed} 까지 요약 (경과 {(time.time() - t_start) / 60:.0f}분) - 상위 15개 ===")
        print(s[cols].head(15).to_string(index=False), flush=True)

    print("\n완료. 결과 파일:")
    for f in ["v7_results.csv", "v7_summary.csv", "v7_train_log.csv"]:
        print(" -", os.path.join(args.out_dir, f))


if __name__ == "__main__":
    main()
