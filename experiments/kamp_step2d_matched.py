"""
KAMP 3번 과제 - D2 보조: 같은 오경보 수준에서 10행 vs 20행 민감도 비교 (학습·추론 없음, step2c CSV만 사용)

왜: D2는 각 모델의 운영 임곗값(보정 Q995)으로 비교했다. 10행은 정상 꼬리 오경보가 더 적었으므로(D1 [5])
    10행의 낮은 탐지율이 '모델이 둔해서'인지 '임곗값이 상대적으로 보수적이라서'인지 구분되지 않는다.
방법(사전 고정, 10/3 11:30): 주입 없는(none) 같은 겹침 구간의 버스트 점수비(peak_ratio)로
    시드마다 기준선 초과율이 정확히 alpha가 되는 배수 c를 정하고(폴드 통합), 탐지 = peak_ratio > c.
    alpha = 1%, 2%. 지속 rest, 전체 상태. 평가용 정상 버스트로 임곗값을 맞추므로 배포용이 아닌 비교 전용.

실행: python kamp_step2d_matched.py --in_dir /kaggle/working/step2c
"""
import os, argparse
import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="/kaggle/working/step2c")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.02])
    args = ap.parse_args()
    P = pd.read_csv(os.path.join(args.in_dir, "synth_point_bursts.csv"))
    P = P[P.duration == "rest"]
    rows = []
    for (q, sd), g in P.groupby(["seq", "seed"]):
        base = g[g.type == "none"].peak_ratio.to_numpy()
        for a in args.alphas:
            c = float(np.quantile(base, 1 - a))
            for (t, l), h in g[g.type != "none"].groupby(["type", "level"]):
                rows.append(dict(alpha=a, seq=q, seed=sd, type=t, level=l, c=c,
                                 rate=float((h.peak_ratio > c).mean()), base_rate=float((base > c).mean())))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(args.in_dir, "synth_matched_fa.csv"), index=False)
    for a, g in R.groupby("alpha"):
        print("=" * 30, f"기준선 초과율 {a:.0%}로 맞춘 탐지율 (시드 평균, 괄호 = 시드 최소~최대), 지속 rest")
        print("배수 c (시드별):", g.groupby(["seq", "seed"]).c.first().round(3).to_dict())
        s = g.groupby(["type", "level", "seq"]).rate.agg(["mean", "min", "max"]).reset_index()
        s["txt"] = s.apply(lambda r: f"{r['mean']:.2f} ({r['min']:.2f}~{r['max']:.2f})", axis=1)
        print(s.pivot_table(index=["type", "level"], columns="seq", values="txt", aggfunc="first").to_string())
        d = g.groupby(["type", "level", "seq"]).rate.mean().unstack("seq")
        d = d[(d.max(axis=1) > 0.1) & (d.min(axis=1) < 0.95)]          # 바닥·천장이 아닌 구간만
        cols = sorted(d.columns)
        diff = d[cols[-1]] - d[cols[0]]
        print(f"정보가 있는 강도({len(d)}개)에서 {cols[-1]}행 - {cols[0]}행 탐지율 차이: "
              f"중앙값 {diff.median():+.2f}, 범위 {diff.min():+.2f}~{diff.max():+.2f}, "
              f"{cols[-1]}행이 높은 조건 {int((diff > 0).sum())}/{len(diff)}\n")


if __name__ == "__main__":
    main()
