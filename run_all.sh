#!/usr/bin/env bash
# 전처리 -> 학습 -> 규칙 결정 -> 추론 -> 분석 전체 실행.  사용법: bash run_all.sh
# 환경변수: EPOCHS(기본 500) PATIENCE(기본 80) RUN_ABLATION(1이면 입력 피처 비교) RUN_BASELINES(1이면 비교 모델 5종+얕은 모델 실행) DETERMINISTIC(1이면 op determinism)
set -e
cd "$(dirname "$0")"
EPOCHS=${EPOCHS:-500}
PATIENCE=${PATIENCE:-80}
ORIG=$(ls data/*.zip | head -1)          # 원본 KAMP zip (ms 단위 타임스탬프의 이상 데이터)

if [ "${RUN_BASELINES:-0}" = "1" ]; then
  # 2장 모델 비교표용 (베이스라인 포함). 시간이 오래 걸리므로 선택 실행.
  python src/kamp_v7_experiments.py --data_dir data --orig_outlier "$ORIG" --out_dir outputs/baselines \
      --seeds 0 1 2 --augs jitter05_scale ${BASELINE_ARGS:-}
fi

DET=""; [ "${DETERMINISTIC:-0}" = "1" ] && DET="--deterministic"
python src/kamp_final_train.py --epochs "$EPOCHS" --patience "$PATIENCE" $DET   # 학습, Q995·K 결정, 가중치 저장
python src/predict.py                       # 저장 가중치로 테스트 예측 CSV 생성
python src/kamp_analysis_pack.py            # 모델 비교표, 실제 이상 추이, 상태별 오경보, 센서 기여도, 추론 시간
python src/kamp_synth_inject.py             # 합성 이상 주입 (탐지 한계, 미탐지 조건)
python src/kamp_gate_check.py               # 오경보 vs 실제 이상 채널 분리 진단
python src/kamp_two_stage.py                # 전류 확인 규칙, 짧은 버스트 대응 (탐색적)
python src/kamp_eda.py                      # 1장 EDA 표·그림
if [ "${RUN_ABLATION:-0}" = "1" ]; then
  python src/kamp_ablation_features.py --variants raw3 vib_corr curr_p2p final5   # 입력 피처 비교 (약 30분, T4)
fi
echo "완료: outputs/ 폴더를 확인하세요"
