# DeepFold3 — Docking Benchmark 5.5 (DB5.5) 평가 저장소

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DeepFoldProtein/db5.5/blob/main/notebooks/DeepFold3_DB55_Colab.ipynb)
[![Inference Code](https://img.shields.io/badge/Inference-vv137%2Fdeepfold3--inference-181717?logo=github)](https://github.com/vv137/deepfold3-inference)
[![Model Weights](https://img.shields.io/badge/🤗%20Weights-vv137%2Fdeepfold3-FFD21E)](https://huggingface.co/vv137/deepfold3)
[![DB5.5 Dataset](https://img.shields.io/badge/🤗%20Dataset-vv137%2Fdb5.5-FFD21E)](https://huggingface.co/datasets/vv137/db5.5)

본 저장소는 평가위원께서 **Google Colab** 또는 로컬 GPU 환경에서 **DeepFold3** 모델의 단백질–단백질 복합체 구조 예측 성능을 **Docking Benchmark 5.5 (DB5.5, 총 257개 복합체)** 전체에 대해 직접 검증·시각화할 수 있도록 구성된 공개 평가 패키지입니다.

---

## 바로 실행하기 & 결과 조회 · 비교하기 (Google Colab)

| 노트북 / 페이지 | 용도 | 링크 |
| --- | --- | --- |
| **전체 257개 결과 탐색 · 비교 노트북 (CPU 전용)** | GPU 없이 **257개 전체 사전 추론 결과(25 samples/case)** 대시보드 조회 · 필터링 · **GT vs 예측 3D 중첩 비교** · 다중 복합체 비교 | [![View on GitHub](https://img.shields.io/badge/GitHub-결과%20탐색%20보기-2EA44F?logo=github)](notebooks/DeepFold3_DB55_Results_Explorer.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DeepFoldProtein/db5.5/blob/main/notebooks/DeepFold3_DB55_Results_Explorer.ipynb) |
| **전체 257개 상세 결과표 (웹 조회)** | 브라우저에서 `Ctrl+F`로 257개 전 복합체 DockQ · CAPRI · ipTM 즉시 검색 및 CSV 열람 | [![Full Results](https://img.shields.io/badge/GitHub-257개%20전체%20결과표-0969DA?logo=github)](results/README.md) [![CSV](https://img.shields.io/badge/CSV-cases.csv-555555)](results/cases.csv) |
| **데모 실행 완료본 (추론 결과 즉시 열람)** | GPU 실행 없이 **모드 A·B·C 실시간 추론 데모 결과(DockQ 표, PAE/PDE 플롯, 3D 중첩 프리뷰)** 를 바로 확인 | [![View on GitHub](https://img.shields.io/badge/GitHub-데모%20바로%20보기-2EA44F?logo=github)](notebooks/DeepFold3_DB55_Demo_Executed.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DeepFoldProtein/db5.5/blob/main/notebooks/DeepFold3_DB55_Demo_Executed.ipynb) |
| **평가용 빈 노트북 (GPU 직접 추론)** | 깨끗한 상태에서 원하는 DB5.5 타겟 또는 임의 서열을 GPU로 직접 추론·평가 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DeepFoldProtein/db5.5/blob/main/notebooks/DeepFold3_DB55_Colab.ipynb) |

---

## 전체 257개 복합체 사전 추론 결과 요약 (Stage 3)

**DeepFold3 (`stage3`, Stage 3 5k EMA)** 모델로 DB5.5 전체 **257개 복합체**에 대해 **5개 시드(`42, 66, 101, 2024, 8888`) × 5개 샘플(총 25개/복합체, 6,425개 모델)** 을 사전 추론·평가한 결과입니다 (`60-day template cutoff` 적용, DB5.5 257개 중 255개는 `2021-09-30` 학습 컷오프 이전 공개 구조).

| 선정 방식 | Success (`≥ 0.23`) | High (`≥ 0.80`) | Medium (`0.49–0.80`) | Acceptable (`0.23–0.49`) | Incorrect (`< 0.23`) | Mean DockQ | Median DockQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Top-1 (Ranking Score)** | **71.2%** (183/257) | **41.6%** | 23.7% | 5.8% | 28.8% | **0.561** | **0.751** |
| **Best-of-25 (Oracle)** | **78.2%** (201/257) | **50.6%** | 19.8% | 7.8% | 21.8% | **0.626** | **0.802** |

![Overall CAPRI Breakdown](results/figures/overview_capri.png)

![Category, Difficulty, and Best-of-K](results/figures/category_difficulty.png)

> 난이도별·카테고리별 세부 표, `ipTM` 신뢰도 보정 곡선(`ipTM ≥ 0.8 → 98.4%` 성공), 257개 전체 복합체 상세 결과표는 [**`results/README.md`**](results/README.md)에서 바로 조회할 수 있으며, 3D 중첩 및 다중 복합체 비교는 [**`DeepFold3_DB55_Results_Explorer.ipynb`**](notebooks/DeepFold3_DB55_Results_Explorer.ipynb)에서 실행할 수 있습니다.

---

### Colab GPU 직접 추론 실행 순서
1. 상단 메뉴에서 **`런타임` → `런타임 유형 변경` → `GPU`** (T4 / L4 / A100)를 선택합니다.
   - **T4 (15GB, 무료)**: ~400 aa 이하 소·중형 복합체 테스트 가능 (`--optim none --precision fp32 --msa-crop-size 4096` 자동 적용)
   - **L4 (22GB) / A100 (40–80GB)**: Triton 커널 가속 + `bf16` 자동 활성화, 대형 복합체 및 배치 평가 권장
2. **1단계(환경 설정)** 셀을 실행하면 추론 엔진(`vv137/deepfold3-inference`)과 시각화 도구가 자동 설치됩니다.
3. 아래 3가지 평가 모드 중 원하는 셀을 실행합니다.
   - **모드 A (단일 타겟 인터랙티브 추론)**: 257개 타겟 중 1개 선택 → 사전계산 MSA/60-day cutoff 템플릿 자동 다운로드 → DeepFold3 추론 → **DockQ / CAPRI 자동 평가** + **PAE/PDE 플롯** + **GT vs 예측 3D 중첩 뷰어**
   - **모드 B (다중 타겟 배치 평가)**: 타겟 서브셋을 모델 1회 로드(`inference-batch`)로 연속 추론 → **CAPRI 성공률 요약표 및 CSV 출력**
   - **모드 C (사용자 임의 서열 추론)**: 단량체/복합체 아미노산 서열 직접 입력 → ColabFold MMseqs2 공개 서버 연동 실시간 MSA 검색 → 구조 예측 및 3D 확인

---

## 구성 요소 및 리소스

| 구성 요소 | 위치 | 설명 |
| --- | --- | --- |
| **사전 추론 결과 탐색 노트북** | [`notebooks/DeepFold3_DB55_Results_Explorer.ipynb`](notebooks/DeepFold3_DB55_Results_Explorer.ipynb) | CPU 전용 · 257개 전체 결과 필터링 · 25-샘플 분포 · GT vs 예측 3D 중첩 비교 |
| **사전 추론 집계표 · 차트** | [`results/README.md`](results/README.md), [`results/cases.csv`](results/cases.csv), [`results/samples.csv`](results/samples.csv) | 257개 복합체 · 6,425개 샘플 · 371개 인터페이스 평가표 및 요약 차트 |
| **Colab 평가 노트북 (직접 실행용)** | [`notebooks/DeepFold3_DB55_Colab.ipynb`](notebooks/DeepFold3_DB55_Colab.ipynb) | 원클릭 GPU 추론 · DockQ 평가 · 3D 중첩 시각화 |
| **Colab 데모 실행 완료본** | [`notebooks/DeepFold3_DB55_Demo_Executed.ipynb`](notebooks/DeepFold3_DB55_Demo_Executed.ipynb) | 모드 A(`1M27`)·모드 B(5개 배치, Top-1 평균 DockQ `0.705`)·모드 C(실시간 MSA) 실제 실행 결과 포함 |
| **타겟 메타데이터** | [`data/targets.csv`](data/targets.csv), [`data/chain_map.csv`](data/chain_map.csv) | 257개 복합체의 분류·난이도·길이·Receptor/Ligand 체인 매핑·템플릿 cutoff 일자 |
| **평가 및 다운로드 스크립트** | [`scripts/fetch_target.py`](scripts/fetch_target.py), [`scripts/eval_dockq.py`](scripts/eval_dockq.py) | HF 타겟/예측 구조 번들 자동 다운로드 및 CAPRI/DockQ 계산기 |
| **DB5.5 데이터셋 · 사전 예측 구조** | [`vv137/db5.5`](https://huggingface.co/datasets/vv137/db5.5) (Hugging Face Dataset) | 257개 타겟 입력 번들(`targets/`) 및 사전 추론 25-샘플 3D 구조(`predictions/cases/`) |
| **DeepFold3 모델 가중치** | [`vv137/deepfold3`](https://huggingface.co/vv137/deepfold3) (Hugging Face Model) | `stage3` (기본값, Stage 3 5k EMA) 및 `stage1` (Stage 1 120k EMA) `.safetensors` |
| **DeepFold3 추론 엔진** | [`vv137/deepfold3-inference`](https://github.com/vv137/deepfold3-inference) | 학습/내부 코드가 제거된 순수 추론 패키지 |

---

## DB5.5 데이터셋 요약 (257개 복합체)

- **난이도 분포**: `Rigid-body` 162개 / `Medium Difficulty` 60개 / `Difficult` 35개
- **카테고리 분포**:
  - `AA` (Antibody–Antigen): 55개 · `AS` (Antigen–Single-domain Ab): 12개
  - `EI` (Enzyme–Inhibitor): 45개 · `ES` (Enzyme–Substrate): 17개 · `ER` (Enzyme–Regulatory): 26개
  - `OG` (Others, G-protein): 23개 · `OR` (Others, Receptor): 24개 · `OX` (Others, Misc): 55개
- **템플릿 공정성**: 모든 타겟의 `input.df3.json`에는 해당 PDB 공개일 **60일 이전 템플릿만 사용**하도록 `maxTemplateDate` 및 `templates_*.cutoff.json`이 사전 필터링되어 있습니다.

---

## 평가 지표 (CAPRI / DockQ)

[`scripts/eval_dockq.py`](scripts/eval_dockq.py)는 Basu & Wallner (2016) / Mirabello & Wallner (2024)의 표준 DockQ 수식을 `gemmi` + `numpy` + `scipy`만으로 정확히 계산하며, 항체 Fab(중쇄+경쇄) 등 다중 체인 Receptor/Ligand와 동형 다량체(homomer) 체인 치환을 모두 지원합니다.

$$\mathrm{DockQ} = \frac{F_{\mathrm{nat}} + \frac{1}{1 + (\mathrm{iRMSD}/1.5)^2} + \frac{1}{1 + (\mathrm{LRMSD}/8.5)^2}}{3}$$

| CAPRI 등급 | DockQ 범위 | 해석 |
| --- | --- | --- |
| **High** | `DockQ ≥ 0.80` | 고정밀 도킹 예측 |
| **Medium** | `0.49 ≤ DockQ < 0.80` | 중정밀 도킹 예측 |
| **Acceptable** | `0.23 ≤ DockQ < 0.49` | 수용 가능한 인터페이스 예측 |
| **Incorrect** | `DockQ < 0.23` | 인터페이스 예측 실패 |

---

## 로컬 GPU 서버에서 직접 실행하기

```bash
# 1. 저장소 클론 및 추론 엔진 설치
git clone https://github.com/DeepFoldProtein/db5.5.git
cd db5.5
pip install git+https://github.com/vv137/deepfold3-inference.git

# 2. 원하는 DB5.5 타겟 번들 및 사전 추론 구조 다운로드 (예: 1M27)
python scripts/fetch_target.py 1M27 --dest db55_targets --with-predictions

# 3. DeepFold3 추론 실행 (HF 가중치 자동 다운로드)
deepfold3 inference \
    --json db55_targets/1M27/input.df3.json \
    --output outputs/1M27 \
    --num-samples 5 \
    --precision bf16 \
    --plot-confidences

# 4. Ground-Truth 대비 DockQ 평가
python scripts/eval_dockq.py \
    --model outputs/1M27/seed-42_sample-0/model.cif \
    --native db55_targets/1M27/gt.pdb \
    --targets-csv data/targets.csv \
    --case 1M27 \
    --aligned-pdb outputs/1M27/top1_aligned.pdb
```

---

## 참고 문헌

- Vreven, T. et al. "Updates to the Integrated Protein–Protein Interaction Benchmarks: Docking Benchmark Version 5 and Affinity Benchmark Version 2." *J. Mol. Biol.* **427**, 3031–3041 (2015).
- Guest, J. D. et al. "An expanded benchmark for antibody–antigen docking and affinity prediction reveals insights into antibody recognition determinants." *Structure* **29**, 606–621 (2021).
- Basu, S. & Wallner, B. "DockQ: A Quality Measure for Protein–Protein Docking Models." *PLoS ONE* **11**, e0161879 (2016).
- Abramson, J. et al. "Accurate structure prediction of biomolecular interactions with AlphaFold 3." *Nature* (2024).

## 라이선스

본 저장소의 코드와 노트북은 [MIT License](LICENSE)를 따릅니다. DB5.5 원본 벤치마크 데이터의 저작권 및 인용 조건은 원저자(Weng Lab)의 배포 조건을 따릅니다.
