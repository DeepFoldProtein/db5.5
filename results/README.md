# DeepFold3 — DB5.5 전체 257개 복합체 사전 추론 결과

[![Explorer on GitHub](https://img.shields.io/badge/GitHub-결과%20탐색%20노트북-2EA44F?logo=github)](../notebooks/DeepFold3_DB55_Results_Explorer.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DeepFoldProtein/db5.5/blob/main/notebooks/DeepFold3_DB55_Results_Explorer.ipynb) [![Precomputed Structures](https://img.shields.io/badge/🤗%20Structures-vv137%2Fdb5.5-FFD21E)](https://huggingface.co/datasets/vv137/db5.5)

본 디렉터리에는 **DeepFold3 (`stage3`, Stage 3 5k EMA)** 가중치로 DB5.5 전체 **257개 복합체**를 **5개 시드(`42, 66, 101, 2024, 8888`) × 5개 샘플(총 25개/복합체, 전체 6,425개 모델)** 사전 추론·평가한 결과가 정리되어 있습니다.

- **평가 기준**: 각 타겟의 PDB 공개일 60일 이전 템플릿만 허용 (`60-day template cutoff`), OpenStructure(OST) 기반 다중 인터페이스 평균 DockQ 기준 (`interfaces.csv`에 개별 체인쌍 인터페이스별 수치 수록).
- **훈련 컷오프 참고**: DB5.5 257개 중 255개 복합체는 PDB 학습 컷오프(`2021-09-30`) 이전 공개 구조이므로, 본 수치는 모델의 기준 성능(baseline reference) 확인용으로 해석하시기 바랍니다.
- **파일 구성**:
  - [`cases.csv`](cases.csv) — 257개 복합체별 Top-1 / Best-of-25 / 평균 DockQ, CAPRI 등급, ipTM, iRMSD, LRMSD, Fnat 요약
  - [`samples.csv`](samples.csv) — 전체 6,425개 샘플(257 × 25)별 상세 평가표
  - [`interfaces.csv`](interfaces.csv) — 전체 371개 Receptor–Ligand 체인쌍 인터페이스별 평가표
  - **사전 추론 3D 구조 파일 (`.cif` + `confidences.json`)**: Hugging Face [`vv137/db5.5`](https://huggingface.co/datasets/vv137/db5.5)의 `predictions/cases/{CASE}.tar.gz`에 257개 전 복합체의 25개 샘플이 모두 저장되어 있으며, [`DeepFold3_DB55_Results_Explorer.ipynb`](../notebooks/DeepFold3_DB55_Results_Explorer.ipynb)에서 CPU-only Colab으로도 즉시 3D 중첩 조회·비교할 수 있습니다.

---

## 1. 전체 성능 요약 (n = 257)

| 선정 방식 | Success (`≥ 0.23`) | High (`≥ 0.80`) | Medium (`0.49–0.80`) | Acceptable (`0.23–0.49`) | Incorrect (`< 0.23`) | Mean DockQ | Median DockQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Top-1 (Ranking Score)** | **71.2%** (183/257) | **41.6%** | 23.7% | 5.8% | 28.8% | **0.561** | **0.751** |
| **Best-of-25 (Oracle)** | **78.2%** (201/257) | **50.6%** | 19.8% | 7.8% | 21.8% | **0.626** | **0.801** |

![Overall CAPRI Breakdown](figures/overview_capri.png)

---

## 2. 난이도별 · 카테고리별 성능 및 샘플링 스케일링

### 난이도별 (Difficulty)

| Difficulty | n | Top-1 Success | Top-1 High | Top-1 Mean DockQ | Best-of-25 Success | Best-of-25 High | Best-of-25 Mean DockQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rigid-body | 162 | 69.8% | 46.3% | 0.571 | 77.2% | 54.9% | 0.642 |
| Medium Difficulty | 60 | 68.3% | 30.0% | 0.500 | 75.0% | 36.7% | 0.553 |
| Difficult | 35 | 82.9% | 40.0% | 0.620 | 88.6% | 54.3% | 0.674 |

### 카테고리별 (Category)

| Category | 설명 | n | Top-1 Success | Top-1 High | Top-1 Mean | Best-of-25 Success | Best-of-25 High | Best-of-25 Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OG** | Others (G-protein) | 23 | 91.3% | 60.9% | 0.696 | 91.3% | 65.2% | 0.716 |
| **EI** | Enzyme–Inhibitor | 45 | 91.1% | 71.1% | 0.771 | 97.8% | 80.0% | 0.832 |
| **ER** | Enzyme–Regulatory | 26 | 84.6% | 46.2% | 0.660 | 92.3% | 57.7% | 0.722 |
| **ES** | Enzyme–Substrate | 17 | 76.5% | 23.5% | 0.515 | 82.4% | 23.5% | 0.566 |
| **OX** | Others (Misc) | 55 | 76.4% | 40.0% | 0.591 | 83.6% | 47.3% | 0.637 |
| **OR** | Others (Receptor) | 24 | 66.7% | 37.5% | 0.543 | 75.0% | 50.0% | 0.612 |
| **AA** | Antibody–Antigen | 55 | 50.9% | 25.5% | 0.396 | 58.2% | 40.0% | 0.505 |
| **AS** | Antigen–Single-domain Ab | 12 | 0.0% | 0.0% | 0.023 | 16.7% | 0.0% | 0.078 |

![Category, Difficulty, and Best-of-K](figures/category_difficulty.png)

### 샘플 수(K)에 따른 성공률 변화

| 샘플 수 (K) | Top-1 Success (`≥ 0.23`) | Top-1 High (`≥ 0.80`) | Best-of-K Success (`≥ 0.23`) | Best-of-K High (`≥ 0.80`) | Best-of-K Mean DockQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (1 sample avg) | 70.8% | 39.2% | 70.8% | 39.2% | 0.551 |
| 5 (1 seed) | 71.2% | 40.9% | 73.5% | 47.1% | 0.589 |
| 10 (2 seeds) | 71.2% | 43.2% | 75.9% | 47.9% | 0.605 |
| 15 (3 seeds) | 71.2% | 42.0% | 77.0% | 49.0% | 0.614 |
| 20 (4 seeds) | 71.2% | 41.2% | 77.8% | 50.2% | 0.620 |
| 25 (5 seeds) | 71.2% | 41.6% | 78.2% | 50.6% | 0.626 |

---

## 3. 신뢰도 보정 (ipTM Calibration) 및 랭킹 정확도

| Top-1 ipTM 구간 | 복합체 수 | Success (`≥ 0.23`) | Medium+ (`≥ 0.49`) | High (`≥ 0.80`) | Mean DockQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `< 0.3` | 26 | 0.0% | 0.0% | 0.0% | 0.022 |
| `0.3 – 0.5` | 37 | 24.3% | 16.2% | 10.8% | 0.184 |
| `0.5 – 0.7` | 88 | 79.5% | 71.6% | 45.5% | 0.621 |
| `0.7 – 0.8` | 45 | 97.8% | 91.1% | 48.9% | 0.743 |
| `≥ 0.8` | 61 | 98.4% | 95.1% | 67.2% | 0.800 |

![Confidence Calibration and Ranking](figures/confidence_and_ranking.png)

---

## 4. 전체 257개 복합체 상세 결과표

> 브라우저에서 `Ctrl+F` (`Cmd+F`)로 PDB ID, 카테고리, 단백질명을 바로 검색하거나, [`cases.csv`](cases.csv)에서 열 정렬·필터링을 사용할 수 있습니다.

| Case | Cat | Difficulty | Tokens | Top-1 Grade | Top-1 DockQ | Best-25 DockQ | Mean | Hits/25 | ipTM | iRMSD | LRMSD | Fnat | Receptor / Ligand |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **1A2K** | OG | Rigid-body | 470 | 🔴 Incorrect | 0.022 | 0.133 | 0.034 | 0/25 | 0.350 | 17.22 | 39.16 | 0.00 | Ran GTPase / Nuclear transport factor 2 |
| **1ACB** | EI | Difficult | 315 | 🟢 High | 0.882 | 0.897 | 0.831 | 25/25 | 0.711 | 0.75 | 2.08 | 0.91 | Chymotrypsin / Eglin C |
| **1AHW** | AA | Rigid-body | 647 | 🔵 Medium | 0.798 | 0.864 | 0.781 | 24/25 | 0.675 | 0.79 | 4.58 | 0.84 | Fab 5g9 / Tissue factor |
| **1AK4** | OX | Rigid-body | 310 | 🔵 Medium | 0.748 | 0.811 | 0.673 | 22/25 | 0.558 | 0.95 | 6.28 | 0.88 | Cyclophilin / HIV capsid |
| **1AKJ** | OX | Rigid-body | 615 | 🔵 Medium | 0.684 | 0.733 | 0.604 | 25/25 | 0.694 | 1.16 | 4.22 | 0.66 | MHC class 1 HLA-A2 / T-cell CD8 coreceptor |
| **1ATN** | OX | Difficult | 633 | 🔵 Medium | 0.677 | 0.702 | 0.631 | 24/25 | 0.650 | 1.63 | 4.93 | 0.82 | Actin / Dnase I |
| **1AVX** | EI | Rigid-body | 400 | 🟢 High | 0.852 | 0.911 | 0.837 | 24/25 | 0.497 | 0.72 | 3.23 | 0.84 | Porcine trypsin / Soybean trypsin inhibitor |
| **1AY7** | EI | Rigid-body | 185 | 🟢 High | 0.886 | 0.915 | 0.886 | 25/25 | 0.583 | 0.66 | 1.49 | 0.85 | RNase Sa / Barstar |
| **1AZS** | OG | Rigid-body | 834 | 🟢 High | 0.836 | 0.849 | 0.829 | 25/25 | 0.887 | 0.93 | 2.94 | 0.85 | Adenylyl cyclase / AC activator Gs α complex |
| **1B6C** | OX | Medium | 449 | 🔵 Medium | 0.537 | 0.564 | 0.531 | 25/25 | 0.643 | 2.14 | 6.64 | 0.66 | FKBP binding protein / TGFbeta receptor |
| **1BKD** | OG | Difficult | 643 | 🟢 High | 0.815 | 0.829 | 0.816 | 25/25 | 0.951 | 1.10 | 2.37 | 0.88 | Ras GTPase / Son of sevenless |
| **1BUH** | EI | Rigid-body | 377 | 🔵 Medium | 0.713 | 0.721 | 0.700 | 25/25 | 0.925 | 2.23 | 2.85 | 0.92 | CDK2 kinase / Ckshs1 |
| **1BVN** | EI | Rigid-body | 570 | 🟢 High | 0.900 | 0.916 | 0.900 | 25/25 | 0.841 | 0.56 | 0.96 | 0.84 | α-amylase / Tendamistat |
| **1CGI** | EI | Medium | 301 | 🟢 High | 0.872 | 0.910 | 0.866 | 25/25 | 0.884 | 0.77 | 1.91 | 0.87 | Bovine chymotrypsinogen / PSTI |
| **1CLV** | EI | Rigid-body | 503 | 🟢 High | 0.810 | 0.882 | 0.832 | 25/25 | 0.505 | 0.75 | 1.08 | 0.65 | α-amylase / α-amylase inhibitor |
| **1D6R** | EI | Rigid-body | 281 | 🟢 High | 0.893 | 0.893 | 0.388 | 10/25 | 0.371 | 0.60 | 2.19 | 0.88 | Bovine trypsin / Bowman-Birk inhibitor |
| **1DE4** | OX | Difficult | 1654 | 🟡 Acceptable | 0.374 | 0.397 | 0.331 | 24/25 | 0.556 | 2.60 | 8.90 | 0.39 | β2-microglobulin / Transferrin receptor ectodom. |
| **1DFJ** | EI | Rigid-body | 581 | 🔵 Medium | 0.781 | 0.807 | 0.777 | 25/25 | 0.772 | 1.11 | 2.77 | 0.80 | Ribonuclease A / Rnase inhibitor |
| **1DQJ** | AA | Rigid-body | 553 | 🟢 High | 0.800 | 0.919 | 0.798 | 25/25 | 0.823 | 0.49 | 6.90 | 0.88 | Fab Hyhel63 / HEW lysozyme |
| **1E4K** | OR | Difficult | 626 | 🟢 High | 0.819 | 0.847 | 0.746 | 25/25 | 0.613 | 1.03 | 3.52 | 0.91 | FC fragment of human IgG 1 / Human FCGR III |
| **1E6E** | ES | Rigid-body | 588 | 🔵 Medium | 0.748 | 0.771 | 0.741 | 25/25 | 0.916 | 1.33 | 1.96 | 0.73 | Adrenoxin reductase / Adrenoxin |
| **1E6J** | AA | Rigid-body | 639 | 🔴 Incorrect | 0.030 | 0.045 | 0.023 | 0/25 | 0.449 | 9.39 | 67.49 | 0.05 | Fab / HIV-1 capsid protein p24 |
| **1E96** | OG | Rigid-body | 395 | 🟢 High | 0.855 | 0.865 | 0.843 | 25/25 | 0.822 | 0.89 | 2.55 | 0.90 | Rac GTPase / p67 Phox |
| **1EAW** | EI | Rigid-body | 299 | 🟢 High | 0.852 | 0.852 | 0.786 | 24/25 | 0.484 | 0.72 | 1.90 | 0.79 | Matriptase / BPTI |
| **1EER** | OR | Difficult | 620 | 🔵 Medium | 0.780 | 0.801 | 0.772 | 25/25 | 0.659 | 1.28 | 3.37 | 0.90 | Erythropoietin / EPO receptor |
| **1EFN** | OX | Rigid-body | 211 | 🟡 Acceptable | 0.425 | 0.539 | 0.441 | 24/25 | 0.369 | 2.40 | 7.52 | 0.43 | HIV-1-NEF protein / SH3 domain |
| **1EWY** | ES | Rigid-body | 401 | 🔴 Incorrect | 0.065 | 0.128 | 0.105 | 0/25 | 0.430 | 10.99 | 18.43 | 0.00 | Ferredoxin reductase / Ferredoxin |
| **1EXB** | OX | Rigid-body | 1740 | 🔴 Incorrect | 0.163 | 0.164 | 0.148 | 0/25 | 0.601 | 4.53 | 12.61 | 0.07 | KV beta2 protein beta subunit / KV1.2  potassium channe... |
| **1EZU** | EI | Rigid-body | 507 | 🟢 High | 0.941 | 0.949 | 0.922 | 25/25 | 0.803 | 0.45 | 1.15 | 0.92 | D102N Trypsin / Ecotin |
| **1F34** | EI | Rigid-body | 475 | 🔵 Medium | 0.630 | 0.652 | 0.618 | 25/25 | 0.543 | 2.13 | 2.96 | 0.67 | Porcine pepsin / Ascaris inhibitor 3 |
| **1F51** | ER | Rigid-body | 483 | 🔵 Medium | 0.781 | 0.818 | 0.757 | 25/25 | 0.714 | 1.01 | 2.05 | 0.71 | Sporulation response factor B / Sporulation response fa... |
| **1F6M** | ES | Difficult | 428 | 🟢 High | 0.801 | 0.839 | 0.619 | 18/25 | 0.356 | 0.94 | 1.51 | 0.71 | Thioredoxin reductse / Thioredoxin 1 |
| **1FAK** | OR | Difficult | 612 | 🔵 Medium | 0.789 | 0.827 | 0.800 | 25/25 | 0.754 | 1.02 | 2.24 | 0.74 | Coagulation factor VIIa / Soluble tissue factor |
| **1FC2** | OX | Medium | 282 | 🔵 Medium | 0.657 | 0.692 | 0.611 | 23/25 | 0.428 | 1.63 | 3.39 | 0.65 | Staphylococcus Protein A / Human Fc fragment |
| **1FCC** | OX | Rigid-body | 468 | 🟢 High | 0.926 | 0.937 | 0.914 | 25/25 | 0.599 | 0.62 | 1.51 | 0.95 | Fc domain of IgG1 MO61 / Strep. protein G C2 fragment |
| **1FFW** | OX | Rigid-body | 262 | 🟢 High | 0.870 | 0.894 | 0.835 | 25/25 | 0.565 | 0.81 | 2.54 | 0.92 | Chemotaxis protein CheY / Chemotaxis protein CheA |
| **1FLE** | EI | Rigid-body | 297 | 🟢 High | 0.860 | 0.884 | 0.858 | 25/25 | 0.692 | 0.74 | 2.03 | 0.83 | Elastase / Elafin |
| **1FQ1** | ES | Difficult | 510 | 🟡 Acceptable | 0.409 | 0.478 | 0.425 | 25/25 | 0.911 | 3.80 | 7.54 | 0.53 | CDK2 kinase / CDK inhibitor 3 |
| **1FQJ** | OG | Rigid-body | 472 | 🟢 High | 0.884 | 0.912 | 0.880 | 25/25 | 0.510 | 0.61 | 1.28 | 0.82 | Gt-alpha / RGS9 |
| **1GCQ** | OX | Rigid-body | 131 | 🟡 Acceptable | 0.397 | 0.764 | 0.388 | 23/25 | 0.342 | 2.62 | 7.30 | 0.37 | GRB2 C-ter SH3 domain / Vav N-ter SH3 domain |
| **1GHQ** | OR | Rigid-body | 442 | 🔴 Incorrect | 0.013 | 0.013 | 0.013 | 0/25 | 0.534 | 14.25 | 51.03 | 0.00 | Complement C3 / Epstein-Barr virus receptor CR2 |
| **1GL1** | EI | Rigid-body | 281 | 🟢 High | 0.871 | 0.917 | 0.869 | 25/25 | 0.865 | 0.91 | 1.59 | 0.89 | α-chymotrypsin / Protease inhibitor LCMI II |
| **1GLA** | ER | Rigid-body | 669 | 🔴 Incorrect | 0.014 | 0.014 | 0.005 | 0/25 | 0.225 | 15.07 | 47.56 | 0.00 | Glycerol Kinase / Glucose specific phosphocarrier |
| **1GP2** | OG | Medium | 764 | 🟢 High | 0.806 | 0.816 | 0.806 | 25/25 | 0.935 | 1.08 | 2.23 | 0.82 | Gi-α / Gi-β, γ |
| **1GPW** | OX | Rigid-body | 454 | 🔵 Medium | 0.683 | 0.700 | 0.665 | 25/25 | 0.897 | 1.55 | 4.41 | 0.78 | HISF protein / Amidotransferase HISH |
| **1GRN** | OG | Medium | 394 | 🔵 Medium | 0.567 | 0.575 | 0.563 | 25/25 | 0.861 | 3.50 | 6.36 | 0.90 | CDC42 GTPase / CDC42 GAP |
| **1GXD** | EI | Rigid-body | 825 | 🟡 Acceptable | 0.482 | 0.496 | 0.451 | 25/25 | 0.756 | 3.15 | 4.00 | 0.44 | proMMP2 type IV collagenase / Metalloproteinase inhibit... |
| **1H1V** | OX | Difficult | 706 | 🔴 Incorrect | 0.054 | 0.330 | 0.065 | 2/25 | 0.197 | 11.60 | 34.97 | 0.09 | Actin / Gelsolin |
| **1H9D** | OX | Rigid-body | 268 | 🟢 High | 0.934 | 0.942 | 0.934 | 25/25 | 0.879 | 0.38 | 2.68 | 0.95 | Runx1 domain of CBFα1 / Dimerisation domain of CBF-β |
| **1HCF** | OR | Rigid-body | 361 | 🔵 Medium | 0.720 | 0.781 | 0.735 | 25/25 | 0.713 | 1.65 | 2.95 | 0.75 | Neurotrophin-4 / TrkB-d5 growth factor receptor |
| **1HE1** | OG | Rigid-body | 311 | 🟢 High | 0.842 | 0.854 | 0.726 | 23/25 | 0.659 | 0.95 | 2.10 | 0.84 | Rac GTPase / Pseudomonas toxin GAP dom. |
| **1HE8** | OG | Medium | 1131 | 🟢 High | 0.806 | 0.828 | 0.786 | 25/25 | 0.936 | 1.09 | 3.32 | 0.90 | Ras GTPase / PIP3 kinase |
| **1HIA** | EI | Rigid-body | 280 | 🟢 High | 0.839 | 0.862 | 0.826 | 25/25 | 0.807 | 1.06 | 2.26 | 0.87 | Kallikrein / Hirustatin |
| **1I2M** | OG | Medium | 618 | 🔵 Medium | 0.518 | 0.538 | 0.523 | 25/25 | 0.771 | 2.24 | 4.91 | 0.49 | Ran GTPase / RCC1 |
| **1I4D** | OG | Rigid-body | 640 | 🔴 Incorrect | 0.010 | 0.013 | 0.010 | 0/25 | 0.493 | 14.69 | 62.36 | 0.00 | Rac GTPase / Arfaptin |
| **1IB1** | OX | Medium | 690 | 🔴 Incorrect | 0.037 | 0.338 | 0.107 | 6/25 | 0.433 | 18.33 | 35.15 | 0.05 | 14-3-3 protein / Serotonin N-acteylase |
| **1IBR** | OG | Difficult | 678 | 🟢 High | 0.877 | 0.898 | 0.883 | 25/25 | 0.902 | 0.90 | 1.14 | 0.88 | Ran GTPase / Importin beta |
| **1IJK** | ER | Medium | 460 | 🔴 Incorrect | 0.006 | 0.541 | 0.106 | 5/25 | 0.314 | 27.33 | 68.85 | 0.00 | Von Willebrand Factor dom. A1 / Botrocetin |
| **1IRA** | OR | Difficult | 471 | 🔵 Medium | 0.756 | 0.814 | 0.769 | 25/25 | 0.921 | 1.24 | 1.59 | 0.70 | Interleukin-1 receptor / Interleukin-1 receptor antagon... |
| **1J2J** | OG | Rigid-body | 211 | 🟢 High | 0.844 | 0.858 | 0.708 | 21/25 | 0.515 | 0.85 | 1.79 | 0.81 | Arf1 GTPase / GAT domain of GGA1 |
| **1JIW** | EI | Medium | 576 | 🟢 High | 0.927 | 0.938 | 0.922 | 25/25 | 0.757 | 0.49 | 0.86 | 0.88 | Alkaline metalloproteinase / Proteinase inhibitor |
| **1JK9** | ES | Difficult | 402 | 🔵 Medium | 0.704 | 0.714 | 0.686 | 25/25 | 0.678 | 1.67 | 2.26 | 0.73 | CCS metallochaperone / SOD1 superoxide dismutase |
| **1JMO** | ER | Difficult | 788 | 🟡 Acceptable | 0.237 | 0.251 | 0.194 | 13/25 | 0.543 | 19.59 | 16.67 | 0.50 | Heparin cofactor / Thrombin |
| **1JPS** | AA | Rigid-body | 658 | 🔵 Medium | 0.704 | 0.726 | 0.682 | 25/25 | 0.567 | 0.88 | 6.83 | 0.76 | Fab D3H44 / Tissue factor |
| **1JTD** | EI | Rigid-body | 536 | 🔴 Incorrect | 0.007 | 0.030 | 0.007 | 0/25 | 0.153 | 25.73 | 64.19 | 0.00 | BLIP-II / TEM-1 beta-lactamase |
| **1JTG** | EI | Rigid-body | 428 | 🟢 High | 0.804 | 0.815 | 0.786 | 25/25 | 0.660 | 0.85 | 2.05 | 0.71 | β-lactamase inhibitor protein / β-lactamase TEM-1 |
| **1JWH** | ER | Rigid-body | 767 | 🔵 Medium | 0.628 | 0.655 | 0.634 | 25/25 | 0.828 | 1.49 | 8.83 | 0.86 | Casein kinase II β chain / Casein kinase II α chain |
| **1JZD** | ER | Difficult | 572 | 🟢 High | 0.827 | 0.839 | 0.726 | 25/25 | 0.707 | 1.05 | 2.33 | 0.88 | DsbC disurfide bond isomerase / DsbD disulfide bond iso... |
| **1K5D** | OG | Medium | 803 | 🟢 High | 0.852 | 0.854 | 0.838 | 25/25 | 0.800 | 0.79 | 1.63 | 0.81 | Ran GTPase / Ran GAP |
| **1K74** | OR | Rigid-body | 571 | 🟢 High | 0.913 | 0.923 | 0.853 | 25/25 | 0.797 | 0.52 | 1.88 | 0.90 | RXR-α / PPAR-gamma |
| **1KAC** | OR | Rigid-body | 309 | 🔴 Incorrect | 0.046 | 0.051 | 0.037 | 0/25 | 0.170 | 10.53 | 23.19 | 0.00 | Adenovirus fiber knob protein / Adenovirus receptor |
| **1KKL** | ES | Medium | 715 | 🟢 High | 0.928 | 0.931 | 0.902 | 25/25 | 0.691 | 0.53 | 0.75 | 0.91 | HPr kinase C-ter domain / HPr |
| **1KLU** | OX | Rigid-body | 608 | 🟢 High | 0.951 | 0.954 | 0.937 | 25/25 | 0.706 | 0.31 | 0.96 | 0.91 | MHC class 2 HLA-DR1 / Staphylococcus enterotoxin C3 |
| **1KTZ** | OR | Rigid-body | 234 | 🔴 Incorrect | 0.075 | 0.653 | 0.090 | 1/25 | 0.196 | 9.41 | 45.64 | 0.17 | TGF-β / TGF-β receptor |
| **1KXP** | OX | Rigid-body | 833 | 🟢 High | 0.870 | 0.881 | 0.870 | 25/25 | 0.950 | 0.66 | 1.48 | 0.80 | Actin / Vitamin D binding protein |
| **1LFD** | OG | Medium | 254 | 🟢 High | 0.890 | 0.892 | 0.869 | 25/25 | 0.538 | 0.67 | 1.06 | 0.85 | Ras / RalGDS Ras-interacting domain |
| **1M10** | ER | Medium | 498 | 🟢 High | 0.811 | 0.840 | 0.809 | 25/25 | 0.596 | 0.95 | 1.56 | 0.75 | Von willebrand factor dom. A1 / Glycoprotein IB-α |
| **1M27** | OX | Rigid-body | 176 | 🔵 Medium | 0.764 | 0.813 | 0.698 | 22/25 | 0.519 | 1.57 | 3.67 | 0.83 | SAP-SLAM Complex / Fyn kinase SH3 domain |
| **1MAH** | EI | Rigid-body | 604 | 🔴 Incorrect | 0.011 | 0.470 | 0.047 | 1/25 | 0.177 | 18.48 | 51.27 | 0.00 | Acetylcholinesterase / Fasciculin |
| **1ML0** | OR | Rigid-body | 840 | 🔴 Incorrect | 0.035 | 0.042 | 0.032 | 0/25 | 0.196 | 15.68 | 31.55 | 0.02 | Viral chemokine binding p. M3 / Chemokine Mcp1 |
| **1MLC** | AA | Rigid-body | 561 | 🔴 Incorrect | 0.039 | 0.052 | 0.040 | 0/25 | 0.604 | 12.59 | 24.97 | 0.00 | Fab44.1 / HEW lysozyme |
| **1MQ8** | OX | Medium | 468 | 🔵 Medium | 0.764 | 0.772 | 0.751 | 25/25 | 0.548 | 1.29 | 3.12 | 0.84 | ICAM-1 domain 1-2 / Integrin α-L I domain |
| **1N2C** | OX | Medium | 2604 | 🔵 Medium | 0.785 | 0.800 | 0.633 | 24/25 | 0.755 | 1.07 | 4.15 | 0.88 | Nitrogenase Mo-Fe protein / Nitrogenase Fe protein |
| **1NW9** | ER | Medium | 375 | 🔴 Incorrect | 0.025 | 0.036 | 0.019 | 0/25 | 0.198 | 15.89 | 35.78 | 0.01 | Capase-9 / BIR3-XIAP |
| **1OC0** | ER | Rigid-body | 430 | 🟢 High | 0.938 | 0.964 | 0.941 | 25/25 | 0.586 | 0.54 | 1.22 | 0.95 | Plasminogen activator inhibitor-1 / Vitronectin Somatom... |
| **1OFU** | OX | Rigid-body | 558 | 🟢 High | 0.851 | 0.875 | 0.845 | 25/25 | 0.664 | 0.80 | 2.21 | 0.84 | SulA (PA3008) / Cell division protein FtsZ |
| **1OPH** | EI | Rigid-body | 637 | 🔵 Medium | 0.670 | 0.673 | 0.639 | 25/25 | 0.789 | 1.84 | 4.82 | 0.85 | α-1-antitrypsin / Trypsinogen |
| **1OYV** | EI | Rigid-body | 397 | 🔴 Incorrect | 0.030 | 0.500 | 0.048 | 1/25 | 0.595 | 15.38 | 28.94 | 0.00 | Subtilisin Carlsberg / Two-headed tomato inhibitor-II |
| **1PPE** | EI | Rigid-body | 252 | 🟢 High | 0.940 | 0.949 | 0.940 | 25/25 | 0.933 | 0.45 | 1.19 | 0.91 | Bovine trypsin / CMTI-1 squash inhibitor |
| **1PVH** | OR | Rigid-body | 370 | 🟢 High | 0.951 | 0.958 | 0.939 | 25/25 | 0.600 | 0.48 | 0.99 | 0.96 | IL6 receptor β chain D2-D3 domains / Leukemia inhibitor... |
| **1PXV** | EI | Difficult | 294 | 🔵 Medium | 0.751 | 0.857 | 0.815 | 25/25 | 0.675 | 1.58 | 2.25 | 0.84 | Cystein protease / Cystein protease inhibitor |
| **1QA9** | OX | Rigid-body | 197 | 🟢 High | 0.859 | 0.870 | 0.777 | 23/25 | 0.557 | 0.88 | 1.64 | 0.87 | CD2 / CD58 |
| **1R0R** | EI | Rigid-body | 325 | 🟢 High | 0.872 | 0.897 | 0.853 | 25/25 | 0.652 | 0.73 | 2.43 | 0.88 | Subtilisin carlsberg / OMTKY |
| **1R6Q** | ER | Medium | 249 | 🟢 High | 0.881 | 0.911 | 0.891 | 25/25 | 0.923 | 0.75 | 0.78 | 0.85 | Clp protease subunit ClpA / Clp protease adaptor protei... |
| **1R8S** | OG | Difficult | 367 | 🔵 Medium | 0.641 | 0.656 | 0.635 | 25/25 | 0.776 | 2.11 | 4.47 | 0.80 | Arf1 GTPase / Sec 7 domain |
| **1RKE** | OX | Difficult | 447 | 🔵 Medium | 0.500 | 0.510 | 0.493 | 25/25 | 0.793 | 4.78 | 3.12 | 0.53 | Vinculin head / Vinculin tail |
| **1RLB** | OX | Rigid-body | 682 | 🔵 Medium | 0.712 | 0.758 | 0.587 | 23/25 | 0.557 | 1.51 | 3.64 | 0.74 | Transthyretin / Retinol binding protein |
| **1RV6** | OR | Rigid-body | 302 | 🔵 Medium | 0.705 | 0.766 | 0.724 | 25/25 | 0.664 | 1.39 | 3.35 | 0.71 | PIGF receptor binding domain / Flt1 protein domain 2 |
| **1S1Q** | OX | Rigid-body | 221 | 🟢 High | 0.914 | 0.914 | 0.905 | 25/25 | 0.731 | 0.55 | 1.22 | 0.88 | UEV domain / Ubiquitin |
| **1S78** | AA | Rigid-body | 1064 | 🔴 Incorrect | 0.009 | 0.011 | 0.008 | 0/25 | 0.387 | 17.12 | 61.93 | 0.00 | pertuzumab (Perjeta) / ErbB2 |
| **1SBB** | OR | Rigid-body | 477 | 🔴 Incorrect | 0.007 | 0.015 | 0.007 | 0/25 | 0.179 | 18.71 | 72.80 | 0.00 | T-cell receptor β / Staphylococcus enterotoxin B |
| **1SYX** | OX | Medium | 228 | 🟢 High | 0.921 | 0.932 | 0.903 | 25/25 | 0.772 | 0.56 | 0.98 | 0.90 | Spliceosomal U5 15 kDa protein / CD2 receptor binding p... |
| **1T6B** | OR | Rigid-body | 924 | 🔴 Incorrect | 0.003 | 0.012 | 0.004 | 0/25 | 0.368 | 32.23 | 101.05 | 0.00 | Anthrax protective antigen / Anthrax toxin receptor |
| **1TMQ** | EI | Rigid-body | 588 | 🔴 Incorrect | 0.050 | 0.763 | 0.058 | 1/25 | 0.128 | 12.12 | 21.73 | 0.00 | alpha-amylase / RAGI inhibitor |
| **1UDI** | EI | Rigid-body | 327 | 🔵 Medium | 0.782 | 0.827 | 0.757 | 24/25 | 0.598 | 1.00 | 1.71 | 0.69 | Uracyl-DNA glycosylase / Glycosylase inhibitor |
| **1US7** | ER | Rigid-body | 479 | 🔵 Medium | 0.690 | 0.734 | 0.685 | 25/25 | 0.715 | 1.21 | 8.21 | 0.94 | Heat shock protein 82 N-ter domain / HSP 90 co-chaperon... |
| **1VFB** | AA | Rigid-body | 352 | 🔴 Incorrect | 0.029 | 0.049 | 0.022 | 0/25 | 0.521 | 8.66 | 33.86 | 0.00 | Fv D1.3 / HEW lysozyme |
| **1WDW** | ER | Rigid-body | 1018 | 🔵 Medium | 0.779 | 0.793 | 0.775 | 25/25 | 0.868 | 1.16 | 1.74 | 0.75 | Tryptophan synthase β chain 1 / Tryptophan synthase α c... |
| **1WEJ** | AA | Rigid-body | 542 | 🟢 High | 0.810 | 0.889 | 0.716 | 24/25 | 0.719 | 0.68 | 5.33 | 0.88 | Fab E8 / Cytochrome C |
| **1WQ1** | OG | Medium | 500 | 🟢 High | 0.817 | 0.842 | 0.817 | 25/25 | 0.931 | 0.85 | 1.38 | 0.74 | Ras GTPase / Ras GAP |
| **1XD3** | OX | Rigid-body | 305 | 🟢 High | 0.906 | 0.912 | 0.905 | 25/25 | 0.858 | 0.58 | 0.87 | 0.85 | UCH-L3 / Ubiquitin |
| **1XQS** | OX | Medium | 471 | 🟢 High | 0.885 | 0.901 | 0.888 | 25/25 | 0.918 | 0.59 | 2.62 | 0.87 | HspBP1 / Hsp70 ATPase domain |
| **1XU1** | OR | Rigid-body | 456 | 🟢 High | 0.812 | 0.897 | 0.795 | 25/25 | 0.595 | 0.88 | 2.40 | 0.77 | TNF domain of APRIL / TNF receptor superfamily member 1... |
| **1Y64** | OX | Difficult | 818 | 🔵 Medium | 0.614 | 0.658 | 0.613 | 24/25 | 0.802 | 2.41 | 3.58 | 0.67 | Actin / BNI1 protein |
| **1YVB** | EI | Rigid-body | 352 | 🟢 High | 0.899 | 0.926 | 0.910 | 25/25 | 0.721 | 0.71 | 2.24 | 0.91 | Falcipain 2 / Cystatin |
| **1Z0K** | OG | Rigid-body | 241 | 🔵 Medium | 0.795 | 0.823 | 0.761 | 24/25 | 0.571 | 1.20 | 1.97 | 0.82 | Rab4A GTPase / RAB4 binding domain of Rabenosyn |
| **1Z5Y** | ES | Rigid-body | 292 | 🔵 Medium | 0.742 | 0.764 | 0.712 | 25/25 | 0.731 | 1.30 | 4.42 | 0.87 | N-term of DsbD / E.coli CCMG protein |
| **1ZHH** | OR | Rigid-body | 586 | 🔴 Incorrect | 0.022 | 0.481 | 0.073 | 3/25 | 0.519 | 16.04 | 34.38 | 0.00 | Autoinducer 2-binding periplasmic protein LuxP / Autoin... |
| **1ZHI** | OX | Rigid-body | 363 | 🟢 High | 0.900 | 0.913 | 0.900 | 25/25 | 0.783 | 0.59 | 2.26 | 0.88 | BAH domain of Orc1 / Sir Orc-interaction domain |
| **1ZLI** | EI | Difficult | 384 | 🟢 High | 0.891 | 0.910 | 0.890 | 25/25 | 0.759 | 0.69 | 0.67 | 0.85 | Carboxypeptidase B / Tick carboxypeptidase inhibitor |
| **1ZM4** | ES | Medium | 1049 | 🟡 Acceptable | 0.383 | 0.433 | 0.372 | 24/25 | 0.719 | 1.96 | 28.93 | 0.70 | Elongation factor 2 / Diphtheria toxin A catalytic domain |
| **2A1A** | ES | Rigid-body | 459 | 🔵 Medium | 0.791 | 0.792 | 0.763 | 25/25 | 0.615 | 1.08 | 3.23 | 0.84 | Eukayotic translation initiation  factor 2-alpha kinase... |
| **2A5T** | OX | Rigid-body | 576 | 🟢 High | 0.891 | 0.918 | 0.884 | 25/25 | 0.828 | 0.75 | 1.44 | 0.94 | NMDA receptor R1-4A subunit ligand-binding core / NMDA ... |
| **2A9K** | ES | Rigid-body | 410 | 🔴 Incorrect | 0.011 | 0.013 | 0.011 | 0/25 | 0.371 | 15.38 | 55.58 | 0.00 | Ras-related protein Ral-A / Mono-ADP-ribosyltransferase C3 |
| **2ABZ** | EI | Rigid-body | 376 | 🟢 High | 0.896 | 0.905 | 0.891 | 25/25 | 0.633 | 0.54 | 1.60 | 0.81 | Carboxypeptidase A1 / Leech carboxypeptidase inhibitor |
| **2AJF** | OR | Rigid-body | 777 | 🔴 Incorrect | 0.007 | 0.021 | 0.007 | 0/25 | 0.114 | 23.32 | 75.58 | 0.00 | ACE2 / SARS spike protein receptor binding domain |
| **2AYO** | ER | Rigid-body | 480 | 🟢 High | 0.831 | 0.838 | 0.831 | 25/25 | 0.945 | 1.09 | 0.59 | 0.85 | Ubiquitin carboxyl-terminal hydrolase 14 / Ubiquitin |
| **2B42** | EI | Rigid-body | 566 | 🟢 High | 0.885 | 0.930 | 0.855 | 24/25 | 0.523 | 0.64 | 1.27 | 0.86 | Xylanase / Xylanase inhibitor |
| **2B4J** | OX | Rigid-body | 430 | 🟢 High | 0.947 | 0.966 | 0.852 | 23/25 | 0.647 | 0.40 | 1.75 | 0.95 | Integrase (HIV-1) / PC4 and SFRS1 interacting protein |
| **2BTF** | OX | Rigid-body | 515 | 🟢 High | 0.901 | 0.923 | 0.907 | 25/25 | 0.910 | 0.65 | 1.00 | 0.87 | Actin / Profilin |
| **2C0L** | OX | Difficult | 427 | 🟢 High | 0.813 | 0.884 | 0.839 | 25/25 | 0.749 | 0.93 | 3.94 | 0.90 | PTS1 and TRP region of PEX5 / SCP2 |
| **2CFH** | OX | Medium | 352 | 🔵 Medium | 0.658 | 0.672 | 0.657 | 25/25 | 0.925 | 1.78 | 2.80 | 0.67 | BET3 / TPC6 |
| **2DD8** | AA | Medium | 660 | 🔴 Incorrect | 0.029 | 0.077 | 0.030 | 0/25 | 0.404 | 13.95 | 31.17 | 0.00 | m396 / SARS spike |
| **2FD6** | AA | Rigid-body | 703 | 🟢 High | 0.810 | 0.902 | 0.799 | 25/25 | 0.722 | 0.52 | 4.74 | 0.95 | Plasminogen receptor antibody / Plasminogen activator r... |
| **2FJG** | AA | Difficult | 645 | 🔴 Incorrect | 0.048 | 0.051 | 0.038 | 0/25 | 0.496 | 10.23 | 35.22 | 0.06 | G6 / VEGF |
| **2FJU** | OG | Rigid-body | 977 | 🟡 Acceptable | 0.431 | 0.469 | 0.428 | 25/25 | 0.772 | 2.62 | 11.38 | 0.69 | Phospholipase β 2 / Rac GTPase |
| **2G77** | OG | Rigid-body | 608 | 🟢 High | 0.879 | 0.902 | 0.884 | 25/25 | 0.846 | 0.68 | 1.35 | 0.83 | GTPase-activating protein GYP1 / Ras-related protein Ra... |
| **2GAF** | ER | Rigid-body | 766 | 🔵 Medium | 0.789 | 0.833 | 0.802 | 25/25 | 0.850 | 0.99 | 2.71 | 0.76 | Poly(A) polymerase VP55 / Vaccinia protein VP39 |
| **2GTP** | OG | Rigid-body | 468 | 🟢 High | 0.896 | 0.921 | 0.896 | 25/25 | 0.907 | 0.72 | 1.61 | 0.89 | Alpha-1 subunit Guanine nucleotide-binding protein G(I)... |
| **2H7V** | OG | Medium | 491 | 🔵 Medium | 0.784 | 0.798 | 0.774 | 25/25 | 0.822 | 1.10 | 3.93 | 0.87 | Rac GTPase / YpkA |
| **2HLE** | OR | Rigid-body | 326 | 🟢 High | 0.811 | 0.840 | 0.784 | 25/25 | 0.644 | 1.18 | 2.40 | 0.89 | Ephrin B4 receptor / Ephrin B2 ectodomain |
| **2HQS** | OX | Rigid-body | 533 | 🟢 High | 0.877 | 0.885 | 0.876 | 25/25 | 0.874 | 0.73 | 1.72 | 0.83 | TolB / Pal |
| **2HRK** | OX | Medium | 329 | 🟢 High | 0.920 | 0.929 | 0.920 | 25/25 | 0.931 | 0.50 | 0.91 | 0.85 | Glutamyl-t-RNA synthetase / GU-4 nucleic binding protein |
| **2I25** | AS | Rigid-body | 250 | 🔴 Incorrect | 0.011 | 0.061 | 0.013 | 0/25 | 0.098 | 20.83 | 50.37 | 0.00 | Shark single domain antigen receptor / Lysozyme |
| **2I9B** | OR | Difficult | 424 | 🔵 Medium | 0.679 | 0.714 | 0.667 | 25/25 | 0.768 | 1.62 | 5.03 | 0.82 | Urokinase plasminogen activator surface receptor / Urok... |
| **2IDO** | ES | Difficult | 269 | 🟢 High | 0.904 | 0.931 | 0.918 | 25/25 | 0.899 | 0.65 | 1.22 | 0.89 | DNA polymerase III ε exonuclease domain / HOT protein (... |
| **2J0T** | EI | Rigid-body | 296 | 🟢 High | 0.898 | 0.904 | 0.853 | 24/25 | 0.557 | 0.69 | 2.22 | 0.93 | MMP1 Intersitial collagenase / Metalloproteinase inhibi... |
| **2J7P** | OX | Difficult | 577 | 🟢 High | 0.892 | 0.905 | 0.892 | 25/25 | 0.922 | 0.67 | 1.58 | 0.90 | SRP GTPase Ffh / Cell division protein FtsY |
| **2MTA** | ES | Rigid-body | 603 | 🟡 Acceptable | 0.457 | 0.619 | 0.457 | 21/25 | 0.558 | 2.26 | 5.53 | 0.36 | Methylamine dehydrogenase / Amicyanin |
| **2NZ8** | ER | Medium | 490 | 🟢 High | 0.891 | 0.902 | 0.891 | 25/25 | 0.951 | 0.78 | 1.12 | 0.93 | Rac GTPase / DH/PH domain of TRIO |
| **2O3B** | EI | Difficult | 377 | 🟢 High | 0.948 | 0.948 | 0.930 | 25/25 | 0.584 | 0.46 | 1.35 | 0.96 | NucA nuclease / NuiA nuclease inhibitor |
| **2O8V** | ES | Rigid-body | 380 | 🟡 Acceptable | 0.316 | 0.325 | 0.313 | 25/25 | 0.858 | 7.80 | 6.02 | 0.24 | PAPS reductase / Thioredoxin |
| **2OOB** | ES | Rigid-body | 128 | 🔴 Incorrect | 0.017 | 0.019 | 0.018 | 0/25 | 0.149 | 13.31 | 42.18 | 0.00 | Ubiquitin ligase / Ubiquitin |
| **2OOR** | ER | Rigid-body | 942 | 🟢 High | 0.885 | 0.893 | 0.808 | 25/25 | 0.824 | 0.57 | 2.54 | 0.89 | NAD(P) transhydrogenase subunit α part 1 / NAD(P) trans... |
| **2OT3** | ER | Difficult | 444 | 🔵 Medium | 0.778 | 0.803 | 0.781 | 25/25 | 0.858 | 1.29 | 1.86 | 0.75 | Rab21 GTPase / Rabex-5 VPS9 domain |
| **2OUL** | EI | Rigid-body | 351 | 🟢 High | 0.923 | 0.940 | 0.892 | 24/25 | 0.684 | 0.51 | 1.96 | 0.92 | Falcipain 2 / Chagasin |
| **2OZA** | OX | Medium | 722 | 🔴 Incorrect | 0.182 | 0.293 | 0.188 | 3/25 | 0.826 | 9.20 | 21.52 | 0.38 | MAP kinase 14 / MAP kinase-activated protein kinase 2 |
| **2PCC** | ES | Rigid-body | 404 | 🟢 High | 0.860 | 0.915 | 0.888 | 25/25 | 0.663 | 0.65 | 2.08 | 0.79 | Cyt C peroxidase / Cytochrome C |
| **2SIC** | EI | Rigid-body | 382 | 🟢 High | 0.942 | 0.942 | 0.911 | 25/25 | 0.735 | 0.53 | 1.26 | 0.96 | Subtilisin / Streptomyces subtilisin inhibitor |
| **2SNI** | EI | Rigid-body | 358 | 🟢 High | 0.802 | 0.838 | 0.803 | 25/25 | 0.676 | 1.10 | 2.67 | 0.84 | Subtilisin / Chymotrypsin inhibitor 2 |
| **2UUY** | EI | Rigid-body | 275 | 🟢 High | 0.921 | 0.926 | 0.900 | 25/25 | 0.761 | 0.43 | 2.71 | 0.93 | Trypsin / Tryptase inhibitor from tick |
| **2VDB** | OX | Rigid-body | 634 | 🟢 High | 0.911 | 0.921 | 0.911 | 25/25 | 0.968 | 0.55 | 3.14 | 0.97 | Serum albumin / Peptostreptococcal albumin-binding protein |
| **2VIS** | AA | Rigid-body | 713 | 🔴 Incorrect | 0.037 | 0.236 | 0.039 | 1/25 | 0.405 | 11.24 | 36.26 | 0.03 | Fab / Flu virus hemagglutinin |
| **2VXT** | AA | Rigid-body | 587 | 🔵 Medium | 0.751 | 0.786 | 0.762 | 25/25 | 0.837 | 1.42 | 4.58 | 0.79 | Murine reference antibody 125-2H FAB / Interleukin-18 |
| **2W9E** | AA | Rigid-body | 540 | 🔴 Incorrect | 0.124 | 0.134 | 0.126 | 0/25 | 0.659 | 6.16 | 24.57 | 0.20 | ICSM 18 FAB fragment / Prion protein fragment |
| **2X9A** | OR | Rigid-body | 201 | 🟢 High | 0.946 | 0.953 | 0.940 | 25/25 | 0.835 | 0.44 | 0.97 | 0.93 | TolA C-terminal domain / G3P TolA binding domain |
| **2YVJ** | ER | Rigid-body | 517 | 🟡 Acceptable | 0.364 | 0.402 | 0.368 | 25/25 | 0.630 | 2.58 | 11.86 | 0.50 | Ferredoxin reductase BPHA4 / Biphenyl dioxygenase ferre... |
| **2Z0E** | ER | Medium | 486 | 🟢 High | 0.835 | 0.854 | 0.832 | 25/25 | 0.844 | 0.90 | 3.12 | 0.91 | Cysteine protease Atg4B / Microtubule-associated protei... |
| **3A4S** | EI | Rigid-body | 242 | 🟢 High | 0.826 | 0.852 | 0.835 | 25/25 | 0.679 | 0.96 | 2.75 | 0.84 | SUMO-conjugating enzyme UBC9 / NFATC2-interacting prote... |
| **3AAA** | OX | Medium | 686 | 🟢 High | 0.861 | 0.877 | 0.864 | 25/25 | 0.890 | 0.80 | 2.23 | 0.89 | Actin capping protein / Myotrophin |
| **3AAD** | OX | Difficult | 450 | 🔴 Incorrect | 0.024 | 0.032 | 0.023 | 0/25 | 0.600 | 19.14 | 41.47 | 0.03 | Double bromodomain / Histone chaperone ASF1 |
| **3BIW** | OX | Rigid-body | 817 | 🔴 Incorrect | 0.017 | 0.039 | 0.024 | 0/25 | 0.266 | 19.60 | 39.00 | 0.00 | Neuroligin-1 / Neuroligin-1-beta |
| **3BP8** | OX | Rigid-body | 887 | 🟡 Acceptable | 0.260 | 0.486 | 0.330 | 19/25 | 0.574 | 5.04 | 10.59 | 0.31 | Mlc transcription regulator / PTS glucose-specific enzy... |
| **3BX7** | OX | Medium | 302 | 🔵 Medium | 0.581 | 0.599 | 0.526 | 23/25 | 0.390 | 2.13 | 4.30 | 0.62 | Lipocalin 2 / CTLA-4 extracellular domain |
| **3CPH** | OG | Medium | 664 | 🟡 Acceptable | 0.335 | 0.353 | 0.325 | 25/25 | 0.600 | 3.21 | 8.50 | 0.33 | Rab GDP-dissociation inhibitor / Ras-related protein Sec4 |
| **3D5S** | OX | Rigid-body | 362 | 🟢 High | 0.849 | 0.864 | 0.848 | 25/25 | 0.590 | 0.76 | 1.10 | 0.78 | Complement C3d fragment / Fibrinogen-binding protein C-... |
| **3DAW** | OX | Medium | 541 | 🔵 Medium | 0.790 | 0.802 | 0.775 | 25/25 | 0.879 | 1.11 | 2.77 | 0.80 | Alpha actin / Twinfilin-1 C-terminal domain |
| **3EO1** | AA | Medium | 664 | 🔵 Medium | 0.754 | 0.854 | 0.759 | 25/25 | 0.597 | 1.12 | 5.57 | 0.91 | GC-1008  FAB fragment / Transforming Growth Factor-Beta 3 |
| **3EOA** | AA | Rigid-body | 615 | 🔴 Incorrect | 0.033 | 0.048 | 0.034 | 0/25 | 0.546 | 14.11 | 27.57 | 0.00 | Efalizumab FAB fragment / Integrin alpha-L I domain |
| **3F1P** | OX | Difficult | 238 | 🔴 Incorrect | 0.011 | 0.012 | 0.012 | 0/25 | 0.744 | 16.19 | 52.09 | 0.00 | HIF2 alpha C-terminal PAS domain / ARNT C-terminal PAS ... |
| **3FN1** | ER | Difficult | 265 | 🟢 High | 0.904 | 0.906 | 0.890 | 25/25 | 0.601 | 0.70 | 1.23 | 0.91 | UQ_con domain from NEDD8-conjugating enzyme UBE2F / NED... |
| **3G6D** | AA | Medium | 555 | 🟢 High | 0.804 | 0.814 | 0.681 | 25/25 | 0.686 | 0.85 | 3.41 | 0.80 | CNTO607 FAB / Interleukin-13 |
| **3H11** | ER | Difficult | 815 | 🔴 Incorrect | 0.222 | 0.754 | 0.330 | 11/25 | 0.571 | 15.30 | 36.44 | 0.61 | Caspase-8 / c-FLIPL protease-like domain |
| **3H2V** | OX | Rigid-body | 262 | 🔴 Incorrect | 0.009 | 0.011 | 0.009 | 0/25 | 0.122 | 22.09 | 57.51 | 0.00 | Vinculin tail domain / Raver1 RRM1 domain |
| **3HI6** | AA | Medium | 612 | 🔴 Incorrect | 0.042 | 0.138 | 0.045 | 0/25 | 0.513 | 13.16 | 25.52 | 0.01 | AL-57 FAB fragment / Integrin alpha-L I domain |
| **3HMX** | AA | Rigid-body | 943 | 🔵 Medium | 0.789 | 0.844 | 0.783 | 25/25 | 0.551 | 0.91 | 4.70 | 0.87 | Ustekinumab FAB / Interleukin-12 |
| **3K75** | ER | Rigid-body | 441 | 🟢 High | 0.925 | 0.938 | 0.925 | 25/25 | 0.876 | 0.46 | 1.51 | 0.93 | DNA polymerase beta / Reduced XRCC1, N-terminal domain |
| **3L5W** | AA | Medium | 557 | 🔵 Medium | 0.734 | 0.853 | 0.754 | 25/25 | 0.766 | 0.72 | 10.79 | 1.00 | C836 FAB / Interleukin-13 |
| **3L89** | OR | Difficult | 729 | 🟢 High | 0.904 | 0.910 | 0.789 | 23/25 | 0.674 | 0.64 | 1.31 | 0.89 | Ad21 fiber knob / CD46 SCR1 and SCR2 domains |
| **3LVK** | ER | Rigid-body | 928 | 🔵 Medium | 0.723 | 0.775 | 0.704 | 25/25 | 0.805 | 1.19 | 2.68 | 0.58 | Cysteine desulfurase IscS / Sulfurtransferase tusA |
| **3MJ9** | AA | Rigid-body | 704 | 🔴 Incorrect | 0.086 | 0.086 | 0.027 | 0/25 | 0.396 | 7.22 | 31.15 | 0.14 | HL4E10 / JAML |
| **3MXW** | AA | Rigid-body | 603 | 🔴 Incorrect | 0.086 | 0.824 | 0.081 | 1/25 | 0.554 | 12.70 | 30.96 | 0.17 | Anti-Shh 5E1 chimera FAB fragment / Sonic Hedgehog N-te... |
| **3P57** | OX | Rigid-body | 292 | 🔴 Incorrect | 0.026 | 0.046 | 0.021 | 0/25 | 0.394 | 12.17 | 42.78 | 0.03 | MEF2A / p300 TAZ2 domain |
| **3PC8** | ER | Rigid-body | 186 | 🟢 High | 0.852 | 0.893 | 0.851 | 25/25 | 0.768 | 0.84 | 3.04 | 0.92 | DNA repair protein XRCC1 / DNA ligase III-alpha BRCT do... |
| **3R9A** | OR | Medium | 1116 | 🔵 Medium | 0.512 | 0.587 | 0.531 | 25/25 | 0.777 | 1.46 | 10.25 | 0.61 | Alanine-glyoxylate aminotransferase / PEX5P TPR repeat ... |
| **3RJQ** | AA | Medium | 525 | 🔴 Incorrect | 0.010 | 0.052 | 0.019 | 0/25 | 0.100 | 17.90 | 55.48 | 0.00 | A12 / C1086 HIV gp120 |
| **3RVW** | AA | Rigid-body | 689 | 🔴 Incorrect | 0.006 | 0.106 | 0.010 | 0/25 | 0.457 | 13.22 | 105.63 | 0.00 | 4C1 FAB / DER P 1 allergen |
| **3S9D** | OR | Medium | 367 | 🟢 High | 0.886 | 0.887 | 0.854 | 25/25 | 0.680 | 0.86 | 1.22 | 0.93 | IFNAR2 / IFNa2 |
| **3SE8** | AA | Rigid-body | 795 | 🟢 High | 0.872 | 0.906 | 0.873 | 25/25 | 0.851 | 0.62 | 4.32 | 0.94 | VRC03 / HIV 93TH057 gp120 |
| **3SGQ** | EI | Rigid-body | 236 | 🟢 High | 0.931 | 0.955 | 0.927 | 25/25 | 0.615 | 0.53 | 1.78 | 0.94 | Streptogrisin B / Ovomucoid inhibitor third domain |
| **3SZK** | OX | Medium | 451 | 🔴 Incorrect | 0.042 | 0.046 | 0.037 | 0/25 | 0.519 | 13.47 | 23.83 | 0.00 | MetHaemoglobin / ISDH-N1 |
| **3U7Y** | AA | Rigid-body | 800 | 🟢 High | 0.852 | 0.881 | 0.825 | 25/25 | 0.816 | 0.74 | 1.88 | 0.84 | NIH45-46 / HIV 93TH057 gp120 |
| **3V6Z** | AA | Medium | 602 | 🔴 Incorrect | 0.030 | 0.040 | 0.031 | 0/25 | 0.526 | 14.84 | 28.86 | 0.00 | FAB E6 / Capsid protein assembly domain |
| **3VLB** | EI | Rigid-body | 635 | 🟢 High | 0.942 | 0.943 | 0.920 | 25/25 | 0.745 | 0.52 | 0.81 | 0.94 | EDGP / Xyloglucan-specific endo-beta-1,4-glucanase A |
| **3WD5** | AA | Rigid-body | 903 | 🟢 High | 0.876 | 0.878 | 0.737 | 24/25 | 0.533 | 0.73 | 1.05 | 0.84 | adalimumab (Humira) / TNFalpha |
| **4CPA** | EI | Rigid-body | 345 | 🟢 High | 0.892 | 0.918 | 0.905 | 25/25 | 0.912 | 0.71 | 2.83 | 0.98 | Carboxypeptidase A / Potato carboxypeptidase inhibitor |
| **4DN4** | AA | Rigid-body | 520 | 🔵 Medium | 0.650 | 0.812 | 0.657 | 25/25 | 0.783 | 1.58 | 5.28 | 0.74 | CNTO888 FAB / MCP-1 |
| **4DW2** | AA | Difficult | 673 | 🔴 Incorrect | 0.035 | 0.081 | 0.043 | 0/25 | 0.460 | 11.80 | 60.30 | 0.07 | mAb-112 / uPA |
| **4ETQ** | AA | Medium | 702 | 🔵 Medium | 0.514 | 0.551 | 0.416 | 23/25 | 0.587 | 1.43 | 11.16 | 0.64 | LA5 / vaccinia D8L IMV |
| **4FP8** | AA | Rigid-body | 733 | 🔴 Incorrect | 0.028 | 0.150 | 0.042 | 0/25 | 0.463 | 8.98 | 42.39 | 0.02 | C05 / influenza H3 HA |
| **4FQI** | AA | Rigid-body | 1979 | 🟢 High | 0.843 | 0.943 | 0.866 | 25/25 | 0.640 | 0.50 | 4.10 | 1.00 | CR9114 FAB / H5N1 influenza virus hemagglutinin |
| **4FZA** | ER | Medium | 611 | 🔵 Medium | 0.727 | 0.746 | 0.725 | 25/25 | 0.926 | 1.21 | 5.42 | 0.84 | MO25 alpha / Serine/threonine-protein kinase MST4 |
| **4G6J** | AA | Rigid-body | 588 | 🟢 High | 0.816 | 0.892 | 0.840 | 25/25 | 0.788 | 0.84 | 4.42 | 0.90 | Canakinumab antibody fragment / Interleukin-1 beta |
| **4G6M** | AA | Rigid-body | 583 | 🔴 Incorrect | 0.047 | 0.903 | 0.151 | 4/25 | 0.539 | 10.21 | 23.40 | 0.00 | Gevokizumab antibody fragment / Interleukin-1 beta |
| **4GAM** | ER | Difficult | 2313 | 🟢 High | 0.815 | 0.845 | 0.825 | 25/25 | 0.816 | 0.89 | 1.54 | 0.73 | Methane monooxygenase hydroxylase / Methane monooxygena... |
| **4GXU** | AA | Rigid-body | 1969 | 🔴 Incorrect | 0.046 | 0.152 | 0.054 | 0/25 | 0.351 | 13.23 | 39.68 | 0.08 | 1F1 antibody / 1918 H1 Hemagglutinin |
| **4H03** | ES | Rigid-body | 793 | 🔴 Incorrect | 0.022 | 0.322 | 0.067 | 4/25 | 0.231 | 19.42 | 33.58 | 0.00 | Iota toxin component IA / Alpha actin |
| **4HX3** | EI | Rigid-body | 362 | 🔵 Medium | 0.797 | 0.891 | 0.747 | 24/25 | 0.651 | 0.91 | 2.95 | 0.78 | Neutral proteinase inhibitor ScNPI / Zinc endoprotease |
| **4IZ7** | EI | Medium | 453 | 🔵 Medium | 0.700 | 0.731 | 0.694 | 25/25 | 0.767 | 1.34 | 3.22 | 0.67 | Non-phosphorylated ERK / PEA-15 Death Effector Domain |
| **4JCV** | OX | Medium | 1229 | 🔵 Medium | 0.573 | 0.592 | 0.563 | 25/25 | 0.559 | 1.56 | 7.38 | 0.70 | Recombinational repair protein RecR / DNA repair protei... |
| **4LW4** | ES | Medium | 958 | 🔵 Medium | 0.603 | 0.620 | 0.566 | 25/25 | 0.874 | 2.33 | 2.90 | 0.60 | Cysteine desulfurase CsdA / Cysteine desulfuration prot... |
| **4M3K** | AS | Medium | 399 | 🔴 Incorrect | 0.014 | 0.014 | 0.012 | 0/25 | 0.157 | 15.78 | 46.91 | 0.00 | cAb-H7S / B. licheniformis beta-lactamase |
| **4M5Z** | AA | Rigid-body | 670 | 🟢 High | 0.823 | 0.871 | 0.831 | 25/25 | 0.713 | 0.96 | 2.98 | 0.85 | 5J8 / influenza H1N1 HA1 |
| **4M76** | OR | Rigid-body | 496 | 🟢 High | 0.834 | 0.886 | 0.848 | 25/25 | 0.666 | 0.85 | 2.53 | 0.82 | C3D / Integrin alpha-M CD11B A-domain |
| **4POU** | AS | Medium | 246 | 🔴 Incorrect | 0.010 | 0.021 | 0.011 | 0/25 | 0.095 | 16.15 | 57.51 | 0.00 | VHHmetal / bovine RNase A |
| **4Y7M** | AS | Rigid-body | 424 | 🔴 Incorrect | 0.004 | 0.023 | 0.007 | 0/25 | 0.137 | 35.55 | 88.65 | 0.00 | nb25 / E coli TssM CTD |
| **5C7X** | AA | Difficult | 574 | 🔵 Medium | 0.519 | 0.759 | 0.537 | 25/25 | 0.715 | 1.41 | 16.64 | 0.77 | MOR04357 / GM-CSF |
| **5CBA** | AA | Medium | 347 | 🔵 Medium | 0.679 | 0.747 | 0.696 | 25/25 | 0.712 | 1.48 | 3.34 | 0.67 | 3B4 scFv / CXCL13 |
| **5E5M** | AS | Medium | 246 | 🔴 Incorrect | 0.012 | 0.016 | 0.013 | 0/25 | 0.200 | 13.17 | 53.57 | 0.00 | H11 / mouse CTLA-4 |
| **5GRJ** | AA | Rigid-body | 451 | 🟢 High | 0.822 | 0.861 | 0.834 | 25/25 | 0.524 | 0.85 | 2.45 | 0.79 | avelumab scFv (Bavencio) / PD-L1 |
| **5HGG** | AS | Medium | 374 | 🔴 Incorrect | 0.008 | 0.293 | 0.030 | 1/25 | 0.092 | 20.41 | 62.46 | 0.00 | Nb4 / uPA |
| **5HYS** | AA | Medium | 900 | 🔴 Incorrect | 0.008 | 0.161 | 0.021 | 0/25 | 0.324 | 24.74 | 58.19 | 0.00 | omalizumab (Xolair) / IgE-Fc3-4 |
| **5JMO** | AS | Rigid-body | 599 | 🔴 Incorrect | 0.004 | 0.035 | 0.006 | 0/25 | 0.186 | 33.38 | 84.23 | 0.00 | Nb14 / Furin |
| **5KOV** | AA | Medium | 958 | 🔴 Incorrect | 0.029 | 0.169 | 0.038 | 0/25 | 0.242 | 10.01 | 44.22 | 0.03 | PL-2 scFv / astrovirus 2 capsid protein spike domain |
| **5O14** | AA | Rigid-body | 709 | 🔴 Incorrect | 0.009 | 0.057 | 0.015 | 0/25 | 0.451 | 11.97 | 89.31 | 0.00 | 1A12 / Neisseria meningitidis fHbp |
| **5O1R** | AA | Rigid-body | 605 | 🟢 High | 0.846 | 0.867 | 0.843 | 25/25 | 0.860 | 0.87 | 2.28 | 0.86 | 5H2 / Neisseria meningitidis NHBA |
| **5SV3** | AS | Rigid-body | 329 | 🔴 Incorrect | 0.136 | 0.144 | 0.133 | 0/25 | 0.460 | 5.92 | 14.39 | 0.09 | A3C8 / Ricin |
| **5VNW** | AS | Medium | 705 | 🔴 Incorrect | 0.003 | 0.003 | 0.003 | 0/25 | 0.345 | 30.20 | 98.57 | 0.00 | Nb.b201 / human serum albumin |
| **5WHK** | AA | Medium | 851 | 🟡 Acceptable | 0.348 | 0.643 | 0.424 | 25/25 | 0.554 | 2.15 | 24.11 | 0.56 | DX-2507 / FcRn-B2M |
| **5WK3** | AA | Rigid-body | 521 | 🔴 Incorrect | 0.155 | 0.182 | 0.158 | 0/25 | 0.673 | 5.69 | 12.16 | 0.06 | M116 / CCL17 |
| **5WUX** | AA | Rigid-body | 909 | 🔴 Incorrect | 0.089 | 0.102 | 0.078 | 0/25 | 0.407 | 7.23 | 16.90 | 0.01 | certolizumab (Cimzia) / TNFalpha |
| **5X0T** | AA | Rigid-body | 564 | 🟢 High | 0.902 | 0.933 | 0.917 | 25/25 | 0.779 | 0.74 | 1.78 | 0.94 | 6H8 / CD147 |
| **5Y9J** | AA | Rigid-body | 905 | 🔵 Medium | 0.594 | 0.781 | 0.524 | 23/25 | 0.569 | 1.04 | 7.93 | 0.57 | belimumab (Benlysta) / B lymphocyte stimulator |
| **6A0Z** | AA | Medium | 989 | 🔴 Incorrect | 0.139 | 0.172 | 0.076 | 0/25 | 0.341 | 4.86 | 23.84 | 0.20 | 13D4 / H5N1 hemagglutinin head |
| **6A77** | AA | Rigid-body | 523 | 🟢 High | 0.828 | 0.845 | 0.822 | 25/25 | 0.808 | 0.96 | 1.40 | 0.80 | B5209B / ROBO1 Ig5 |
| **6AL0** | AA | Medium | 622 | 🟡 Acceptable | 0.293 | 0.364 | 0.279 | 25/25 | 0.490 | 4.30 | 32.07 | 0.70 | NZ-1 / A. aeolicus site-2 protease homolog with PA tag ... |
| **6B0S** | AA | Rigid-body | 521 | 🔵 Medium | 0.674 | 0.921 | 0.768 | 25/25 | 0.719 | 0.52 | 17.87 | 0.92 | 1710 Fab fragment / circumsporozoite protein aTSR domain |
| **6BPC** | AA | Rigid-body | 798 | 🔴 Incorrect | 0.011 | 0.761 | 0.040 | 1/25 | 0.453 | 13.56 | 63.39 | 0.00 | 4F7 / Plasmodium vivax reticulocyte-binding protein 2b |
| **6CWG** | AS | Rigid-body | 405 | 🔴 Incorrect | 0.025 | 0.026 | 0.024 | 0/25 | 0.246 | 10.91 | 34.46 | 0.00 | A9 / Ricin |
| **6DBG** | AS | Rigid-body | 443 | 🔴 Incorrect | 0.048 | 0.281 | 0.083 | 3/25 | 0.179 | 9.52 | 25.67 | 0.02 | R303 / Listeria monocytogenes internalin B |
| **6EY6** | AS | Medium | 768 | 🔴 Incorrect | 0.002 | 0.024 | 0.010 | 0/25 | 0.377 | 45.21 | 114.01 | 0.00 | nb130 / P. gingivalis PorM |
| **6OC3** | AA | Rigid-body | 676 | 🔴 Incorrect | 0.042 | 0.044 | 0.043 | 0/25 | 0.550 | 13.14 | 27.96 | 0.03 | FluA-20 / H1 hemagglutinin head |
| **7CEI** | EI | Rigid-body | 293 | 🟢 High | 0.873 | 0.894 | 0.881 | 25/25 | 0.777 | 0.88 | 1.86 | 0.92 | Colicin E7 nuclease / Im7 immunity protein |
| **BAAD** | OX | Medium | 450 | 🔴 Incorrect | 0.009 | 0.025 | 0.010 | 0/25 | 0.600 | 17.68 | 61.74 | 0.00 | Double bromodomain / Histone chaperone ASF1 |
| **BOYV** | EI | Rigid-body | 397 | 🟢 High | 0.834 | 0.890 | 0.761 | 24/25 | 0.595 | 0.74 | 4.79 | 0.94 | Subtilisin Carlsberg / Two-headed tomato inhibitor-II |
| **BP57** | OX | Rigid-body | 292 | 🔴 Incorrect | 0.013 | 0.026 | 0.018 | 0/25 | 0.394 | 11.24 | 59.88 | 0.00 | MEF2A / p300 TAZ2 domain |
| **CP57** | OX | Rigid-body | 292 | 🔴 Incorrect | 0.111 | 0.337 | 0.207 | 15/25 | 0.394 | 7.66 | 20.21 | 0.14 | MEF2A / p300 TAZ2 domain |
