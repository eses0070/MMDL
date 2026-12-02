# 최종 SFT 모델 학습 및 MMMU Test 평가 보고서

팀 최테고 | 고은성 · 김석민 · 김현진  
기록 기준: 최종 공개 학습 및 평가 artifacts

## 1. 연구 목적 및 최종 결과

Qwen3-VL-4B-Instruct에 다양한 멀티모달 추론 데이터를 사용하여 LoRA SFT를 수행하고, NoWait 및 Ans-Prefix를 포함한 평가 구성으로 정확도와 생성 토큰 수를 측정하였다. 최종 평가는 MMMU Validation, MMMU Test 및 MMMU-Pro Standard Test(10 options)를 사용하였다.

| 평가 | Base (3407) | Base (42) | SFT (3407) | SFT (42) | SFT 평균 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMMU Validation | 62.56% | — | 62.44% | 61.78% | 62.11% |
| MMMU Test | 59.78% | — | 57.70% | — | — |
| MMMU-Pro Standard Test | 47.92% | 49.02% | 49.08% | 50.58% | 49.83% |

Base와 SFT의 평가 조건에는 생성 토큰 상한 및 NoWait 적용 여부의 차이가 있다. 따라서 아래 결과는 전체 평가 구성 간 비교이며, 순수 SFT 효과나 공식 벤치마크 점수로 해석하지 않는다. 기존 Base Validation은 별도 혼합 채점 결과이다.

## 2. 학습 데이터 구성

총 2,312개 문항을 사용하였다. 데이터셋별 문항 수를 고정하고, 확보 가능한 후보 중 상대적으로 적게 포함된 분야를 우선하여 선별하였다.

| 데이터셋 | 문항 수 | 비율 |
| --- | ---: | ---: |
| MMVistaReason | 1,327 | 57.40% |
| OpenMMReasoner | 489 | 21.15% |
| MMFineReason | 321 | 13.88% |
| TAT-DQA | 65 | 2.81% |
| BMMR | 65 | 2.81% |
| SpatialChain | 25 | 1.08% |
| VisReason | 20 | 0.87% |
| **합계** | **2,312** | **100%** |

MMFineReason 321문항은 검증된 압축 CoT를 사용하였다. 동일한 감사 기준으로 평균 CoT 길이는 3,659.70에서 824.41토큰으로 줄었다(약 77.5% 감소). 학습 문항의 순서, 질문, assistant target, source revision, sample ID 및 이미지 해시를 manifest에 저장하였다. 고유 디코딩 이미지 수는 2,273개이다. 저장소의 재현 안내에는 평가 데이터와 정규화 질문의 정확 일치 중복이 없다고 기록되어 있다. 이는 의미적 유사 문항까지 제거했음을 뜻하지 않는다.

| 주요 분야 | 문항 수 | 주요 분야 | 문항 수 |
| --- | ---: | --- | ---: |
| 수학 | 359 | 차트·시각 자료 | 359 |
| 공간 추론 | 163 | 화학 | 159 |
| 생물학 | 135 | 물리학 | 130 |
| 임상의학 | 125 | 기계공학 | 120 |
| 지리학 | 71 | 공학 | 63 |
| 인식 | 63 | 해부학 | 59 |
| 약학·보건 | 52 | 컴퓨터과학 | 49 |

전체 26개 분야의 분포는 [stats.json](../../experiments/sft_redesign/artifacts/dataset/stats.json)을 참조한다. 학습 분류와 평가 과목이 일대일 대응하지 않으며, 모든 분야가 동일한 비중은 아니다.

- [최종 학습 manifest](../../experiments/sft_redesign/artifacts/dataset/train.jsonl.gz)
- [데이터 검증 기록](../../experiments/sft_redesign/artifacts/dataset/verification.json)
- [이미지 및 manifest 복원 코드](../../code/sft/restore_dataset.py)

## 3. SFT 학습 설정

| 항목 | 설정 |
| --- | --- |
| Base 모델 | Qwen/Qwen3-VL-4B-Instruct |
| Model revision | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| GPU | RTX 4090 (24 GiB), 단일 GPU |
| Precision / Attention | BF16 / SDPA, 양자화 없음 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | Language attention q_proj, k_proj, v_proj, o_proj |
| Vision encoder / merger | Frozen |
| Epochs / optimizer steps | 2 / 578 |
| Batch size / gradient accumulation | 2 / 4 (effective batch 8) |
| Learning rate / scheduler | 2e-5 / cosine |
| Optimizer / warmup ratio | AdamW / 0.03 |
| Weight decay / max grad norm | 0 / 1 |
| Training seed | 3407 |
| Gradient checkpointing | On, non-reentrant |
| 이미지 픽셀 범위 | 401,408–2,007,040 |
| Loss | Assistant-only causal LM cross-entropy |

Qwen chat template을 사용하고 assistant 응답과 종료 토큰에만 loss를 적용하였다. 원본 이미지 순서를 보존하고 target tokenization을 확인하였다. 기록된 최장 학습 시퀀스는 16,784토큰이다. 학습 시간은 약 2시간 25분(8,721.93초), 전체 평균 train loss는 0.6727이었다. 이 loss는 정답 정확도나 reasoning correctness 자체를 의미하지 않는다.

[학습 코드](../../code/sft/train.py) · [학습 설정 및 로그](../../experiments/sft_redesign/artifacts/training.json)

## 4. 추론 및 채점

Base와 SFT Test는 같은 pinned Student revision과 Qwen3-8B Judge를 사용하였다. vLLM 배치 최대 동시 시퀀스 32, context 49,152, 이미지 픽셀 범위 1,003,520–4,014,080, temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.0, presence penalty 1.5를 적용하였다.

| 조건 | Base Test | SFT MMMU Test | SFT MMMU-Pro Test 및 Val |
| --- | --- | --- | --- |
| Adapter | 미적용 | 적용 | 적용 |
| Max new tokens | 2,000 | 2,048 | 8,192 |
| Ans-Prefix trigger | 1,900 | 1,900 | 7,500 |
| NoWait | OFF | ON | ON |
| Seed | 3407 | 3407 | 3407, 42 |
| Repetition Guard | ON | ON | ON |

Base Test와 SFT MMMU Test는 고해상도 vision prefill 안전 설정(max_num_batched_tokens 4,096, GPU memory utilization 0.84)을 사용하였다. NoWait는 지정 토큰의 생성을 제한하며, Ans-Prefix는 설정 경계에서 최종 답안 접두사를 강제하고 답안 출력을 유도한다. 채점은 저장 응답의 최종 답안을 추출하는 로컬 Judge와 terminal rules/Parser v2 fallback을 사용한다. 미추출은 오답으로 집계한다. MMMU-Pro는 benchmark 예시의 참조 순서와 달리 이미지의 숫자 슬롯 순서를 사용하였다.

[평가 코드](../../experiments/sft_redesign/evaluate.py) · [Ans-Prefix 구현](../../experiments/nowait/validation/force_answer.py) · [NoWait 마스크](../../experiments/nowait/pilot/nowait_mask.py)

## 5. 상세 평가 결과

| 평가 | Seed | 정답 / 전체 | 정확도 | 평균 생성 토큰 | 미추출 | Ans-Prefix 성공 / 발동 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical Base MMMU Val | 3407 | 563 / 900 | 62.56% | — | — | — |
| SFT MMMU Val | 3407 | 562 / 900 | 62.44% | 1,330.78 | 18 | 58 / 58 |
| SFT MMMU Val | 42 | 556 / 900 | 61.78% | 1,270.44 | 13 | 57 / 57 |
| Base MMMU Test | 3407 | 6,277 / 10,500 | 59.78% | 997.81 | 164 | 3,250 / 3,261 |
| SFT MMMU Test | 3407 | 6,059 / 10,500 | 57.70% | 811.32 | 173 | 2,233 / 2,262 |
| Base MMMU-Pro Test | 3407 | 829 / 1,730 | 47.92% | 1,026.21 | 17 | 562 / 562 |
| Base MMMU-Pro Test | 42 | 848 / 1,730 | 49.02% | 1,006.95 | 15 | 520 / 520 |
| SFT MMMU-Pro Test | 3407 | 849 / 1,730 | 49.08% | 1,445.70 | 21 | 132 / 132 |
| SFT MMMU-Pro Test | 42 | 875 / 1,730 | 50.58% | 1,484.60 | 17 | 129 / 129 |

MMMU Test의 SFT 구성은 Base 대비 정답 218건 감소(-2.08%p), 평균 생성 토큰 18.69% 감소를 보였다. MMMU-Pro Test의 동일 seed 비교에서는 정답 20건 증가(+1.16%p)하였으나 평균 생성 토큰은 증가하였다. 두 seed 평균은 Base 48.47%, SFT 49.83%로 1.36%p 차이가 났다.

### MMMU Test 과목별 주요 변화 (seed 3407)

| 과목 | Base | SFT | 변화 (%p) |
| --- | ---: | ---: | ---: |
| Architecture and Engineering | 37.02% | 42.83% | +5.81 |
| Music | 28.44% | 32.34% | +3.89 |
| Electronics | 36.72% | 39.45% | +2.73 |
| Geography | 52.39% | 47.26% | -5.13 |
| Basic Medical Science | 65.64% | 59.82% | -5.83 |
| Psychology | 75.41% | 69.51% | -5.90 |
| Literature | 87.50% | 78.57% | -8.93 |
| Manage | 66.94% | 57.55% | -9.39 |

위 표는 주요 상승·하락 과목을 선별한 것이다. 전체 과목별 결과 및 문항별 판정은 각 run artifact에서 확인할 수 있다.

- [Base MMMU Test](../../experiments/sft_redesign/artifacts/evaluation/base-mmmu-test-3407.json)
- [SFT MMMU Test](../../experiments/sft_redesign/artifacts/evaluation/mmmu-test-3407.json)
- [Base MMMU-Pro Test seed 3407](../../experiments/sft_redesign/artifacts/evaluation/base-mmmu-pro-test-3407.json) / [seed 42](../../experiments/sft_redesign/artifacts/evaluation/base-mmmu-pro-test-42.json)
- [SFT MMMU-Pro Test seed 3407](../../experiments/sft_redesign/artifacts/evaluation/mmmu-pro-test-3407.json) / [seed 42](../../experiments/sft_redesign/artifacts/evaluation/mmmu-pro-test-42.json)
- [SFT MMMU Val seed 3407](../../experiments/sft_redesign/artifacts/evaluation/mmmu-validation-3407.json) / [seed 42](../../experiments/sft_redesign/artifacts/evaluation/mmmu-validation-42.json)
- [전체 문항별 압축 결과 및 provenance](../../experiments/sft_redesign/artifacts/evaluation/)

## 6. 결론 및 한계

MMMU Test에서는 정확도와 평균 생성 길이가 함께 감소했으며, MMMU-Pro에서는 정확도 상승과 평균 생성 길이 증가가 관측되었다. 과목별 성능 변화도 일정하지 않았다. 따라서 모든 평가에서 성능 및 추론 효율이 동시에 향상되었다고 주장할 수 없다. LoRA 자체의 영향을 분리하려면 동일한 생성 상한, NoWait 설정, seed, 채점 조건을 유지한 adapter on/off 비교가 필요하다.

## 7. 재현 방법

저장소 루트 [README](../../README.md)의 환경 설치 및 모델 다운로드 명령을 먼저 실행한다. 이후:

```bash
# Published artifact verification (CPU)
python3.12 experiments/sft_redesign/verify_artifacts.py

# Exact training manifest restoration, LoRA training, MMMU Val
bash experiments/sft_redesign/run.sh

# SFT Test evaluation
bash experiments/sft_redesign/run_test.sh all
```

Base Test는 [루트 README의 4절](../../README.md#4-reproduce-base-test-evaluation-no-training)의 명령으로 별도 재현한다. 실행 설정, predictions, judgments 및 summary는 각 output directory에 저장된다. 데이터 원본과 모델 snapshot은 pinned revision으로 내려받고 이미지 해시를 검증한다. 기존 adapter는 저장소에 포함되어 있지 않으므로 재학습이 필요하며, GPU/라이브러리 및 샘플링 차이에 따른 결과 변동이 가능하다. 저장 artifact 검증은 신규 GPU 재현과 구분한다.

[상세 재현 안내](../../experiments/sft_redesign/README.md) · [Baseline 보고서](mmmu_baseline.md)
