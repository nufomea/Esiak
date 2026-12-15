# Esiak
가소적 신경망 구현

100M 내외의 작은 언어 모델에서 **뇌 가소성(neural plasticity)** 을 구현하는 것을 목표로 하는 연구 프로젝트입니다.
주 연구 주제는 **TTT(Test-Time Training)** 로, 모델이 추론 중에도 새로운 정보를 배워 성장하고,
컨텍스트 윈도우의 한계를 넘어서며, 학습되지 않은 문제를 주어진 정보만으로 해결하는 능력을 기르는 것입니다.

이 저장소는 현재 그 기반이 되는 **사전학습 환경**을 담고 있습니다.

## 구성

| 항목 | 구현 |
|---|---|
| 구조 | Pre-norm Transformer (RMSNorm → Attention / MoE → residual) |
| 어텐션 | 기본 MHA + RoPE, `F.scaled_dot_product_attention` (조건이 맞으면 FlashAttention 커널) |
| FFN | SwiGLU 전문가로 구성된 MoE |
| MoE | 실제 전문가 8 + **zero expert 4** (MoE++ 방식), top-2, 공유 전문가 1 |
| 균형 조정 | 보조 로스 없음. 선택률에 따라 bias 를 갱신 (DeepSeek-V3 방식) |
| 옵티마이저 | **Muon**: 은닉층 2D 행렬 / **AdamW**: 1D 파라미터(RMSNorm), 임베딩, lm_head, 라우터 |
| 스케줄러 | 선형 warmup → cosine 감쇠 (`min_lr_ratio` 까지) |
| 정밀도 | `torch.autocast` bf16 (bf16 미지원 GPU 에서는 fp16 + GradScaler 로 자동 대체) |
| 토크나이저 | SentencePiece BPE 32k, 한/영 혼합, byte fallback |
| 데이터 | HF Hub 스트리밍: FineWeb-Edu(영어) + FineWeb-2 `kor_Hang`(한국어), 기본 5:5 |

기본 설정(`configs/base.json`) 기준 파라미터 수: **전체 92.8M**, 토큰당 활성 **36.1M ~ 50.3M**
(d_model 512, 12층, 8헤드, 전문가 은닉 384, 임베딩 공유).

### Zero Expert MoE 동작 방식 (`esiak/model/moe.py`)

- 라우터는 `실제 전문가 E + zero expert Z` 개의 슬롯에 sigmoid 점수를 매기고 top-k 슬롯을 고릅니다.
  zero expert 는 출력이 0(연산 없음)이므로, zero 가 뽑힌 만큼 실제 전문가 수가 줄어 **토큰마다 0 ~ k 개**의 전문가가 활성화됩니다.
- 선택은 `점수 + bias` 로, 게이트 가중치는 bias 없는 점수를 선택된 k 개 안에서 정규화해 씁니다.
- optimizer step 이후 `model.update_router_biases()` 가 누적된 선택 통계로 bias 를 갱신합니다.
  - **실제 전문가 bias**: 평균보다 덜 뽑힌 전문가 `+γ`, 더 뽑힌 전문가 `-γ`, 이후 평균 0 으로 맞춤.
  - **zero bias** (zero 슬롯 공유 스칼라): zero 선택 비율이 `target_zero_ratio` 보다 낮으면 `+γ_z`, 높으면 `-γ_z`.
    기본 0.25 → 토큰당 평균 실제 전문가 1.5개. `None` 으로 두면 zero bias 를 고정하고 라우터가 자유롭게 정합니다.
- 학습 로그의 `experts/tok`, `zero`, `maxload`(1.0 = 완전 균형)로 상태를 확인할 수 있습니다.

## 디렉터리

```
esiak/
  config.py            ModelConfig / TrainConfig
  model/               layers(RMSNorm, RoPE, SwiGLU), attention, moe, transformer
  optim/               muon, builder(파라미터 분배, warmup+cosine)
  data/                sources(HF 스트리밍 혼합), dataset(uint16 샤드 로더)
scripts/
  train_tokenizer.py   SentencePiece BPE 학습
  prepare_data.py      텍스트 → 토큰 샤드(.bin)
configs/               base.json (기본), debug.json (초소형 동작 확인용)
train.py               사전학습 루프 (grad accumulation, 평가, 체크포인트/재개)
tests/                 단위 테스트
```

## Colab 에서 실행

bf16 과 FlashAttention 커널은 **A100 / L4** 런타임에서 동작합니다. T4 는 bf16 을 지원하지 않아 fp16 으로 자동 대체됩니다.

```bash
# 1) 코드 + 의존성
!git clone https://github.com/nufomea/Esiak.git
%cd Esiak
!pip install -r requirements.txt

# (권장) Google Drive 에 데이터/체크포인트 저장 — 런타임이 끊겨도 이어서 학습
from google.colab import drive; drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/esiak && ln -sfn /content/drive/MyDrive/esiak/data data \
  && ln -sfn /content/drive/MyDrive/esiak/checkpoints checkpoints && ln -sfn /content/drive/MyDrive/esiak/tokenizer tokenizer

# 2) 토크나이저 (한/영 혼합 30만 문서)
!python scripts/train_tokenizer.py --num_docs 300000 --en_ratio 0.5

# 3) 토큰 샤드 생성 (예: 학습 20억 토큰, 검증 500만 토큰)
!python scripts/prepare_data.py --train_tokens 2e9 --val_tokens 5e6 --en_ratio 0.5

# 4) 학습 (체크포인트가 있으면 자동 재개)
!python train.py --config configs/base.json
# 설정 덮어쓰기 예:  --micro_batch_size 8 --grad_accum_steps 8 --compile true --target_zero_ratio none
```

## 로컬 동작 확인

```bash
pip install -r requirements.txt
python -m pytest -q tests
python train.py --config configs/debug.json --data_dir <작은 샤드 디렉터리>
```

## 다음 단계

- TTT(Test-Time Training) 레이어/메커니즘 설계 및 적용
