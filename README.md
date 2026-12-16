# Esiak
가소적 신경망 구현

100M 내외의 작은 언어 모델에서 **뇌 가소성(neural plasticity)** 을 구현하는 것을 목표로 하는 연구 프로젝트입니다.
주 연구 주제는 **TTT(Test-Time Training)** 로, 모델이 추론 중에도 새로운 정보를 배워 성장하고,
컨텍스트 윈도우의 한계를 넘어서며, 학습되지 않은 문제를 주어진 정보만으로 해결하는 능력을 기르는 것입니다.

이 저장소는 현재 그 기반이 되는 **사전학습 환경**과 **기억 신경망(TTT)** 을 담고 있습니다.

## 구성

| 항목 | 구현 |
|---|---|
| 구조 | Pre-norm Transformer (RMSNorm → Attention / MoE → residual) |
| 어텐션 | 기본 MHA + RoPE, `F.scaled_dot_product_attention` (조건이 맞으면 FlashAttention 커널) |
| FFN | SwiGLU 전문가로 구성된 MoE |
| MoE | 실제 전문가 8 + **zero expert 4** (MoE++ 방식), top-2, 공유 전문가 = **기억 신경망** |
| 기억 신경망 (TTT) | 공유 전문가 자리의 SwiGLU. 추론 중에도 별도 Adam 으로 학습, 시퀀스마다 독립 |
| 균형 조정 | 보조 로스 없음. 선택률에 따라 bias 를 갱신 (DeepSeek-V3 방식) |
| 옵티마이저 | **Muon**: 은닉층 2D 행렬 / **AdamW**: 1D 파라미터(RMSNorm), 임베딩, lm_head, 라우터 |
| 스케줄러 | 선형 warmup → cosine 감쇠 (`min_lr_ratio` 까지) |
| 정밀도 | `torch.autocast` bf16 (bf16 미지원 GPU 에서는 fp16 + GradScaler 로 자동 대체) |
| 토크나이저 | SentencePiece BPE 32k, 한/영 혼합, byte fallback, 특수 토큰 6종 (`<|시작|>`/`<|종료|>` 등) |
| 샘플링 | temperature, top-k, top-p, 최대 생성 토큰 수, eos_id (`esiak/sampling.py`) |
| 데이터 | HF Hub: FineWeb-2 `kor_Hang`(한국어) + FineWeb-Edu(영어) = **6:4**, 150만 문서. 토크나이저와 base 학습이 같은 코퍼스 사용 |

기본 설정(`configs/base.json`) 기준 파라미터 수: **전체 92.8M**, 토큰당 활성 **36.1M ~ 50.3M**
(d_model 512, 12층, 8헤드, 전문가·기억 은닉 384, 임베딩 공유). 시퀀스별 기억 상태(Δ + Adam 상태)는 시퀀스당 약 85MB(fp32) 입니다.

### 기억 신경망 (TTT, `esiak/model/memory.py`)

FFN(라우팅 전문가)은 추론을, 기억 신경망은 기억을 담당하도록 나눈 구조입니다.

- **구조**: 각 레이어 MoE 의 공유 전문가(항상 활성) 자리에 들어가는 SwiGLU. 가중치 = 학습되는 기본값 `W0` + 시퀀스별 변화량 `Δ`.
- **세션 / 배치**: 새 세션은 `Δ = 0`(모두 같은 기본값)에서 시작하고, 배치 안의 시퀀스마다 `Δ` 를 따로 가집니다.
  컨텍스트가 다르면 기억도 달라집니다. 기억은 일종의 컨텍스트 윈도 역할을 합니다.
- **기록 (write)**: 기억 신경망만 쌓은 작은 모델로 다음 토큰 예측(NTP)을 하고, 그 로스로 `Δ` 만 기억 전용 Adam 으로 갱신합니다.
  ```
  토큰 → 임베딩 → 1번 레이어 어텐션(+잔차)            ← 메인 파라미터, 고정
       → [RMSNorm_l → 기억_l → +잔차] × L            ← 기억_l 만 갱신 (RMSNorm 은 메인 것 공유, 고정)
       → 최종 RMSNorm → lm_head → NTP 로스            ← 메인 것 공유, 고정
  ```
  청크(`memory_chunk_len`, 기본 256 토큰) 단위로 순서대로 갱신하므로 `Δ` 가 RNN 의 은닉 상태처럼 동작합니다.
- **읽기 (read)**: 메인 모델 forward 에서 기억은 `W0 + Δ.detach()` (프리즈). `Δ` 로는 기울기가 흐르지 않고,
  `W0` 에는 1차 근사(FOMAML) 기울기가 흘러 좋은 기본값이 학습됩니다. `W0` 는 Muon 으로 학습됩니다.
- **학습 과제** (`MemoryTaskDataset`): 문서 앞부분 청크 + **방해 문서 청크**(최소 1개)를 섞어 기억에 쓰고,
  그 문서의 뒷부분(목표 구간, `seq_len`)을 예측합니다. 정답 구간은 기억에 쓰지 않고, 어텐션은 목표 구간만 봅니다.
  → 앞 내용은 기억에서만 꺼낼 수 있으므로 모델이 기억을 활용하도록 학습됩니다. 처음(base 학습)부터 이 방식으로 학습합니다.
- **추론** (`esiak/inference.py` 의 `MemorySession`): 어텐션 버퍼가 윈도를 넘으면 가장 오래된 청크를 기억에 기록하고 버퍼에서 뺍니다.
  `memorize()` 로 문서를 직접 기억에 쓸 수도 있고, `reset()` 은 새 세션을 시작합니다.
- **로그**: 학습 중 `write a->b` (첫/마지막 기록 청크의 기억 모델 로스), `ctx` (문맥 청크가 들어간 샘플 비율),
  평가 시 `기억 없음` (같은 배치를 기본값 W0 로 예측한 로스)과 `기억 이득` (= 기억 없음 − 기억 사용)을 출력합니다.

### 특수 토큰과 출력 템플릿 (`esiak/tokenizer.py`, `esiak/chat_template.py`)

| id | 토큰 | 용도 |
|---|---|---|
| 0 / 1 | `<pad>` / `<unk>` | |
| 2 | `<|시작|>` | **모든 입력의 첫 토큰** (sos) |
| 3 | `<|종료|>` | **모델 출력의 끝** (eos) |
| 4 / 5 | `<|구분>` / `<구분|>` | 대화 블록 시작 / 끝 |
| 6 / 7 | `<|도구>` / `<도구|>` | 도구 블록 시작 / 끝 |

- 모두 SentencePiece **control symbol** 입니다. 웹 문서나 사용자 입력에 같은 문자열이 있어도 특수 토큰이 되지 않고, 코드로만 삽입됩니다.
- **base 학습 형식**: 문서마다 `<|시작|> 문서 <|종료|>`.
- **대화 템플릿** (이후 SFT 단계용, base 학습에는 쓰지 않음). `encode_chat()` 으로 인코딩하고 `parse_chat()` 으로 출력을 분해합니다.
  ```
  <|시작|><|구분> 사용자
  안녕하세요? <구분|>
  <|구분> 인공지능
  <|도구> 생각
  1과 1을 더해야 해. <도구|>
  1+1=2입니다. <구분|>
  ```
- 텍스트를 조각내 이어 붙여도 공백이 정확히 보존되도록 `add_dummy_prefix=False` 로 학습합니다.

### 샘플링 (`esiak/sampling.py`)

- `sample_next(logits, temperature, top_k, top_p)`: temperature 가 0 이하이면 greedy 입니다.
- `generate(model, idx, max_new_tokens, temperature, top_k, top_p, eos_id)`: eos_id 는 정수 또는 목록입니다.
  eos 가 나온 시퀀스는 이후를 pad 로 채우고, 모두 끝나면 멈춥니다. `Transformer.generate` 와 `MemorySession.generate` 가 이를 씁니다.
- `generate_text(model, tok, text, ...)`: `<|시작|> text` 로 시작해 `<|종료|>` 에서 멈춥니다.
- CLI: `python scripts/generate.py --ckpt checkpoints/base/best.pt --prompt "..." --top_k 50 --top_p 0.95 [--session]`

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
  model/               layers(RMSNorm, RoPE, SwiGLU), attention, moe, memory(기억 신경망), transformer
  optim/               muon, builder(파라미터 분배, warmup+cosine)
  data/                sources(HF 스트리밍 혼합, corpus.jsonl), dataset(샤드 로더, 기억 과제 샘플러)
  inference.py         MemorySession (추론 중 기억 학습)
  tokenizer.py         SentencePiece 래퍼, 특수 토큰
  chat_template.py     대화 템플릿 포맷터/파서 (SFT 용)
  sampling.py          temperature / top-k / top-p / eos 샘플링, 생성
scripts/
  download_corpus.py   인터넷 → data/corpus.jsonl (토크나이저·base 학습 공용)
  train_tokenizer.py   corpus.jsonl → SentencePiece BPE
  prepare_data.py      corpus.jsonl → 토큰 샤드(.bin)
  generate.py          체크포인트에서 텍스트 생성
configs/               base.json (기본), debug.json (초소형 동작 확인용)
train.py               사전학습 루프 (grad accumulation, 평가, 체크포인트/재개)
tests/                 단위 테스트
```

## Colab 에서 실행

bf16 과 FlashAttention 커널은 **A100 / L4** 런타임에서 동작합니다. T4 는 bf16 을 지원하지 않아 fp16 으로 자동 대체됩니다.

```bash
# 1) 코드 + 의존성 (여러 번 실행해도 안전: 이미 있으면 최신으로 갱신)
%cd /content
!test -d Esiak || git clone https://github.com/nufomea/Esiak.git
%cd /content/Esiak
!git pull -q
!pip install -q -r requirements.txt

# (권장) Google Drive 에 데이터/체크포인트 저장 — 런타임이 끊겨도 이어서 학습
from google.colab import drive; drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/esiak/{data,checkpoints,tokenizer}
!for d in data checkpoints tokenizer; do [ -e "$d" ] && [ ! -L "$d" ] || ln -sfn "/content/drive/MyDrive/esiak/$d" "$d"; done

# 2) 코퍼스 수집 (한국어 6 : 영어 4, 150만 문서, 중단 후 재실행하면 이어서 받음)
!python scripts/download_corpus.py --num_docs 1500000 --ko_ratio 0.6

# 3) 토크나이저 (같은 코퍼스)
!python scripts/train_tokenizer.py --corpus data/corpus.jsonl

# 4) 토큰 샤드 생성 (같은 코퍼스 전체, 앞쪽 500만 토큰은 검증용)
!python scripts/prepare_data.py --corpus data/corpus.jsonl --val_tokens 5e6

# 5) 학습 (체크포인트가 있으면 자동 재개). 스텝당 유효 배치 = micro_batch_size x grad_accum_steps
!python train.py --config configs/base.json

# 6) 생성 확인
!python scripts/generate.py --ckpt checkpoints/base/best.pt --prompt "신경 가소성이란" --top_p 0.95
# 설정 덮어쓰기 예:  --micro_batch_size 8 --grad_accum_steps 8 --memory_lr 3e-3 --n_write_chunks 6
#                    --use_memory false  (기억 없이 일반 언어모델로 학습)
```

## 로컬 동작 확인

```bash
pip install -r requirements.txt
python -m pytest -q tests
python train.py --config configs/debug.json --data_dir <작은 샤드 디렉터리>
```

추론 중 기억 학습 예:

```python
from esiak.inference import MemorySession
sess = MemorySession(model)          # 새 세션 = 기본값 기억
sess.memorize(doc_tokens)            # 문서를 기억에 기록 (별도 Adam 으로 학습)
out = sess.generate(prompt_tokens, max_new_tokens=100)
sess.reset()                         # 다음 세션
```

## 다음 단계

- 실제 코퍼스에서 기억 하이퍼파라미터(`memory_lr`, 청크 길이/수, 청크당 스텝) 튜닝과 `기억 이득` 추적
- 기억 활용 능력 평가 과제 (긴 문서 질의응답, 학습되지 않은 정보 기반 추론 등)
