# Esiak
가소적 신경망 구현

**뇌 가소성(neural plasticity)** 을 구현하는 것을 목표로 하는 연구 프로젝트입니다. 사용 중에도 가중치가 바뀌는
**기억 신경망(TTT/Titans 계열)** 으로 (1) 어텐션 창 밖의 정보를 기억하고 (2) 바뀐 규칙에 빠르게 적응하는지를 확인합니다.

> 이전 버전: 게임 강화학습 v1(RGB 3게임, MoE, PPO)은 [`rl-v1` 브랜치](https://github.com/nufomea/Esiak/tree/rl-v1),
> 작은 언어 모델(SLM) 사전학습은 [`slm` 브랜치](https://github.com/nufomea/Esiak/tree/slm)에 있습니다.

## 현재 단계: 1단계 — 퐁 시퀀스 예측으로 기억 검증 (지도학습)

설계 문서의 단계별 계획 중 "기억 검증"에 해당합니다. 강화학습(PPO)은 기억의 효과가 확인된 뒤에 붙입니다.

### 환경 (`esiak/pong.py`)

- 32×32 **흑백 이진 화면** (채널 1개, 1 픽셀 = 1 칸). 오른쪽 패들이 나, 왼쪽은 상대, 공은 1 픽셀.
- 행동 3개: **없음 / 상 / 하**. 한 결정 = 한 프레임.
- 숨은 규칙 **키 반전**(`inverted`): 세션 시작 때 50% 확률로 켜지고, 세션 중간에 한 번 바뀔 수 있습니다.
  화면에는 나타나지 않으므로 키와 패들 움직임의 관계를 보고 알아내야 합니다.
- 교과서 정책: 공이 내 쪽으로 오면 도착 위치로 패들을 옮기고, 멀어지는 동안은 가만히 있습니다 (현재 규칙에 맞는 키를 누름,
  10% 확률로 무작위 키). 무작위 키가 없으면 지지 않습니다.

### 모델 (`esiak/model.py`)

결정 하나 = 토큰 하나 (화면 투영 + 직전 키 임베딩). 블록 = **짧은 창 어텐션(기본 8 토큰)** → **기억 층** → MLP.

기억 층(선형 기억, 머리마다 행렬 M):
- 학습된 투영으로 q, k(정규화), v 를 만들고 읽기는 `M q`.
- 내부 손실 `½ Σ η_t ‖M k_t − v_t‖²`, 청크(8 토큰)마다 `M ← (1 − ᾱ)M − (1/C) Σ η_t (M k_t − v_t) k_tᵀ`.
  기록 세기 η 와 망각 α 는 입력에 따라 달라지는 게이트입니다.
- 초기값 M0 와 모든 투영은 바깥 학습이 **갱신을 거슬러 역전파**로 배웁니다 (무엇을 어떻게 기록할지를 학습).

### 학습과 평가 (`esiak/train.py`)

손실 = 교과서의 다음 키 CE + `frame_coef` × 다음 화면 BCE. 고정 시드 평가 세션으로 다음을 잽니다.

| 지표 | 의미 |
|---|---|
| `ce_all` | 전체 결정의 키 예측 CE |
| `ce_onset`, `acc_onset` | **움직임 시작** 결정: 교과서가 8 결정 이상 가만히 있다가 처음 움직이는 순간. 키 규칙을 알려 주는 정보가 어텐션 창 밖에만 있어 기억이 있어야 맞힐 수 있음 |
| `flip_a_b` | 규칙이 바뀐 뒤 a~b 결정 구간의 CE (적응 곡선) |
| `frame` | 다음 화면 BCE |
| `nowrite_*` | 기억 모델에서 기억 갱신을 끈 결과 (절제 실험) |

비교 모델: `nomem` (기억 없음, 같은 창), `full` (기억 없이 전체 어텐션 = 상한 기준선).

## 실행

```bash
pip install -r requirements.txt
python scripts/train.py --out runs/memory --minutes 15                        # 기억 모델
python scripts/train.py --out runs/nomem --memory false --minutes 15          # 기억 없음
python scripts/train.py --out runs/full --memory false --window 0 --minutes 15  # 전체 어텐션
python scripts/compare.py runs/memory runs/nomem runs/full --out runs/compare.png
python -m pytest -q tests
```

`TrainConfig`·`ModelConfig` 의 모든 필드를 `--필드 값` 으로 바꿀 수 있습니다 (예: `--d_model 192 --chunk 16 --momentum 0.9`).
같은 `--out` 으로 다시 실행하면 이어서 학습합니다. 출력: `ckpt.pt`, `metrics.json`, `curves.png`, `config.json`.

- **Kaggle**: `kaggle/esiak_kaggle.ipynb` → `python kaggle/run.py --stage train --model all --hours 11` (세 모델 동시 학습 후 비교표).
- **휴대폰(Pydroid 3)**: `main.py` 실행 → 기억 모델 15분 학습.
