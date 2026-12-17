# Esiak
가소적 신경망 구현

**뇌 가소성(neural plasticity)** 을 구현하는 것을 목표로 하는 연구 프로젝트입니다. 주 연구 주제는
**TTT(Test-Time Training)** 로, 모델이 사용 중에도 새로운 정보를 배워 학습되지 않은 문제를 주어진 정보만으로 해결하는 능력을 기르는 것입니다.

현재 main 은 **게임 강화학습 실험**입니다. 모델은 64×64 RGBA 화면을 보고 행동(없음/↑/↓/←/→/결정)과
다음 화면 예측 이미지를 출력하며, 규칙이 세션마다 바뀌는 게임을 최대한 빨리 클리어해야 합니다.
**기억 신경망**이 플레이 중에 다음 화면 예측으로 학습하며 새 규칙에 빠르게 적응하는지를, 기억이 없는 같은 크기의
비교 모델과 견주어 봅니다.

> 이전의 작은 언어 모델(SLM, ~100M) 사전학습 코드(토크나이저, 코퍼스, 기억 과제 학습, 샘플링 등)는
> [`slm` 브랜치](https://github.com/nufomea/Esiak/tree/slm)에 있습니다.

## 게임

32×32 격자를 2배 확대해 64×64 로 렌더합니다.

| 게임 | 클리어 | 실패 | 결정 키 (기능이 켜진 세션에서만) |
|---|---|---|---|
| pong | 스크립트 상대에게 3점 | 공을 놓침 | 대시 (공 쪽으로 3칸, 쿨다운 8) |
| snake | 먹이 5개 | 벽/몸 충돌 | 대기 (한 번 멈춤, 쿨다운 3) |
| dodge (탄막 피하기) | 코인 5개 | 탄에 맞음 | 탄 느리게 (24프레임, 쿨다운 60) |

## 세션 (`esiak/games/session.py`)

- **검은 화면** = 세션 종료 → 다음 세션은 게임과 규칙을 무작위로 다시 뽑는다.
- **반투명 화면** (알파 0.5) = 연습 단계 (`practice_frames`). 무작위로 교과서 플레이(코딩된 시범, 모델은 실행된
  키를 본다) 또는 직접 시험 플레이. 이 단계에서 결정 키를 누르면 바로 실전으로 넘어간다.
- **실전** (알파 1). 클리어하면 바로 검은 화면 → 다음 게임. 실패하면 **흰 화면** 후 재시작하고 타이머는 계속 흐른다.
  `real_frames` 를 넘기면 실패로 기록. 클리어 시간 = 실전 시작부터 클리어까지의 프레임 수.
- 규칙 변형 (각각 `rule_prob` 확률): 입력 반전(상하/좌우), 출력(키) 반전, 색 변경, 축 교환(키 축 교환 +
  화면 90° 회전), 기능 추가 (pong 좌우 이동·대시, snake 대기, dodge 느리게).
- 보상: 프레임당 `step_penalty` -0.001, 클리어 +1, 실패 -0.2.

## 모델 (`esiak/rl/model.py`)

pre-norm 블록 (RMSNorm, 양방향 MHA, SwiGLU Zero Expert MoE), Muon+AdamW.
최근 `frames` 개 화면을 8×8 패치(화면당 64 토큰)로 자르고, 화면별로 직전에 실행된 행동 임베딩을 더한 뒤
양방향 어텐션으로 처리한다. 읽기 토큰 → 정책·가치, 최근 화면 패치 토큰 + 실행된 행동 → 다음 화면 예측.

- **기억 모델** (`--use_memory true`): MoE 공유 전문가 자리가 기억 신경망. `memory_write_every` 프레임마다
  모은 (화면, 실행된 행동 → 다음 화면) 전이로 **다음 화면 예측 로스**를 계산해, 메인 파라미터는 고정한 채
  기억(Δ) 만 별도 Adam 으로 갱신한다 (NTP 와 같은 방식). 환경마다 기억이 따로 있고,
  세션이 바뀌면 그 환경의 기억만 기본값으로 초기화된다.
- **비교 모델** (`--use_memory false`): 같은 크기의 일반 SwiGLU 공유 전문가. 파라미터 수가 같다.
- 메인 모델 학습: A2C (GAE) + 엔트로피 + 다음 화면 예측 보조 로스 (`aux_coef`).

## 학습 / 평가

```bash
python scripts/train_rl.py --config configs/rl_gpu.json --out_dir checkpoints/rl/memory
python scripts/train_rl.py --config configs/rl_gpu.json --use_memory false --out_dir checkpoints/rl/baseline
python scripts/train_rl.py --config configs/rl_cpu.json          # CPU 용 작은 설정
# 평가: 메인 파라미터 고정, 기억만 갱신
python scripts/eval_rl.py --ckpt checkpoints/rl/memory/ckpt.pt --sessions 300
python scripts/eval_rl.py --ckpt checkpoints/rl/memory/ckpt.pt --no_memory_write   # 기억 기록 끔
python scripts/eval_rl.py --ckpt checkpoints/rl/baseline/ckpt.pt
```

학습 로그에는 최근 `metrics_window` 세션의 클리어율·평균 클리어 시간(게임별 포함)과 연습 단계 길이, 스킵 비율,
보조 예측 로스(`aux`), 기억 기록 로스(`mem`)가 나온다. 체크포인트(`ckpt.pt`) 의 `history` 에 로그가 함께 저장된다.
평가 결과는 JSON (기억 모델 `eval_mem.json` / 기억 기록 끔 `eval_nomem.json`, 비교 모델 `eval.json`) 으로 저장된다.

## 기억 신경망 (TTT, `esiak/model/memory.py`)

- **구조**: 각 레이어 MoE 의 공유 전문가(항상 활성) 자리에 들어가는 SwiGLU. 가중치 = 학습되는 기본값 `W0` + 환경별 변화량 `Δ`.
- **세션 / 배치**: 새 세션은 `Δ = 0`(모두 같은 기본값)에서 시작하고, 환경마다 `Δ` 를 따로 가집니다.
- **기록 (write)**: 기억 신경망만 쌓은 작은 모델로 다음 화면을 예측하고, 그 로스로 `Δ` 만 기억 전용 Adam 으로 갱신합니다.
  ```
  최근 화면 + 행동 → 패치 임베딩 → 1번 레이어 어텐션(+잔차)     ← 메인 파라미터, 고정
                  → [RMSNorm_l → 기억_l → +잔차] × L            ← 기억_l 만 갱신 (RMSNorm 은 메인 것 공유, 고정)
                  → 최종 RMSNorm → 이미지 헤드(+실행한 행동) → 다음 화면 MSE   ← 메인 것 공유, 고정
  ```
  `memory_write_every` 프레임마다 순서대로 갱신하므로 `Δ` 가 RNN 의 은닉 상태처럼 동작합니다.
- **읽기 (read)**: 메인 모델 forward 에서 기억은 `W0 + Δ.detach()` (프리즈). `Δ` 로는 기울기가 흐르지 않고,
  `W0` 에는 1차 근사(FOMAML) 기울기가 흘러 좋은 기본값이 학습됩니다. `W0` 는 Muon 으로 학습됩니다.
- **fp16** (T4): 기억 기록은 자체 동적 로스 스케일러(`MemoryGradScaler`)로 underflow 를 막고, 넘침이 생기면 그 갱신을 건너뜁니다.

### Zero Expert MoE 동작 방식 (`esiak/model/moe.py`)

- 라우터는 `실제 전문가 E + zero expert Z` 개의 슬롯에 sigmoid 점수를 매기고 top-k 슬롯을 고릅니다.
  zero expert 는 출력이 0(연산 없음)이므로, zero 가 뽑힌 만큼 실제 전문가 수가 줄어 **토큰마다 0 ~ k 개**의 전문가가 활성화됩니다.
- 선택은 `점수 + bias` 로, 게이트 가중치는 bias 없는 점수를 선택된 k 개 안에서 정규화해 씁니다.
- optimizer step 이후 `model.update_router_biases()` 가 누적된 선택 통계로 bias 를 갱신합니다.
  - **실제 전문가 bias**: 평균보다 덜 뽑힌 전문가 `+γ`, 더 뽑힌 전문가 `-γ`, 이후 평균 0 으로 맞춤.
  - **zero bias** (zero 슬롯 공유 스칼라): zero 선택 비율이 `target_zero_ratio` 보다 낮으면 `+γ_z`, 높으면 `-γ_z`.
    기본 0.25 → 토큰당 평균 실제 전문가 1.5개. `None` 으로 두면 zero bias 를 고정하고 라우터가 자유롭게 정합니다.
- 학습 로그의 `experts/tok` 으로 토큰당 평균 실제 전문가 수를 확인할 수 있습니다.

## 디렉터리

```
esiak/
  config.py            ModelConfig (블록·MoE·기억 신경망)
  model/               layers(RMSNorm, SwiGLU), attention(양방향 MHA), moe, memory(기억 신경망), block
  optim/               muon, builder(파라미터 분배, warmup+cosine)
  games/               pong / snake / dodge, 세션·규칙 변형 환경 (SessionEnv, VecEnv)
  rl/                  게임 모델(기억/비교), A2C 학습·평가, 설정
scripts/
  train_rl.py          게임 강화학습 (A2C)
  eval_rl.py           게임 모델 평가 (기억만 갱신)
kaggle/
  run.py               Kaggle 실행기 (train / eval 단계, 체크포인트 자동 이어받기)
  esiak_kaggle.ipynb   Kaggle 노트북
configs/               rl_gpu.json (Kaggle T4 기본), rl_cpu.json (CPU 용 작은 설정)
tests/                 단위 테스트
```

## Kaggle 에서 학습

1. `kaggle/esiak_kaggle.ipynb` 를 Kaggle 에 업로드(**File → Import Notebook**)하고, Settings 에서
   **Internet: On**, **Accelerator: GPU T4 x2** 를 고릅니다.
2. `STAGE = "train"` 으로 두고 **Save Version → Save & Run All (Commit)**. 기억 모델과 비교 모델을 GPU 하나씩
   동시에 학습하고, 11시간이 되면 체크포인트를 저장하고 끝납니다. 출력: `rl/memory/`, `rl/baseline/`
   (`ckpt.pt`, `train.log`, `config.json`).
3. 이어서 학습: **Add Input → Your Work → 이 노트북의 출력(이전 버전)** 을 붙이고 다시 실행합니다.
4. `STAGE = "eval"`: 메인 파라미터 고정, 기억만 갱신하며 평가 → `rl/memory/eval_mem.json`,
   `rl/memory/eval_nomem.json` (기억 기록 끔), `rl/baseline/eval.json`.

`EXTRA` 예: `--model memory` (한 모델만), `--hours 6`, `--n_envs 64`, `--sessions 500`.
명령줄: `python kaggle/run.py --stage train|eval [--model memory|baseline|both] [그 밖의 학습/평가 인자]`.

## 로컬 동작 확인

```bash
pip install -r requirements.txt
python -m pytest -q tests
python scripts/train_rl.py --config configs/rl_cpu.json --total_updates 20 --log_interval 5
```
