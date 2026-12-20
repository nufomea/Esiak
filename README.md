# Esiak
가소적 신경망 구현

**뇌 가소성(neural plasticity)** 을 구현하는 것을 목표로 하는 연구 프로젝트입니다. 주 연구 주제는
**TTT(Test-Time Training)** 로, 모델이 사용 중에도 새로운 정보를 배워 학습되지 않은 문제를 주어진 정보만으로 해결하는 능력을 기르는 것입니다.

현재 main 은 **게임 강화학습 실험**입니다. 모델은 64×64 RGB 화면(최근 몇 장), 이전에 실행된 키, 연습 중인지를 알리는
연습 토큰을 보고, 키 하나(없음/↑/↓/←/→/결정)와 다음 화면 예측 이미지를 출력하며, 규칙이 세션마다 바뀌는 게임을 최대한 빨리
클리어해야 합니다. **기억 신경망**이 연습(교과서 플레이 보기)과 실전 중에 다음 화면·다음 행동 예측(지도 학습)으로 학습하며
새 규칙에 빠르게 적응하는지를, 기억이 없는 같은 크기의 비교 모델과 견주어 봅니다.

> 이전의 작은 언어 모델(SLM, ~100M) 사전학습 코드(토크나이저, 코퍼스, 기억 과제 학습, 샘플링 등)는
> [`slm` 브랜치](https://github.com/nufomea/Esiak/tree/slm)에 있습니다.

## 게임 (`esiak/games/`)

32×32 격자를 2배 확대해 64×64 로 렌더합니다. 위쪽 4칸(8픽셀)은 **개수 표시줄**로, 3×5 픽셀 숫자로 점수·목표를 그립니다
(변형 `hud_bottom` 이면 아래쪽). 클리어 조건은 클리어 조건 단계(`goal_level`) 0~4(4 = 원래) 에 따라 달라집니다.

| 게임 | 기본 규칙 | 클리어 | 실패 | 표시 |
|---|---|---|---|---|
| pong | 좌우 패들, ↑↓ 로 조작, 오른쪽이 자신. 공 하나 | 1 / 2 / 3 / 3 / 3점 | 공을 놓침 (점수를 먹힘) | `내 점수/목표` |
| snake | 길이 5 로 시작, 사과는 한 번에 3개, 먹으면 길어짐 | 목표 길이 (5 + 1 / 2 / 3 / 4 / 5) | 벽·자기 몸 충돌 | 목표 길이 |
| dodge (탄막 피하기) | 2×2 플레이어, 네 벽에서 직진하는 탄(반대 벽에 닿으면 사라짐), 코인 1개 | 코인 1 / 2 / 3 / 4 / 5개 | 탄에 맞음 | `모은 코인/목표` |

게임별 변형 (세션마다 각각 `rule_prob` 확률):

- **pong**: 위아래 패들 + ←→ 조작(`vertical`), 왼쪽(위쪽)이 자신(`mine_left`), 공 2~3개(`multi_ball`),
  공이 내 패들에 닿을 때(±1프레임) 결정 키 → 그 공이 12프레임 동안 2배 속도(`boost`)
- **snake**: 한 번에 놓이는 사과 1·2·4·5개(`apples`)
- **dodge**: 벽에서 튕기며 사라지지 않는 탄(`bounce`, 최대 4개), 대각선 탄(`diagonal`), 3프레임마다 3칸씩
  순간이동하는 탄(`teleport`), 점수 반전(`inverted`: 탄에 맞으면 +1, 코인을 먹으면 −1, 점수가 음수면 실패)
- 공통: 개수 표시 아래쪽(`hud_bottom`)

## 세션 (`esiak/games/session.py`)

- **검은 화면** = 세션 종료(클리어 또는 시간 초과) → 다음 세션은 게임과 규칙을 무작위로 다시 뽑는다.
- **연습** (`practice_frames` 40 프레임 고정, 스킵 없음) = **교과서 플레이 보기**. 코딩된 시범이 게임을 하고, 모델의 키는
  무시된다. 모델은 관측 기록에서 교과서가 **누른 키**를 함께 보고, 입력의 **연습 토큰**이 켜진다.
- **실전** (최대 `real_frames` 600 프레임). 클리어하면 바로 검은 화면 → 다음 게임. 실패하면 **흰 화면** 후
  재시작하고 타이머는 계속 흐른다. 600 프레임을 넘기면 실패로 기록.
- **클리어 시간(클리어 프레임) = 실전 프레임** (연습은 포함하지 않음).
- **키 반복** (`action_repeat` 2): 모델은 2 프레임마다 키를 한 번 고르고 그 키를 2 프레임 동안 누른다 (보상은 합산).
  세션·구간이 바뀌거나 연습 중 교과서의 키가 바뀌면 반복을 일찍 끊는다. 시간·보상은 게임 프레임 단위.
- 세션 공통 규칙 변형 (각각 `rule_prob` 확률): 화면 반전(상하/좌우), 키 반전, 색 변경, 축 교환(키 축 교환 +
  화면 90° 회전), 게임별 변형(위 목록).
- 보상 (실전에서만): 실전 프레임마다 `step_penalty` −0.001 (600 프레임이면 −0.6, 실전 중 실패 후 흰 화면 포함),
  실패해 게임이 다시 시작되면 `fail_penalty` −0.2, 득점·사과·코인 `point_reward` +0.5,
  퐁에서 공을 내 패들로 받아치면 `hit_reward` +0.2,
  클리어 = `clear_reward × (1 + speed_bonus × (1 − 실전 프레임 / 600))` (즉시 클리어 2.0 → 제한 시간 직전 1.0).
- **초반 학습용** (`early`, 클리어 조건이 최종이 되기 전 커리큘럼 1~4단계): 근접 보상(퐁: 다가오는 공과 패들, 스네이크: 가장
  가까운 사과, 탄막: 코인 / 점수 반전이면 가장 가까운 탄). 매 프레임 `approach_reward × (직전 거리 − 지금 거리)` 라서
  가까워지면 칸당 +0.1, 멀어지면 −0.1. 목표를 달성해 새 목표로 바뀔 때는 벌점이 없고, 죽고 다시 시작해 멀어진 것은
  벌점으로 친다 (`approach_respawn`: 다가갔다 죽기를 반복해 근접 보상을 버는 것 방지).

## 커리큘럼 (`esiak/rl/ppo.py` 의 `Curriculum`)

학습은 쉬운 단계에서 시작해, 각 단계에서 최근 `curriculum_window`(200) 세션의 클리어율이
`curriculum_threshold`(0.7) 이상이면 다음 단계로 올라간다. 클리어 조건이 최종이 되기 전 단계는 초반 보상을 쓴다 (`--curriculum_early false` 로 끔) (체크포인트에 저장되어 이어서 학습할 때도 유지).

| 단계 | 1 | 2 | 3 | 4 | 5 | 6 | 7 (최종) |
|---|---|---|---|---|---|---|---|
| 클리어 조건 (`goal_level`, 퐁·사과·코인) | 0 (1·1·1) | 1 (2·2·2) | 2 (3·3·3) | 3 (3·4·4) | 4 (3·5·5) | 4 | 4 |
| 규칙 변형 확률 | 0 | 0 | 0 | 0 | 0 | `rule_prob`/2 | `rule_prob` (0.5) |
| 초반 보상 (`early`) | ✓ | ✓ | ✓ | ✓ | | | |

무작위 정책의 클리어율(변형 없음)은 조건 0: 0.78, 1: 0.21, 2: 0.02, 3 이상: 0 이다 (1단계는 거의 바로 통과).

`--curriculum false` 이면 처음부터 최종 단계로 학습한다. 평가는 기본으로 최종 단계, 영상은 기본으로 학습 중인 단계를 쓴다
(`--env_stage final|current`).

## 모델 (`esiak/rl/model.py`)

pre-norm 블록 (RMSNorm, 양방향 MHA, SwiGLU Zero Expert MoE), Muon+AdamW.
정밀도: CPU 는 fp32, bf16 하드웨어 지원 GPU(Ampere 이상)는 bf16, T4 등 그 밖의 GPU 는 fp16.
토큰 = `[최근 frames(4) 개 RGB 화면의 패치 토큰][지난 actions(8) 번 결정의 행동 토큰][읽기 토큰][연습 토큰]`,
마스크 없는 양방향 어텐션. 패치는 `patch`×`patch` (GPU 설정 8×8 = 화면당 64 토큰, CPU 설정 16×16 = 16 토큰).
- 패치 토큰 = 패치 임베딩 + **패치 위치** 임베딩(프레임 공통) + **시간**(몇 결정 전인지)
- 행동 토큰 = 실행된 키 임베딩(교과서 플레이면 교과서 키, 기록 없음은 '모름') + 시간. 그 프레임 직후에 실행된 행동은 프레임과 같은 시간값.
- 시간 표현 `time_encoding`: `emb` = 학습된 시간 임베딩을 더함, `rope` = 시간 축 RoPE (q/k 의 앞쪽 `rope_frac` 차원만 회전,
  읽기·연습 토큰은 회전 없음 = 현재 시점, 패치 위치는 어느 쪽이든 학습된 임베딩)
- 읽기 토큰 → 정책·가치, 최근 화면 패치 토큰 + 실행된 키 → 다음 화면 예측
(다음 화면 예측의 키 임베딩은 입력 키 임베딩과 따로 둔다: 묶은(tied) 가중치 없음).

- **기억 모델** (`--use_memory true`): MoE 공유 전문가 자리가 기억 신경망. 아래 "기억 신경망" 참고.
- **비교 모델** (`--use_memory false`): 같은 크기의 일반 SwiGLU 공유 전문가. 파라미터 수가 같다.
- 메인 모델 학습: **PPO** (`esiak/rl/ppo.py`). 환경 `n_envs` 개 × `rollout_len` 프레임을 모은 뒤
  `ppo_epochs` 번 × `ppo_minibatches` 개 미니배치로 재사용한다 (클리핑 `clip_eps` 0.2, GAE γ 0.995 λ 0.95,
  엔트로피, 다음 화면 예측 보조 로스 `aux_coef`). 정책·엔트로피 로스는 모델이 실제로 조작한 실전 결정에만 건다
  (연습·검은/흰 화면은 키가 무시되므로 제외, 가치·보조 로스는 전부). 연습 구간에서는 교과서 키 모방 로스(CE)를 `bc_coef` 0.5 배로 더한다 (0 이면 끔). 모방 로스는 행동 기록을 '모름'으로 가린 입력으로 계산한다 (직전 키를 따라 누르는 지름길 차단). 보상은 할인 리턴의 이동 표준편차로 나눠 스케일을 맞춘다
  이점은 롤아웃 전체(1024~2048 개) 기준으로 정규화한다 (A2C 때의 128 개 배치보다 잡음이 훨씬 적다). 세션은 끊지 않고 이어지는 과제로 본다
  (빨리 끝낼수록 다음 세션의 보상이 빨리 온다).
  기억 모델은 롤아웃 중 결정마다 단기 기억을, 장기 기억이 바뀔 때마다 장기 기억 스냅숏을 저장해, 학습 때 각 결정이
  실제로 썼던 기억(세션이 바뀐 행은 기본값)을 그대로 복원해 다시 계산한다.
  한 업데이트 = `n_envs × rollout_len` 결정 (CPU 설정 16 × 64 = 1024, GPU 설정 32 × 64 = 2048, 키 반복 2 면 게임 프레임은 약 2 배)

## 학습 / 평가

```bash
python scripts/train_rl.py --config configs/rl_gpu.json --out_dir checkpoints/rl/memory
python scripts/train_rl.py --config configs/rl_gpu.json --use_memory false --out_dir checkpoints/rl/baseline
python scripts/train_rl.py --config configs/rl_cpu.json          # CPU 용 작은 설정
# 평가: 메인 파라미터 고정, 기억만 갱신
python scripts/eval_rl.py --ckpt checkpoints/rl/memory/ckpt.pt --sessions 300
python scripts/eval_rl.py --ckpt checkpoints/rl/memory/ckpt.pt --no_memory_write   # 기억 기록 끔
python scripts/eval_rl.py --ckpt checkpoints/rl/baseline/ckpt.pt
# 플레이 영상 (GIF, 낮은 fps 로 천천히)
python scripts/play_video.py --ckpt checkpoints/rl/memory/ckpt.pt --fps 8
python scripts/play_video.py --ckpt checkpoints/rl/memory/ckpt.pt --fps 2 --skip_sessions 2 --real_only
python scripts/play_video.py --ckpt checkpoints/rl/memory/ckpt.pt --sessions 6   # 연속 6 세션 + 요약 화면
```

**플레이 영상** (`esiak/rl/video.py`): 한 세션(검은 화면 → 연습 → 실전 → 종료)을 GIF 로 저장한다 (영상 한 프레임 = 모델 결정 한 번).
학습이 끝난 뒤 만드는 영상도 평가와 같이 메인 파라미터는 고정(`model.eval()`)하고 기억 신경망만 갱신하며 플레이한다.
`--sessions N` 이면 연속한 N 세션(게임·규칙이 매번 바뀜)을 한 영상에 이어 붙이고, 끝에 세션별 게임·결과·클리어 프레임·규칙 요약 화면을 붙인다
(같은 내용을 옆에 JSON 으로도 저장). 프레임을 만들자마자 파일에 쓰므로 긴 영상도 메모리를 거의 쓰지 않는다.
왼쪽은 모델이 본 화면(연습 구간은 주황 테두리 + `PRACTICE`), 오른쪽은 모델이 실행된 키로 예측한 다음 화면이고,
아래에 게임·구간·목표 진행·연습/실전 프레임, 누른 키 → 실제 실행된 키(연습이면 교과서 키), 보상·누적 보상, 실패 횟수, 규칙, 결과가 표시된다.
기본 8 fps (`--fps`), 화면 4배 확대 (`--scale`).

학습 로그에는 최근 `metrics_window` 세션의 클리어율·평균 클리어 프레임(게임별 포함)·평균 실패 횟수,
보조 예측 로스(`aux`), 기억 기록 로스(`mem 단기 / 장기`), PPO 의 근사 KL(`kl`)·클리핑 비율(`clip`), 커리큘럼 단계, 시간 비중(`act` 행동 선택, `env` 환경,
`mem_short` 단기 기록, `mem_long` 장기 기록, `learn` 역전파·옵티마이저)이 나온다. 체크포인트(`ckpt.pt`) 의 `history` 에 로그가 함께 저장된다.
**학습 곡선** `train_curves.png` (저장할 때마다 갱신, `esiak/rl/plot.py`, PIL 만 사용): PPO 로스, 다음 화면 예측 MSE, 기억 기록 로스(단기·장기),
클리어율, 클리어 프레임을 **10 세션씩 묶어** 그린다 (옅은 선 = 묶음 값, 진한 선 = 이동 평균, 점선 = 커리큘럼 단계 상승).
평가 결과는 JSON (기억 모델 `eval_mem.json` / 기억 기록 끔 `eval_nomem.json`, 비교 모델 `eval.json`) 으로 저장된다.

## 기억 신경망 (TTT, `esiak/model/memory.py`)

- **구조**: 각 레이어 MoE 의 공유 전문가(항상 활성) 자리에 들어가는 SwiGLU. 가중치 = 학습되는 기본값 `W0` + 환경별 변화량 `Δ`.
- **세션 / 배치**: 새 세션은 `Δ = 0`(모두 같은 기본값)에서 시작하고, 환경마다 `Δ` 를 따로 가집니다.
- **단기 기억 / 장기 기억**: 기억 가중치 = `W0 + Δ_장기 + Δ_단기`. 둘 다 세션마다 0 으로 초기화.
  - **단기** (`memory_short_layers` 1): 1번 레이어 기억에만 있는 Δ. **결정마다 바로** 방금 전이 하나로 갱신.
    기록 순전파는 1번 레이어만 가동하고(라우팅 전문가 포함, 고정) 최종 norm → 헤드로 바로 간다 (메모리·시간 절약).
  - **장기**: 모든 레이어 기억의 Δ. `memory_long_every`(8) 결정(= 16 프레임)마다 모은 전이로 **모델 전체**를 가동해 갱신
    (각 전이 당시의 단기 Δ 는 고정해서 함께 씀).
- **기록 (write)**: 메인 파라미터(어텐션·라우팅 전문가·정규화·헤드)는 모두 켜되 고정하고, 기울기는 기억 Δ 로만 계산해
  기억 전용 Adam 으로 갱신합니다 (`update_memory`). 로스 = 다음 화면 MSE × `memory_frame_coef`(1.0)
  + 다음 행동 CE(정책 헤드 logits vs 실행된 키) × (연습: 교과서 키 `memory_action_practice` 1.0 / 실전: 실행한 키
  `memory_action_real` 0 = 끔(자기 행동 모방 방지) / 검은·흰 화면 0). 계수는 같아도 값의 크기(CE 약 1.8, MSE 약 0.03~0.12) 때문에
  연습 구간에서는 행동 예측의 비중이 훨씬 크고, 실전에서는 다음 화면 예측만 한다. 1번 레이어 어텐션 출력은 기억과 무관하므로 행동을 고를 때 계산한 값을 그대로 씁니다.
  순서대로 갱신하므로 `Δ` 가 RNN 의 은닉 상태처럼 동작합니다.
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
  rl/                  게임 모델(기억/비교), PPO 학습·평가·커리큘럼, 플레이 영상, 학습 곡선, 설정
scripts/
  train_rl.py          게임 강화학습 (PPO)
  eval_rl.py           게임 모델 평가 (기억만 갱신)
  play_video.py        한 세션 플레이 영상 (GIF)
main.py                대화형 명령줄 실행기 (Pydroid/PC, esiak/cli.py)
kaggle/
  run.py               Kaggle 실행기 (train / eval / video 단계, 체크포인트 자동 이어받기)
  esiak_kaggle.ipynb   Kaggle 노트북
configs/               rl_cpu.json (CPU 용 작은 설정 0.69M: d96·3층·패치 16·4 프레임·행동 8, Kaggle·Pydroid 기본), rl_gpu.json (GPU 용, 4 프레임·행동 8)
tests/                 단위 테스트
```

## Kaggle 에서 학습 (CPU)

1. `kaggle/esiak_kaggle.ipynb` 를 Kaggle 에 업로드(**File → Import Notebook**)하고, Settings 에서
   **Internet: On**, **Accelerator: None** 을 고릅니다. (GPU 가 켜져 있으면 `configs/rl_gpu.json` 으로 학습합니다.)
2. `STAGE = "train"` 으로 두고 **Save Version → Save & Run All (Commit)**. **기억 모델만** CPU 코어를 모두 써서
   학습(`configs/rl_cpu.json`)하고, 11시간이 되면 체크포인트를 저장한 뒤 플레이 영상을 만들고 끝납니다.
   출력: `rl/memory/` (`ckpt.pt`, `train.log`, `train_curves.png`, `config.json`, `play.gif` = 연속 3 세션).
   이전 형식(RGBA·변경 키) 체크포인트는 이어 받지 않고 처음부터 학습합니다.
   비교 모델은 나중에 `EXTRA = "--model baseline"` 으로 따로 학습합니다 (`--model both` 면 코어를 반씩 나눠 동시에).
3. 이어서 학습: **Add Input → Your Work → 이 노트북의 출력(이전 버전)** 을 붙이고 다시 실행합니다 (커리큘럼 단계도 이어짐).
4. `STAGE = "eval"`: 메인 파라미터 고정, 기억만 갱신하며 평가 → `rl/memory/eval_mem.json`,
   `rl/memory/eval_nomem.json` (기억 기록 끔). 비교 모델을 학습했다면 `--model both` 로 `rl/baseline/eval.json` 도.
5. `STAGE = "video"`: 플레이 영상만 다시 만들기 (`EXTRA = "--video_sessions 6 --fps 2"`, 실전만: `--real_only`).

`EXTRA` 예: `--model baseline` (비교 모델, 기본은 memory), `--hours 6`, `--sessions 500`, `--env_stage current` (eval 을 학습 중 단계로).
명령줄: `python kaggle/run.py --stage train|eval|video [--model memory|baseline|both] [그 밖의 학습/평가/영상 인자]`.

## 휴대폰에서 실행 (Pydroid 3, `main.py`)

저장소 맨 위의 `main.py` 가 같은 폴더의 `esiak` 패키지를 불러와 대화형 명령줄(`esiak/cli.py`)을 띄웁니다.

1. Pydroid 3 메뉴 → **Pip** 에서 `torch`, `numpy`, `pillow` 설치.
2. 저장소를 폰에 받기 (GitHub 의 **Code → Download ZIP** 후 압축 해제, 또는 Pydroid 터미널에서 `git clone`).
3. 저장소 폴더의 `main.py` 를 Pydroid 로 열어 실행하고, 프롬프트 `esiak>` 에 명령어 입력 (`help` 로 목록):

```
train memory 2            기억 모델 2시간 학습 (정지 버튼 → 저장 후 멈춤, 다시 실행하면 이어서)
train baseline 2          비교 모델 학습
status                    학습 기록 요약 (업데이트, 커리큘럼 단계, 최근 클리어율)
eval memory 100           평가 (메인 고정, 기억만 갱신). nomem / greedy / current 추가 가능
video memory sessions=5   연속 5 세션 플레이 영상 GIF + 요약 화면 (연습 포함, fps=2 로 천천히, real = 실전만)
where                     저장 폴더 (Kaggle 의 rl/memory/ckpt.pt 를 esiak_runs/memory/ 에 복사하면 이어서 사용)
```

설정은 CPU 설정(`configs/rl_cpu.json`)과 같고, `이름=값` 으로 덮어씁니다 (예: `train memory 1 n_envs=8`,
`video memory games=snake`). 결과는 `main.py` 옆 `esiak_runs/` 에 저장됩니다. PC 에서도 `python main.py` 로 같습니다.

## 로컬 동작 확인

```bash
pip install -r requirements.txt
python -m pytest -q tests
python scripts/train_rl.py --config configs/rl_cpu.json --total_updates 3 --log_interval 1
```
