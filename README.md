# MazeRL

절차적으로 생성한 미로에서 **전문가 시연 기반 모방학습(BC, DAgger)**과 **강화학습(PPO)**을 같은 평가 체계로 비교하는 프로젝트입니다. 시연의 양과 질, BC → RL fine-tuning, 부분 관측(로컬 시야, 누적 지도)까지 다룹니다.

<p align="center">
  <img src="figures/rollout_compare.gif" width="520" alt="같은 11×11 미로에서 PPO는 헤매고, one-hot 입력 BC는 44스텝 최단 경로로 도착">
  <img src="figures/partial_explore.gif" width="260" alt="5×5 시야와 누적 지도로 탐색하는 정책: 막다른 길에 들어갔다가 되돌아와 골에 도착">
</p>

## 주요 특징

- **절차적 미로 생성**: 랜덤 DFS 완전 미로(5×5~11×11), 루프 있는 미로, 무작위 출발점
- **고정 평가 체계**: 크기별 200개 테스트 미로, seed 3~4개 평균 ± 표준편차, 성공률·SPL·충돌·경로 효율
- **모방학습**: BFS 전문가 → Behavior Cloning, DAgger, 불완전 시연(무작위 실수, 체계적 우회 습관, DART)
- **강화학습**: PPO(Actor-Critic, GAE, clipping) 직접 구현, BC 초기화 fine-tuning(critic 분리, KL 페널티)
- **부분 관측**: 5×5 로컬 시야, 누적 점유 지도, 전체 지도를 아는 전문가 vs 지도만 보는 전문가
- **재현성**: 모든 표와 그림은 `runs/`의 결과 JSON에서 스크립트로 재생성(`make_figures.py`)

## 실험 결과

고정 테스트 세트(크기별 200개), seed 3~4개, 최종 모델 기준 성공률(평균 ± 표준편차). 11×11 기준:

| 방법 | 입력 인코딩 | 출발 | 11×11 (greedy) | 11×11 (sampled) | 루프 미로 11×11 (greedy) |
|------|------|-----|-----|-------|------|
| PPO v3 | 스칼라 | 모서리 | 0% | 1±1% | 0% |
| PPO v3 | one-hot 평면 | 모서리 | 0% | 2±1% | 0% |
| PPO + 로컬 5×5 시야 (옛 v5 재구현) | 로컬 | 모서리 | 0% | 26±4% | 1% |
| BC, 시연 4000개/크기 | 스칼라 | 모서리 | 33±3% | 79±2% | 9% |
| BC, 시연 16000개/크기 | 스칼라 | 모서리 | 78±1% | 97±2% | 22% |
| **BC, 시연 4000개/크기** | **one-hot 평면** | 모서리 | **96±1%** | **98±1%** | **58%** |
| BC, **부분 관측**(누적 지도, 5×5 시야) | one-hot 평면 | 무작위 | 70±3% | 75±1% | 59% |
| BFS oracle | – | – | 100% | – | 100% |

5×5·7×7은 모든 모방학습 방법에서 100%. 부분 관측 행은 무작위 출발 테스트셋 기준.

**핵심 결과**
- **전문가 시연 기반 BC가 PPO를 압도한다.** PPO는 입력 인코딩을 바꿔도 9×9 이상을 풀지 못한다.
- **입력 인코딩이 가장 큰 변수였다.** 같은 데이터에서 스칼라를 one-hot 평면으로만 바꿔도 11×11이 33%→96%로 오른다. 시연을 4배로 늘린 효과(78%)보다 크다.
- **부분 관측에서도 전체 지도를 아는 전문가를 모방하는 편이 낫다.** 누적 지도 학생은 privileged 전문가를 따라 했을 때(70%)가 모방 가능한 optimistic 전문가를 따라 했을 때(53%)보다 좋았다.
- **같은 라벨 예산이면 DAgger보다 전문가 시연을 더 모으는 쪽이 나았다**(전체 관측, 부분 관측 모두).
- **시연 품질은 틀린 양보다 틀린 방식이 중요했다.** 무작위 실수(7.5%)보다 갈림길에서 막다른 길로 들어가는 체계적 습관(9.7%)이 9×9 성공률을 훨씬 크게 떨어뜨렸다(90% vs 47%, 스칼라 인코딩).
- **BC 정책을 PPO로 그대로 fine-tuning하면 정책이 무너진다.** critic 분리와 KL 페널티를 함께 써야 유지되고, 그래도 BC를 넘지 못했다.
- 이전 README에 적혀 있던 "PPO v3 9×9 ~70%, 11×11 ~50%"는 재현되지 않아 수정했다. 커밋된 결과 그림에도 9×9 4%, 11×11 2%로 찍혀 있었다. 반면 로컬 관측 PPO(v5)의 학습 중 수치는 재현됐다.
- 자세한 설정과 해석은 [EXPERIMENTS.md](EXPERIMENTS.md) 참고.

### 그래프

<p align="center"><img src="figures/headline.png" width="760" alt="방법별 11×11 성공률"></p>

<details>
<summary><b>세부 실험 그래프 4개</b>: 시연 수, 시연 품질, BC→PPO fine-tuning, 부분 관측</summary>

<p align="center"><img src="figures/demo_scaling.png" width="620" alt="시연 수에 따른 11×11 성공률"></p>

<p align="center"><img src="figures/demo_quality.png" width="760" alt="시연 품질에 따른 9×9 성공률"></p>

<p align="center"><img src="figures/finetune_curves.png" width="820" alt="BC 초기화 PPO fine-tuning 검증 곡선"></p>

<p align="center"><img src="figures/partial_observation.png" width="720" alt="부분 관측에서 관측 종류와 전문가별 11×11 성공률"></p>

</details>

### 평가 지표

`evaluate.py`로 계산한다. 학습 중 성공률이 아니라, 학습이 끝난 정책을 고정 미로에서 평가한다.

| 지표 | 정의 |
|------|------|
| Success | 제한 스텝(`size²×3`) 안에 골에 도달한 비율 |
| SPL | Success weighted by Path Length. 최단 경로 대비 효율 (벽 충돌도 스텝에 포함) |
| Collisions | 에피소드당 벽 충돌 횟수 |
| Path ratio | 성공한 에피소드의 (실제 스텝 / 최단 경로) |

테스트 세트는 세 가지다. `perfect`는 학습 분포와 같은 DFS 완전 미로(모서리 출발)이고, `loops10`은 내부 벽의 10%를 뚫어 경로가 여러 개인 미로, `perfect_rs`는 출발점이 무작위인 완전 미로다.

## 환경

### 관측 (Observation)
| 이름 | 내용 | 차원 |
|------|------|------|
| `full` (스칼라) | 미로 전체를 1차원으로 펼친 벡터. 벽(1)·통로(0)·에이전트(2)·골(3)을 3으로 나눔. 원래 설정 | 121 |
| `fullmap` (one-hot) | 미로 전체를 평면 5개(통로, 벽, 방문, 에이전트, 골)로 표현 | 605 |
| `local` | 에이전트 주변 5×5 시야(벽, 골) + 골 상대 좌표 | 52 |
| `map` | 5×5 시야로 본 칸만 누적한 지도. `fullmap`과 같은 평면, 미탐색 칸은 0 | 605 |

작은 미로는 11×11 프레임 왼쪽 위에 배치해 네트워크 하나로 모든 크기를 처리한다.

### 행동 (Action)
4방향 이동: 상(0), 하(1), 좌(2), 우(3)

### 보상 (Reward)
| 이벤트 | 보상 |
|--------|------|
| 골 도달 | +10.0 + maze_size |
| 벽 충돌 | -0.2 |
| 매 스텝 | -0.05 + 0.1 × (맨해튼 거리 감소량) |

PPO만 보상을 쓴다. 맨해튼 거리 보상은 미로와 맞지 않는다. 최단 경로 스텝의 33~40%가 맨해튼 거리를 늘리기 때문이다([EXPERIMENTS.md](EXPERIMENTS.md) 2단계).

## 실행 방법

### 요구사항
- Python 3
- PyTorch
- NumPy
- Matplotlib

### 설치 및 실행

```bash
pip install torch numpy matplotlib
```

```bash
# PPO 학습 + 고정 테스트 세트 평가 (seed별)
python3 train_ppo.py --seed 0

# BFS 전문가 → BC(시연 1000/2000/4000개) + DAgger (seed별)
python3 train_imitation.py --seed 0

# 체크포인트 / oracle / 무작위 정책 평가
python3 evaluate.py --policy ppo --ckpt runs/ppo_seed0/model.pt --sample --test-set loops10
python3 evaluate.py --policy oracle

# seed 간 평균 ± 표준편차
python3 summarize.py runs/ppo_seed*/eval_perfect_sampled.json

# 시연 수(n250~n16000)와 품질(noisy, DART, detour) 실험
python3 train_demos.py --seed 0 --config all

# 부분 관측: 관측(full/fullmap/local/map) × 전문가(privileged/optimistic)
python3 train_partial.py --seed 0 --obs map --expert privileged
python3 train_partial.py --seed 0 --obs local --ppo

# BC 체크포인트를 PPO로 fine-tuning (train_imitation.py 이후)
python3 train_finetune.py --seed 0 --variant warmup_kl --init bc2000 --separate-critic --tag _sep

# 기존 실험 스크립트 (결과 그림 생성)
python3 maze_rl_project.py        # PPO v3
python3 maze_dqn_project.py       # DQN + PER
python3 maze_ppo_lstm_project.py  # PPO + LSTM

# README 그림·GIF 재생성 (runs/ 결과 기반)
python3 make_figures.py

# 테스트
python3 -m pytest -q tests
```

결과는 `results/` 폴더에 시각화 이미지(.png)와 모델 가중치(.pt)로 저장됩니다.

## 프로젝트 구조

```
MazeRL/
├── mazerl/
│   ├── env.py              # MazeEnv (모든 스크립트 공용), BFS 거리
│   ├── ppo.py              # Actor-Critic, GAE, PPO, 커리큘럼 학습 루프
│   ├── imitation.py        # BFS 전문가 라벨, Behavior Cloning, DAgger, 불완전 시연자
│   ├── partial.py          # 로컬 시야, 누적 지도, privileged/optimistic 전문가
│   └── evaluation.py       # 고정 테스트 세트, 정책 래퍼, 지표
├── train_ppo.py            # seed별 학습 + 평가 → runs/ppo_seed<N>/
├── train_imitation.py      # BC / DAgger 학습 + 평가 → runs/{bc*,dagger}_seed<N>/
├── train_finetune.py       # BC → PPO fine-tuning 변형들 → runs/ft_*_seed<N>/
├── train_demos.py          # 시연 수·품질 실험 → runs/demo_*_seed<N>/
├── train_partial.py        # 부분 관측·인코딩 실험 → runs/po_*_seed<N>/
├── make_figures.py         # README 그림·GIF 생성 → figures/
├── evaluate.py             # 체크포인트 / oracle / random 평가
├── summarize.py            # seed 간 집계
├── tests/                  # 환경 호환성, 테스트 세트, 지표 검증
├── data/                   # 고정 테스트 미로 (test_perfect, test_loops10)
├── maze_rl_project.py      # PPO v3 실험 + 결과 그림
├── maze_dqn_project.py     # Dueling Double DQN + PER
├── maze_ppo_lstm_project.py# PPO + LSTM
├── figures/                # README 그림·GIF
├── EXPERIMENTS.md          # 실험 기록 (재현 검증 포함)
└── results/                # 기존 결과 그림, 모델
```

## 현재까지의 관찰

- 스칼라 한 칸 한 값 인코딩은 MLP에게 불리하다. 1~3단계의 절대 수치는 이 인코딩 기준이다.
- 모서리 출발 미로에서는 5×5 시야만으로 낙관적 계획을 세워도 항상 최단 경로가 나온다. 그래서 부분 관측 실험은 무작위 출발로 했다.
- PPO는 인코딩과 무관하게 큰 미로에서 실패한다. 로컬 관측이 PPO에는 가장 나았다.
- 결정론적(greedy) 정책은 벽에 부딪히면 같은 관측을 받아 무한 반복한다. 그래서 평가는 greedy와 sampled를 모두 보고한다.
