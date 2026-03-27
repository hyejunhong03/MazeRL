# RL Maze Explorer — 실험 기록

## 프로젝트 개요
절차적 생성(DFS) 미로 환경에서 강화학습 에이전트가 커리큘럼 학습(5×5 → 7×7 → 9×9 → 11×11)으로 미로를 푸는 프로젝트.

---

## 실험 결과 요약

| 실험 | 알고리즘 | 관측 | 네트워크 | 5×5 | 7×7 | 9×9 | 11×11 | 소요시간 |
|------|----------|------|----------|-----|-----|-----|-------|---------|
| PPO v1 | PPO | 전역(패딩) | MLP 2층 128 | 100% | 0% | 0% | 0% | ~3분 |
| PPO v2 | PPO | 전역(패딩) | MLP 2층 256 | 100% | ~90% | ~50% | ~30-40% | ~8분 |
| **PPO v3** | **PPO** | **전역(패딩)** | **MLP 3층 256** | **100%** | **~100%** | **~60-70%** | **~50%** | **~13분** |
| PPO v4 (CNN) | PPO | 전역(2D패딩) | CNN 3층+Linear | 100% | ~100% | ~2-10% | ~0% | ~28분 |
| PPO v5 (로컬) | PPO | 로컬5×5+골방향 | MLP 3층 256 | 100% | ~90-100% | ~50-68% | ~10-34% | ~6분 |
| DQN v1 | Dueling DDQN+PER | 전역(패딩) | MLP 3층 256 | 100% | ~96% | ~0% | ~0% | ~25분 |
| LSTM v1 | PPO+LSTM | 전역(패딩) | MLP 2층+LSTM | 100% | ~30% | ~4% | ~0% | ~37분 |
| LSTM v2 | PPO+LSTM | 전역(패딩) | MLP 2층+LSTM | 100% | ~76% | ~2% | ~0% | ~78분 |

**최고 성능: PPO v3**

---

## 각 실험 상세

### PPO v1 (baseline)
- **파일**: `maze_rl_project.py` (초기 버전)
- **설정**: MLP 2층(128), lr=3e-4, ent_coef=0.02, episodes=400
- **결과**: 5×5만 해결. 네트워크 용량과 에피소드 수 부족
- **결과 파일**: `results/maze_rl_results.png`

### PPO v2
- **파일**: `maze_rl_project.py`
- **변경**: hidden 128→256, lr 3e-4→5e-4, ent_coef 0.02→0.05, episodes 400→800, rollout 1024→2048
- **결과**: 7×7 해결(~90%), 9×9/11×11 부분적으로 학습됨
- **결과 파일**: `results/maze_rl_results_v2.png`

### PPO v3 (최고 성능)
- **파일**: `maze_rl_project.py` (현재 버전)
- **변경**: backbone 2층→3층, episodes 800→1500, LR 선형 감소(min 0.02), goal_reward=10+maze_size
- **결과**: 7×7 ~100%, 9×9 ~60-70%, 11×11 ~50%
- **분석**: MLP 깊이 증가와 보상 스케일링이 효과적. LR decay로 안정적 수렴
- **결과 파일**: `results/maze_rl_results_v3.png`, `results/ppo_maze_model_v3.pt`

### PPO v4 (CNN)
- **파일**: `maze_rl_project.py` (이후 v3으로 롤백)
- **변경**: MLP→CNN(Conv2d 3층 + Linear), episodes 2000
- **결과**: 9×9 이상 완전 실패
- **실패 원인**: CNN 파라미터 과다(~200만), 제로패딩이 CNN에 비효율, LR decay가 너무 빠름
- **결과 파일**: `results/maze_rl_results_v4.png`

### PPO v5 (로컬 관측)
- **파일**: `maze_rl_project.py` (이후 v3으로 롤백)
- **변경**: 전역 관측→로컬 5×5 시야(25) + 골 상대좌표(2) = 27차원, MLP 3층 256
- **결과**: v3보다 하락. 11×11에서 불안정
- **실패 원인**: 로컬 시야만으로는 미로의 전체 구조(막다른 길 여부) 판단 불가. 골 방향은 직선 방향일 뿐 우회 경로 정보 없음
- **결과 파일**: `results/maze_rl_results_v5.png`

### DQN v1 (Dueling Double DQN + PER)
- **파일**: `maze_dqn_project.py`
- **설정**: Dueling DDQN, PER(SumTree, alpha=0.6), eps 1.0→0.05, lr=1e-4, batch=128, buffer=200K
- **결과**: 7×7까지 학습되나 9×9부터 완전 실패
- **실패 원인**: 오프폴리시 리플레이 버퍼에 이전 레벨 경험이 남아 커리큘럼 전환 시 catastrophic interference. epsilon이 너무 빠르게 감소
- **결과 파일**: `results/dqn_maze_rl_results_v1.png`, `results/dqn_maze_model_v1.pt`

### PPO+LSTM v1
- **파일**: `maze_ppo_lstm_project.py`
- **설정**: MLP 2층(256) encoder + LSTM(128), truncated BPTT(seq_len=32), episodes=1500
- **결과**: 7×7 ~30%, 9×9 이상 거의 0%
- **실패 원인**: LSTM 학습이 MLP보다 훨씬 느림. 전역 관측에서는 "기억"이 불필요(모든 정보가 현재 프레임에 존재). seq_len=32로는 긴 에피소드의 장기 의존성 학습 불가
- **결과 파일**: `results/ppo_lstm_maze_results_v1.png`, `results/ppo_lstm_maze_model_v1.pt`

### PPO+LSTM v2
- **파일**: `maze_ppo_lstm_project.py` (현재 버전)
- **변경**: episodes 1500→3000
- **결과**: 7×7 ~76%로 v1 대비 개선, 9×9 여전히 ~2%
- **분석**: 에피소드 2배 늘렸지만 시간 대비 효율이 PPO v3의 1/5 수준
- **결과 파일**: `results/ppo_lstm_maze_results_v2.png`, `results/ppo_lstm_maze_model_v2.pt`

---

## 핵심 교훈

### PPO가 이 환경에서 최적인 이유
1. **온폴리시 학습**이 커리큘럼 전환에 안정적 (매 롤아웃마다 버퍼 초기화)
2. **클리핑**으로 정책 급변 방지 → 이전 레벨에서 배운 지식이 보존됨
3. 매번 새 미로가 생성되므로 **최신 경험**이 가장 가치있음

### 전역 관측 + MLP가 최적인 이유
1. 전체 미로가 보이므로 "현재 관측 → 최적 행동"의 **단순 매핑**으로 충분
2. CNN은 11×11 입력에 대해 과도한 파라미터, MLP가 더 효율적
3. LSTM은 전역 관측에서 불필요 (부분 관측 환경에서만 유리)
4. 로컬 관측은 미로 전체 구조 파악 불가

### 효과적이었던 튜닝
- 네트워크 깊이 증가 (2층→3층): 복잡한 미로 패턴 학습
- 엔트로피 계수 증가 (0.02→0.05): 탐색 강화로 골 도달 경험 확보
- LR 선형 감소: 초반 빠른 탐색 + 후반 안정적 수렴
- 보상 스케일링 (goal_reward=10+size): 큰 미로에서의 성공에 더 큰 인센티브

---

## 파일 구조

```
maze/
├── maze_rl_project.py          # PPO v3 (최고 성능, 메인)
├── maze_dqn_project.py         # DQN + PER 실험
├── maze_ppo_lstm_project.py    # PPO + LSTM 실험
├── EXPERIMENTS.md              # 이 파일
├── CLAUDE.md                   # Claude Code 가이드
└── results/
    ├── maze_rl_results.png         # PPO v1
    ├── maze_rl_results_v2.png      # PPO v2
    ├── maze_rl_results_v3.png      # PPO v3 (최고)
    ├── maze_rl_results_v4.png      # PPO CNN
    ├── maze_rl_results_v5.png      # PPO 로컬관측
    ├── dqn_maze_rl_results_v1.png  # DQN
    ├── ppo_lstm_maze_results_v1.png # LSTM v1
    ├── ppo_lstm_maze_results_v2.png # LSTM v2
    ├── ppo_maze_model_v3.pt        # PPO v3 모델
    ├── dqn_maze_model_v1.pt        # DQN 모델
    ├── ppo_lstm_maze_model_v1.pt   # LSTM v1 모델
    └── ppo_lstm_maze_model_v2.pt   # LSTM v2 모델
```
