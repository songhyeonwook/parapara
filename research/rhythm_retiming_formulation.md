# Rhythm-Preserving Time Reparameterization for Robot Dance Retargeting

*(작성: 2026-07-08, 논문/특허 공용 기술 정식화 초안)*

## 1. 문제 배경과 동기

영상에서 리타겟팅한 춤 동작을 로봇이 수행할 때, 로봇의 속도·가속 한계
때문에 동작을 느리게 재생해야 하는 경우가 많다. 현재의 관행(본
프로젝트 포함)은 **균일 시간 스케일링**(예: 전체 3배 슬로우)인데, 이는
두 가지 문제를 갖는다:

1. **과잉 감속**: 전체 춤에서 가장 빠른 한 구간이 요구하는 배율로 춤
   전체를 늦춘다. 느린 구간은 필요 이상으로 느려진다.
2. 균일 스케일링은 비트 간 상대 타이밍(리듬 구조)은 보존하지만, 곡의
   원 템포에서 멀어질수록 "같은 춤"이라는 인상이 약해진다.

반대로 구간별로 제각기 최소시간으로 재생(TOPP식 time-optimal)하면
리듬 구조가 완전히 파괴된다. 즉 **실행 가능성(feasibility)과 리듬
충실도(rhythmic fidelity) 사이의 트레이드오프**가 존재하며, 이를
명시적으로 최적화한 정식화는 선행연구에 없다.

### 선행연구와의 차별점

| 선행연구 | 접근 | 한계 |
|---|---|---|
| Nakaoka et al. (HRP-2 folk dance, 2003-) | 모캡 → 프리미티브 분할 → 수작업 타이밍 | 타이밍이 사전 프로그래밍 |
| Shiratori, Kudoh, Nakaoka, Ikeuchi (2007) | 음악 피드백용 상체/하체 동작 시간 스케일링 | 휴리스틱 규칙 기반, 최적성 개념 없음 |
| Oliveira et al. (2012), "Overcoming Motor-Rate Limitations…" | 온라인 비트 메트리컬 레벨 전환(반박자 춤) | 온라인 휴리스틱, 오프라인 최적 재타이밍 아님 |
| TOPP / TOPP-RA (Pham & Pham, 2018) | 경로 고정, 최소시간 재매개변수화 | 목적이 최소시간뿐 — 리듬 구조 무시 |
| GMR (ICRA 2026), VideoMimic (CoRL 2025) | 공간적 리타겟팅/RL 추종 | 시간 구조는 다루지 않음 |

**본 정식화의 기여 주장(claim)**: 포즈 히트(비트) 구조를 보존 대상으로
정의하고, 구간별 템포 배율에 대한 **볼록 최적화**로 실행가능-리듬충실
트레이드오프의 파레토 프론티어를 계산 가능하게 만든 최초의 정식화.

## 2. 문제 설정

### 입력
- 리타겟팅된 관절 키포즈 시퀀스 \(q_0, q_1, \dots, q_K \in \mathbb{R}^n\)
  (본 파이프라인의 pose-hit 검출기: 사지 방향 각속도의 국소 최소점).
- 원본 영상의 포즈 히트 시각 \(t_0 < t_1 < \dots < t_K\),
  구간 길이 \(\tau_i = t_{i+1} - t_i\) (원본 리듬 구조).
- 로봇 한계: 관절 속도 \(v_{\max}\), 가속 \(a_{\max}\)
  (일반화: 토크 한계 — §6).

### 결정 변수
구간별 **템포 배율** \(s_i = T_i / \tau_i > 0\), 여기서 \(T_i\)는 로봇이
구간 \(i\)를 수행하는 시간. \(s_i = 1\)이면 원속도, \(s_i = 3\)이면 해당
구간만 3배 슬로우.

### 구간별 실행가능성 (TOPP식 하한)
구간 내 보간을 smoothstep \(\sigma(u) = 3u^2 - 2u^3\)으로 두면
(\(\Delta_i = \max_j |q_{i+1,j} - q_{i,j}|\), 관절별 최대 변위):

- 최대 속도 \(= \tfrac{3}{2}\Delta_i / T_i \le v_{\max}\)
  \(\Rightarrow T_i \ge \tfrac{3\Delta_i}{2 v_{\max}}\)
- 최대 가속 \(= 6\Delta_i / T_i^2 \le a_{\max}\)
  \(\Rightarrow T_i \ge \sqrt{6\Delta_i / a_{\max}}\)

따라서 \(s_i \ge s_i^{\min} := \frac{1}{\tau_i}\max\!\left(
\tfrac{3\Delta_i}{2v_{\max}},\ \sqrt{6\Delta_i/a_{\max}}\right).\)

(일반 보간/밀집 궤적에서는 \(s_i^{\min}\)을 해당 구간의 원속도 프로파일
최대값으로부터 동일하게 계산 — 하한이 상수라는 구조는 유지된다.)

### 리듬 충실도의 정의
리듬 구조는 구간 길이의 **비율** \(\{\tau_i/\tau_j\}\)이다. 재생 후
비율은 \(\{s_i\tau_i / (s_j\tau_j)\}\)이므로, 모든 \(s_i\)가 같을 때
(균일 스케일) 비율이 완전 보존된다. 로그 템포
\(x_i := \log s_i\)를 도입하면 비율 왜곡은 \(|x_i - x_j|\)로
대칭적으로 측정된다.

## 3. 최적화 정식화

\[
\begin{aligned}
\min_{x \in \mathbb{R}^{K},\, \mu \in \mathbb{R}} \quad
& \underbrace{\sum_{i} w_i (x_i - \mu)^2}_{\text{리듬 왜곡}}
\;+\; \alpha \underbrace{\sum_{i} (x_{i+1} - x_i)^2}_{\text{템포 급변 억제}}
\;+\; \lambda\, \underbrace{\mu}_{\text{전체 감속 페널티}} \\
\text{s.t.}\quad & x_i \ge \log s_i^{\min} \quad \forall i
\end{aligned}
\]

- \(\mu\)는 평균 로그 템포(전체 배속). 첫 항이 0이면 완전 균일
  스케일(리듬 완전 보존).
- \(w_i = \tau_i\) (긴 구간의 왜곡이 더 들리므로 길이 가중).
- \(\alpha\): 인접 구간 간 템포 변화(루바토)의 부드러움. 사람 청지각은
  급격한 템포 점프에 민감하고 완만한 루바토에는 관대하다는 음악심리학
  근거를 인용 가능.
- \(\lambda \ge 0\): 왜곡-감속 트레이드오프 파라미터. \(\lambda\) 스윕이
  파레토 프론티어를 준다.

**명제 1 (볼록성).** 목적함수는 \((x,\mu)\)에 대해 볼록(이차)이고
제약은 박스 제약이므로 위 문제는 볼록 QP이며 전역 최적해를 갖는다. ∎

**명제 2 (균일 스케일 지배).** 실행가능한 균일 스케일의 최솟값은
\(s_{\text{unif}} = \max_i s_i^{\min}\)이고 총 시간은
\(s_{\text{unif}}\sum_i \tau_i\). 본 정식화의 해는 임의의
\(\lambda>0\)에서 총 시간 \(\sum_i e^{x_i}\tau_i \le
s_{\text{unif}}\sum_i \tau_i\)를 만족한다 (균일해가 feasible점이므로).
즉 **리듬 왜곡을 유한하게 허용하는 대가로 총 시간이 단조 감소**한다. ∎

### 확장: 메트리컬 양자화 (특허 청구항 후보)
전체 배속 \(e^\mu\)를 음악적으로 의미 있는 비율
\(\{1, \tfrac{4}{3}, \tfrac{3}{2}, 2, 3, 4\}\)로 제한하면(반박자/삼분박
춤), 재생 음악을 정수비로 시간 신장할 때 비트가 정확히 정렬된다.
\(\mu\)에 대한 이산 선택 + 각 후보에서 볼록 QP → 혼합이산이지만 후보가
유한하므로 완전 열거 가능.

## 4. 평가 지표

1. **리듬 왜곡** \(D = \operatorname{std}_w(x_i)\) (균일 스케일이면 0).
2. **총 재생 시간** \(T_{\text{tot}} = \sum e^{x_i}\tau_i\)
   (짧을수록 원 템포에 가까움).
3. 파레토 곡선: \(\lambda\) 스윕으로 \((D, T_{\text{tot}})\) 플롯.
   기준점: (a) 균일 최소 스케일 \((0, s_{\text{unif}}\Sigma\tau)\),
   (b) 구간별 최소시간(TOPP식) \((D_{\max}, \Sigma s_i^{\min}\tau_i)\).
4. (사용자 스터디 계획) 같은 춤을 세 방식으로 재생한 영상 비교 —
   "원본과 같은 춤으로 느껴지는가" 리커트 척도.

## 5. 실험 계획 (본 리포지토리 자산 활용)

- 데이터: parapara2/3 (이미 pose-hit 검출·리타겟팅 완료).
- 구현: `dance/retiming.py` — \(s_i^{\min}\) 계산 + QP(proxsuite) +
  세 기준선 비교, `choreo_from_video.py`에 `--retime` 옵션.
- 가설: 균일 3배 슬로우 대비, 같은 리듬 왜곡 예산(예: D ≤ 0.1)에서
  총 시간 20-40% 단축(빠른 스윙 구간만 국소 감속).

## 6. 일반화 방향 (논문 확장 절)

- 토크 한계: \(s_i^{\min}\)을 구간별 TOPP-RA 하한으로 대체 (LP로 계산,
  구조 불변).
- 밀집 궤적 재타이밍: 구간 상수 배율 대신 조각별 선형 \(x(t)\) —
  여전히 볼록.
- 온라인 버전: 라이브 음악 템포 추종과 결합 (Oliveira et al. 2012의
  원칙화된 대체).
- 지각 가중치 \(w_i\)의 학습: 사용자 스터디 데이터로 회귀.

## 7. 특허 청구항 소재 (초안 메모)

1. [방법] 영상에서 검출한 포즈 히트 구간별로, 로봇 구동 한계로부터
   유도된 구간별 최소 템포 배율을 하한 제약으로 하고 로그 템포의
   분산(리듬 왜곡)과 총 재생 시간의 가중합을 최소화하는 볼록 최적화로
   구간별 재생 속도를 결정하는 로봇 동작 재타이밍 방법.
2. [종속] 전체 배속을 음악적 정수비 집합으로 양자화하여 반주 음악의
   시간 신장과 비트를 정렬하는 방법.
3. [종속] 인접 구간 템포 변화율에 평활 페널티를 부여하는 방법.
4. [시스템] 위 방법을 포즈 추정-리타겟팅-충돌 필터와 결합한 파이프라인.

## 참고문헌 (초안)

- S. Nakaoka et al., "Generating Whole Body Motions for a Biped Humanoid
  Robot from Captured Human Dances," ICRA 2003.
- T. Shiratori, S. Kudoh, S. Nakaoka, K. Ikeuchi, "Temporal Scaling of
  Upper Body Motion for Sound Feedback System of a Dancing Humanoid
  Robot," IROS 2007.
- J. L. Oliveira et al., "Overcoming Motor-Rate Limitations in Online
  Synchronized Robot Dancing," Int. J. Comput. Intell. Syst., 2012.
- H. Pham, Q.-C. Pham, "A New Approach to Time-Optimal Path
  Parameterization Based on Reachability Analysis," IEEE T-RO 2018.
- Y. Ze et al., "GMR: General Motion Retargeting," ICRA 2026.
- A. Allshire et al., "Visual Imitation Enables Contextual Humanoid
  Control (VideoMimic)," CoRL 2025.
- D. Müller et al., "Olaf: Bringing an Animated Character to Life in the
  Physical World," arXiv:2512.16705, 2025.
