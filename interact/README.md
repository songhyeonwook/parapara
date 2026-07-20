# interact — 사람이 말한 동작을 로봇이 수행

자연어 명령(한/영) → **Gemini가 판단** → OpenArm v1 스킬 선택·파라미터화 →
편안함 IK로 궤적 생성 → RViz 실행. 2단계(사람-소통)의 첫 걸음.

## 한 명령

```bash
cd ~/pinocchio/interact
./say.sh "wave hello with your right hand"
./say.sh "왼손으로 앞에 있는 물건을 집어"
./say.sh "이리와 손짓해줘"
```

## 구성

- `command_to_action.py` — Gemini가 명령을 `{skill, params, say}`로 해석
  (`GEMINI_API_KEY` 없거나 실패 시 키워드 폴백으로 오프라인 동작).
- `skills.py` — 손-공간 파라미터 스킬 라이브러리 + 태스크→관절 궤적 빌더.
  모든 스킬이 편안함 IK(`dance/ik_dense`)로 풀려 로봇 자연 워크스페이스 안에서 동작.
- `run_command.py` — 오케스트레이터 (`--play`로 RViz까지).

## 스킬 (Gemini가 여기서 고름)

| 스킬 | 설명 |
|---|---|
| home | 편한 자세로 |
| raise_arm / raise_both | 팔 들기 |
| wave / beckon | 인사 / 이리와 |
| point {front,up,left,right,down} | 가리키기 |
| clap | 박수 |
| reach {target} | 손을 특정 위치로 |
| pick {target} | 물건 집어 들기 (그리퍼) |
| give | 앞으로 내밀고 놓기 |

base 좌표계: x=앞, y=왼쪽, z=위 (m). 어깨 도달 ~0.45m.

## 설계 노트 (CEM 방향과의 관계)

지금은 **스킬 라우팅**(LLM이 정해진 스킬 중 선택). 다음 단계로,
`research/expressive_manipulation_proposal.md`의 표현 불변량·인간 결합을
스킬 실행에 결합 → 같은 "집어"라도 상황·상대에 맞춰 표현이 달라지는 방향.
지각(카메라)이 붙으면 target을 말이 아니라 인식으로 채운다.
