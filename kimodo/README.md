# kimodo — 텍스트 → 모션 → OpenArm 춤

NVIDIA [Kimodo](https://github.com/nv-tlabs/kimodo)(kinematic motion diffusion,
로보티즈 AI Sapiens가 쓰는 그 모델)로 **텍스트 프롬프트만으로 춤 모션을 생성**해
기존 파이프라인(D-F: 게이트 → 리타게팅 → 리듬 리타이밍 → 충돌 QP)에 물리는 실험.
영상 없이 "para para dance" 같은 문장으로 OpenArm 춤 궤적을 만든다.

## 구성 (저장소에는 스크립트만 포함)

- `kimodo_to_coords.py` — SOMA30 npz(`posed_joints` [T,30,3], 월드, 30fps) →
  가상 정면 카메라 좌표 CSV(60fps 업샘플, GVHMR 어댑터와 동일 포맷).
  손목 방향용 MCP 3점은 SOMA의 엄지/중지 끝점으로 합성.
- `run_kimodo_dance.py` — CSV → pipeline2 D-F → `output/<name>_trajectory.json`
- 제외(용량): `kimodo/`(업스트림 클론), `checkpoints/`, `text_encoders/`, `venv/`

## 셋업 재현

```bash
# 1. 코드 + 디퓨전 체크포인트
curl -L https://codeload.github.com/nv-tlabs/kimodo/tar.gz/refs/heads/main | tar xz
mv kimodo-main kimodo
hf download nvidia/Kimodo-SOMA-RP-v1.1 --local-dir checkpoints/Kimodo-SOMA-RP-v1.1

# 2. venv (gvhmr 환경의 torch 상속, transformers==5.1 격리)
conda activate gvhmr && python -m venv --system-site-packages venv
source venv/bin/activate && pip install -e ./kimodo

# 3. 텍스트 인코더 (LLM2Vec = Llama-3-8B + PEFT 2단)
#    meta-llama는 HF 게이트 → 비게이트 미러로 우회:
hf download NousResearch/Meta-Llama-3-8B-Instruct --exclude "original/*" \
    --local-dir checkpoints/llama3-8b-instruct
hf download McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp --local-dir checkpoints/llm2vec-mntp
hf download McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised --local-dir checkpoints/llm2vec-supervised
#    text_encoders/McGill-NLP/<이름>/ 으로 복사 후 adapter_config.json 의
#    base_model_name_or_path 를 로컬 llama3-8b-instruct 절대경로로 수정
#    (kimodo가 TEXT_ENCODERS_DIR 밑에서 원래 HF id 경로 구조로 찾는다)

# 4. 생성 → 변환 → 궤적 → RViz
./generate_parapara.sh
```

## 메모

- 필요 VRAM ~17GB (텍스트 인코더가 대부분; `TEXT_ENCODER_DEVICE=cpu`로 3GB까지 절감)
- Kimodo 출력 fps=30, 우리 리타이밍은 FPS=60 가정 → 어댑터에서 선형 업샘플
- 라이선스: 코드 Apache-2.0, SOMA 체크포인트 NVIDIA Open Model License
