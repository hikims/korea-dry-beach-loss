# code — 한국 해변 연구에 쓰는 해안선 PDE (2026-12-08 이론 폴더에서 나눔)

모델 식은 이론 폴더의 `../../NIMS_CoastalErosion/theory/pde_model_proposal.md`, 차폐 확장의 식은 `../theory/sheltering_closure.md`, 결과는 `RESULTS_KO.md`(원래 문서의 9–15절).

## 계산은 C++/TBB 로 옮김 (2026-12-08)
이 폴더의 계산은 모두 `../cpp/` 의 C++20 + oneTBB 프로그램이 한다. Python 은 그림(matplotlib)과 애니메이션(Pillow)만 그리며,
C++ 이 `out/` 에 쓴 파일을 읽는다. 출력 파일의 경로, 이름, npz 키, 자료형, JSON 키는 Python 판과 같다.

| C++ 프로그램 (`../cpp/bin/`) | 옛 Python | 출력 (`out/`) |
|---|---|---|
| `code_run_ensemble` | `run_ensemble.py` | `ensemble.npz`, `params.json` |
| `code_run_shelter` | `run_shelter.py` | `shelter.json`, `shelter.npz` |
| `code_erosion_frames` | `make_erosion_images.py` 의 계산 | `erosion_frames.npz`(평면도의 해안선), `erosion_images.json` |
| `code_shelter_figdata` | `make_figures_shelter.py` 의 계산 | `shelter_figdata.npz`(fig24 열지도, fig30/31 평면도), `shelter_figdata.json` |
| `code_shelter_theory` | `run_shelter_theory.py` (+ `analytic.py`, `analytic_shelter.py`) | `shelter_theory.json`, `shelter_theory.npz`, `shelter_theory_modes.npz`(fig32 모드) |
| `code_diag_shelter_theory` | `diag_shelter_theory.py` | `shelter_theory_diag.json` |

- 모델 본체(`coastpde.py`, `coastshelter.py`)는 공통 코어 `../cpp/src/model.cpp` 에, 해석 근사(`analytic.py`, `analytic_shelter.py`)는
  `../cpp/src/code/analytic*.cpp` 에 있다. 차폐 앙상블은 같은 연산을 더 빨리 하는 `../cpp/src/code/shelter_fast.cpp` 를 쓴다(코어와 비트 단위로 같음을 실행 때마다 확인).
- numba 의 난수를 그대로 재현하므로 `ensemble.npz`, `params.json`, `shelter.*`, `erosion_images.json`, 평면도와 차폐 그림(fig18–fig31, gif 3개)은
  이식 전 결과와 비트 단위로 같다. 반해석 이론(`shelter_theory.*`, fig34–fig36, fig38, fig39)은 numpy `default_rng` 의 정규·지수 난수를
  재현할 수 없어 몬테카를로 오차 안에서만 같다(예: 2100년까지 손실 비율 차이 최대 0.008). 대조는 `python3 ../cpp/tests/check_code.py`.
- `coastpde.py`, `analytic.py`, `run_ensemble.py` 와 그 결과는 이론 폴더 `../../NIMS_CoastalErosion/code/` 의 사본이었다. 모델을 고칠 때는 두 곳(이론 폴더의 Python, 이 저장소의 C++)을 함께 고치거나 차이를 여기에 적는다.
- 옛 Python 계산 파일(`coastpde.py`, `coastshelter.py`, `analytic*.py`, `run_*.py`, `diag_shelter_theory.py`)은 보관(`../archive/python_compute/`)으로 옮겼다.
- 그림 스크립트: `planview.py`(평면도 공용 모듈), `make_erosion_images.py`(fig18–fig22, `fig/erosion_frames/`, gif 2개),
  `make_figures_shelter.py`(fig24–fig31, `anim_storm_shelter.gif`, `out/figures_shelter_summary.json`),
  `make_figures_shelter_theory.py`(fig32–fig39, `out/figures_shelter_theory_summary.json`).
- 해석 근사의 유도는 `../theory/sheltered_first_passage.md`, 차폐 식은 `../theory/sheltering_closure.md`.

## 실행
```bash
cd /Users/mkim/Desktop/Research/NIMS_Coastal_Korea
cmake -S cpp -B cpp/build_code -DCOAST_AREAS=code -DCMAKE_PREFIX_PATH=/opt/homebrew && cmake --build cpp/build_code -j 16
cpp/bin/code_run_ensemble           # 약 10초
cpp/bin/code_run_shelter            # 약 1–2분 (Python 약 2분)
cpp/bin/code_erosion_frames         # 1초
cpp/bin/code_shelter_figdata        # 1초
cpp/bin/code_shelter_theory         # 약 2분 (Python 약 10분)
cpp/bin/code_diag_shelter_theory    # 약 15초 (Python 약 3분)
cd code
python3 make_erosion_images.py
python3 make_figures_shelter.py
python3 make_figures_shelter_theory.py
```
C++ 프로그램은 위 순서대로 앞의 출력을 읽는다. 그림에는 Python 3, numpy, matplotlib, Pillow 만 필요하다(numba 불필요).

## 주의
- 모든 매개변수는 예시값이다. 보정 시험(`../calibration/`)에서도 매개변수를 정할 만큼의 결과는 나오지 않았다.
- 기울기 표사의 계수는 문헌 범위 안에서도 두 배 이상 불확실하고 차폐 결과가 그에 민감하다(`RESULTS_KO.md` 10절).
