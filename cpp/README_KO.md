# cpp — 계산 코드 (C++20 + oneTBB), 2026-12-08

이 폴더의 계산은 모두 C++/TBB 로 옮겼다. Python 에는 그림 스크립트와, 자료 내려받기·위성 영상 처리만 남았다.
옛 Python 계산 코드는 `../archive/python_compute/` 에 있고, 옮기기 직전 결과의 사본은 `../archive/reference_outputs/` 에 있다.

## 만들기와 실행
Homebrew 의 `tbb`, `cmake` 를 쓴다.
```bash
cpp/run_all.sh build
```
```bash
cpp/run_all.sh            # 전체 (만들기 → code → calibration → projection → 그림)
```
```bash
cpp/run_all.sh projection # 한 단계만: build | code | calibration | projection | figures
```
실행 파일은 `cpp/bin/<폴더>_<이름>` 이고, 프로젝트 폴더 안 어디에서 실행해도 된다(경로는 `paths.hpp` 가 찾는다. `COAST_ROOT` 로 바꿀 수 있다). 출력 파일의 경로, 이름, npz 키, dtype, JSON 키는 옛 Python 과 같다. 순서는 `run_all.sh` 에 있다. projection 은 calibration 의 `out_mangsang/calibration_base.json` 을 읽으므로 그 뒤에 돌린다.

## 구성
| 위치 | 내용 |
|---|---|
| `include/coast/*.hpp`, `src/*.cpp` | 공용 코어: npy/npz·JSON 입출력, 난수(`rng.hpp`), 해안선 PDE·차폐·구조물·앙상블(`model.hpp`), ERA5 파랑 변환(`waves.hpp`), AR6 해수면(`climate.hpp`), 통계(`stats.hpp`), 행렬(`linalg.hpp`), 최적화(`optim.hpp`) |
| `src/code/`, `apps/code_*.cpp` | 기준 앙상블, 차폐 검증·앙상블, 해석 이론(`analytic`, `analytic_shelter`), 평면도·그림 자료 |
| `src/calibration/`, `apps/calibration_*.cpp` | 보정 해빈(`Site`), 보정, 부트스트랩·kappa 프로파일, 쌍둥이 실험, placebo, 경험적 점검, 그림 자료. `--site gungchon|mangsang` |
| `src/projection/`, `apps/projection_*.cpp` | 망상 앙상블, 소실 통계, 대책, 구조물, salient, 동해안 98개 해빈, 그림 자료 |
| `tests/` | 옛 Python 결과와의 대조: `check_core.py`, `check_code.py`, `check_calibration.py`, `check_projection.py` |

TBB 로 나눈 곳: 앙상블 구성원, 차폐 경우, 몬테카를로 표본, 최적화의 개체군 평가, 부트스트랩 반복, 프로파일 점, 쌍둥이 실험, 구조물 표, 98개 해빈.

## 옛 Python 과 같은가
- 컴파일 옵션 `-ffp-contract=off -fno-builtin-sin -fno-builtin-cos` 는 지우지 말 것. clang 이 곱셈·덧셈을 합치거나 같은 각의 sin, cos 를 `__sincos` 로 합치면 결과가 1 ulp 달라진다.
- 난수: numba 안의 `np.random`(MT19937, 극좌표 정규분포)과 numpy `default_rng`(PCG64 의 `integers`, `random`, `standard_normal` 의 ziggurat)를 비트 단위로 재현한다. calibration 의 표준정규 ziggurat 은 `src/calibration/` 에 있다.
- 비트 단위로 같은 것: 파랑 강제, 단일 해법, 모든 앙상블(`ensemble.npz`, `shelter.npz`, `ens_*.npz`, `struct/*.npz` 65개), 소실 통계(`vuln`, `measures`, `struct_*`, `reg_vuln`), 보정 해빈의 모델 출력과 비용, 대부분의 그림.
- 반올림 차이만 있는 것(상대 1e-11 이하): 최소제곱을 거치는 값(Householder QR 과 LAPACK 의 차이).
- 다른 것:
  - **최적화 결과.** 보정 7개 중 6개는 비용이 1e-12 안에서 같고, 망상 trend 는 매개변수가 0.3 % 다르다.
  - **부트스트랩·쌍둥이 실험.** 차분 진화의 무작위 경로가 scipy 와 달라 개별 적합값이 다르지만 분포는 같다. 예: kappa 중앙값 254 대 267.
  - **차폐 이론의 몬테카를로 값.** 시드 사이 퍼짐의 1–2배 안에서 같다. 예: 2100년 소실 비율 차이 최대 0.007.
- 망상 `calibration_base.json` 은 C++ 보정으로 다시 썼고 매개변수가 상대 2e-7 달라졌다. 지금의 `projection/out` 은 대조를 위해 옛 보정 파일(`COAST_CALIBRATION_BASE=../archive/reference_outputs/calibration/out_mangsang/calibration_base.json`)로 계산했다. 새 보정으로 다시 돌리면 해안선이 1e-4 m 정도 달라진다.

## Python 에 남은 것
- 그림: `code/make_*.py`, `planview.py`, `calibration/make_figures*.py`, `projection/make_figures_*.py`. C++ 가 쓴 `out/` 의 파일만 읽는다.
- 자료와 위성 영상: `calibration/fetch_*.py`, `run_extract*.py`, `shoreline.py`, `projection/reg_fetch.py`, `reg_inventory.py`, `reg_geometry.py`, `beach_width.py`, `salient_fetch.py`, `salient_core.py`, `salient_sites.py`, `salient_measure.py` (네트워크, STAC, rasterio, shapely, skimage).
