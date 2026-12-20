# 벤데타 공격 동작 분류 프로젝트

## 프로젝트 소개

오버워치 2 벤데타의 네 공격 동작을 3D 관절 시퀀스로 분류하는 AI & Machine Learning 기말 프로젝트다. 라벨은 A 기본 공격, B 소용돌이 질주, C 치솟는 베기, D 칼날 투영이다. 데이터는 사용자가 직접 수집한 게임 플레이 영상에서 파생했다. 원본 MP4와 크롭·시연 영상은 교수님 제출 지침에 따라 포함하지 않았다.

MediaPipe BlazePose의 33개 world landmark를 추출하고 Expanded Left 2 공통 크롭을 적용했다. NPZ의 관절 좌표를 결측 프레임 사이에서 시간 보간하고, 영상 전체를 30개 시점으로 선형 정규화해 (30, 99) 입력을 만든다. 좌표는 관절 순서와 XYZ 축을 유지한다.

## 포함 데이터

- `data/raw_keypoints_cropped/` Train 24개와 Val 8개의 크롭 NPZ
- `data/test_keypoints_cropped/` 독립 Test 1의 NPZ 8개
- `results/final_test2/` 독립 Test 2의 NPZ와 결과
- `data/dataset/` X_train, y_train, X_val, y_val, 라벨 매핑, 메타데이터
- `data/test_dataset/` 기존 Test 1 모델 입력 배열 및 라벨
- `checkpoints/best_mlp.pth` 최초 기본 MLP 체크포인트
- `results/experiments/mlp_vs_cnn/` 비교용 MLP 및 기본 1D CNN 결과와 체크포인트
- `results/experiments/temporal_shift/` 시간 이동 증강 CNN의 대조군·증강군 체크포인트와 결과
- `results/final_test/`, `results/final_test2/` 독립 테스트 결과, 예측 CSV, 혼동행렬, 프로토콜

최초 기본 MLP와 모델 비교용 MLP는 서로 다른 체크포인트다. 공식 독립 평가의 MLP는 비교용 체크포인트를 사용했다.

## 설치 및 실행 순서

기준 실행 환경은 Windows, Python 3.9.25, PyTorch 2.8.0 CPU, NumPy 1.26.4, MediaPipe 0.10.21, opencv-contrib-python 4.11.0.86, Viser 1.1.1이다. PowerShell에서 이 프로젝트 폴더로 이동한 뒤 실행한다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

저장된 데이터와 체크포인트로 검증 예측을 다시 만들려면 다음을 실행한다. 이 명령은 재학습하지 않으며 배열·예측 파일을 `verification/`에 쓴다.

```powershell
python scripts/verify_submission.py
```

모델 학습은 다음 명령으로 수행한다. 이 스크립트는 `checkpoints/best_mlp.pth`를 기록하므로 기존 가중치를 보존하려면 제출 폴더의 별도 사본에서 실행한다.

```powershell
python scripts/p3_train_mlp.py
```

비교 실험 재실행 명령은 다음과 같다. 기존 실험 결과 폴더에 결과를 기록하므로 기존 체크포인트와 결과를 보존할 복사본에서 실행한다.

```powershell
python scripts/experiment_compare_mlp_cnn.py
python scripts/experiment_time_shift.py
```

독립 평가 스크립트는 새 평가 결과 폴더를 만들고 테스트 MP4에서 관절을 추출하므로 해당 MP4가 있어야 한다. Test 2 실행은 다음과 같다.

```powershell
python scripts/experiment_independent_test2.py
```

Test 1 실행 명령은 다음과 같다.

```powershell
python scripts/experiment_final_independent_test.py
```

시간 이동 증강 CNN은 최초 Test 1 이후 개발되어 Test 1에서 평가하지 않았다. 이 프로젝트는 그 평가를 수행하지 않는다.

## Viser 시각화

다음 명령으로 Viser를 시작하고 터미널이 안내하는 주소(기본 포트 8088)를 브라우저에서 연다.

```powershell
python scripts/visualize_vendetta_viser_v7_3_research.py
```

MP4 없이도 관절 애니메이션, 저장된 예측, 정분류·오분류 표시, 확률 그래프와 동작 비교·오분류·모델 비교·설정 화면을 볼 수 있다. 이 화면은 CSV에 저장된 예측을 표시하며, 실행 시 모델을 새로 학습하거나 테스트를 다시 평가하지 않는다.

영상 패널을 선택적으로 사용하려면 프로젝트 루트 아래에 화면에서 확인할 클립과 같은 이름의 MP4를 둔다.

```text
data/raw_videos/A_val_01.mp4
data/test_videos/A_test_01.mp4
data/test2_videos/A_test2_01.mp4
```

한 화면에 표시할 클립마다 해당 파일이 있어야 한다. 폴더와 MP4는 제출물에 포함되지 않으며 GitHub에도 올리지 않는다. 원본 영상이 없으면 BlazePose 재추출, 게임 영상 패널, 영상부터 시작하는 독립 테스트 평가는 실행할 수 없다.

## 주요 저장 결과

| 모델 | Validation | Test 1 | Test 2 |
|---|---:|---:|---:|
| 비교용 MLP | 100% (8/8) | 87.5% (7/8) | 87.5% (7/8) |
| 기본 1D CNN | 100% (8/8) | 75% (6/8) | 87.5% (7/8) |
| 시간 이동 증강 CNN | 100% (8/8) | 미평가 | 100% (8/8) |

수치는 저장된 결과 CSV 기준이다. Test 2는 서술형 평가 이후 진행한 독립 테스트다. 영상 수가 적고 게임 화면 효과가 포즈 추정에 영향을 줄 수 있다. 학습 재실행 결과가 기존 체크포인트와 완전히 같다고 보장하지 않는다.
