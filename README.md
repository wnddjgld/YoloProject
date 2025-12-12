# 🔥 AI 화재 및 연기 감지 시스템

YOLOv8 기반의 실시간 화재 및 연기 감지 시스템입니다. 웹캠을 통한 실시간 감지와 이미지 업로드를 통한 분석을 지원합니다.

## 📋 프로젝트 개요

- **모델**: YOLOv8m (Medium) - Transfer Learning
- **데이터셋**: Roboflow Fire and Smoke Dataset v4
- **학습 데이터**: 9,593개 이미지
- **감지 클래스**: `fire`, `smoke`, `other` (3개 클래스)
- **이미지 크기**: 640x640

## 🎯 주요 기능

### 1. 이미지 분석 모드
- 이미지 업로드를 통한 화재/연기 감지
- 위험도 수치 계산 및 시각화
- 감지된 객체 정보 제공

### 2. 실시간 영상 모드
- 웹캠을 통한 실시간 감지
- 실시간 위험도 모니터링
- 감지 결과 즉시 표시

### 3. 위험도 등급 시스템
- 🚨 **매우 위험 (Critical)**: 신뢰도 80% 이상
- ⚠️ **주의 (Warning)**: 신뢰도 50~80%
- 👀 **감지됨 (Detected)**: 신뢰도 50% 미만
- ✅ **안전 (Safe)**: 감지 없음

## 🛠️ 기술 스택

- **딥러닝 프레임워크**: Ultralytics YOLOv8
- **웹 프레임워크**: Streamlit
- **컴퓨터 비전**: OpenCV
- **이미지 처리**: PIL (Pillow)
- **개발 언어**: Python 3.x

## 📦 설치 방법

### 1. 필수 패키지 설치

```bash
pip install ultralytics streamlit opencv-python pillow
```

### 2. 프로젝트 구조

```
2025_11_14/
├── app.py                 # Streamlit 웹 애플리케이션
├── Train.py              # 모델 학습 스크립트
├── test.py               # 웹캠 테스트 스크립트
├── data.yaml             # 데이터셋 설정
├── train/                # 학습 데이터
├── valid/                # 검증 데이터
├── test/                 # 테스트 데이터
└── runs/detect/train3/   # 학습 결과
    └── weights/
        └── best.pt       # 학습된 최적 모델
```

## 🚀 사용 방법

### 1. 모델 학습 (선택사항)

```python
python Train.py
```

학습 완료 후 `runs/detect/train3/weights/best.pt`에 최적 모델이 저장됩니다.

### 2. Streamlit 웹 애플리케이션 실행

```bash
streamlit run app.py
```

브라우저가 자동으로 열리며 `http://localhost:8501`에서 접속 가능합니다.

### 3. 간단한 웹캠 테스트

```python
python test.py
```

OpenCV 창에서 실시간 감지 결과를 확인할 수 있습니다. (ESC 키로 종료)

## 📊 데이터셋 정보

- **출처**: [Roboflow Universe](https://universe.roboflow.com/fire-project/fire-and-smoke-lkzok)
- **라이선스**: CC BY 4.0
- **전처리**: 
  - Auto-orientation (EXIF 기반)
  - 640x640 크기 조정 (Stretch)
- **포맷**: YOLOv8

## ⚙️ 학습 설정

```yaml
모델: yolov8m.pt (전이학습)
Epochs: 30
Batch Size: 16
Image Size: 640x640
Device: GPU (CUDA)
Optimizer: Auto
Learning Rate: 0.01
```

## 💡 사용 예시

### 이미지 분석
1. 웹 애플리케이션에서 "이미지 업로드 모드" 선택
2. 분석할 이미지 업로드
3. AI 분석 결과 및 위험도 확인

### 실시간 감지
1. 웹 애플리케이션에서 "실시간 영상 모드" 선택
2. "카메라 켜기" 체크박스 클릭
3. 실시간으로 화재/연기 감지 및 위험도 모니터링

## 📝 주요 파일 설명

### `app.py`
Streamlit 기반 웹 애플리케이션의 메인 파일입니다.
- 이미지 업로드 모드와 실시간 영상 모드 제공
- 위험도 계산 및 시각화
- 사용자 친화적인 인터페이스

### `Train.py`
YOLOv8 모델 학습을 위한 스크립트입니다.
- 전이학습 기반 모델 학습
- 학습된 모델 자동 저장
- 웹캠 및 이미지 예측 기능 포함

### `test.py`
OpenCV 기반 간단한 웹캠 테스트 스크립트입니다.
- 빠른 테스트를 위한 최소 구현
- 실시간 감지 결과 확인

### `data.yaml`
데이터셋 경로 및 클래스 정보를 포함합니다.
- 학습/검증/테스트 데이터 경로
- 클래스 이름 및 개수

## 🔧 환경 설정

### GPU 사용 시
```python
device=0  # CUDA GPU 사용
```

### CPU 사용 시
```python
device='cpu'  # CPU로 변경
```

### 경로 수정
`Train.py` 및 `app.py`의 모델 경로를 본인의 환경에 맞게 수정하세요:

```python
MODEL_PATH = "your/path/to/best.pt"
```

## 🎓 학습 결과

학습이 완료되면 다음 파일들이 생성됩니다:
- `runs/detect/trainX/weights/best.pt` - 최적 모델
- `runs/detect/trainX/weights/last.pt` - 마지막 epoch 모델
- `runs/detect/trainX/results.png` - 학습 결과 그래프
- `runs/detect/trainX/confusion_matrix.png` - 혼동 행렬

## ⚠️ 주의사항

1. **GPU 메모리**: YOLOv8m 모델은 GPU 메모리를 많이 사용합니다. 메모리가 부족한 경우 `yolov8s.pt` 또는 `yolov8n.pt` 사용을 권장합니다.

2. **웹캠 권한**: 실시간 감지 모드 사용 시 웹캠 접근 권한이 필요합니다.

3. **경로 설정**: Windows 환경에서는 경로 구분자를 `/` 또는 `\\`로 통일하세요.

4. **모델 파일**: 학습된 `best.pt` 파일이 없는 경우, 먼저 `Train.py`를 실행하여 모델을 학습시켜야 합니다.

## 📄 라이선스

- **데이터셋**: CC BY 4.0 (Roboflow)
- **프로젝트**: MIT License (또는 원하는 라이선스 명시)

## 🤝 기여

프로젝트 개선을 위한 이슈 제기 및 풀 리퀘스트는 언제나 환영합니다!

## 📞 문의

프로젝트 관련 문의사항이 있으시면 이슈를 등록해주세요.

---

**Made with ❤️ using YOLOv8 and Streamlit**
