import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image

# ---------------------------------------------------------
# 1. 설정 및 모델 로드
# ---------------------------------------------------------
st.set_page_config(page_title="화재/연기 감지 시스템", layout="wide")

MODEL_PATH = "D:/AIprojects/yolo8/2025_11_14/runs/detect/train3/weights/best.pt"


@st.cache_resource
def load_model():
    try:
        model = YOLO(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"모델을 찾을 수 없습니다. 경로를 확인해주세요.\n에러 내용: {e}")
        return None


model = load_model()


# ---------------------------------------------------------
# 2. 위험도 계산 함수
# ---------------------------------------------------------
def calculate_risk_level(results):
    """
    감지된 객체의 신뢰도(Confidence)를 기반으로 위험도를 계산
    """
    max_conf = 0.0
    detected_classes = []

    # 감지된 박스들을 순회하며 가장 높은 신뢰도 찾기
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])  # 신뢰도 (0.0 ~ 1.0)
            cls = int(box.cls[0])  # 클래스 인덱스
            class_name = model.names[cls]

            detected_classes.append(class_name)
            if conf > max_conf:
                max_conf = conf

    # 위험도 등급 산정 로직 (예시)
    if max_conf >= 0.8:
        risk_status = "🚨 매우 위험 (Critical)"
        color = "red"
    elif max_conf >= 0.5:
        risk_status = "⚠️ 주의 (Warning)"
        color = "orange"
    elif max_conf > 0:
        risk_status = "👀 감지됨 (Detected)"
        color = "yellow"
    else:
        risk_status = "✅ 안전 (Safe)"
        color = "green"

    return max_conf, risk_status, color, set(detected_classes)


# ---------------------------------------------------------
# 3. 메인 UI 구성
# ---------------------------------------------------------
st.title("🔥 AI 화재 및 연기 감지 시스템")
st.markdown("YOLOv8 모델을 사용하여 화재와 연기를 감지하고 위험도를 알립니다.")

# 사이드바에서 모드 선택
mode = st.sidebar.selectbox("모드 선택", ["이미지 업로드 모드", "실시간 영상 모드"])

# ---------------------------------------------------------
# 4. 기능 구현: 이미지 업로드 모드
# ---------------------------------------------------------
if mode == "이미지 업로드 모드":
    st.header("🖼️ 이미지 분석")
    uploaded_file = st.file_uploader("사진을 업로드하세요", type=['jpg', 'jpeg', 'png'])

    if uploaded_file is not None and model is not None:
        # 이미지를 PIL 형식으로 열기
        image = Image.open(uploaded_file)

        # 화면 분할 (원본 vs 결과)
        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="업로드된 원본 사진", use_container_width=True)

        # 예측 실행
        results = model(image)

        # 결과 이미지 생성
        res_plotted = results[0].plot()

        # 위험도 분석
        max_conf, risk_status, color, classes = calculate_risk_level(results)

        with col2:
            st.image(res_plotted, caption="AI 분석 결과", use_container_width=True)

        # 결과 리포트 출력
        st.divider()
        st.subheader("📊 분석 리포트")
        st.markdown(f"**현재 상태:** :{color}[{risk_status}]")
        st.markdown(f"**최대 위험도 수치:** {max_conf * 100:.2f}%")
        if classes:
            st.markdown(f"**감지된 요소:** {', '.join(classes)}")
        else:
            st.markdown("화재나 연기가 감지되지 않았습니다.")

# ---------------------------------------------------------
# 5. 기능 구현: 실시간 영상 모드
# ---------------------------------------------------------
elif mode == "실시간 영상 모드":
    st.header("🎥 실시간 웹캠 감지")

    # 시작/정지 제어를 위한 체크박스
    run = st.checkbox('카메라 켜기')

    # 결과를 표시할 빈 공간(Placeholder) 생성
    frame_window = st.image([])
    status_text = st.empty()

    if run and model is not None:
        cap = cv2.VideoCapture(0)  # 0번 카메라

        if not cap.isOpened():
            st.error("웹캠을 열 수 없습니다.")
        else:
            while run:
                ret, frame = cap.read()
                if not ret:
                    st.error("카메라 영상을 읽을 수 없습니다.")
                    break

                # YOLO 추론
                results = model(frame)

                # 위험도 계산
                max_conf, risk_status, color, _ = calculate_risk_level(results)

                # 결과 프레임 그리기
                annotated_frame = results[0].plot()

                # OpenCV는 BGR, Streamlit은 RGB 순서이므로 변환 필요
                annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

                # 화면 업데이트
                frame_window.image(annotated_frame)

                # 실시간 상태 텍스트 업데이트
                status_text.markdown(f"### 현재 위험도: :{color}[{risk_status}] ({max_conf * 100:.1f}%)")

            cap.release()
    else:
        st.info("카메라 켜기 버튼을 체크하면 실시간 감지가 시작됩니다.")