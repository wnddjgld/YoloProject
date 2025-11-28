import os
from ultralytics import YOLO
from multiprocessing import freeze_support

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ---------------------------------
# 1) 학습 함수
# ---------------------------------
def train_model():
    """
    데이터셋의 YAML 파일을 기반으로 YOLOv8 모델 학습
    """
    print("🚀 모델 학습 시작...")

    # 전이학습 모델 불러오기
    model = YOLO("yolov8m.pt")

    # 데이터셋 학습
    results = model.train(
        data='D:/AIprojects/yolo8/2025_11_14/data.yaml',  # YAML 경로
        epochs=30,
        imgsz=640,
        device=0
    )

    print("🎉 학습 완료!")
    return model


# ---------------------------------
# 2) 학습된 best.pt 로드
# ---------------------------------
def load_best_model():
    best_weight_path = "D:/AIprojects/yolo8/2025_11_14/runs/detect/train3/weights/best.pt"

    print(f"📦 best.pt 로드 중: {best_weight_path}")
    model = YOLO(best_weight_path)
    print("👌 best.pt 로드 완료!")
    return model


# # ---------------------------------
# # 3) 이미지 예측
# # ---------------------------------
# def predict_image(model):
#     img_path = 'D:/AIprojects/yolo8/2025_11_24/b.jpg'
#     print("🖼 이미지 예측 시작...")
#     model.predict(source=img_path, save=True, show=True)
#
#
# ---------------------------------
# 4) 실시간 웹캠
# ---------------------------------
def predict_webcam(model):
    print("📸 웹캠 실시간 감지 시작...")
    model.predict(
        source=0,        # 웹캠 번호
        show=True,       # 화면에 결과 출력
        stream=True,     # 실시간 처리
        device=0         # GPU 사용
    )



# ---------------------------------
# 메인 실행
# ---------------------------------
if __name__ == "__main__":
    freeze_support()

    # # Step 1: 학습 먼저 수행
    # train_model()
#
    # Step 2: 학습된 best.pt 자동 로드
    model = load_best_model()
#
#     # Step 3: 아래에서 원하는 동작 선택해 실행
#     # predict_image(model)      # 이미지 예측
    predict_webcam(model)       # 웹캠 실시간 감지
