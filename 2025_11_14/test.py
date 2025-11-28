import cv2
from ultralytics import YOLO

# 1. 모델 로드
model = YOLO("D:/AIprojects/yolo8/2025_11_14/runs/detect/train3/weights/best.pt")

# 2. 카메라 열기 (0번: 기본 웹캠)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ 카메라 열기 실패!")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 3. YOLO 추론
    results = model(frame)

    # 4. 결과 이미지에 박스 그리기
    annotated_frame = results[0].plot()

    # 5. 화면 표시
    cv2.imshow("YOLO Detection", annotated_frame)

    # ESC 키 종료
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()