from ultralytics import YOLO
import cv2

MODEL_PATH = 'runs/detect/yolov8n_crop_weed_model3/weights/best.pt'
IMAGE_PATH = 'C:/Users/surya/Downloads/image.jpg'  # <-- IMPORTANT: Change this to your image path!

model = YOLO(MODEL_PATH)

results = model(IMAGE_PATH)

annotated_image = results[0].plot()

cv2.imshow("Crop and Weed Detection", annotated_image)
cv2.waitKey(0) 
cv2.destroyAllWindows()

print(f"Prediction complete. Results displayed for '{IMAGE_PATH}'.")
