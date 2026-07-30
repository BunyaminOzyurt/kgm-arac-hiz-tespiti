"""
ADIM 2 - Araç Hız Tahmini

Roboflow'un "How to Estimate Speed with Computer Vision" makalesindeki
perspektif dönüşüm mantığı temel alınmıştır (kaynak: blog.roboflow.com).
Bu script'te ek bir kütüphane (supervision) kullanmadan, sadece
ultralytics + opencv ile aynı fikri uyguluyoruz.

Video kaynağı: Roboflow'un resmi "vehicles.mp4" örnek videosu
(otoyol, sabit kamera, 3840x2160). Kalibrasyon (SOURCE/TARGET) değerleri
bu videoya özel olarak Roboflow tarafından ölçülüp paylaşılmıştır.

Çıkmak için pencerede 'q' tuşuna bas.
"""

from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict, deque

VIDEO_PATH = "vehicles.mp4"  # az önce indirdiğin video
OUTPUT_PATH = "vehicles_speed_result.mp4"  # sonucu da bir dosyaya kaydedelim

# COCO sınıf ID'leri: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = [2, 3, 5, 7]

# --- Roboflow'un vehicles.mp4 için ölçtüğü kalibrasyon noktaları ---
# SOURCE: görüntüdeki (piksel) dörtgen - yolun bir bölümü
# TARGET: bu bölümün gerçek dünyadaki ölçüsü (metre) - 24m genişlik, 249m uzunluk
SOURCE = np.array([
    [1252, 787],
    [2298, 803],
    [5039, 2159],
    [-550, 2159],
], dtype=np.float32)

TARGET = np.array([
    [0, 0],
    [24, 0],
    [24, 249],
    [0, 249],
], dtype=np.float32)


class ViewTransformer:
    """Görüntü koordinatlarını gerçek dünya (metre) koordinatlarına çevirir."""

    def __init__(self, source: np.ndarray, target: np.ndarray):
        self.m = cv2.getPerspectiveTransform(source, target)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        if points.size == 0:
            return points
        reshaped = points.reshape(-1, 1, 2).astype(np.float32)
        transformed = cv2.perspectiveTransform(reshaped, self.m)
        return transformed.reshape(-1, 2)


def main():
    model = YOLO("yolov8n.pt")
    view_transformer = ViewTransformer(source=SOURCE, target=TARGET)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"HATA: Video açılamadı: {VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {width}x{height} @ {fps:.1f} FPS")

    out = cv2.VideoWriter(
        OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    # Her aracın son 1 saniyelik (gerçek dünya) y-konumlarını tutuyoruz
    coordinates = defaultdict(lambda: deque(maxlen=int(fps)))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, classes=VEHICLE_CLASSES, persist=True, verbose=False)[0]

        annotated = frame.copy()

        if results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            track_ids = results.boxes.id.cpu().numpy().astype(int)

            # Her kutunun alt-orta noktasını referans al (aracın yolla temas ettiği nokta)
            bottom_centers = np.array([
                [(x1 + x2) / 2, y2] for x1, y1, x2, y2 in boxes
            ])
            transformed = view_transformer.transform_points(bottom_centers)

            for (x1, y1, x2, y2), track_id, (tx, ty) in zip(boxes, track_ids, transformed):
                coordinates[track_id].append(ty)

                speed_text = "..."
                if len(coordinates[track_id]) > fps / 2:
                    y_start = coordinates[track_id][-1]
                    y_end = coordinates[track_id][0]
                    distance_m = abs(y_start - y_end)
                    time_s = len(coordinates[track_id]) / fps
                    speed_kmh = (distance_m / time_s) * 3.6
                    speed_text = f"{speed_kmh:.0f} km/h"

                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(
                    annotated, f"ID{track_id} {speed_text}",
                    (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )

        out.write(annotated)
        cv2.imshow("Arac Hiz Tahmini - Cikmak icin 'q'", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\nBitti. Sonuç videosu kaydedildi: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
