from ultralytics import YOLO
import cv2
import os
import time
import json
from datetime import datetime
import easyocr

# === Config ===
MODEL_PATH = "yolov8n.pt"           # modelo YOLO
OUTPUT_DIR = "capturas_autos"       # carpeta donde se guardarán imágenes y JSON
DELAY_SECONDS = 0.5                 # anti-rebote entre detecciones muy seguidas

# Clases COCO que consideraremos como "vehículos"
VEHICLE_CLASSES = [2, 3, 5, 7]      # car, motorbike, bus, truck

# Crear carpeta si no existe
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Cargar modelo YOLOv8
model = YOLO(MODEL_PATH)

# Cargar OCR (EasyOCR)
# Puedes agregar 'es' si quieres, pero para placas con letras y números 'en' va bien
reader = easyocr.Reader(['en'], gpu=False)

# Webcam
results = model.predict(
    source=0,       # webcam mirando a la carretera
    conf=0.4,       # puedes ajustar esto
    stream=True,
    verbose=False
)

window_name = "Contador de autos + LPR (patentes)"

vehicle_counter = 0
prev_vehicle_in_band = False
last_capture_time = 0

for result in results:
    # Frame con cajas dibujadas
    frame = result.plot()
    h, w, _ = frame.shape

    # Definir banda horizontal (por ejemplo, zona central del frame)
    band_top = int(h * 0.4)
    band_bottom = int(h * 0.6)

    # Dibujar banda en el frame (solo visual)
    cv2.rectangle(
        frame,
        (0, band_top),
        (w, band_bottom),
        (255, 0, 0),
        2
    )

    # Ver si hay algún vehículo con centro dentro de la banda
    vehicle_in_band = False

    if result.boxes is not None:
        boxes = result.boxes.xyxy
        classes = result.boxes.cls

        for box, cls in zip(boxes, classes):
            cls_id = int(cls)
            if cls_id in VEHICLE_CLASSES:
                x1, y1, x2, y2 = box.tolist()
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                # Centro del vehículo
                cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

                # Ver si el centro está dentro de la banda
                if band_top <= cy <= band_bottom:
                    vehicle_in_band = True

    now = time.time()

    # Transición: antes no había vehículo en banda y ahora sí
    if vehicle_in_band and not prev_vehicle_in_band:
        if now - last_capture_time > DELAY_SECONDS:
            vehicle_counter += 1
            last_capture_time = now

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = f"auto_{vehicle_counter}_{timestamp}"
            img_filename = f"{base_name}.jpg"
            img_filepath = os.path.join(OUTPUT_DIR, img_filename)

            # Guardar imagen completa
            cv2.imwrite(img_filepath, frame)
            print(f"[AUTO #{vehicle_counter}] Foto guardada: {img_filepath}")

            # === LECTURA DE PATENTE (LPR) CON OCR ===
            # EasyOCR trabaja con BGR o RGB, pero frame de OpenCV ya sirve
            ocr_results = reader.readtext(frame)

            plate_text = None
            plate_conf = None

            # Tomamos el texto con mayor "confidence"
            if ocr_results:
                best = max(ocr_results, key=lambda r: r[2])  # r = (bbox, text, conf)
                plate_text = best[1]
                plate_conf = float(best[2])

                print(f"[LPR] Texto detectado: {plate_text} (conf={plate_conf:.2f})")
            else:
                print("[LPR] No se detectó texto en la imagen")

            # Guardar JSON con metadatos
            meta = {
                "timestamp": timestamp,
                "filename_image": img_filename,
                "vehicle_index": vehicle_counter,
                "plate_text": plate_text,
                "plate_confidence": plate_conf,
            }

            json_filename = f"{base_name}.json"
            json_filepath = os.path.join(OUTPUT_DIR, json_filename)
            with open(json_filepath, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            print(f"[META] JSON guardado: {json_filepath}")

            # Mostrar aviso en pantalla
            cv2.putText(
                frame,
                "FOTO + PATENTE CAPTURADA",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

    # Actualizar estado de vehículo en banda
    prev_vehicle_in_band = vehicle_in_band

    # Mostrar contador en pantalla
    text_count = f"Autos contados: {vehicle_counter}"
    cv2.putText(
        frame,
        text_count,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )

    cv2.imshow(window_name, frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
