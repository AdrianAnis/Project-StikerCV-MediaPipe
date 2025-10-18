import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
face_mesh = mp_face.FaceMesh(min_detection_confidence=0.7, min_tracking_confidence=0.7)

def load_stiker(path, size=(200, 200)):
    if not os.path.exists(path):
        print(f"[ERROR] File tidak ditemukan: {path}")
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)
    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] Gagal membaca gambar: {path}")
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)
    return cv2.resize(img, size)

foto_tangan = load_stiker("foto.png")
foto_pipi = load_stiker("foto2.png")
foto_lidah = load_stiker("foto3.png")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def cek_jari(landmark):
    jari = {
        "ibu": (4, 3),
        "telunjuk": (8, 6),
        "tengah": (12, 10),
        "manis": (16, 14),
        "kelingking": (20, 18)
    }
    terbuka = {n: landmark[tip][1] < landmark[bawah][1] for n, (tip, bawah) in jari.items()}
    if terbuka["telunjuk"] and not any([terbuka["tengah"], terbuka["manis"], terbuka["kelingking"]]):
        return "HAAA"
    else:
        return "HMMMM"

# === Fungsi Deteksi Lidah ===
def deteksi_lidah(landmarks, h, w):
    try:
        atas_mulut = landmarks[13]
        bawah_mulut = landmarks[14]
        jarak_mulut = abs(atas_mulut.y - bawah_mulut.y) * h
        return jarak_mulut > 20  
    except:
        return False

kamera = cv2.VideoCapture(0)

while kamera.isOpened():
    ret, frame = kamera.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    hasil_tangan = hands.process(rgb)
    hasil_wajah = face_mesh.process(rgb)

    h, w, _ = frame.shape
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    wajah = face_cascade.detectMultiScale(gray, 1.3, 5)

    x1, y1 = w - 210, 10
    x2, y2 = w - 10, 210

    if hasil_tangan.multi_hand_landmarks:
        for tgn in hasil_tangan.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, tgn, mp_hands.HAND_CONNECTIONS)
            landmark_pos = [(int(lm.x * w), int(lm.y * h)) for lm in tgn.landmark]
            bentuk = cek_jari(landmark_pos)
            ujung_telunjuk = landmark_pos[8]

            cv2.putText(frame, bentuk, (30, 50), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 0, 150), 2)

            if bentuk == "HAAA":
                frame[y1:y2, x1:x2] = foto_tangan

            for (x, y, w_f, h_f) in wajah:
                area_tengah = (x + w_f // 4, y + h_f // 3, x + 3 * w_f // 4, y + h_f)
                cv2.rectangle(frame, (area_tengah[0], area_tengah[1]),
                              (area_tengah[2], area_tengah[3]), (0, 255, 0), 1)

                if (area_tengah[0] < ujung_telunjuk[0] < area_tengah[2] and
                    area_tengah[1] < ujung_telunjuk[1] < area_tengah[3]):
                    frame[y1:y2, x1:x2] = foto_pipi
                    cv2.putText(frame, "", (30, 100),
                                cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)

    if hasil_wajah.multi_face_landmarks:
        for faceLms in hasil_wajah.multi_face_landmarks:
            if deteksi_lidah(faceLms.landmark, h, w):
                frame[y1:y2, x1:x2] = foto_lidah
                cv2.putText(frame, "WLEEE!!!", (30, h - 50),
                            cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("Deteksi 3 Kondisi", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

kamera.release()
cv2.destroyAllWindows()
