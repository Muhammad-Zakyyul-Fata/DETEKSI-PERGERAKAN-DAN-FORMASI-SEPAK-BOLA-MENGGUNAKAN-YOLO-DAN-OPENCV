
import os
import cv2
import time
import numpy as np
from collections import Counter
from ultralytics import YOLO


# ============================================================
# 1. KONFIGURASI
# ============================================================

VIDEO_INPUT = "dataset/3.mp4"
VIDEO_OUTPUT = "hasil/tracking_dan_formasi_laliga.mp4"

MODEL_PATHS = [
    "yolo26n.pt",
    "models/yolo26n.pt"
]

CONFIDENCE = 0.18
IMAGE_SIZE = 1280

# Segmentasi lapangan
GRASS_H_MIN = 25
GRASS_H_MAX = 100
GRASS_S_MIN = 35
GRASS_V_MIN = 30

MIN_FIELD_AREA_RATIO = 0.04
FIELD_CLOSE_KERNEL = 17

# Pemeriksaan posisi kaki
FOOT_SAMPLE_RADIUS = 5
MIN_FOOT_GREEN_RATIO = 0.55

# Tracking
MAX_TRACK_DISTANCE = 190
MAX_MISSED_FRAMES = 10
MAX_ROLE_HISTORY = 12

# Garis formasi
LINE_THICKNESS = 1

# Warna BGR
BLUE = (255, 0, 0)
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

os.makedirs("hasil", exist_ok=True)


# ============================================================
# 2. MEMUAT MODEL YOLO
# ============================================================

model_path = next(
    (path for path in MODEL_PATHS if os.path.isfile(path)),
    None
)

if model_path is None:
    raise FileNotFoundError(
        "Model yolo26n.pt tidak ditemukan. "
        "Letakkan model di folder utama atau folder models."
    )

print("=" * 65)
print("DETEKSI PEMAIN, WASIT, BOLA, DAN GARIS FORMASI")
print("Tim merah-putih : Kotak biru")
print("Tim biru muda   : Kotak hijau")
print("Wasit           : Kotak merah")
print("Bola            : Kotak kuning")
print("Garis formasi   : Minimum Spanning Tree")
print("=" * 65)

print("[INFO] Memuat model:", model_path)

model = YOLO(model_path)

print("[INFO] Model berhasil dimuat.")


# ============================================================
# 3. MEMBUKA VIDEO
# ============================================================

if not os.path.isfile(VIDEO_INPUT):
    raise FileNotFoundError(
        f"Video tidak ditemukan: {VIDEO_INPUT}"
    )

cap = cv2.VideoCapture(VIDEO_INPUT)

if not cap.isOpened():
    raise RuntimeError("Video tidak dapat dibuka.")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25.0

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

print("[INFO] Video:", VIDEO_INPUT)
print("[INFO] Resolusi:", width, "x", height)
print("[INFO] FPS:", fps)
print("[INFO] Total frame:", total_frames)


# ============================================================
# 4. MENYIAPKAN VIDEO OUTPUT
# ============================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    VIDEO_OUTPUT,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    cap.release()
    raise RuntimeError("Gagal membuat video output.")


# ============================================================
# 5. SEGMENTASI AREA LAPANGAN
# ============================================================

def make_field_mask(frame):

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    lower = np.array(
        [GRASS_H_MIN, GRASS_S_MIN, GRASS_V_MIN],
        dtype=np.uint8
    )

    upper = np.array(
        [GRASS_H_MAX, 255, 255],
        dtype=np.uint8
    )

    mask = cv2.inRange(
        hsv,
        lower,
        upper
    )

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (FIELD_CLOSE_KERNEL, FIELD_CLOSE_KERNEL)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=2
    )

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        open_kernel,
        iterations=1
    )

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    if count <= 1:
        return np.zeros(
            (height, width),
            dtype=np.uint8
        )

    largest_idx = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    largest_area = stats[
        largest_idx,
        cv2.CC_STAT_AREA
    ]

    if largest_area < (
        width * height * MIN_FIELD_AREA_RATIO
    ):
        return np.zeros(
            (height, width),
            dtype=np.uint8
        )

    field_mask = np.zeros_like(mask)

    field_mask[labels == largest_idx] = 255

    erode_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    field_mask = cv2.erode(
        field_mask,
        erode_kernel,
        iterations=1
    )

    return field_mask


# ============================================================
# 6. MEMERIKSA POSISI OBJEK DI LAPANGAN
# ============================================================

def is_inside_field(mask, x, y):

    h, w = mask.shape[:2]

    x = int(x)
    y = int(y)

    if x < 0 or x >= w:
        return False

    if y < 0 or y >= h:
        return False

    r = FOOT_SAMPLE_RADIUS

    x1 = max(0, x - r)
    x2 = min(w, x + r + 1)

    y1 = max(0, y - r)
    y2 = min(h, y + r + 1)

    patch = mask[y1:y2, x1:x2]

    if patch.size == 0:
        return False

    green_ratio = (
        np.count_nonzero(patch) / patch.size
    )

    return green_ratio >= MIN_FOOT_GREEN_RATIO


# ============================================================
# 7. KLASIFIKASI WARNA JERSEY
# ============================================================

def classify_jersey(crop):

    """
    Tim 1: Jersey merah-putih.
    Tim 2: Jersey biru muda.
    Warna lain: Kandidat wasit atau pemain lain.
    """

    if crop is None or crop.size == 0:
        return "PEMAIN_LAIN"

    ch, cw = crop.shape[:2]

    if ch < 5 or cw < 5:
        return "PEMAIN_LAIN"

    torso = cv2.resize(
        crop,
        (64, 64),
        interpolation=cv2.INTER_AREA
    )

    hsv = cv2.cvtColor(
        torso,
        cv2.COLOR_BGR2HSV
    )

    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Warna merah
    red_mask = (
        ((hue <= 10) | (hue >= 170)) &
        (sat >= 65) &
        (val >= 55)
    )

    # Warna biru muda
    blue_mask = (
        (hue >= 80) &
        (hue <= 110) &
        (sat >= 40) &
        (val >= 70)
    )

    red_ratio = float(np.mean(red_mask))
    blue_ratio = float(np.mean(blue_mask))

    if (
        red_ratio >= 0.055
        and red_ratio > blue_ratio
    ):
        return "TIM_MERAH_PUTIH"

    if (
        blue_ratio >= 0.10
        and blue_ratio > red_ratio
    ):
        return "TIM_BIRU_MUDA"

    return "PEMAIN_LAIN"


# ============================================================
# 8. TRACKING OBJEK
# ============================================================

class SimpleTracker:

    def __init__(self):

        self.tracks = {}
        self.next_id = 1

    def update(self, detections):

        matched_ids = set()

        for detection in detections:

            position, box, role = detection

            x, y = position

            best_id = None
            best_distance = MAX_TRACK_DISTANCE

            for track_id, track in self.tracks.items():

                if track_id in matched_ids:
                    continue

                old_role = Counter(
                    track["roles"]
                ).most_common(1)[0][0]

                if old_role != role:
                    continue

                old_x, old_y = track["pos"]

                distance = np.hypot(
                    x - old_x,
                    y - old_y
                )

                if distance < best_distance:

                    best_distance = distance
                    best_id = track_id

            if best_id is None:

                self.tracks[self.next_id] = {
                    "pos": (x, y),
                    "box": box,
                    "roles": [role],
                    "missed": 0
                }

                matched_ids.add(self.next_id)
                self.next_id += 1

            else:

                track = self.tracks[best_id]

                old_x, old_y = track["pos"]

                smooth_x = int(
                    0.70 * x + 0.30 * old_x
                )

                smooth_y = int(
                    0.70 * y + 0.30 * old_y
                )

                track["pos"] = (
                    smooth_x,
                    smooth_y
                )

                track["box"] = box
                track["missed"] = 0

                track["roles"].append(role)

                if len(track["roles"]) > MAX_ROLE_HISTORY:
                    track["roles"].pop(0)

                matched_ids.add(best_id)

        # Menghapus objek yang sudah lama tidak terlihat.
        for track_id in list(self.tracks.keys()):

            if track_id not in matched_ids:

                self.tracks[track_id]["missed"] += 1

                if (
                    self.tracks[track_id]["missed"]
                    > MAX_MISSED_FRAMES
                ):
                    del self.tracks[track_id]

        active = {}

        for track_id, track in self.tracks.items():

            if track["missed"] <= 2:

                role = Counter(
                    track["roles"]
                ).most_common(1)[0][0]

                active[track_id] = {
                    "pos": track["pos"],
                    "box": track["box"],
                    "role": role
                }

        return active


tracker = SimpleTracker()


# ============================================================
# 9. GARIS FORMASI MINIMUM SPANNING TREE
# ============================================================

def draw_mst_lines(frame, player_items, color):

    if len(player_items) < 2:
        return

    points = [
        item[1]
        for item in player_items
    ]

    n = len(points)

    used = [False] * n
    min_dist = [float("inf")] * n
    parent = [-1] * n

    min_dist[0] = 0

    for _ in range(n):

        current = -1
        current_best = float("inf")

        for i in range(n):

            if (
                not used[i]
                and min_dist[i] < current_best
            ):
                current_best = min_dist[i]
                current = i

        if current == -1:
            break

        used[current] = True

        if parent[current] != -1:

            p1 = points[current]
            p2 = points[parent[current]]

            cv2.line(
                frame,
                (
                    int(p1[0]),
                    int(p1[1])
                ),
                (
                    int(p2[0]),
                    int(p2[1])
                ),
                color,
                LINE_THICKNESS,
                cv2.LINE_AA
            )

        for j in range(n):

            if used[j]:
                continue

            distance = np.hypot(
                points[current][0] - points[j][0],
                points[current][1] - points[j][1]
            )

            if distance < min_dist[j]:

                min_dist[j] = distance
                parent[j] = current


# ============================================================
# 10. MENGGAMBAR KOTAK DAN LABEL KECIL
# ============================================================

def draw_object(frame, box, label, color):

    x1, y1, x2, y2 = [
        int(v) for v in box
    ]

    # Kotak deteksi tipis
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2,
        cv2.LINE_AA
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Ukuran tulisan kecil
    scale = 0.38
    thickness = 1
    padding = 4

    text_w, text_h = cv2.getTextSize(
        label,
        font,
        scale,
        thickness
    )[0]

    label_y = max(
        0,
        y1 - text_h - padding * 2
    )

    # Mencegah label keluar dari sisi kanan video
    label_x2 = min(
        width - 1,
        x1 + text_w + padding * 2
    )

    cv2.rectangle(
        frame,
        (x1, label_y),
        (label_x2, label_y + text_h + padding * 2),
        color,
        -1
    )

    cv2.putText(
        frame,
        label,
        (x1 + padding, label_y + text_h + padding),
        font,
        scale,
        WHITE,
        thickness,
        cv2.LINE_AA
    )


# ============================================================
# 11. PANEL INFORMASI KECIL
# ============================================================

def draw_info_panel(
    frame,
    frame_number,
    total_frames,
    redwhite_count,
    blue_count,
    referee_count,
    ball_count
):

    info_lines = [
        (f"FRAME: {frame_number}/{total_frames}", WHITE),
        (f"MERAH-PUTIH: {redwhite_count}", BLUE),
        (f"BIRU MUDA: {blue_count}", GREEN),
        (f"WASIT: {referee_count}", RED),
        (f"BOLA: {ball_count}", YELLOW)
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Panel lebih kecil
    font_scale = 0.32
    thickness = 1
    padding = 6
    line_gap = 16

    text_sizes = [
        cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness
        )[0]
        for text, color in info_lines
    ]

    text_width = max(
        size[0] for size in text_sizes
    )

    panel_w = text_width + padding * 2
    panel_h = len(info_lines) * line_gap + padding * 2

    # Panel hitam kecil di pojok kiri atas
    cv2.rectangle(
        frame,
        (10, 10),
        (10 + panel_w, 10 + panel_h),
        (20, 20, 20),
        -1
    )

    y_text = 10 + padding + 10

    for text, color in info_lines:

        cv2.putText(
            frame,
            text,
            (10 + padding, y_text),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA
        )

        y_text += line_gap


# ============================================================
# 12. PROSES VIDEO
# ============================================================

print("\n[INFO] Memulai pemrosesan video...")

start_time = time.time()
frame_number = 0

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        # ----------------------------------------------------
        # A. SEGMENTASI LAPANGAN
        # ----------------------------------------------------

        field_mask = make_field_mask(frame)

        # ----------------------------------------------------
        # B. DETEKSI YOLO
        # ----------------------------------------------------

        results = model.predict(
            source=frame,
            classes=[0, 32],
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            verbose=False
        )

        detections = []

        ball_box = None
        ball_confidence = 0.0

        # ----------------------------------------------------
        # C. MEMBACA HASIL DETEKSI
        # ----------------------------------------------------

        if results and results[0].boxes is not None:

            for det in results[0].boxes:

                class_id = int(
                    det.cls[0].item()
                )

                confidence = float(
                    det.conf[0].item()
                )

                x1, y1, x2, y2 = (
                    det.xyxy[0]
                    .cpu()
                    .numpy()
                    .astype(int)
                )

                x1 = max(0, min(width - 1, x1))
                y1 = max(0, min(height - 1, y1))
                x2 = max(0, min(width - 1, x2))
                y2 = max(0, min(height - 1, y2))

                box_w = x2 - x1
                box_h = y2 - y1

                if box_w <= 0 or box_h <= 0:
                    continue

                # ============================================
                # DETEKSI ORANG
                # ============================================

                if class_id == 0:

                    if box_h < 28:
                        continue

                    foot_x = (x1 + x2) // 2

                    foot_y = (
                        y2 - max(1, int(box_h * 0.02))
                    )

                    # Hanya orang di dalam lapangan
                    if not is_inside_field(
                        field_mask,
                        foot_x,
                        foot_y
                    ):
                        continue

                    crop_y1 = y1 + int(box_h * 0.12)
                    crop_y2 = y1 + int(box_h * 0.72)

                    crop_x1 = x1 + int(box_w * 0.18)
                    crop_x2 = x2 - int(box_w * 0.18)

                    crop_y1 = max(0, crop_y1)
                    crop_y2 = min(height, crop_y2)

                    crop_x1 = max(0, crop_x1)
                    crop_x2 = min(width, crop_x2)

                    jersey_crop = frame[
                        crop_y1:crop_y2,
                        crop_x1:crop_x2
                    ]

                    role = classify_jersey(
                        jersey_crop
                    )

                    detections.append(
                        (
                            (foot_x, foot_y),
                            (x1, y1, x2, y2),
                            role
                        )
                    )

                # ============================================
                # DETEKSI BOLA
                # ============================================

                elif class_id == 32:

                    ball_x = (x1 + x2) // 2
                    ball_y = (y1 + y2) // 2

                    if not is_inside_field(
                        field_mask,
                        ball_x,
                        ball_y
                    ):
                        continue

                    if confidence > ball_confidence:

                        ball_confidence = confidence

                        ball_box = (
                            x1,
                            y1,
                            x2,
                            y2
                        )

        # ----------------------------------------------------
        # D. TRACKING
        # ----------------------------------------------------

        active_objects = tracker.update(
            detections
        )

        # ----------------------------------------------------
        # E. MEMISAHKAN KEDUA TIM
        # ----------------------------------------------------

        redwhite_players = []
        lightblue_players = []
        other_candidates = []

        for track_id, obj in active_objects.items():

            item = (
                track_id,
                obj["pos"],
                obj["box"]
            )

            if obj["role"] == "TIM_MERAH_PUTIH":

                redwhite_players.append(item)

            elif obj["role"] == "TIM_BIRU_MUDA":

                lightblue_players.append(item)

            else:

                other_candidates.append(item)

        # ----------------------------------------------------
        # F. MEMILIH KANDIDAT WASIT
        # ----------------------------------------------------

        referee = None

        if other_candidates:

            known_players = (
                redwhite_players + lightblue_players
            )

            if known_players:

                team_positions = np.array(
                    [item[1] for item in known_players],
                    dtype=np.float32
                )

                reference_center = np.median(
                    team_positions,
                    axis=0
                )

                referee = min(
                    other_candidates,
                    key=lambda item: float(
                        np.linalg.norm(
                            np.array(
                                item[1],
                                dtype=np.float32
                            ) - reference_center
                        )
                    )
                )

            else:

                frame_center = np.array(
                    [width / 2, height / 2],
                    dtype=np.float32
                )

                referee = min(
                    other_candidates,
                    key=lambda item: float(
                        np.linalg.norm(
                            np.array(
                                item[1],
                                dtype=np.float32
                            ) - frame_center
                        )
                    )
                )

        # ----------------------------------------------------
        # G. MEMASUKKAN PEMAIN LAIN KE TIM TERDEKAT
        # ----------------------------------------------------

        for item in other_candidates:

            if referee is not None:
                if item[0] == referee[0]:
                    continue

            if redwhite_players and lightblue_players:

                red_center = np.mean(
                    [p[1] for p in redwhite_players],
                    axis=0
                )

                blue_center = np.mean(
                    [p[1] for p in lightblue_players],
                    axis=0
                )

                distance_red = np.linalg.norm(
                    np.array(item[1]) - red_center
                )

                distance_blue = np.linalg.norm(
                    np.array(item[1]) - blue_center
                )

                if distance_red <= distance_blue:
                    redwhite_players.append(item)
                else:
                    lightblue_players.append(item)

            elif redwhite_players:

                redwhite_players.append(item)

            elif lightblue_players:

                lightblue_players.append(item)

        # ----------------------------------------------------
        # H. MENGGAMBAR GARIS FORMASI
        # ----------------------------------------------------

        draw_mst_lines(
            frame,
            redwhite_players,
            BLUE
        )

        draw_mst_lines(
            frame,
            lightblue_players,
            GREEN
        )

        # ----------------------------------------------------
        # I. MENGGAMBAR TIM MERAH-PUTIH
        # ----------------------------------------------------

        for track_id, position, box in redwhite_players:

            draw_object(
                frame,
                box,
                f"MERAH-PUTIH #{track_id}",
                BLUE
            )

        # ----------------------------------------------------
        # J. MENGGAMBAR TIM BIRU MUDA
        # ----------------------------------------------------

        for track_id, position, box in lightblue_players:

            draw_object(
                frame,
                box,
                f"BIRU MUDA #{track_id}",
                GREEN
            )

        # ----------------------------------------------------
        # K. MENGGAMBAR WASIT
        # ----------------------------------------------------

        if referee is not None:

            draw_object(
                frame,
                referee[2],
                "WASIT",
                RED
            )

        # ----------------------------------------------------
        # L. MENGGAMBAR BOLA
        # ----------------------------------------------------

        if ball_box is not None:

            draw_object(
                frame,
                ball_box,
                "BOLA",
                YELLOW
            )

        # ----------------------------------------------------
        # M. PANEL INFORMASI KECIL
        # ----------------------------------------------------

        draw_info_panel(
            frame,
            frame_number,
            total_frames,
            len(redwhite_players),
            len(lightblue_players),
            1 if referee is not None else 0,
            1 if ball_box is not None else 0
        )

        # ----------------------------------------------------
        # N. MENYIMPAN FRAME
        # ----------------------------------------------------

        out.write(frame)

        # ----------------------------------------------------
        # O. PROGRES PEMROSESAN
        # ----------------------------------------------------

        if frame_number % 25 == 0:

            elapsed = time.time() - start_time

            percentage = (
                frame_number / total_frames * 100
                if total_frames > 0
                else 0
            )

            print(
                f"[PROGRES] {frame_number}/{total_frames} "
                f"({percentage:.1f}%) | "
                f"Merah-putih: {len(redwhite_players)} | "
                f"Biru muda: {len(lightblue_players)} | "
                f"Wasit: {1 if referee is not None else 0} | "
                f"Waktu: {elapsed:.1f}s"
            )

finally:

    # Memastikan video tetap ditutup dengan benar
    cap.release()
    out.release()
    cv2.destroyAllWindows()


# ============================================================
# 13. SELESAI
# ============================================================

elapsed = time.time() - start_time

print("\n" + "=" * 65)
print("PEMROSESAN SELESAI")
print("=" * 65)

print("Total frame :", frame_number)
print(f"Waktu       : {elapsed:.2f} detik")
print("Hasil video :", VIDEO_OUTPUT)

print("=" * 65)
