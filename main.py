from collections import deque
import time
import cv2
import imutils
import config
from detector import SurveillanceDetector
from recognizer import FaceRecognizer
from alerter import AlertManager


def draw_tactical_hud(frame, fps, threat_level, env_counts, total_incidents, red_zone_rect, mode_label):
    h, w, _ = frame.shape
    rx1, ry1, rx2, ry2 = red_zone_rect

    # 1. Draw semi-transparent Restricted Red Zone overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (0, 0, 220), -1)
    cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, frame)
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)
    cv2.putText(frame, "RESTRICTED RED ZONE", (rx1 + 8, ry1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    # 2. Top Command Header Bar
    cv2.rectangle(frame, (0, 0), (w, 36), (20, 25, 35), -1)
    threat_color = (
        (0, 0, 255)
        if threat_level == "CRITICAL"
        else ((0, 165, 255) if threat_level == "ELEVATED" else (0, 255, 0))
    )
    cv2.putText(frame, f"THREAT: {threat_level}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, threat_color, 2)
    cv2.putText(
        frame,
        f"HUM:{env_counts['humans']} ANI:{env_counts['animals']} OBJ:{env_counts['objects']} | ALERTS:{total_incidents} | {mode_label} | FPS:{fps:.0f}",
        (195, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (220, 230, 240),
        1,
    )

    # 3. Bottom Hotkey Legend Bar
    cv2.rectangle(frame, (0, h - 24), (w, h), (20, 25, 35), -1)
    cv2.putText(
        frame,
        "HOTKEYS: [N] Night-Vision CLAHE   [T] Thermal/Inferno View   [Q] Quit",
        (10, h - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (180, 200, 220),
        1,
    )


def main():
    print("[SYSTEM] Initializing Tactical Surveillance Pipeline...")
    detector = SurveillanceDetector()
    recognizer = FaceRecognizer()
    alerter = AlertManager()

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("[ERROR] Could not open camera.")
        return

    print("[SYSTEM] Active. Hotkeys: 'n' = Night Vision, 't' = Thermal Mode, 'q' = Quit.")

    frame_count = 0
    PROCESS_EVERY_N_FRAMES = 5
    last_results = []
    last_env = {"humans": [], "animals": [], "objects": []}

    track_trails = {}
    track_first_seen = {}

    force_night_mode = False
    thermal_mode = False
    prev_time = time.time()
    fps = 0.0

    rx1_r, ry1_r, rx2_r, ry2_r = config.RED_ZONE_RATIO

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame from camera.")
            break

        _, orig_w, _ = frame.shape
        frame = imutils.resize(frame, width=min(config.FRAME_WIDTH, orig_w))
        fh, fw, _ = frame.shape
        frame_count += 1

        now = time.time()
        fps = 1.0 / max(0.001, (now - prev_time))
        prev_time = now

        processed_frame, night_active = detector.enhance_low_light(frame, force_night_mode)
        display_frame = processed_frame.copy()

        if thermal_mode:
            gray_thermal = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2GRAY)
            display_frame = cv2.applyColorMap(gray_thermal, cv2.COLORMAP_INFERNO)
            mode_label = "THERMAL"
        elif night_active:
            mode_label = "NIGHT-IR"
        else:
            mode_label = "OPTICAL"

        rx1 = int(rx1_r * fw)
        ry1 = int(ry1_r * fh)
        rx2 = int(rx2_r * fw)
        ry2 = int(ry2_r * fh)

        faces = detector.detect_faces(processed_frame)

        if frame_count % PROCESS_EVERY_N_FRAMES == 0 or len(faces) != len(last_results):
            last_env = detector.scan_environment(processed_frame)
            current_results = []

            phone_boxes = [obj["box"] for obj in last_env["objects"] if obj["label"] == "cell phone"]
            matched_human_ids = set()

            for (x, y, w, h) in faces:
                cx, cy = x + w // 2, y + h // 2
                in_red_zone = (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)

                assigned_id = -1
                for hum in last_env["humans"]:
                    hx1, hy1, hx2, hy2 = hum["box"]
                    if hx1 <= cx <= hx2 and hy1 <= cy <= hy2:
                        assigned_id = hum["id"]
                        matched_human_ids.add(assigned_id)
                        break

                is_inside_phone = any(
                    (px1 - 20 <= cx <= px2 + 20) and (py1 - 20 <= cy <= py2 + 20)
                    for (px1, py1, px2, py2) in phone_boxes
                )

                if is_inside_phone:
                    name = "MOBILE_DEVICE"
                    score = 0.0
                    dwell_seconds = 0.0
                    incident = "MOBILE_PHONE_OBJECT"
                else:
                    pad = 25
                    y1 = max(0, y - pad)
                    y2 = min(fh, y + h + pad)
                    x1 = max(0, x - pad)
                    x2 = min(fw, x + w + pad)
                    face_crop = processed_frame[y1:y2, x1:x2]

                    name, score, is_live = recognizer.identify_face(face_crop)

                    if name == "Unknown":
                        key_id = assigned_id if assigned_id != -1 else 0
                        if key_id not in track_first_seen:
                            track_first_seen[key_id] = now
                        dwell_seconds = now - track_first_seen[key_id]
                    else:
                        if assigned_id in track_first_seen:
                            del track_first_seen[assigned_id]
                        dwell_seconds = 0.0

                    incident = alerter.evaluate_and_alert(name, score, in_red_zone, dwell_seconds, display_frame)

                current_results.append({
                    "id": assigned_id,
                    "box": (x, y, w, h),
                    "name": name,
                    "score": score,
                    "incident": incident,
                    "dwell": dwell_seconds,
                })

            for hum in last_env["humans"]:
                hid = hum["id"]
                if hid not in matched_human_ids:
                    hx1, hy1, hx2, hy2 = hum["box"]
                    hcx, hcy = (hx1 + hx2) // 2, (hy1 + hy2) // 2
                    in_rz = (rx1 <= hcx <= rx2) and (ry1 <= hcy <= ry2)
                    if hid not in track_first_seen:
                        track_first_seen[hid] = now
                    dwell = now - track_first_seen[hid]
                    if dwell >= 3.0:
                        inc = alerter.evaluate_and_alert("MASKED_SUBJECT", 0.0, in_rz, dwell, display_frame)
                        current_results.append({
                            "id": hid,
                            "box": (hx1, hy1, hx2 - hx1, max(40, (hy2 - hy1) // 3)),
                            "name": "MASKED_SUBJECT",
                            "score": 0.0,
                            "incident": inc,
                            "dwell": dwell,
                        })

            last_results = current_results
        else:
            for i, (x, y, w, h) in enumerate(faces):
                if i < len(last_results):
                    last_results[i]["box"] = (x, y, w, h)

        active_ids = set()
        for hum in last_env["humans"]:
            hid = hum["id"]
            if hid == -1:
                continue
            active_ids.add(hid)
            hx1, hy1, hx2, hy2 = hum["box"]
            center = ((hx1 + hx2) // 2, (hy1 + hy2) // 2)
            track_trails.setdefault(hid, deque(maxlen=25)).append(center)

            pts = list(track_trails[hid])
            for j in range(1, len(pts)):
                cv2.line(display_frame, pts[j - 1], pts[j], (255, 200, 0), 2)
            cv2.putText(display_frame, f"ID #{hid}", (hx1, max(48, hy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)

        for stale_id in list(track_trails.keys()):
            if stale_id not in active_ids:
                del track_trails[stale_id]

        for animal in last_env["animals"]:
            ax1, ay1, ax2, ay2 = animal["box"]
            cv2.rectangle(display_frame, (ax1, ay1), (ax2, ay2), (255, 255, 0), 1)
            cv2.putText(
                display_frame,
                f"ANIMAL: {animal['label']} (IGNORED)",
                (ax1, max(48, ay1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 0),
                1,
            )

        for obj in last_env["objects"]:
            ox1, oy1, ox2, oy2 = obj["box"]
            cv2.rectangle(display_frame, (ox1, oy1), (ox2, oy2), (0, 215, 255), 1)
            cv2.putText(
                display_frame,
                f"OBJ: {obj['label']}",
                (ox1, max(48, oy1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 215, 255),
                1,
            )

        threat_level = "NORMAL"
        for item in last_results:
            inc = item["incident"]
            if inc in {"CRIMINAL_DETECTED", "SPOOF_ATTACK", "RED_ZONE_INTRUSION", "SUSPICIOUS_LOITERING", "MASKED_INTRUDER"}:
                threat_level = "CRITICAL"
            elif inc == "UNIDENTIFIED_PERSON" and threat_level != "CRITICAL":
                threat_level = "ELEVATED"

            x, y, w, h = item["box"]
            name = item["name"]
            score = item["score"]
            tid = f"#{item['id']} " if item["id"] != -1 else ""

            if name == "MOBILE_DEVICE":
                color = (0, 215, 255)
                label = "MOBILE PHONE OBJECT (IGNORED)"
            elif name == "MASKED_SUBJECT":
                color = (0, 0, 255)
                label = f"{tid}MASKED / OCCLUDED SUBJECT!"
            elif threat_level == "CRITICAL":
                color = (0, 0, 255)
                label = "SPOOF ATTACK DETECTED!" if name == "SPOOF_ATTACK" else f"{tid}{name} [{inc}] ({score:.1f}%)"
            elif name == "Unknown":
                color = (0, 165, 255)
                label = f"{tid}Unknown [{inc}] ({item['dwell']:.1f}s)"
            else:
                color = (0, 255, 0)
                label = f"{tid}{name} [{inc}] ({score:.1f}%)"

            cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
            cv2.rectangle(display_frame, (x, max(38, y - 26)), (x + w, y), color, cv2.FILLED)
            cv2.putText(display_frame, label, (x + 5, max(55, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 2)

        env_counts = {k: len(v) for k, v in last_env.items()}
        draw_tactical_hud(display_frame, fps, threat_level, env_counts, alerter.total_incidents, (rx1, ry1, rx2, ry2), mode_label)

        cv2.imshow("Tactical Border Surveillance Command", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("n"):
            force_night_mode = not force_night_mode
            print(f"[MODE] Manual Night-Vision CLAHE: {'ON' if force_night_mode else 'AUTO'}")
        elif key == ord("t"):
            thermal_mode = not thermal_mode
            print(f"[MODE] Thermal Inferno View: {'ON' if thermal_mode else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    print("[SYSTEM] Tactical Command Offline.")


if __name__ == "__main__":
    main()
