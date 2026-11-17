import csv
import hashlib
import os
import subprocess
import threading
import time
import winsound
from datetime import datetime
import cv2
import config


class AlertManager:
    def __init__(self):
        os.makedirs(config.ALERTS_DIR, exist_ok=True)
        self.last_alert_time = {}
        self.total_incidents = 0
        self.last_hash = "GENESIS_BORDER_LOG_0000"

        if not os.path.exists(config.ALERT_CSV):
            with open(config.ALERT_CSV, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "Name", "Incident_Type", "Zone", "Confidence", "Snapshot", "SHA256_Chain"])
        else:
            try:
                with open(config.ALERT_CSV, "r", newline="") as f:
                    rows = list(csv.reader(f))
                    if len(rows) > 1 and len(rows[-1]) >= 7:
                        self.last_hash = rows[-1][-1]
            except Exception:
                pass

    def _play_siren_async(self, is_criminal=False, spoken_text=""):
        """Plays urgent siren beeps followed by spoken Windows TTS voice alert in background."""
        def _worker():
            try:
                if is_criminal:
                    for _ in range(3):
                        winsound.Beep(1400, 160)
                        winsound.Beep(900, 160)
                else:
                    winsound.Beep(1100, 220)

                if spoken_text:
                    ps_cmd = (
                        f'Add-Type -AssemblyName System.Speech; '
                        f'$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; '
                        f'$s.Speak("{spoken_text}")'
                    )
                    subprocess.run(["powershell", "-Command", ps_cmd], creationflags=0x08000000)
            except Exception:
                winsound.MessageBeep(winsound.MB_ICONHAND)

        threading.Thread(target=_worker, daemon=True).start()

    def _compute_tamper_hash(self, timestamp, name, incident, zone, snapshot_name):
        payload = f"{self.last_hash}|{timestamp}|{name}|{incident}|{zone}|{snapshot_name}"
        new_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        self.last_hash = new_hash
        return new_hash

    def evaluate_and_alert(self, name, confidence, in_red_zone, dwell_seconds, frame):
        base_role = config.WATCHLIST_STATUS.get(name, "UNKNOWN_INTRUDER")

        if name == "SPOOF_ATTACK":
            incident = "SPOOF_ATTACK"
        elif base_role == "CRIMINAL":
            incident = "CRIMINAL_DETECTED"
        elif in_red_zone and base_role != "AUTHORIZED":
            incident = "RED_ZONE_INTRUSION"
        elif in_red_zone and base_role == "AUTHORIZED":
            incident = "RESTRICTED_ZONE_ENTRY"
        elif name == "Unknown" and dwell_seconds >= config.LOITERING_THRESHOLD_SECONDS:
            incident = "SUSPICIOUS_LOITERING"
        elif name == "Unknown":
            incident = "UNIDENTIFIED_PERSON"
        else:
            incident = "AUTHORIZED"

        zone_label = "RED_ZONE" if in_red_zone else "PERIMETER"
        alert_key = f"{name}_{incident}"
        now = time.time()

        if now - self.last_alert_time.get(alert_key, 0) < config.ALERT_COOLDOWN_SECONDS:
            return incident

        self.last_alert_time[alert_key] = now
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        snapshot_name = f"{timestamp}_{incident}_{name}.jpg"
        snapshot_path = os.path.join(config.ALERTS_DIR, snapshot_name)
        cv2.imwrite(snapshot_path, frame)

        conf_str = f"{confidence:.1f}%" if confidence > 0 else "N/A"
        row_hash = self._compute_tamper_hash(timestamp, name, incident, zone_label, snapshot_name)

        with open(config.ALERT_CSV, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, name, incident, zone_label, conf_str, snapshot_name, row_hash])

        if incident in {"CRIMINAL_DETECTED", "SPOOF_ATTACK", "RED_ZONE_INTRUSION", "SUSPICIOUS_LOITERING", "MASKED_INTRUDER"}:
            self.total_incidents += 1
            print(f"[CRITICAL] {incident} | {name} | Zone: {zone_label} | Hash: {row_hash}")

            # Build spoken voice alert message
            clean_incident = incident.replace("_", " ")
            clean_name = "" if name in {"Unknown", "SPOOF_ATTACK", "MASKED_SUBJECT"} else f". Identity {name}"
            voice_msg = f"Security Alert. {clean_incident}{clean_name}."

            self._play_siren_async(
                is_criminal=(incident == "CRIMINAL_DETECTED"),
                spoken_text=voice_msg,
            )
        else:
            print(f"[LOGGED] {incident} | {name} ({conf_str}) | Zone: {zone_label} | Hash: {row_hash}")

        return incident
