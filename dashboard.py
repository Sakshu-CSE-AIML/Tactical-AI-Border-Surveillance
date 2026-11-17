import hashlib
import os
import time
import pandas as pd
import streamlit as st
import config
import csv

st.set_page_config(
    page_title="Border Surveillance Command Center",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Tactical Border Surveillance — Command Center")
st.caption("Real-Time Intrusion Telemetry, Watchlist Recognition & SHA-256 Audit Verification")


def verify_csv_integrity(df):
    """Verifies the SHA-256 hash chain in alert_log.csv to detect any manual log tampering."""
    if "SHA256_Chain" not in df.columns or df.empty:
        return True, "No hash chain records yet."

    prev_hash = "GENESIS_BORDER_LOG_0000"
    for idx, row in df.iterrows():
        payload = f"{prev_hash}|{row['Timestamp']}|{row['Name']}|{row['Incident_Type']}|{row['Zone']}|{row['Snapshot']}"
        expected_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        if str(row["SHA256_Chain"]).strip() != expected_hash:
            return False, f"TAMPER DETECTED at Row #{idx + 1} ({row['Timestamp']})!"
        prev_hash = expected_hash
    return True, "All records cryptographically verified (Intact)."


# Sidebar controls
st.sidebar.header("⚙️ Command Controls")
auto_refresh = st.sidebar.checkbox("Live Auto-Refresh (every 3s)", value=True)
filter_type = st.sidebar.selectbox(
    "Filter Incident Type",
    ["ALL", "CRIMINAL_DETECTED", "RED_ZONE_INTRUSION", "MASKED_INTRUDER", "SUSPICIOUS_LOITERING", "SPOOF_ATTACK", "AUTHORIZED"],
)

if not os.path.exists(config.ALERT_CSV):
    st.warning("No incident logs found yet. Run `python main.py` first to start capturing events.")
    st.stop()

with open(config.ALERT_CSV, "r", newline="") as f:
    rows = [r for r in csv.reader(f) if len(r) >= 6]

if len(rows) <= 1:
    st.info("Waiting for new tactical events from main.py...")
    st.stop()

columns = ["Timestamp", "Name", "Incident_Type", "Zone", "Confidence", "Snapshot", "SHA256_Chain"]
normalized_rows = [r[:7] + [""] * (7 - len(r[:7])) for r in rows[1:]]
df = pd.DataFrame(normalized_rows, columns=columns)

# 1. Tamper-Proof Audit Status Banner
is_valid, audit_msg = verify_csv_integrity(df)
if is_valid:
    st.success(f"🔒 Audit Log Integrity: {audit_msg}")
else:
    st.error(f"🚨 SECURITY BREACH: {audit_msg}")

# 2. Top KPI Metric Cards
critical_types = {"CRIMINAL_DETECTED", "RED_ZONE_INTRUSION", "MASKED_INTRUDER", "SUSPICIOUS_LOITERING", "SPOOF_ATTACK"}
critical_count = int(df["Incident_Type"].isin(critical_types).sum()) if not df.empty else 0
authorized_count = int((df["Incident_Type"] == "AUTHORIZED").sum()) if not df.empty else 0
red_zone_count = int((df["Zone"] == "RED_ZONE").sum()) if not df.empty else 0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Logged Events", len(df))
col2.metric("Critical Threats", critical_count)
col3.metric("Red-Zone Breaches", red_zone_count)
col4.metric("Authorized Entries", authorized_count)

st.divider()

# 3. Live Incident Table & Latest Snapshot Gallery
left_col, right_col = st.columns([1.4, 1])

filtered_df = df if filter_type == "ALL" else df[df["Incident_Type"] == filter_type]

with left_col:
    st.subheader("📋 Live Incident Telemetry Log")
    st.dataframe(filtered_df.iloc[::-1], use_container_width=True, height=420)

with right_col:
    st.subheader("📸 Latest Captured Snapshots")
    recent_rows = filtered_df.iloc[::-1].head(4)
    if recent_rows.empty:
        st.info("No snapshots match the selected filter.")
    else:
        for _, row in recent_rows.iterrows():
            snap_path = os.path.join(config.ALERTS_DIR, str(row["Snapshot"]))
            if os.path.exists(snap_path):
                st.image(
                    snap_path,
                    caption=f"[{row['Incident_Type']}] {row['Name']} | {row['Zone']} | {row['Timestamp']}",
                    use_container_width=True,
                )

if auto_refresh:
    time.sleep(3)
    st.rerun()
