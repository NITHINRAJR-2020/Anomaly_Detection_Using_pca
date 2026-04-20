from scapy.all import sniff, IP, TCP, UDP, ICMP
import numpy as np
import time
from collections import defaultdict
import joblib
import threading

# =========================
# LOAD MODEL
# =========================
model = joblib.load("model.pkl")

scaler = model["scaler"]
pca = model["pca"]
mean_z = model["mean_z"]
std_z = model["std_z"]

# =========================
# CONFIG
# =========================
WINDOW = 15          # strict batch window
THRESHOLD = 5.0

flows = defaultdict(lambda: {
    "dst_ports": [],
    "dst_ips": [],
    "sizes": [],
    "protos": [],
    "flags": [],
    "count": 0,
    "start_time": time.time()
})

# =========================
# UTIL
# =========================
def entropy(x):
    if not x:
        return 0
    vals, counts = np.unique(x, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p))

# =========================
# PACKET HANDLER
# =========================
def packet_callback(pkt):
    if IP not in pkt:
        return

    src = pkt[IP].src

    row = flows[src]

    row["count"] += 1
    row["dst_ips"].append(pkt[IP].dst)
    row["sizes"].append(len(pkt))

    proto = "OTHER"
    dport = None
    flags = ""

    if TCP in pkt:
        proto = "TCP"
        dport = pkt[TCP].dport
        flags = str(pkt[TCP].flags)
    elif UDP in pkt:
        proto = "UDP"
        dport = pkt[UDP].dport
    elif ICMP in pkt:
        proto = "ICMP"

    row["protos"].append(proto)
    row["flags"].append(flags)

    if dport:
        row["dst_ports"].append(dport)

# =========================
# FEATURE EXTRACTION
# =========================
def compute_features(row):
    n = row["count"]
    if n < 3:
        return None

    duration = WINDOW  # fixed 15 sec window

    ports = row["dst_ports"]
    ips   = row["dst_ips"]
    sizes = row["sizes"]
    protos= row["protos"]
    flags = row["flags"]

    syn = sum(1 for f in flags if "S" in f and "A" not in f)
    rst = sum(1 for f in flags if "R" in f)
    fin = sum(1 for f in flags if "F" in f)
    ack = sum(1 for f in flags if "A" in f)

    return np.array([
        n / duration,
        len(set(ports)),
        len(set(ips)),
        np.mean(sizes),
        np.std(sizes),
        syn / n,
        rst / n,
        fin / n,
        ack / n,
        protos.count("TCP") / n,
        protos.count("UDP") / n,
        protos.count("ICMP") / n,
        entropy(ports),
        entropy(ips),
        sum(sizes),
        max(ports) if ports else 0
    ])

# =========================
# DETECTION
# =========================
def detect(feats):
    x_scaled = scaler.transform([feats])
    z = pca.transform(x_scaled)[0]
    dist = np.linalg.norm((z - mean_z) / (std_z + 1e-6))
    return dist

# =========================
# MONITOR LOOP (STRICT BATCH)
# =========================
def monitor():
    print("\n=== STRICT 15s BATCH DETECTION ===\n")

    while True:
        time.sleep(WINDOW)  # collect for 15 sec

        print("\n--- New 15s Window ---")

        for ip, row in flows.items():
            feats = compute_features(row)
            if feats is None:
                continue

            score = detect(feats)

            if score > THRESHOLD:
                print(f"🚨 ANOMALY: {ip} | score={score:.3f}")
            else:
                print(f"OK: {ip} | score={score:.3f}")

        # 🔥 reset completely for next window
        flows.clear()

# =========================
# START
# =========================
threading.Thread(
    target=lambda: sniff(prn=packet_callback, store=False),
    daemon=True
).start()

monitor()
