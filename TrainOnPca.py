from scapy.all import sniff, IP, TCP, UDP, ICMP
import numpy as np
import time
from collections import defaultdict, deque
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib

# =========================
# CONFIG
# =========================
WINDOW = 15   # sliding window (seconds)

flows = defaultdict(lambda: deque())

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
    now = time.time()

    info = {
        "ts": now,
        "dst": pkt[IP].dst,
        "size": len(pkt),
        "proto": "OTHER",
        "dport": None,
        "flags": ""
    }

    if TCP in pkt:
        info["proto"] = "TCP"
        info["dport"] = pkt[TCP].dport
        info["flags"] = str(pkt[TCP].flags)
    elif UDP in pkt:
        info["proto"] = "UDP"
        info["dport"] = pkt[UDP].dport
    elif ICMP in pkt:
        info["proto"] = "ICMP"

    flows[src].append(info)

    # 🔥 sliding window eviction
    while flows[src] and flows[src][0]["ts"] < now - WINDOW:
        flows[src].popleft()

# =========================
# FEATURE EXTRACTION
# =========================
def compute_features(pkts):
    if not pkts or len(pkts) < 3:
        return None

    n = len(pkts)
    duration = pkts[-1]["ts"] - pkts[0]["ts"]
    if duration <= 0:
        duration = 1e-6

    ports = [p["dport"] for p in pkts if p["dport"]]
    ips   = [p["dst"] for p in pkts]
    sizes = [p["size"] for p in pkts]
    protos= [p["proto"] for p in pkts]
    flags = [p["flags"] for p in pkts]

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
# START SNIFFING
# =========================
print("Sniffing... generate normal traffic for ~30 seconds")

sniff(prn=packet_callback, store=False, timeout=30)

# =========================
# BUILD MATRIX
# =========================
X = []
ips = []

for ip, pkts in flows.items():
    feats = compute_features(list(pkts))
    if feats is not None:
        X.append(feats)
        ips.append(ip)

if len(X) < 2:
    print("Not enough data for PCA")
    exit()

X = np.array(X)

print("\nMatrix shape:", X.shape)

# =========================
# PCA TRAINING
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# reduced-space stats
mean_z = np.mean(X_pca, axis=0)
std_z  = np.std(X_pca, axis=0)

# =========================
# SAVE MODEL
# =========================
joblib.dump({
    "scaler": scaler,
    "pca": pca,
    "mean_z": mean_z,
    "std_z": std_z
}, "model.pkl")

print("\nModel saved successfully")
print("PCA components:", pca.n_components_)
print("Variance retained:", np.sum(pca.explained_variance_ratio_))