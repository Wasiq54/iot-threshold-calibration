"""Shared paths, roles, and constants for the Gotham calibration pilot (see ../protocol.md)."""
import json, os
STUDY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(STUDY))
CSV_DIR = os.path.join(ROOT, "02_datasets/downloads/gotham2025_processed")
INV = os.path.join(ROOT, "02_datasets/inventory/gotham_out")
PROC = os.path.join(STUDY, "data/processed")
RES = os.path.join(STUDY, "results")
CHK = os.path.join(STUDY, "checkpoints")
EXCLUDED = {"iotsim-cooler-motor-1", "iotsim-hydraulic-system-1", "iotsim-predictive-maintenance-1"}
ATTACK_GROUPS = [1, 4, 7, 11, 14]
CAL_GROUPS = [2, 3, 5, 6, 8, 9, 10, 12, 13, 16]
BENIGN_PHASE = ("2025-01-14 18:00:00", "2025-01-14 20:59:59.999999")
N_CAL, ALPHA, KS, DRAWS = 1000, 0.01, [1, 2, 4, 8], 400
PROTOS = ["tcp", "udp", "mqtt", "coap", "tls", "rtsp", "rtp", "rtcp", "dns", "ntp", "icmp", "http", "telnet", "data", "gre"]
FEATURES = ["frame_len"] + [f"p_{p}" for p in PROTOS] + ["ip_proto", "ip_flags", "ip_tos", "tcp_flags", "tcp_win", "tcp_wscale",
            "tcp_pdu", "tcp_optlen", "min_port", "sport_lt1024", "dport_lt1024", "outbound"]
FORBIDDEN = {"frame.time", "eth.src", "eth.dst", "ip.src", "ip.dst", "ip.checksum", "tcp.checksum", "tcp.options", "ip.ttl"}

def groups():
    cl = json.load(open(os.path.join(INV, "clusters_all.json")))
    return {d: i + 1 for i, g in enumerate(cl["groups"]) for d in g}

def devices_in(gids):
    g = groups()
    return sorted(d for d, gi in g.items() if gi in gids and d not in EXCLUDED)

def roles(test_group):
    train = [x for x in ATTACK_GROUPS if x != test_group]
    return dict(test=devices_in([test_group]), train=devices_in(train), cal=devices_in(CAL_GROUPS))

def log(msg):
    import time
    with open(os.path.join(STUDY, "experiment_log.md"), "a") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
