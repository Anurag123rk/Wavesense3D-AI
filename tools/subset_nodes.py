"""Keep only some receivers of a recorded session, e.g. to compare 2 vs 3 nodes on the same recording.

    python tools/subset_nodes.py data/loc/T1.npz --nodes 1 2 --out data/loc/T1_n12.npz
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wavesense.loc.preprocess import load_session, save_session  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--nodes", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = load_session(a.session)
    ids = [n["id"] for n in d["meta"]["nodes"]]
    idx = [ids.index(n) for n in a.nodes]
    meta = dict(d["meta"])
    meta["nodes"] = [d["meta"]["nodes"][i] for i in idx]
    meta["session"] = f'{meta.get("session", "")}_n{"".join(map(str, a.nodes))}'
    save_session(a.out, d["t"], d["iq"][:, idx], d["valid"][:, idx], d["rssi"][:, idx],
                 d["label"], d["posture"], meta)
    print(f"{a.out}: nodes {a.nodes} of {ids}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
