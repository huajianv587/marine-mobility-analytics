"""Download a deterministic vessel subsample of one DMA AIS day.

Streams the ~0.5-0.8 GB daily zip from aisdata.ais.dk and keeps only
Class A/B rows whose hash(MMSI) % modulus == 0 (default 25, i.e. ~4% of vessels,
full-day tracks). The archive is never stored; output goes to data/
(git-ignored, do not commit).

Usage:
    python download_ais_sample.py --date 2024-06-15
    python download_ais_sample.py --date 2024-06-15 --modulus 25 --max-kept 200000
"""
import argparse
import json
import os
import time

from ais_real import dma_url, stream_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2024-06-15", help="YYYY-MM-DD (daily archives from 2024-03)")
    ap.add_argument("--modulus", type=int, default=25)
    ap.add_argument("--max-kept", type=int, default=None,
                    help="stop early after this many kept rows (truncates the day)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"data/aisdk-{args.date}-sample-mod{args.modulus}.csv"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    t0 = time.time()
    stats = stream_sample(dma_url(args.date), out, modulus=args.modulus,
                          max_kept=args.max_kept,
                          progress=lambda s: print(
                              f"  scanned {s['rows_scanned']:,} kept {s['rows_kept']:,}",
                              flush=True))
    stats["seconds"] = round(time.time() - t0, 1)
    stats["out"] = out
    stats["out_bytes"] = os.path.getsize(out)
    with open(out + ".meta.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
