#!/usr/bin/env python3
"""Pull raw Kaiko/Cloudburst full order book + trades for a list of pairs and
days into the /SAN tree that scripts/build_events_day.sh expects.

Runs on the cluster only (needs ~/volume-set-mtpp/credentials.json and the
google-cloud-storage package in ~/volume-set-mtpp/venv). Idempotent: valid
existing files are skipped.

    python3 scripts/wash/gcs_fetch.py --exchange krkn --pairs funusd,fluxusd \
        --month 2026-10 --days 1-29 [--probe cbse] [--dry-run]

--probe <exchange> only lists which of the pair bases exist on that
exchange (usd / usdt / usdc quotes) and exits.
"""
import argparse
import gzip
import os
import sys
from pathlib import Path

B = "kaiko-delivery-cloudburst"
BASE = Path(os.environ.get("WASH_DATA_BASE", "/SAN/medic/TFOW/data"))
CREDS = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS",
                       str(Path.home() / "volume-set-mtpp" / "credentials.json"))


def days_list(spec):
    out = []
    for tok in spec.split(","):
        if "-" in tok:
            a, b = tok.split("-"); out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    return out


def client():
    from google.cloud import storage
    from google.oauth2 import service_account
    creds = service_account.Credentials.from_service_account_file(CREDS)
    return storage.Client(credentials=creds, project=creds.project_id)


def prefixes(cl, p):
    it = cl.list_blobs(B, prefix=p, delimiter="/"); list(it); return sorted(it.prefixes)


def gz_valid(path: Path) -> bool:
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exchange", default="krkn")
    ap.add_argument("--pairs", required=True, help="comma list of pair symbols, e.g. funusd,ethusd")
    ap.add_argument("--month", default="2026-10")
    ap.add_argument("--days", default="1-29")
    ap.add_argument("--probe", default=None, help="exchange code to probe for the same bases, then exit")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cl = client()
    pairs = [p.strip() for p in args.pairs.split(",") if p.strip()]

    if args.probe:
        fob = {p.split("/")[3] for p in prefixes(cl, f"full_order_book/{args.probe}/spot/")}
        trd = {p.split("/")[3] for p in prefixes(cl, f"trades/{args.probe}/spot/")}
        print(f"pair,base,{args.probe}_fob,{args.probe}_trades")
        for p in pairs:
            base = p[:-4] if p.endswith(("usdt", "usdc")) else p[:-3]
            cands = [base + q for q in ("usd", "usdt", "usdc")]
            print(f"{p},{base},{';'.join(c for c in cands if c in fob) or '-'},{';'.join(c for c in cands if c in trd) or '-'}")
        return

    bucket = cl.bucket(B)
    n_ok = n_skip = n_miss = 0
    for pair in pairs:
        for day in days_list(args.days):
            d = f"{args.month}-{day:02d}"
            for kind, pre in (("full_order_book", "full_order_book"), ("trades", "trades")):
                rel = f"{kind}/{args.exchange}/spot/{pair}/{args.month}/{pre}_{args.exchange}_spot_{pair}_{d}.csv.gz"
                dst = BASE / rel
                if dst.exists() and gz_valid(dst):
                    n_skip += 1; continue
                blob = bucket.blob(rel)
                if not blob.exists():
                    print(f"MISSING gs://{B}/{rel}"); n_miss += 1; continue
                if args.dry_run:
                    blob.reload(); print(f"WOULD_FETCH {rel} {blob.size/1e6:.1f}MB"); continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(".part")
                blob.download_to_filename(str(tmp))
                if not gz_valid(tmp):
                    tmp.unlink(missing_ok=True); print(f"CORRUPT {rel}"); n_miss += 1; continue
                os.replace(tmp, dst)
                n_ok += 1
                print(f"FETCHED {rel} {dst.stat().st_size/1e6:.1f}MB", flush=True)
    print(f"DONE fetched={n_ok} skipped={n_skip} missing={n_miss}")


if __name__ == "__main__":
    main()
