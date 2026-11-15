#!/usr/bin/env bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N itch_fetch
#$ -l h_rt=12:00:00
#$ -l tmem=2G
#$ -l h_vmem=2G
# Fetch public Nasdaq TotalView-ITCH 5.0 sample days (full-depth, message-level
# US equities) for the stock-market experiment requested by ICLR reviewer u8C3.
#
# Source: https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/  (Nasdaq's public sample
# directory; no account needed). Default set = the one CONTIGUOUS trading week
# in that directory, Mon 8 - Fri 12 Dec 2025 (51.3 GB gz), which supports a
# day-level split (train Mon-Wed | val Thu | test Fri).
#
#   cd ~/simulation && mkdir -p logs/reviewer_data
#   qsub -o logs/reviewer_data/ scripts/reviewer_data/fetch_nasdaq_itch.sh
#   # optional out-of-time days (two consecutive sessions, May 2026, 29 GB):
#   qsub -o logs/reviewer_data/ -v FILES="itch50_05_15.gz itch50_05_18.gz" \
#        scripts/reviewer_data/fetch_nasdaq_itch.sh
#
# Idempotent and resumable: a finished file whose size matches the server's
# Content-Length is skipped; a partial download continues from its .part file.
# The server serves no usable checksum sidecars (.done/.md5sum return an HTML
# error page), so integrity = exact byte count + full `gzip -t`; the sha256 of
# every file is recorded in MANIFEST.tsv for the data statement.
hostname; date
set -o pipefail

DEST="${DEST:-/SAN/medic/TFOW/data/itch/nasdaq}"
BASE_URL="${BASE_URL:-https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH}"
FILES="${FILES:-S120825-v50.txt.gz S120925-v50.txt.gz S121025-v50.txt.gz S121125-v50.txt.gz S121225-v50.txt.gz}"

[ -d /SAN/medic/TFOW ] || { echo "SAN_NOT_VISIBLE host=$(hostname)"; exit 1; }
mkdir -p "$DEST" || exit 1
MAN="$DEST/MANIFEST.tsv"
[ -s "$MAN" ] || printf 'file\tbytes\tsha256\tfirst16_hex\tserver_last_modified\tfetched_utc\turl\n' > "$MAN"

size_of() { stat -c %s "$1" 2>/dev/null || echo 0; }

rc=0
for f in $FILES; do
  url="$BASE_URL/$f"; dst="$DEST/$f"; part="$dst.part"
  hdr=$(curl -sI --max-time 120 "$url" | tr -d '\r')
  want=$(echo "$hdr" | awk 'tolower($1)=="content-length:"{print $2}' | tail -1)
  lastmod=$(echo "$hdr" | sed -n 's/^[Ll]ast-[Mm]odified: //p' | tail -1)
  if [ -z "$want" ]; then echo "HEAD_FAILED $f (no Content-Length; outbound HTTPS blocked on $(hostname)?)"; rc=1; continue; fi

  if [ -s "$dst" ] && [ "$(size_of "$dst")" = "$want" ]; then
    echo "SKIP_EXISTS $f bytes=$want"
  else
    echo "FETCH_START $(date) $f want=$want have_part=$(size_of "$part")"
    for attempt in 1 2 3 4 5 6 7 8; do
      [ "$(size_of "$part")" = "$want" ] && break
      curl -fL -sS --retry 5 --retry-delay 20 --connect-timeout 60 -C - -o "$part" "$url"
      crc=$?
      [ "$(size_of "$part")" = "$want" ] && break
      echo "RETRY $f attempt=$attempt curl_rc=$crc have=$(size_of "$part")"; sleep 30
    done
    have=$(size_of "$part")
    if [ "$have" != "$want" ]; then echo "SIZE_MISMATCH $f have=$have want=$want"; rc=1; continue; fi
    if ! gzip -t "$part"; then echo "GZIP_INVALID $f"; rc=1; continue; fi
    mv "$part" "$dst" || { rc=1; continue; }
    echo "FETCHED $(date) $f bytes=$have"
  fi

  if ! grep -q "^$f	" "$MAN"; then
    sha=$(sha256sum "$dst" | cut -d' ' -f1)
    # ITCH 5.0: 2-byte big-endian length then the message; a valid file opens
    # with a System Event message, i.e. bytes 00 0c 53 ('S').
    head16=$( (gzip -dc "$dst" 2>/dev/null | head -c 16 | od -An -tx1 | tr -d ' \n') || true )
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$f" "$(size_of "$dst")" "$sha" "$head16" "$lastmod" "$(date -u +%FT%TZ)" "$url" >> "$MAN"
    echo "MANIFEST $f sha256=$sha first16=$head16"
  fi
done

echo "== $DEST"; ls -la "$DEST"; du -sh "$DEST"
date; echo "ITCH_FETCH_DONE rc=$rc"
exit $rc
