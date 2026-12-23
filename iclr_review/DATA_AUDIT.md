# TFOW data audit (2026-11-10T23:32:57Z)

> Note added 11 Nov 2026. This report counts files, so eight built day files
> that are empty appear below as built days: `binc_mars` BTC on 5–6 Feb 2026 and
> ETH on 5 Feb 2026, and in the earlier sets Bitfinex SOL on 2 Jan and Binance XRP
> on 4–7 Jan 2026. The audit script has since been changed to list empty event
> files. `DATA_COVERAGE.md` has the corrected counts, the comparison with the
> provider and the check of the hours covered inside each day.

Base: `/SAN/medic/TFOW/data`. Listing pass is metadata-only; integrity pass = `gzip -t` on the sub-trees named at the end.

## 1. Raw order books and trades, by venue / symbol

`fob` = full_order_book files, `trd` = trades files. Gaps = days missing INSIDE the covered span. `fob-only` / `trd-only` = days present in one tree but not the other (event construction needs both).

| venue | inst | symbol | fob days | fob span | fob gaps | fob size | trd days | fob-only | trd-only | tiny/zero |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|
| bfnx | spot | btcusd | 31 | 2026-01-01..2026-01-31 | - | 1018.8M | 31 | 0 | 0 | 0 |
| bfnx | spot | dogeusd | 31 | 2026-01-01..2026-01-31 | - | 386.5M | 31 | 0 | 0 | 0 |
| bfnx | spot | ethusd | 31 | 2026-01-01..2026-01-31 | - | 655.2M | 31 | 0 | 0 | 0 |
| bfnx | spot | solusd | 31 | 2026-01-01..2026-01-31 | - | 420.3M | 31 | 0 | 0 | 0 |
| bfnx | spot | xrpusd | 31 | 2026-01-01..2026-01-31 | - | 532.3M | 31 | 0 | 0 | 0 |
| binc | spot | bnbusdt | 343 | 2025-07-01..2026-06-08 | - | 11.0G | 343 | 0 | 0 | 0 |
| binc | spot | btcusdt | 342 | 2025-07-01..2026-03-16, 2026-03-18..2026-06-08 | 2026-03-17 | 39.4G | 342 | 0 | 0 | 0 |
| binc | spot | dogeusdt | 343 | 2025-07-01..2026-06-08 | - | 10.8G | 343 | 0 | 0 | 0 |
| binc | spot | ethusdt | 339 | 2025-07-01..2026-03-20, 2026-03-25..2026-06-08 | 2026-03-21, 2026-03-22, 2026-03-23, 2026-03-24 | 39.4G | 339 | 0 | 0 | 0 |
| binc | spot | solusdt | 343 | 2025-07-01..2026-06-08 | - | 12.0G | 343 | 0 | 0 | 0 |
| binc | spot | xrpusdt | 343 | 2025-07-01..2026-06-08 | - | 11.3G | 343 | 0 | 0 | 0 |
| cbse | spot | bnbusd | 31 | 2026-01-01..2026-01-31 | - | 444.1M | 31 | 0 | 0 | 0 |
| cbse | spot | btcusdt | 90 | 2026-01-01..2026-03-31 | - | 8.3G | 90 | 0 | 0 | 0 |
| cbse | spot | cfgusd | 313 | 2026-01-01..2026-11-09 | - | 1.2G | 311 | 2 | 0 | 0 |
| cbse | spot | deepusd | 268 | 2026-02-11..2026-06-19, 2026-06-24..2026-11-09 | 2026-06-20, 2026-06-21, 2026-06-22, 2026-06-23 | 1.2G | 270 | 0 | 2 | 0 |
| cbse | spot | dogeusdt | 31 | 2026-01-01..2026-01-31 | - | 207.3M | 31 | 0 | 0 | 0 |
| cbse | spot | ethusdt | 90 | 2026-01-01..2026-03-31 | - | 6.7G | 90 | 0 | 0 | 0 |
| cbse | spot | plumeusd | 313 | 2026-01-01..2026-11-09 | - | 1.5G | 311 | 2 | 0 | 0 |
| cbse | spot | prousd | 313 | 2026-01-01..2026-11-09 | - | 3.4G | 313 | 0 | 0 | 0 |
| cbse | spot | solusdt | 90 | 2026-01-01..2026-03-31 | - | 2.5G | 90 | 0 | 0 | 0 |
| cbse | spot | sxtusd | 313 | 2026-01-01..2026-11-09 | - | 642.2M | 313 | 0 | 0 | 0 |
| cbse | spot | xrpusdt | 31 | 2026-01-01..2026-01-31 | - | 675.2M | 31 | 0 | 0 | 0 |
| cbse | spot | zamausd | 263 | 2026-02-02..2026-06-19, 2026-07-08..2026-11-09 | 2026-06-20, 2026-06-21, 2026-06-22, 2026-06-23, 2026-06-24, 2026-06-25 (+12) | 2.2G | 232 | 31 | 0 | 0 |
| cbse | spot | zrxusd | 313 | 2026-01-01..2026-11-09 | - | 3.1G | 313 | 0 | 0 | 0 |
| gmni | spot | bnbusd | 31 | 2026-01-01..2026-01-31 | - | 325.0M | 31 | 0 | 0 | 0 |
| gmni | spot | btcusdt | 31 | 2026-01-01..2026-01-31 | - | 568.3M | 31 | 0 | 0 | 0 |
| gmni | spot | dogeusd | 31 | 2026-01-01..2026-01-31 | - | 557.8M | 31 | 0 | 0 | 0 |
| gmni | spot | ethusdt | 31 | 2026-01-01..2026-01-31 | - | 217.3M | 31 | 0 | 0 | 0 |
| gmni | spot | solusd | 31 | 2026-01-01..2026-01-31 | - | 1.5G | 31 | 0 | 0 | 0 |
| gmni | spot | xrpusd | 31 | 2026-01-01..2026-01-31 | - | 1.2G | 31 | 0 | 0 | 0 |
| huob | spot | bnbusdt | 31 | 2026-01-01..2026-01-31 | - | 152.1M | 31 | 0 | 0 | 0 |
| huob | spot | btcusdt | 31 | 2026-01-01..2026-01-31 | - | 1.8G | 31 | 0 | 0 | 0 |
| huob | spot | dogeusdt | 31 | 2026-01-01..2026-01-31 | - | 958.0M | 31 | 0 | 0 | 0 |
| huob | spot | ethusdt | 31 | 2026-01-01..2026-01-31 | - | 1.4G | 31 | 0 | 0 | 0 |
| huob | spot | solusdt | 31 | 2026-01-01..2026-01-31 | - | 890.5M | 31 | 0 | 0 | 0 |
| huob | spot | xrpusdt | 31 | 2026-01-01..2026-01-31 | - | 821.2M | 31 | 0 | 0 | 0 |
| kcon | spot | bnbusdt | 31 | 2026-01-01..2026-01-31 | - | 461.1M | 31 | 0 | 0 | 0 |
| kcon | spot | btcusdt | 31 | 2026-01-01..2026-01-31 | - | 990.6M | 31 | 0 | 0 | 0 |
| kcon | spot | dogeusdt | 31 | 2026-01-01..2026-01-31 | - | 810.2M | 31 | 0 | 0 | 0 |
| kcon | spot | ethusdt | 31 | 2026-01-01..2026-01-31 | - | 1.1G | 31 | 0 | 0 | 0 |
| kcon | spot | solusdt | 31 | 2026-01-01..2026-01-31 | - | 684.1M | 31 | 0 | 0 | 0 |
| kcon | spot | xrpusdt | 31 | 2026-01-01..2026-01-31 | - | 1.0G | 31 | 0 | 0 | 0 |
| krkn | spot | btcusd | 14 | 2026-10-16..2026-10-29 | - | 1.5G | 14 | 0 | 0 | 0 |
| krkn | spot | cfgusd | 313 | 2026-01-01..2026-11-09 | - | 1.1G | 313 | 0 | 0 | 0 |
| krkn | spot | deepusd | 313 | 2026-01-01..2026-11-09 | - | 1.3G | 311 | 2 | 0 | 0 |
| krkn | spot | ethusd | 23 | 2026-10-01..2026-10-09, 2026-10-16..2026-10-29 | 2026-10-10, 2026-10-11, 2026-10-12, 2026-10-13, 2026-10-14, 2026-10-15 | 2.7G | 23 | 0 | 0 | 0 |
| krkn | spot | fluxusd | 313 | 2026-01-01..2026-11-09 | - | 932.7M | 313 | 0 | 0 | 0 |
| krkn | spot | funusd | 36 | 2026-10-05..2026-11-09 | - | 184.9M | 251 | 0 | 215 | 0 |
| krkn | spot | hypeusd | 9 | 2026-10-01..2026-10-09 | - | 401.3M | 9 | 0 | 0 | 0 |
| krkn | spot | pepeusd | 9 | 2026-10-01..2026-10-09 | - | 230.2M | 9 | 0 | 0 | 0 |
| krkn | spot | plumeusd | 313 | 2026-01-01..2026-11-09 | - | 1.7G | 313 | 0 | 0 | 0 |
| krkn | spot | prousd | 37 | 2026-10-04..2026-11-09 | - | 242.3M | 265 | 0 | 228 | 0 |
| krkn | spot | solusd | 9 | 2026-10-01..2026-10-09 | - | 480.4M | 9 | 0 | 0 | 0 |
| krkn | spot | spaceusd | 37 | 2026-10-04..2026-11-09 | - | 218.5M | 242 | 0 | 205 | 0 |
| krkn | spot | sxtusd | 313 | 2026-01-01..2026-11-09 | - | 749.3M | 313 | 0 | 0 | 0 |
| krkn | spot | xrpusd | 23 | 2026-10-01..2026-10-09, 2026-10-16..2026-10-29 | 2026-10-10, 2026-10-11, 2026-10-12, 2026-10-13, 2026-10-14, 2026-10-15 | 2.7G | 23 | 0 | 0 | 0 |
| krkn | spot | zamausd | 37 | 2026-10-04..2026-11-09 | - | 367.1M | 232 | 0 | 195 | 0 |
| krkn | spot | zrxusd | 313 | 2026-01-01..2026-11-09 | - | 1.2G | 313 | 0 | 0 | 0 |

Totals: full_order_book 190.2G in 7337 files; trades 24.2G in 8145 files.

Stray / non-day files under the raw trees: 0

## 2. Coinbase benchmark pairs: per-month raw size (activity proxy)

| symbol | month | fob days | fob size | mean fob/day | trd days | trd size |
|---|---|---:|---:|---:|---:|---:|
| bnbusd | 2026-01 | 31 | 444.1M | 14.3M | 31 | 3.4M |
| btcusdt | 2026-01 | 31 | 2.0G | 67.3M | 31 | 2.6M |
| btcusdt | 2026-02 | 28 | 3.3G | 121.6M | 28 | 5.3M |
| btcusdt | 2026-03 | 31 | 2.9G | 96.0M | 31 | 3.6M |
| cfgusd | 2026-01 | 31 | 35.2M | 1.1M | 31 | 226K |
| cfgusd | 2026-02 | 28 | 35.1M | 1.3M | 28 | 615K |
| cfgusd | 2026-03 | 31 | 108.9M | 3.5M | 31 | 2.0M |
| cfgusd | 2026-04 | 30 | 215.6M | 7.2M | 30 | 2.4M |
| cfgusd | 2026-05 | 31 | 212.4M | 6.9M | 31 | 2.3M |
| cfgusd | 2026-06 | 30 | 128.4M | 4.3M | 28 | 1.5M |
| cfgusd | 2026-07 | 31 | 103.8M | 3.3M | 31 | 1019K |
| cfgusd | 2026-08 | 31 | 70.5M | 2.3M | 31 | 684K |
| cfgusd | 2026-09 | 30 | 131.6M | 4.4M | 30 | 1.2M |
| cfgusd | 2026-10 | 31 | 118.5M | 3.8M | 31 | 670K |
| cfgusd | 2026-11 | 9 | 24.9M | 2.8M | 9 | 121K |
| deepusd | 2026-02 | 18 | 71.2M | 4.0M | 18 | 268K |
| deepusd | 2026-03 | 31 | 152.2M | 4.9M | 31 | 508K |
| deepusd | 2026-04 | 30 | 112.3M | 3.7M | 30 | 83K |
| deepusd | 2026-05 | 31 | 192.5M | 6.2M | 31 | 642K |
| deepusd | 2026-06 | 26 | 129.7M | 5.0M | 28 | 289K |
| deepusd | 2026-07 | 31 | 123.7M | 4.0M | 31 | 215K |
| deepusd | 2026-08 | 31 | 119.8M | 3.9M | 31 | 243K |
| deepusd | 2026-09 | 30 | 139.4M | 4.6M | 30 | 419K |
| deepusd | 2026-10 | 31 | 164.9M | 5.3M | 31 | 532K |
| deepusd | 2026-11 | 9 | 32.2M | 3.6M | 9 | 82K |
| dogeusdt | 2026-01 | 31 | 207.3M | 6.7M | 31 | 782K |
| ethusdt | 2026-01 | 31 | 2.1G | 70.4M | 31 | 5.0M |
| ethusdt | 2026-02 | 28 | 2.6G | 94.3M | 28 | 9.6M |
| ethusdt | 2026-03 | 31 | 2.0G | 67.0M | 31 | 4.7M |
| plumeusd | 2026-01 | 31 | 120.1M | 3.9M | 31 | 1.2M |
| plumeusd | 2026-02 | 28 | 101.4M | 3.6M | 28 | 782K |
| plumeusd | 2026-03 | 31 | 152.5M | 4.9M | 31 | 1.1M |
| plumeusd | 2026-04 | 30 | 98.1M | 3.3M | 30 | 647K |
| plumeusd | 2026-05 | 31 | 155.5M | 5.0M | 31 | 1.2M |
| plumeusd | 2026-06 | 30 | 101.7M | 3.4M | 28 | 718K |
| plumeusd | 2026-07 | 31 | 81.5M | 2.6M | 31 | 738K |
| plumeusd | 2026-08 | 31 | 130.5M | 4.2M | 31 | 1.4M |
| plumeusd | 2026-09 | 30 | 181.7M | 6.1M | 30 | 2.3M |
| plumeusd | 2026-10 | 31 | 335.7M | 10.8M | 31 | 3.6M |
| plumeusd | 2026-11 | 9 | 61.4M | 6.8M | 9 | 313K |
| prousd | 2026-01 | 31 | 190.0M | 6.1M | 31 | 856K |
| prousd | 2026-02 | 28 | 446.0M | 15.9M | 28 | 1020K |
| prousd | 2026-03 | 31 | 255.5M | 8.2M | 31 | 486K |
| prousd | 2026-04 | 30 | 523.4M | 17.4M | 30 | 597K |
| prousd | 2026-05 | 31 | 404.2M | 13.0M | 31 | 424K |
| prousd | 2026-06 | 30 | 402.0M | 13.4M | 30 | 536K |
| prousd | 2026-07 | 31 | 243.2M | 7.8M | 31 | 461K |
| prousd | 2026-08 | 31 | 160.1M | 5.2M | 31 | 275K |
| prousd | 2026-09 | 30 | 355.5M | 11.9M | 30 | 486K |
| prousd | 2026-10 | 31 | 398.4M | 12.9M | 31 | 1.2M |
| prousd | 2026-11 | 9 | 74.5M | 8.3M | 9 | 464K |
| solusdt | 2026-01 | 31 | 753.4M | 24.3M | 31 | 1.5M |
| solusdt | 2026-02 | 28 | 996.3M | 35.6M | 28 | 2.0M |
| solusdt | 2026-03 | 31 | 777.3M | 25.1M | 31 | 1.2M |
| sxtusd | 2026-01 | 31 | 96.4M | 3.1M | 31 | 631K |
| sxtusd | 2026-02 | 28 | 56.8M | 2.0M | 28 | 316K |
| sxtusd | 2026-03 | 31 | 43.9M | 1.4M | 31 | 266K |
| sxtusd | 2026-04 | 30 | 30.2M | 1.0M | 30 | 173K |
| sxtusd | 2026-05 | 31 | 34.7M | 1.1M | 31 | 212K |
| sxtusd | 2026-06 | 30 | 29.6M | 1009K | 30 | 183K |
| sxtusd | 2026-07 | 31 | 28.8M | 950K | 31 | 328K |
| sxtusd | 2026-08 | 31 | 12.4M | 411K | 31 | 146K |
| sxtusd | 2026-09 | 30 | 124.6M | 4.2M | 30 | 695K |
| sxtusd | 2026-10 | 31 | 123.3M | 4.0M | 31 | 932K |
| sxtusd | 2026-11 | 9 | 61.5M | 6.8M | 9 | 198K |
| xrpusdt | 2026-01 | 31 | 675.2M | 21.8M | 31 | 607K |
| zamausd | 2026-02 | 27 | 263.6M | 9.8M | 27 | 2.4M |
| zamausd | 2026-03 | 31 | 170.7M | 5.5M | 31 | 410K |
| zamausd | 2026-04 | 30 | 237.9M | 7.9M | 30 | 855K |
| zamausd | 2026-05 | 31 | 162.5M | 5.2M | 19 | 186K |
| zamausd | 2026-06 | 19 | 124.7M | 6.6M | 0 | 0B |
| zamausd | 2026-07 | 24 | 232.5M | 9.7M | 24 | 2.1M |
| zamausd | 2026-08 | 31 | 200.2M | 6.5M | 31 | 1.1M |
| zamausd | 2026-09 | 30 | 389.7M | 13.0M | 30 | 2.2M |
| zamausd | 2026-10 | 31 | 373.2M | 12.0M | 31 | 1.2M |
| zamausd | 2026-11 | 9 | 111.9M | 12.4M | 9 | 219K |
| zrxusd | 2026-01 | 31 | 468.3M | 15.1M | 31 | 1.3M |
| zrxusd | 2026-02 | 28 | 469.9M | 16.8M | 28 | 1.3M |
| zrxusd | 2026-03 | 31 | 336.3M | 10.8M | 31 | 768K |
| zrxusd | 2026-04 | 30 | 298.1M | 9.9M | 30 | 771K |
| zrxusd | 2026-05 | 31 | 389.8M | 12.6M | 31 | 703K |
| zrxusd | 2026-06 | 30 | 518.7M | 17.3M | 30 | 655K |
| zrxusd | 2026-07 | 31 | 183.6M | 5.9M | 31 | 248K |
| zrxusd | 2026-08 | 31 | 126.4M | 4.1M | 31 | 478K |
| zrxusd | 2026-09 | 30 | 189.7M | 6.3M | 30 | 513K |
| zrxusd | 2026-10 | 31 | 192.7M | 6.2M | 31 | 454K |
| zrxusd | 2026-11 | 9 | 35.6M | 4.0M | 9 | 93K |

## 3. Built event sets (`events/<set>/events_<venue>_<symbol>_<day>.jsonl.gz`)

| set | symbol | days | span | gaps | size | zero-byte |
|---|---|---:|---|---|---:|---:|
| bfnx | btcusd | 7 | 2026-01-01..2026-01-07 | - | 114.1M | 0 |
| bfnx | ethusd | 7 | 2026-01-01..2026-01-07 | - | 93.4M | 0 |
| bfnx | solusd | 7 | 2026-01-01..2026-01-07 | - | 62.7M | 0 |
| bfnx | xrpusd | 7 | 2026-01-01..2026-01-07 | - | 76.2M | 0 |
| binc | btcusdt | 7 | 2026-01-01..2026-01-07 | - | 182.7M | 0 |
| binc | ethusdt | 7 | 2026-01-01..2026-01-07 | - | 193.0M | 0 |
| binc | solusdt | 7 | 2026-01-01..2026-01-07 | - | 196.3M | 0 |
| binc | xrpusdt | 7 | 2026-01-01..2026-01-07 | - | 17.6M | 0 |
| binc_btc_eth_sol_21 | (no `events_*` day files; 0 other files) | 0 | - | - | - | - |
| binc_btc_eth_sol_21_v2 | btcusdt | 7 | 2026-01-01..2026-01-07 | - | 314.7M | 0 |
| binc_btc_eth_sol_21_v2 | ethusdt | 7 | 2026-01-01..2026-01-07 | - | 329.5M | 0 |
| binc_btc_eth_sol_21_v2 | solusdt | 7 | 2026-01-01..2026-01-07 | - | 325.9M | 0 |
| binc_mars | btcusdt | 342 | 2025-07-01..2026-03-16, 2026-03-18..2026-06-08 | 1: 2026-03-17 | 19.4G | 0 |
| binc_mars | ethusdt | 339 | 2025-07-01..2026-03-20, 2026-03-25..2026-06-08 | 4: 2026-03-21, 2026-03-22, 2026-03-23, 2026-03-24 | 23.2G | 0 |
| binc_mars | solusdt | 343 | 2025-07-01..2026-06-08 | - | 22.2G | 0 |
| binc_solusdt | (no `events_*` day files; 0 other files) | 0 | - | - | - | - |
| cbse | btcusdt | 7 | 2026-01-01..2026-01-07 | - | 337.0M | 0 |
| cbse | ethusdt | 7 | 2026-01-01..2026-01-07 | - | 373.0M | 0 |
| cbse | solusdt | 7 | 2026-01-01..2026-01-07 | - | 201.6M | 0 |
| cbse | xrpusdt | 7 | 2026-01-01..2026-01-07 | - | 219.0M | 0 |
| cbse_btc_7_v2 | btcusdt | 2 | 2026-01-01..2026-01-02 | - | 34.7M | 0 |
| cbse_btc_7d | btcusdt | 7 | 2026-01-01..2026-01-07 | - | 730.1M | 0 |
| cbse_eth_7d | ethusdt | 7 | 2026-01-01..2026-01-07 | - | 822.8M | 0 |
| cbse_sol_7d | solusdt | 7 | 2026-01-01..2026-01-07 | - | 407.2M | 0 |
| gmni | btcusdt | 7 | 2026-01-01..2026-01-07 | - | 94.5M | 0 |
| gmni | ethusdt | 7 | 2026-01-01..2026-01-07 | - | 35.7M | 0 |
| gmni | solusd | 7 | 2026-01-01..2026-01-07 | - | 278.6M | 0 |
| gmni | xrpusd | 7 | 2026-01-01..2026-01-07 | - | 178.7M | 0 |
| gmni_eth_7_v2 | ethusdt | 7 | 2026-01-01..2026-01-07 | - | 65.5M | 0 |
| gmni_eth_7_v2_marks | ethusdt | 7 | 2026-01-01..2026-01-07 | - | 65.4M | 0 |
| huob | btcusdt | 7 | 2026-01-01..2026-01-07 | - | 59.8M | 0 |
| huob | ethusdt | 7 | 2026-01-01..2026-01-07 | - | 85.7M | 0 |
| huob | solusdt | 7 | 2026-01-01..2026-01-07 | - | 41.6M | 0 |
| huob | xrpusdt | 7 | 2026-01-01..2026-01-07 | - | 91.7M | 0 |
| kcon | btcusdt | 7 | 2026-01-01..2026-01-07 | - | 910K | 0 |
| kcon | ethusdt | 7 | 2026-01-01..2026-01-07 | - | 606K | 0 |
| kcon | solusdt | 7 | 2026-01-01..2026-01-07 | - | 384K | 0 |
| kcon | xrpusdt | 7 | 2026-01-01..2026-01-07 | - | 404K | 0 |
| krkn_btcusd_oct | btcusd | 14 | 2026-10-16..2026-10-29 | - | 899.8M | 0 |
| krkn_cfgusd_oct | cfgusd | 29 | 2026-10-01..2026-10-29 | - | 248.7M | 0 |
| krkn_deepusd_oct | deepusd | 29 | 2026-10-01..2026-10-29 | - | 200.5M | 0 |
| krkn_ethusd_oct | ethusd | 23 | 2026-10-01..2026-10-09, 2026-10-16..2026-10-29 | 6: 2026-10-10, 2026-10-11, 2026-10-12, 2026-10-13, 2026-10-14 ... | 2.0G | 0 |
| krkn_fluxusd_oct | fluxusd | 29 | 2026-10-01..2026-10-29 | - | 226.6M | 0 |
| krkn_funusd_oct | funusd | 25 | 2026-10-05..2026-10-29 | - | 164.0M | 0 |
| krkn_hypeusd_oct | hypeusd | 9 | 2026-10-01..2026-10-09 | - | 686.8M | 0 |
| krkn_pepeusd_oct | pepeusd | 9 | 2026-10-01..2026-10-09 | - | 372.5M | 0 |
| krkn_plumeusd_oct | plumeusd | 29 | 2026-10-01..2026-10-29 | - | 420.3M | 0 |
| krkn_prousd_oct | prousd | 26 | 2026-10-04..2026-10-29 | - | 116.0M | 0 |
| krkn_solusd_oct | solusd | 9 | 2026-10-01..2026-10-09 | - | 742.7M | 0 |
| krkn_spaceusd_oct | spaceusd | 26 | 2026-10-04..2026-10-29 | - | 224.8M | 0 |
| krkn_sxtusd_oct | sxtusd | 29 | 2026-10-01..2026-10-29 | - | 125.9M | 0 |
| krkn_xrpusd_oct | xrpusd | 23 | 2026-10-01..2026-10-09, 2026-10-16..2026-10-29 | 6: 2026-10-10, 2026-10-11, 2026-10-12, 2026-10-13, 2026-10-14 ... | 1.7G | 0 |
| krkn_zamausd_oct | zamausd | 26 | 2026-10-04..2026-10-29 | - | 243.1M | 0 |
| krkn_zrxusd_oct | zrxusd | 29 | 2026-10-01..2026-10-29 | - | 148.1M | 0 |

## 4. Raw days that have no built event file yet

A day counts as buildable when both its order-book and its trades file exist. Building is the expensive step (up to ~20 CPU-hours for a dense 24 h Coinbase BTC day).

| venue | symbol | buildable days | already built | to build | to-build span |
|---|---|---:|---:|---:|---|
| bfnx | btcusd | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| bfnx | dogeusd | 31 | 0 | 31 | 2026-01-01..2026-01-31 |
| bfnx | ethusd | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| bfnx | solusd | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| bfnx | xrpusd | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| binc | bnbusdt | 343 | 0 | 343 | 2025-07-01..2026-06-08 |
| binc | btcusdt | 342 | 342 | 0 | - |
| binc | dogeusdt | 343 | 0 | 343 | 2025-07-01..2026-06-08 |
| binc | ethusdt | 339 | 339 | 0 | - |
| binc | solusdt | 343 | 343 | 0 | - |
| binc | xrpusdt | 343 | 7 | 336 | 2025-07-01..2025-12-31, 2026-01-08..2026-06-08 |
| cbse | bnbusd | 31 | 0 | 31 | 2026-01-01..2026-01-31 |
| cbse | btcusdt | 90 | 7 | 83 | 2026-01-08..2026-03-31 |
| cbse | cfgusd | 311 | 0 | 311 | 2026-01-01..2026-06-21, 2026-06-24..2026-11-09 |
| cbse | deepusd | 268 | 0 | 268 | 2026-02-11..2026-06-19, 2026-06-24..2026-11-09 |
| cbse | dogeusdt | 31 | 0 | 31 | 2026-01-01..2026-01-31 |
| cbse | ethusdt | 90 | 7 | 83 | 2026-01-08..2026-03-31 |
| cbse | plumeusd | 311 | 0 | 311 | 2026-01-01..2026-06-21, 2026-06-24..2026-11-09 |
| cbse | prousd | 313 | 0 | 313 | 2026-01-01..2026-11-09 |
| cbse | solusdt | 90 | 7 | 83 | 2026-01-08..2026-03-31 |
| cbse | sxtusd | 313 | 0 | 313 | 2026-01-01..2026-11-09 |
| cbse | xrpusdt | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| cbse | zamausd | 232 | 0 | 232 | 2026-02-02..2026-05-19, 2026-07-08..2026-11-09 |
| cbse | zrxusd | 313 | 0 | 313 | 2026-01-01..2026-11-09 |
| gmni | bnbusd | 31 | 0 | 31 | 2026-01-01..2026-01-31 |
| gmni | btcusdt | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| gmni | dogeusd | 31 | 0 | 31 | 2026-01-01..2026-01-31 |
| gmni | ethusdt | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| gmni | solusd | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| gmni | xrpusd | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| huob | bnbusdt | 31 | 0 | 31 | 2026-01-01..2026-01-31 |
| huob | btcusdt | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| huob | dogeusdt | 31 | 0 | 31 | 2026-01-01..2026-01-31 |
| huob | ethusdt | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| huob | solusdt | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| huob | xrpusdt | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| kcon | bnbusdt | 31 | 0 | 31 | 2026-01-01..2026-01-31 |
| kcon | btcusdt | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| kcon | dogeusdt | 31 | 0 | 31 | 2026-01-01..2026-01-31 |
| kcon | ethusdt | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| kcon | solusdt | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| kcon | xrpusdt | 31 | 7 | 24 | 2026-01-08..2026-01-31 |
| krkn | btcusd | 14 | 14 | 0 | - |
| krkn | cfgusd | 313 | 29 | 284 | 2026-01-01..2026-09-30, 2026-10-30..2026-11-09 |
| krkn | deepusd | 311 | 29 | 282 | 2026-01-01..2026-06-21, 2026-06-24..2026-09-30, 2026-10-30..2026-11-09 |
| krkn | ethusd | 23 | 23 | 0 | - |
| krkn | fluxusd | 313 | 29 | 284 | 2026-01-01..2026-09-30, 2026-10-30..2026-11-09 |
| krkn | funusd | 36 | 25 | 11 | 2026-10-30..2026-11-09 |
| krkn | hypeusd | 9 | 9 | 0 | - |
| krkn | pepeusd | 9 | 9 | 0 | - |
| krkn | plumeusd | 313 | 29 | 284 | 2026-01-01..2026-09-30, 2026-10-30..2026-11-09 |
| krkn | prousd | 37 | 26 | 11 | 2026-10-30..2026-11-09 |
| krkn | solusd | 9 | 9 | 0 | - |
| krkn | spaceusd | 37 | 26 | 11 | 2026-10-30..2026-11-09 |
| krkn | sxtusd | 313 | 29 | 284 | 2026-01-01..2026-09-30, 2026-10-30..2026-11-09 |
| krkn | xrpusd | 23 | 23 | 0 | - |
| krkn | zamausd | 37 | 26 | 11 | 2026-10-30..2026-11-09 |
| krkn | zrxusd | 313 | 29 | 284 | 2026-01-01..2026-09-30, 2026-10-30..2026-11-09 |

## 5. Token sets (MarS-style order tokens)

- `binc_mars`: 1029 files, 309.4G. btcusdt: 342 days 2025-07-01..2026-06-08; ethusdt: 339 days 2025-07-01..2026-06-08; solusdt: 343 days 2025-07-01..2026-06-08. Bundles: binc_btcusdt.bundle.pkl.gz, binc_ethusdt.bundle.pkl.gz, binc_solusdt.bundle.pkl.gz
- `smoke`: 2 files, 13.4M. . Bundles: binc_btcusdt.bundle.pkl.gz

## 6. Integrity (`gzip -t`)

- `full_order_book/cbse/spot`: 2459 files, 0 invalid (1583s)
- `trades/cbse/spot`: 2426 files, 0 invalid (100s)
- `full_order_book/krkn/spot`: 2112 files, 0 invalid (2393s)
- `trades/krkn/spot`: 2953 files, 0 invalid (53s)

Checked 9950 files, 0 invalid.

## 7. Findings that need attention

- binc/spot/btcusdt: 1 internal fob gap day(s): 2026-03-17
- binc/spot/ethusdt: 4 internal fob gap day(s): 2026-03-21, 2026-03-22, 2026-03-23, 2026-03-24
- cbse/spot/cfgusd: 2 fob day(s) without trades, e.g. 2026-06-22
- cbse/spot/deepusd: 4 internal fob gap day(s): 2026-06-20, 2026-06-21, 2026-06-22, 2026-06-23
- cbse/spot/plumeusd: 2 fob day(s) without trades, e.g. 2026-06-22
- cbse/spot/zamausd: 18 internal fob gap day(s): 2026-06-20, 2026-06-21, 2026-06-22, 2026-06-23, 2026-06-24, 2026-06-25, 2026-06-26, 2026-06-27, 2026-06-28, 2026-06-29, 2026-06-30, 2026-07-01
- cbse/spot/zamausd: 31 fob day(s) without trades, e.g. 2026-05-20
- krkn/spot/deepusd: 2 fob day(s) without trades, e.g. 2026-06-22
- krkn/spot/ethusd: 6 internal fob gap day(s): 2026-10-10, 2026-10-11, 2026-10-12, 2026-10-13, 2026-10-14, 2026-10-15
- krkn/spot/xrpusd: 6 internal fob gap day(s): 2026-10-10, 2026-10-11, 2026-10-12, 2026-10-13, 2026-10-14, 2026-10-15

_Audit wall time 4131s._
