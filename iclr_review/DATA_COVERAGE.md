# Data coverage on the HPC store

State of `/SAN/medic/TFOW/data` on 11 Nov 2026, after both downloads of that
day. Everything is crypto spot data from the Kaiko/Cloudburst feed. There are no
equity data, by decision.

This file goes further than a list of days. Every raw file was compared with the
provider's copy, and every row of every built event file and of every raw
order-book file was read to see which hours each day really covers (Section 9).

## Bottom line

1. **The raw data are complete and intact.** 58 venue–pair series on seven
   venues, 15,482 files, each exactly the size of the provider's object. The
   benchmark assets (Coinbase BTC, ETH, SOL) have 90 days each, 1 Jan – 31 Mar
   2026.
2. **Built events are what limits the revision.** The benchmark has events for 7
   of those 90 days: 65.5 M events, against about 1.07 billion in the quarter.
   The wash-study tokens have up to 313 raw days and events for October only.
3. **The benchmark week is clean.** All 21 day files cover the full 24 hours.
   The feed was down 0.2% of the time, and the one outage over a minute is the
   known one on 6 Jan.
4. **The Kraken feed is not clean, and unevenly so.** In October it restarts
   about 90 times a day and is down 4–5% of the time, on all pairs at once. In
   the wash study that is 1.8% of the reference days and 4.7% of the suspect
   days. Each restart also leaves a block of market orders stamped at one
   instant in the built events (Section 4).
5. **The Binance set has holes.** Three empty days, four or five partial days
   per asset, and 13–17 days per asset with more than an hour of silence.
6. **Activity is far from constant.** Weekend days run at a little over half
   of weekdays, the last week of January at 1.2–1.4 times the built week, and
   5–6 Feb at about three to four times.

What follows from it, in the order of `REVISION_PLAN.md`:

- Build 8–31 Jan for BTC, ETH and SOL first: 72 day-builds, about 237 M events.
- Use 15–21 Feb and 15–21 Mar as the out-of-time weeks. The first week of each
  month, which the first version of the plan named, has the worst outages of
  that month (Section 4).
- Before reading the wash results, mask the Kraken restarts and check the listed
  episodes against them (Section 4). Fetch the Kraken controls for 30 Oct – 9 Nov
  (4.2 G, Section 7).
- Rebuild or drop the three empty Binance days, and exclude the partial ones.

Terms used below:

- **Raw**: the provider's files, one order-book file (`full_order_book`) and one
  trades file per pair and UTC day.
- **Built events**: the typed event files that the models read, made from a raw
  day by `scripts/build_events_day.sh`. A day can be built only if it has both
  raw files.
- **Events** are counted as the sum of `event_count`. One row of a built file
  can carry several events with the same timestamp.
- **Restart**: a full-snapshot row (type `s`) in the raw order book. In the
  sets checked, nearly every such row follows a pause of a second or more, which
  is how a restart of the provider's collection shows up. The **pause** of a
  restart is the time since the raw row before it.
- Sizes are in GiB, written G.

## 1. At a glance

| Used for | Venue | Pairs | Raw | Built events |
|---|---|---|---|---|
| Benchmark | Coinbase | BTC, ETH, SOL (USDT) | 1 Jan – 31 Mar 2026, 90 days each | 1–7 Jan, 7 days each, 65.5 M events |
| Benchmark, more assets | Coinbase | XRP, DOGE (USDT), BNB (USD) | 1–31 Jan 2026, 31 days each | none in the current format |
| Long horizon and MarS-style baseline | Binance | BTC, ETH, SOL (USDT) | 1 Jul 2025 – 8 Jun 2026: 342, 339, 343 days | 336, 333, 339 full days, 5.15 billion events, plus order tokens |
| Not used | Binance | XRP, DOGE, BNB (USDT) | 1 Jul 2025 – 8 Jun 2026, 343 days each | none |
| Wash study, suspects | Kraken | CFG, FLUX, PLUME, SXT, ZRX, DEEP | 1 Jan – 9 Nov 2026, 313 days each | 1–29 Oct |
| Wash study, suspects | Kraken | FUN, ZAMA, PRO, SPACE | 4 or 5 Oct – 9 Nov 2026, 36–37 days | from the first day to 29 Oct |
| Wash study, controls | Kraken | BTC, ETH, XRP | BTC 16–29 Oct; ETH, XRP 1–9 and 16–29 Oct 2026 | all of it |
| Wash study, clean-venue reference | Coinbase | CFG, PLUME, PRO, SXT, ZRX, DEEP, ZAMA | 1 Jan – 9 Nov 2026 for five; DEEP from 11 Feb, ZAMA from 2 Feb | none |
| Other venues, January | Bitfinex, Gemini, Huobi, KuCoin | BTC, ETH, SOL, XRP, DOGE, BNB (no BNB on Bitfinex) | 1–31 Jan 2026, 31 days each | 1–7 Jan for four symbols, earlier format |
| Not used | Kraken | SOL, HYPE, PEPE | 1–9 Oct 2026 | all of it |

What the draft uses today: the three Coinbase sets for 1–7 Jan (benchmark),
Gemini ETH for 1–7 Jan (Gemini tables and the TBPTT 2×2 in `docs/RESULTS.md`),
and the thirteen Kraken pairs for 16–29 Oct (wash study: train 16–22, reference
23–25, suspect days 26–29; 123.9 M events in 182 day files).

## 2. Coverage by month

Each cell is the number of days with an order-book file. A second number in
brackets is how many of those days also have a trades file, shown only when it
is lower. A dot means no order book.

### Coinbase, 2026

| Pair | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Days | Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `btcusdt` | 31 | 28 | 31 | · | · | · | · | · | · | · | · | 90 | 8.3 G |
| `ethusdt` | 31 | 28 | 31 | · | · | · | · | · | · | · | · | 90 | 6.7 G |
| `solusdt` | 31 | 28 | 31 | · | · | · | · | · | · | · | · | 90 | 2.5 G |
| `xrpusdt` | 31 | · | · | · | · | · | · | · | · | · | · | 31 | 0.7 G |
| `dogeusdt` | 31 | · | · | · | · | · | · | · | · | · | · | 31 | 0.2 G |
| `bnbusd` | 31 | · | · | · | · | · | · | · | · | · | · | 31 | 0.4 G |
| `cfgusd` | 31 | 28 | 31 | 30 | 31 | 30 (28) | 31 | 31 | 30 | 31 | 9 | 313 (311) | 1.2 G |
| `plumeusd` | 31 | 28 | 31 | 30 | 31 | 30 (28) | 31 | 31 | 30 | 31 | 9 | 313 (311) | 1.5 G |
| `prousd` | 31 | 28 | 31 | 30 | 31 | 30 | 31 | 31 | 30 | 31 | 9 | 313 | 3.4 G |
| `sxtusd` | 31 | 28 | 31 | 30 | 31 | 30 | 31 | 31 | 30 | 31 | 9 | 313 | 0.6 G |
| `zrxusd` | 31 | 28 | 31 | 30 | 31 | 30 | 31 | 31 | 30 | 31 | 9 | 313 | 3.1 G |
| `deepusd` | · | 18 | 31 | 30 | 31 | 26 | 31 | 31 | 30 | 31 | 9 | 268 | 1.2 G |
| `zamausd` | · | 27 | 31 | 30 | 31 (19) | 19 (0) | 24 | 31 | 30 | 31 | 9 | 263 (232) | 2.2 G |

November runs to the 9th, the latest day at the provider when the data were
fetched.

### Kraken, 2026

| Pair | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Days | Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cfgusd` | 31 | 28 | 31 | 30 | 31 | 30 | 31 | 31 | 30 | 31 | 9 | 313 | 1.1 G |
| `fluxusd` | 31 | 28 | 31 | 30 | 31 | 30 | 31 | 31 | 30 | 31 | 9 | 313 | 0.9 G |
| `plumeusd` | 31 | 28 | 31 | 30 | 31 | 30 | 31 | 31 | 30 | 31 | 9 | 313 | 1.7 G |
| `sxtusd` | 31 | 28 | 31 | 30 | 31 | 30 | 31 | 31 | 30 | 31 | 9 | 313 | 0.7 G |
| `zrxusd` | 31 | 28 | 31 | 30 | 31 | 30 | 31 | 31 | 30 | 31 | 9 | 313 | 1.2 G |
| `deepusd` | 31 | 28 | 31 | 30 | 31 | 30 (28) | 31 | 31 | 30 | 31 | 9 | 313 (311) | 1.3 G |
| `funusd` | · | · | · | · | · | · | · | · | · | 27 | 9 | 36 | 0.2 G |
| `prousd` | · | · | · | · | · | · | · | · | · | 28 | 9 | 37 | 0.2 G |
| `spaceusd` | · | · | · | · | · | · | · | · | · | 28 | 9 | 37 | 0.2 G |
| `zamausd` | · | · | · | · | · | · | · | · | · | 28 | 9 | 37 | 0.4 G |
| `btcusd` (control) | · | · | · | · | · | · | · | · | · | 14 | · | 14 | 1.5 G |
| `ethusd` (control) | · | · | · | · | · | · | · | · | · | 23 | · | 23 | 2.7 G |
| `xrpusd` (control) | · | · | · | · | · | · | · | · | · | 23 | · | 23 | 2.7 G |
| `solusd` | · | · | · | · | · | · | · | · | · | 9 | · | 9 | 0.5 G |
| `hypeusd` | · | · | · | · | · | · | · | · | · | 9 | · | 9 | 0.4 G |
| `pepeusd` | · | · | · | · | · | · | · | · | · | 9 | · | 9 | 0.2 G |

FUN, PRO, SPACE and ZAMA also have trades files with no order book for 195 to
228 earlier days of 2026 (FUN from 15 Jan, PRO from 1 Jan, SPACE from 23 Jan,
ZAMA from 2 Feb). Those days cannot be built.

### Binance, July 2025 – June 2026

| Pair | Jul | Aug | Sep | Oct | Nov | Dec | Jan | Feb | Mar | Apr | May | Jun | Days | Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `btcusdt` | 31 | 31 | 30 | 31 | 30 | 31 | 31 | 28 | 30 | 30 | 31 | 8 | 342 | 39.4 G |
| `ethusdt` | 31 | 31 | 30 | 31 | 30 | 31 | 31 | 28 | 27 | 30 | 31 | 8 | 339 | 39.4 G |
| `solusdt` | 31 | 31 | 30 | 31 | 30 | 31 | 31 | 28 | 31 | 30 | 31 | 8 | 343 | 12.0 G |
| `xrpusdt` | 31 | 31 | 30 | 31 | 30 | 31 | 31 | 28 | 31 | 30 | 31 | 8 | 343 | 11.3 G |
| `dogeusdt` | 31 | 31 | 30 | 31 | 30 | 31 | 31 | 28 | 31 | 30 | 31 | 8 | 343 | 10.8 G |
| `bnbusdt` | 31 | 31 | 30 | 31 | 30 | 31 | 31 | 28 | 31 | 30 | 31 | 8 | 343 | 11.0 G |

Every Binance order-book day has its trades file. The series ends on 8 Jun 2026.

### Bitfinex, Gemini, Huobi, KuCoin

January 2026 only, 31 days per pair with both files and no missing day:
Bitfinex `btcusd`, `ethusd`, `solusd`, `xrpusd`, `dogeusd`; Gemini `btcusdt`,
`ethusdt`, `solusd`, `xrpusd`, `dogeusd`, `bnbusd`; Huobi and KuCoin the six
USDT pairs. 18.3 G of order books in total.

## 3. Built event sets

Sets in the current format. Every row carries `timestamp`, `events`,
`event_count` and `lob_state` with the ten-level ladders and the recorded mid. A
full day is a day file whose rows span at least 23.5 hours.

| Set | Pairs | Day files | Full days | Events | Span |
|---|---|---:|---:|---:|---|
| `cbse_btc_7d` | Coinbase BTC | 7 | 7 | 24.6 M | 1–7 Jan 2026 |
| `cbse_eth_7d` | Coinbase ETH | 7 | 7 | 26.3 M | 1–7 Jan 2026 |
| `cbse_sol_7d` | Coinbase SOL | 7 | 7 | 14.7 M | 1–7 Jan 2026 |
| `gmni_eth_7_v2_marks` | Gemini ETH | 7 | 7 | 2.3 M | 1–7 Jan 2026 |
| `binc_mars` | Binance BTC | 342 | 336 | 1,578 M | 1 Jul 2025 – 8 Jun 2026 |
| `binc_mars` | Binance ETH | 339 | 333 | 2,045 M | same |
| `binc_mars` | Binance SOL | 343 | 339 | 1,525 M | same |
| `krkn_<pair>_oct` | CFG, DEEP, FLUX, PLUME, SXT, ZRX | 29 each | all | 41.3 M | 1–29 Oct 2026 |
| `krkn_<pair>_oct` | PRO, SPACE, ZAMA | 26 each | all | 19.0 M | 4–29 Oct 2026 |
| `krkn_<pair>_oct` | FUN | 25 | all | 4.6 M | 5–29 Oct 2026 |
| `krkn_<pair>_oct` | BTC (control) | 14 | all | 26.5 M | 16–29 Oct 2026 |
| `krkn_<pair>_oct` | ETH, XRP (controls) | 23 each | all | 103.8 M | 1–9 and 16–29 Oct 2026 |
| `krkn_<pair>_oct` | SOL, HYPE, PEPE | 9 each | all | 49.9 M | 1–9 Oct 2026 |

Notes on these sets:

- The benchmark week holds 40.6, 43.5 and 24.2 events a second on average for
  BTC, ETH and SOL.
- `binc_mars` is a batched feed: 7–9 events per row on average, at 100 ms
  stamps. Its day files that are not full days are listed in Section 4.
  `data/tokens/binc_mars` holds the MarS-style order tokens for the same days.
- The draft gives the Kraken daily counts as 56k–393k for the suspects and
  1.2M–3.5M for the controls. Those are rows per day over 23–29 Oct. Over the
  whole window, 16–29 Oct, the ranges are 47k (PRO, 16 Oct) to 489k (PLUME, 16
  Oct) and 0.80M (BTC, 17 Oct) to 3.54M (ETH, 26 Oct).

Earlier-pipeline sets, kept for reference. Their rows have no `lob_state`.

- `bfnx`, `binc`, `cbse`, `gmni`, `huob`, `kcon`: BTC, ETH, SOL and XRP for 1–7
  Jan 2026. Five day files are empty (Bitfinex SOL on 2 Jan, Binance XRP on 4–7
  Jan), and the three other Binance XRP days stop after 5 to 15 hours.
- The `kcon` files hold trades only, a few tens of thousands of events a week.
  KuCoin's order-book feed consists of snapshots alone (every raw row is type
  `s`), and the constructor emits no book events from a snapshot. KuCoin cannot
  be used as a venue with the current constructor.
- `cbse_btc_7_v2` (1–2 Jan): both files are truncated gzip streams and cannot be
  read to the end. `gmni_eth_7_v2` (1–7 Jan) is an intermediate version.
- `binc_btc_eth_sol_21_v2`: links into `binc_mars` for 1–7 Jan.
- `binc_btc_eth_sol_21` and `binc_solusdt`: 28 links to uncompressed files that
  no longer exist. Only their tensor caches remain.

## 4. Hours covered inside each day

A day file can exist and still miss part of the day. Two things cause it: the
provider's collection of a venue stops for a while, or a build is cut short.
Every built event row and every raw order-book row was read to find both.

No build of a current-format set was cut short: each of the 1,413 non-empty day
files starts and ends within a minute of its raw file. The three empty Binance
days are the only build failures (Section 6). All the damage below comes from
the feed.

### What a restart does to the built events

The constructor replaces the book at a snapshot row and emits no book events for
it. It does emit every trade that printed since the previous book row, as market
orders stamped at the snapshot. After a long pause that is one row with hundreds
of market orders at a single instant and no book events between them.

Example: Kraken BTC on 28 Oct 2026. The raw book stops at 10:03:36 and resumes
with a snapshot at 10:26:01. The built file has one row at 10:26:01.003 with
`event_count` 1,129, all market orders. The largest block in the Kraken sets
holds 2,271.

The trades are real but their timing is not. A model or a detector sees a burst
at one instant that no trader produced, so these rows have to be dropped or
masked, together with the pause before them.
`data_coverage/FEED_RESTART_LIST.tsv` lists every restart of the benchmark,
Gemini and Kraken sets with its time, pause and block size.

### Coinbase benchmark assets

The built week, 1–7 Jan 2026:

- All 21 day files run from 00:00:00 to 23:59:59.
- 9.4 restarts a day; 2.6 a day follow a pause of ten seconds or more. Total
  time down: 0.22%.
- One outage over a minute: 6 Jan, 21:40:28 to 22:02:01, 867 s in four pauses,
  the same on all three assets. This is the gap already noted in the draft. SOL
  has one more pause of 70 s on 7 Jan at 19:54.
- 0.3–0.5% of the market orders sit in restart blocks; the largest block holds
  50 to 68.

The whole quarter, from the raw files:

- 88 of the 90 days are full. On **1 Feb** the files stop at 16:15, and on
  **2 Feb** they start between 04:46 and 07:16. The same hole is in the Kraken
  and Binance files, so it is the provider's.
- The three assets go silent together for a minute or more 188 times, on 43 of
  the 90 days, 11.8 hours in all.
- Counting those silences and the two partial days, the quarter loses 29.0 hours
  of 2,160 (1.3%), most of it on 1–2 Feb. January loses 152 minutes.

Time lost and activity in the blocks the plan uses. The rates for unbuilt days
are estimates from raw size (Section 5).

| Block | Time lost | Events per second, BTC / ETH / SOL |
|---|---:|---|
| Built week, 1–7 Jan | 16 min | 40.6 / 43.5 / 24.2 (measured) |
| Train, 1–17 Jan | 69 min (0.28%) | 38 / 41 / 25 |
| Validation, 18–24 Jan | 45 min (0.45%) | 38 / 45 / 21 |
| Test, 25–31 Jan | 38 min (0.38%) | 56 / 59 / 29 |
| Out-of-time, 15–21 Feb | 24 min (0.24%) | 54 / 47 / 25 |
| Out-of-time, 15–21 Mar | 15 min (0.15%) | 51 / 41 / 24 |
| 1–7 Feb (first version of the plan) | 1,104 min (11%) | 101 / 89 / 55 |
| 1–7 Mar (first version of the plan) | 189 min (1.9%) | 80 / 60 / 40 |

15–21 Feb and 15–21 Mar are the cleanest Sunday-to-Saturday weeks of their
months, which matches 25–31 Jan. The outage intervals of the quarter are in
`data_coverage/COINBASE_FEED_GAPS_2026-Q1.tsv`.

### Kraken, October 2026

All 364 day files span the day. The feed itself is much worse than Coinbase's.

- About 90 restarts a day. On BTC, 49 a day follow a pause of ten seconds or
  more and 17 a day a pause of a minute or more.
- The pauses fall at the same times on every pair. BTC, ETH and XRP, at 20–30
  events a second each, go silent within the same second, 328 times for a minute
  or more over the 23 days checked.
- Restart blocks hold 4.9% of the market orders of BTC, 4.5% of ETH, 4.4% of
  XRP, and between 1.8% and 5.6% of each suspect.

The load is uneven across the wash-study design:

| Days | Time down | Restarts a day after a pause of 1 min or more | Market orders in restart blocks, controls | Same, ten suspects |
|---|---:|---:|---:|---:|
| Train, 16–22 Oct | 6.7% | 26 | 6.6% | 5.8% |
| Reference, 23–25 Oct | 1.8% | 2.6 | 2.1% | 1.3% |
| Suspect, 26–29 Oct | 4.7% | 13 | 3.9% | 2.5% |

The study reads a change between the reference and the suspect days. The suspect
days have 2.6 times the downtime and about twice the share of market orders in
blocks. On the suspect days 703 of the 27,674 market orders of the ten suspects
are in blocks, against 226 of 17,142 on the reference days. I have not rerun the
detector, so I cannot say how much of the reported change this explains. It has
to be ruled out: mask the restarts on every pair, check each listed episode
against them, and report the masked share.

`data_coverage/KRAKEN_FEED_GAPS_2026-10.tsv` lists the 328 venue-wide silences.
The days after the screen (30 Oct – 9 Nov) cannot be checked in the same way
until the controls for those days are fetched.

### Binance, `binc_mars`

Day files that are not full days. The partial days are holes at the provider:
the raw files stop or start at the same times. The empty days are failed builds
(Section 6).

| Asset | Empty | Partial days (hours covered) |
|---|---|---|
| BTC | 5 Feb, 6 Feb 2026 | 1 Feb (00:00–16:15), 16 Mar (00:00–15:14), 18 Mar (14:37–24:00), 25 Mar (00:00–21:46) |
| ETH | 5 Feb 2026 | 1 Feb (00:00–16:15), 18 Mar (00:00–14:37), 19 Mar (16:51–24:00), 20 Mar (00:00–13:15), 25 Mar (16:42–22:35) |
| SOL | none | 1 Feb (00:00–16:15), 18 Mar (00:00–14:37), 19 Mar (16:06–24:00), 25 Mar (00:00–20:47) |

Silences inside otherwise full days:

- A silence of a minute or more on 125 to 138 days per asset, 55 to 70 hours in
  all (0.7–0.9% of the time).
- More than an hour of silence in total on 17, 14 and 13 days for BTC, ETH and
  SOL. The worst are 2 Feb 2026 (7.5 hours, BTC), 17 Dec 2025 (6.7–6.9 hours),
  26 Mar 2026 (4.4 hours), 3 Oct and 28 Oct 2025 (3.6–3.7 hours each).
- All three assets lose more than ten minutes on 48 days, among them 1–9 and
  11–15 Jan 2026.

### Other raw files

- **1–2 Feb 2026** are partial on every venue that has them: the files stop at
  16:15 on 1 Feb and start between 03:31 and 09:03 on 2 Feb. This covers
  Coinbase BTC, ETH and SOL, the five Coinbase reference pairs listed by then,
  and the six long Kraken pairs.
- **6–7 Nov 2026**, Coinbase reference pairs: the files stop at 23:36 on 6 Nov
  and start at 04:26 on 7 Nov. These are two of the eleven days after the
  screen.
- **20 Jun and 15 Sep 2026**, the six long Kraken pairs: the files stop at 23:45
  and 23:25.
- Coinbase DEEP on 11 Feb and ZAMA on 2 Feb start mid-day. Those are the first
  days of the two series at the provider.
- Restarts per day, median: Coinbase 24 over the quarter, Kraken 46 over the
  long history and about 90 in October, Bitfinex 44, Huobi 42, Binance 8,
  Gemini 8.

## 5. Raw days that are not built yet

Building is the expensive step. `scripts/build_events_day.sh` notes about 20
hours for a dense January day and allows 36.

| Group | Day-builds | Days |
|---|---:|---|
| Coinbase BTC, ETH, SOL | 83 each | 8–31 Jan (24), February (28), March (31) |
| Coinbase XRP, DOGE, BNB | 31 each | January; XRP 1–7 Jan exists only in the earlier format |
| Kraken CFG, FLUX, PLUME, SXT, ZRX | 284 each | 1 Jan – 30 Sep (273) and 30 Oct – 9 Nov (11) |
| Kraken DEEP | 282 | the same, less 22–23 Jun (no trades file) |
| Kraken FUN, ZAMA, PRO, SPACE | 11 each | 30 Oct – 9 Nov |
| Coinbase PRO, SXT, ZRX | 313 each | all of 2026 to 9 Nov |
| Coinbase CFG, PLUME | 311 each | the same, less 22–23 Jun |
| Coinbase DEEP | 268 | 11 Feb – 19 Jun and 24 Jun – 9 Nov |
| Coinbase ZAMA | 232 | 2 Feb – 19 May and 8 Jul – 9 Nov |
| Binance BTC, ETH | 2 and 1 | rebuild 5–6 Feb 2026 (BTC) and 5 Feb 2026 (ETH) |

Binance XRP, DOGE and BNB and the January data of the four other venues are
also unbuilt; the plan does not use them.

What the plan needs first (`REVISION_PLAN.md`, items C and 4.2):

- January for the day-level split: 8–31 Jan for BTC, ETH and SOL, 72
  day-builds, about 237 M events.
- The two out-of-time weeks, 15–21 Feb and 15–21 Mar: 42 more, about 146 M
  events.
- Wash study, days after the screen: 30 Oct – 9 Nov for the ten Kraken pairs,
  110 day-builds, plus 280 on Coinbase if the seven reference pairs are built
  for 1 Oct – 9 Nov (77 for the eleven days alone).

### How busy the unbuilt days are

Raw order-book size predicts the event count well. On the 21 built days the
events per megabyte of raw file stay within 10% of the asset's mean (correlation
0.99). The estimates here and in Section 4 use that ratio; they are not counts.

- **Quarter.** About 456 M events for BTC, 390 M for ETH and 225 M for SOL, 1.07
  billion in all. January alone is about 303 M. The built week is 65.5 M.
- **Weekly cycle.** Weekdays are 1.6–1.9 times weekend days in January. A
  validation block of three days cannot represent a test week.
- **Late January.** The test week, 25–31 Jan, runs at 1.3–1.5 times the
  validation week, 18–24 Jan. A κ frozen on validation meets that shift.
- **Early February.** 1–7 Feb runs at 2.1–2.5 times the built week. 5 and 6 Feb
  are the largest days of the quarter for all three assets, at 2.8–3.9 times the
  mean built day, about 150, 125 and 93 events a second.
- **Build time.** The largest day in 8–31 Jan (30 or 31 Jan) is 1.3–1.4 times
  the largest day built so far, and the two out-of-time weeks stay at or below
  that. 5 and 6 Feb are 2.1–2.9 times the largest built day and would probably
  not finish in 36 hours. They are also the days whose Binance builds came out
  empty.

## 6. Gaps and problems at the level of days

### Absent at the provider

The fetch asked for these files and the provider has none.

| Venue | Pair | Missing | Dates |
|---|---|---|---|
| Binance | BTC | order book | 17 Mar 2026 |
| Binance | ETH | order book | 21–24 Mar 2026 |
| Coinbase | CFG, PLUME | trades | 22–23 Jun 2026 |
| Coinbase | DEEP | order book; trades | 20–23 Jun 2026; 22–23 Jun 2026 |
| Coinbase | ZAMA | order book; trades | 20 Jun – 7 Jul 2026 (18 days); 20 May – 7 Jul 2026 (49 days) |
| Kraken | DEEP | trades | 22–23 Jun 2026 |
| Kraken | FUN, PRO | trades | 20 May – 7 Jul 2026, except 24 Jun |
| Kraken | SPACE, ZAMA | trades | 20 May – 7 Jul 2026 |
| Kraken | FUN, ZAMA, PRO, SPACE | order book | everything before 4 Oct 2026 (FUN: 5 Oct) |

For the two Binance gaps the provider has the trades file and no order book;
neither was fetched. FUN, FLUX and SPACE are not listed on Coinbase, so they
have no clean-venue reference at all.

### Not fetched, by choice

- Kraken controls outside the study window: nothing after 29 Oct, nothing for
  ETH and XRP on 10–15 Oct, nothing for BTC before 16 Oct. The suspects now run
  to 9 Nov, so the eleven days after the screen have no controls yet.
- Coinbase BTC, ETH and SOL outside 1 Jan – 31 Mar 2026; XRP, DOGE and BNB
  outside January.
- The suspect tokens before 1 Jan 2026.
- Binance after 8 Jun 2026, and the four other venues outside January 2026.

Section 7 says what the provider holds for each of these.

### Built files that are empty

- `binc_mars`, BTC on 5 and 6 Feb 2026 and ETH on 5 Feb 2026. The files
  decompress to zero bytes and the matching token files are 209-byte stubs. The
  raw files are present, and they are the three largest order-book days in the
  whole Binance set (461, 404 and 430 MB against a median of about 110 MB), so
  the build most likely failed on size; I have not read the build logs. The
  long-horizon set is therefore missing its most active days.
- Earlier-pipeline sets: Bitfinex SOL on 2 Jan 2026 and Binance XRP on 4–7 Jan
  2026.

`DATA_AUDIT.md` counts these as built days because it counts files. The audit
script now lists empty event files separately.

## 7. At the provider and not on the store

Listed on 11 Nov 2026 for all 58 series. The latest day at the provider was
9 Nov 2026 on every venue. Order books begin on 18 Aug 2024 for every pair that
was listed by then. `data_coverage/PROVIDER_VS_STORE.tsv` has the full table.

| Venue | Pairs | Order books at the provider | On the store | Not fetched |
|---|---|---|---|---|
| Coinbase | BTC, ETH, SOL (USDT) | 18 Aug 2024 – 9 Nov 2026, 803 days | 90 days | 713 days each; 70.3, 65.1, 25.1 G |
| Coinbase | XRP, DOGE (USDT) | 18 Aug 2024 – 9 Nov 2026 | 31 days | 771 and 772 days; 24.4 and 9.9 G |
| Coinbase | BNB (USD) | from 22 Oct 2025, 384 days | 31 days | 353 days; 9.2 G |
| Coinbase | PRO, ZRX | from 18 Aug 2024 | 313 days | 490 and 491 days; 6.6 and 31.7 G |
| Coinbase | SXT, CFG, PLUME | from 8 May, 25 Sep and 10 Dec 2025 | 313 days | 238, 98 and 22 days; 1.6 G |
| Coinbase | DEEP, ZAMA | from 11 Feb and 2 Feb 2026 | all | none |
| Kraken | BTC, ETH, XRP | 18 Aug 2024 – 9 Nov 2026, 804 days | 14, 23, 23 days | 790, 781, 781 days; 68.1, 71.7, 61.4 G |
| Kraken | CFG, ZRX | from 18 Aug 2024 | 313 days | 485 and 490 days; 3.1 and 2.9 G |
| Kraken | FLUX, PLUME, SXT, DEEP | from 8 Apr, 28 Apr, 14 May and 10 Jun 2025 | 313 days | 268, 248, 232, 205 days; 5.1 G |
| Kraken | FUN, ZAMA, PRO, SPACE | from 4–5 Oct 2026 | all | none |
| Kraken | SOL, PEPE, HYPE | SOL, PEPE from 18 Aug 2024; HYPE from 26 Jul 2026 | 9 days | 794, 793, 98 days |
| Binance | all six | 18 Aug 2024 – 9 Nov 2026, 799–803 days | 339–343 days | 460 days each: 306 before 1 Jul 2025, 154 after 8 Jun 2026; 155 G |
| Bitfinex, Gemini, Huobi | all | from 18 Aug 2024 (Gemini BNB from 23 Dec 2025) | 31 days | about 772 days each |
| KuCoin | all six | from 13 Nov 2025, 362 days | 31 days | 331 days each |

For the pairs with history that far back, the provider has no order book on
10–18 Feb 2025 and 7 Mar 2025, and none on 20 Feb 2025 for most of them.

Spans that the plan may want, with order books and trades together:

| Span | Days | Size |
|---|---:|---:|
| Kraken BTC, ETH, XRP, 30 Oct – 9 Nov 2026 (controls for the days after the screen) | 11 each | 4.2 G |
| Kraken ETH, XRP, 10–15 Oct 2026 | 6 each | 1.4 G |
| Kraken BTC, 1–15 Oct 2026 | 15 | 1.4 G |
| Coinbase BTC, ETH, SOL, 1 Apr – 30 Jun 2026 | 91 each | 12.6 G |
| Coinbase BTC, ETH, SOL, 1 Jul – 9 Nov 2026 | 132 each | 14.8 G |
| Coinbase XRP, DOGE, BNB, 1 Feb – 31 Mar 2026 | 59 each | 2.9 G |
| Binance BTC, ETH, SOL, 9 Jun – 9 Nov 2026 | 154 each | 30.7 G |

To fetch a span (lists are joined with `+` because `qsub -v` splits on commas):

```bash
cd /SAN/medic/TFOW/reviewer_data
# Kraken controls for the days after the screen
qsub -o logs/ -l h='!hoots*' -v EXCHANGE=krkn,PAIRS=btcusd+ethusd+xrpusd,SPEC=2026-10:30-31+2026-11:1-9 code/fetch_cbse_extend.sh
# Coinbase majors, any months
qsub -o logs/ -l h='!hoots*' -v SPEC=2026-04:1-30+2026-05:1-31,PAIRS=btcusdt+ethusdt+solusdt code/fetch_cbse_extend.sh
```

## 8. Where it is and how big

Layout under `/SAN/medic/TFOW/data`:

- raw: `{full_order_book,trades}/<venue>/spot/<pair>/<YYYY-MM>/<kind>_<venue>_spot_<pair>_<YYYY-MM-DD>.csv.gz`
  (Binance trades sit directly under the pair directory, with no month level);
- events: `events/<set>/events_<venue>_<pair>_<YYYY-MM-DD>.jsonl.gz`;
- tokens: `tokens/binc_mars/`.

Venue codes: `bfnx` Bitfinex, `binc` Binance, `cbse` Coinbase, `gmni` Gemini,
`huob` Huobi, `kcon` KuCoin, `krkn` Kraken.

| Venue | Pairs | Order-book files | Size | Trades files | Size |
|---|---:|---:|---:|---:|---:|
| Binance | 6 | 2,053 | 124.0 G | 2,053 | 23.7 G |
| Coinbase | 13 | 2,459 | 32.0 G | 2,426 | 0.1 G |
| Kraken | 16 | 2,112 | 16.0 G | 2,953 | 0.1 G |
| Huobi | 6 | 186 | 6.0 G | 186 | 0.1 G |
| KuCoin | 6 | 186 | 5.0 G | 186 | 0.3 G |
| Gemini | 6 | 186 | 4.4 G | 186 | under 0.1 G |
| Bitfinex | 5 | 155 | 2.9 G | 155 | under 0.1 G |
| **Total** | **58** | **7,337** | **190.2 G** | **8,145** | **24.2 G** |

| Other trees | Files | Size |
|---|---:|---:|
| Event day files, all sets | 1,593 | 78.2 G |
| Tensor caches inside the event sets (`.tensor_cache*`) | 63 | 216.6 G |
| Tokens (`tokens_cache.dat` is 287.7 G of it) | 1,031 | 309.4 G |

The store shows 905 G used of 5.0 T. The tensor caches are derived from the
event files and can be rebuilt. For scale, the evaluation cache of a 7-day set
is 11.8 G for BTC, 12.6 G for ETH and 6.6 G for SOL.

## 9. How this was produced

| Check | What it covers | Result |
|---|---|---|
| File listing | all raw, event and token files | the tables of Sections 1–3 and 8 |
| Comparison with the provider | every day the provider holds for the 58 series | all 15,482 raw files have the provider's size; none is missing from a fetched span |
| `gzip -t` (job 7734577) | the 9,950 Coinbase and Kraken raw files | none invalid |
| Read of every built event row (job 7735185) | 1,593 day files, 1.13 billion rows, 5.69 billion events | two unreadable files, both in `cbse_btc_7_v2` |
| Read of every raw order-book row (job 7735192) | 7,337 files, 8.08 billion rows | none unreadable; partial days and silences as in Section 4 |
| Restarts and blocks (job 7735201) | the 392 day files of the benchmark, Gemini and Kraken sets | Section 4 |

What is still unchecked: the hours covered by the trades files; restart blocks
in `binc_mars`; and whether the wash results survive the masking.

Supporting tables, in `iclr_review/data_coverage/`:

| File | Rows | Content |
|---|---:|---|
| `EVENT_TIME_COVERAGE.tsv` | 1,593 | per built day file: rows, events, first and last row, longest silence |
| `RAW_TIME_COVERAGE.tsv` | 7,337 | the same per raw order-book file; `events` holds the number of snapshot rows |
| `FEED_RESTARTS.tsv` | 392 | per built day file: restarts, time down, market orders in blocks |
| `FEED_RESTART_LIST.tsv` | 31,097 | every restart: pair, day, time, pause, block size |
| `KRAKEN_FEED_GAPS_2026-10.tsv` | 328 | venue-wide Kraken silences of a minute or more, 1–9 and 16–29 Oct |
| `COINBASE_FEED_GAPS_2026-Q1.tsv` | 188 | the same for Coinbase BTC, ETH and SOL, 1 Jan – 31 Mar |
| `PROVIDER_VS_STORE.tsv` | 58 | per series: what the provider holds, what is on the store, what was not fetched |

Scripts, in `scripts/reviewer_data/` with copies in
`/SAN/medic/TFOW/reviewer_data/code/`: `audit_tfow_data.{py,sh}` (day-level
audit, `DATA_AUDIT.md`), `event_time_coverage.{py,sh}` (hours covered, events or
raw), `feed_restart_rows.{py,sh}` (restarts and blocks).

To refresh after the next fetch or build:

```bash
cd /SAN/medic/TFOW/reviewer_data
qsub -o logs/ -l h='!hoots*' code/audit_tfow_data.sh              # about 70 min with the gzip pass
qsub -o logs/ -l h='!hoots*' code/event_time_coverage.sh          # built events, 24 tasks, about 5 min
qsub -o logs/ -l h='!hoots*' -N raw_timecov -t 1-48 -v RAW=1,NTASKS=48 code/event_time_coverage.sh
qsub -o logs/ -l h='!hoots*' code/feed_restart_rows.sh            # benchmark, Gemini and Kraken sets
```
