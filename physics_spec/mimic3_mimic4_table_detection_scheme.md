# mimic3 and mimic4 in order book market making terms: the six rows of the comparison table, derived

###### tags: `mimic3` `mimic4` `point process` `order book` `market making`

Status on 2026-12-10. This note is the detection-scheme note of 2026-12-09 rewritten in the terms of market making in a limit order book. Its mathematics is unchanged: mimic3 and mimic4 are two instances of one scheme, and each row of the comparison table in section 1 is derived from the definitions. What has changed is the reading. The scheme is stated from the side of a market maker who watches the feed of the book and has to forecast the events that touch her quotes, and every object has a name from that setting: makers and takers, quotes and fills, the background flow, the latent orders behind the feed, and what one book update and one quiet interval tell about them. The definitions follow the code as it is in the working tree (`volume_set_mtpp/models/mimic2_decoder.py` with the mimic3 switches, `volume_set_mtpp/models/mimic4_decoder.py`). Every derived statement was tested against the two decoders with `physics_spec/mimic3_mimic4_table_checks.py` (section 8). Section 6 gives the prediction metrics and the simulated stylized facts of the two models in their common run. The original text with the physical names (emitters, detectors, reference amplitudes) is kept as `mimic3_mimic4_table_physical_names.md`, and section 3.7 is the dictionary between the two. `mimic3_mimic4_table.md` holds the same material in general market terms. The parameter tables and the path of an event into the fit are in `mimic3_mimic4_models.md`.

[TOC]

## 1. The table and where each row is derived

The table as it was given:

| aspect | mimic3 | mimic4 | derived in |
|---|---|---|---|
| state | one shared state, 18 modes | 68 states, one per event type | Proposition 1 |
| memories | 9 fixed (1 µs to 100 s), shared by all types | one learned per type, same range | Proposition 2 |
| gain | learned, 403 to 534 on BTC | none, so each type's rate is bounded | Proposition 3 |
| after an arrival | click changes the whole shared state | click changes only the arriving type's state | Proposition 4 |
| link between types | the shared state, plus centred jumps | kicks only (68 × 68 tables) | Proposition 5 |
| $\kappa$ in rollouts | multiplies the rates | scales the clock (rates and decay together) | Proposition 6 |

The same six rows as the questions of a market maker. The words in italics are defined in sections 2 and 3.

| what a market maker asks | mimic3 | mimic4 |
|---|---|---|
| What do I keep track of to forecast the events at my quotes? | one estimate of the *latent orders* behind the whole book, 18 numbers, from which the rates of all 68 event types are read | 68 separate estimates, one per event type |
| For how long does a book update matter? | over nine fixed *memories* from 1 µs to 100 s, the same for every event type | over one fitted memory per event type |
| How large is the crowd behind the flow? | $s$ identical *participants*, fitted (403 to 534 on BTC), so book updates can come in bursts far above their mean rate | one participant per event type, so the rate of a type stays inside a band around its *background rate* |
| What do I learn from one book update? | I revise the whole estimate by one factor, so my forecast of every event type changes: a quote added at the best ask changes the forecast of fills on the bid | I revise the estimate of the type that arrived and of no other |
| How does an event of one type change my forecast of another? | through the common estimate, and through the *reaction* of the market to the event (the jumps, in proportion to its *surprise*) | only through the reaction of the market (the kicks, two 68 × 68 tables) |
| How is a simulated market matched to a day's number of book updates? | $\kappa$ multiplies the number of participants: a busier market with the same memories | $\kappa$ speeds up the clock: the same market played faster |

Section 2 gives the setting and the notation. Section 3 states the scheme and the two models. Section 4 has one proposition per row. Section 5 traces the six rows back to four choices. Section 6 reports how the two fitted models performed, and what that means for a simulated market in which a maker would quote.

## 2. Setting and notation

### 2.1 The book, the makers and the takers

A market maker quotes both sides of a limit order book: a bid at which she buys and an ask at which she sells. Her quotes rest in the book until a taker trades against them or she pulls them. She earns the spread when both sides are filled in turn, and she carries inventory, with the risk of a price move against it, when one side is filled and the other is not. What she needs from a model of the order flow is therefore the rate of every kind of event that touches her quotes: how often takers trade against the best quotes, how often other makers add, pull or improve quotes, and how these rates move after each event.

The data are the full-depth book and the trades of Coinbase for BTC, ETH and SOL. The book-rule construction replays the book and writes every change of it as events, so that the events reproduce the book: a limit order or an inside-spread order adds its size at its price, and a cancellation or a market order removes its size. All rows of the feed that share a timestamp form one record (the feed resolves 1 µs). For every price that a record changes, the part of the change that trades do not explain gives one event. An event has a class, a side (bid `b`, ask `a`) and a level.

| class | who acts | what happens in the book | for a maker who rests there | level |
|---|---|---|---|---|
| limit order, `LO` | a maker adds a quote at or behind the best price of its side | the depth at that price grows | more size competes for the same takers | rank of the price on its side after the record, 1 for the best quote |
| cancellation, `CO` | a maker pulls a quote (no trade explains the removal; a removal that empties the price is included) | the depth at that price falls | liquidity is withdrawn; at level 1 the best quote thins or disappears | rank of the price on its side (the rank before the record when the price is emptied) |
| market order, `MO` | a taker trades at the best quote: `MO_a` lifts the ask (a buy), `MO_b` hits the bid (a sell) | resting size at the best quote is consumed | makers at that quote are filled: those on the ask sell, those on the bid buy | always 1 |
| inside-spread order, `IS` | a maker posts a quote strictly inside the spread | a new best quote on its side; the spread narrows | the quotes at the old best price are no longer first in line | improvement over the previous best quote of its side, in ticks of 0.01 |

### 2.2 The feed: 68 event types and the stream of arrivals

A limit order or a cancellation at levels 1 to 10 and an inside-spread order of 1 to 10 ticks have a type of their own. A limit order or a cancellation beyond level 10, and an inside-spread order that improves the quote by more than 10 ticks, have the out-of-range type of their class and side (`OUT`). This gives $K = 6 \times 10 + 2 + 6 = 68$ types in a fixed order.

| indices | types | event |
|---|---|---|
| 0 to 9, 10 to 19 | `LO_b_L1` to `LO_b_L10`, `LO_a_L1` to `LO_a_L10` | a quote added at bid or ask level 1 to 10 |
| 20 to 29, 30 to 39 | `CO_b_L1` to `CO_b_L10`, `CO_a_L1` to `CO_a_L10` | a quote pulled at bid or ask level 1 to 10 |
| 40, 41 | `MO_b_L1`, `MO_a_L1` | a taker hits the bid, lifts the ask |
| 42 to 51, 52 to 61 | `IS_b_L1` to `IS_b_L10`, `IS_a_L1` to `IS_a_L10` | a maker improves the best bid or the best ask by 1 to 10 ticks |
| 62 to 67 | `LO_b_OUT`, `LO_a_OUT`, `CO_b_OUT`, `CO_a_OUT`, `IS_b_OUT`, `IS_a_OUT` | a quote added or pulled beyond level 10, an improvement of more than 10 ticks |

An **arrival** is one book update on the feed: one record that holds at least one event, at its timestamp $t_i$. A record can hold several events (5 to 6% of the arrivals on the SOL training days do). The **scored type** $e_i$ of an arrival is its first type in the order of the table. A record that holds a quote added or pulled at levels 1 to 10 together with a trade is therefore scored as the quote event. In this note an arrival of type $e$ is an arrival whose scored type is $e$, and a simulated arrival carries one type.

**Price-moving types and their direction.** Trades and quote improvements move the best quotes. The direction of a type is $\sigma_e = +1$ for the 12 types that push the price up (`MO_a_L1`, the ask is lifted, and every `IS_b` type, the best bid is raised), $\sigma_e = -1$ for the 12 types that push it down (`MO_b_L1`, the bid is hit, and every `IS_a` type, the best ask is lowered), and $\sigma_e = 0$ for the other 44 types.

**The feed of the test day by class of event** (14 Oct 2026, shares of the arrivals by scored type).

| class of event | types | BTC | ETH | SOL |
|---|---|---|---|---|
| limit orders, levels 1 to 10 | 20 | 23.75% | 23.77% | 29.95% |
| cancellations, levels 1 to 10 | 20 | 28.27% | 31.26% | 42.26% |
| market orders | 2 | 0.05% | 0.05% | 0.05% |
| inside-spread orders, 1 tick | 2 | 4.82% | 6.05% | 15.30% |
| inside-spread orders, 2 to 10 ticks | 18 | 0.70% | 0.93% | 0.85% |
| limit orders beyond level 10 | 2 | 20.96% | 20.23% | 5.60% |
| cancellations beyond level 10 | 2 | 18.43% | 15.87% | 5.97% |
| inside-spread orders, more than 10 ticks | 2 | 3.03% | 1.84% | 0.01% |
| price-moving types together | 24 | 8.60% | 8.88% | 16.21% |
| arrivals with a scored type on the test day | | 5,368,838 | 4,720,635 | 3,243,017 |
| arrivals per second | | 62.15 | 54.65 | 37.54 |

The feed is mostly the work of makers. Adding and pulling quotes is 91% of the arrivals on BTC and ETH and 84% on SOL. The price-moving types are 8.6%, 8.9% and 16.2% of the arrivals, and quote improvements of one tick are 56%, 68% and 94% of those. Arrivals scored as trades are 0.05% on every coin: 2,592, 2,537 and 1,650 on the test day, one in 33, 34 and 52 seconds. This number is a lower bound on the number of trades, because a trade that shares its record with a quote event of levels 1 to 10 is scored as that quote event. The mean gap between two book updates is 16, 18 and 27 ms.

### 2.3 What a model sees of the market

| in the record | in the model input | used by |
|---|---|---|
| timestamp | gap $\Delta_i = t_i - t_{i-1}$, rounded to 1 µs | fading of the latent flow, expected arrivals of the gap, decay of the backbone |
| set of event types | all types of the record | backbone |
| | scored type $e_i$ | the click, the row of the tables, the type term of the loss |
| sizes | stored | not used |
| book state (spread, depth, imbalance) | stored | not used |
| order of the events inside the record | not stored | |

Neither model sees a price, a size, the spread or the state of the book. The level of a quote enters through its type only. The models therefore describe the feed as a sequence of times and types. They hold no book and no quote of any particular maker: a rate does not depend on whether the level it refers to holds any size.

### 2.4 What a model tells a market maker

A model gives every type a rate $\lambda_e(t)$, the expected number of arrivals of type $e$ per second at time $t$ given the feed before $t$ (the intensity of the market-making literature). Some of the 68 rates, in the words of a maker:

| rate of | what it measures |
|---|---|
| `MO_a_L1`, `MO_b_L1` | how often takers lift the ask or hit the bid: the pace at which the makers at the best quotes are filled |
| `IS_a_L1` to `IS_a_OUT`, `IS_b_L1` to `IS_b_OUT` | how often a maker steps inside the spread and takes the first place in line on the ask or on the bid |
| `CO_a_L1`, `CO_b_L1` | how often quotes are pulled from the best ask or the best bid |
| `LO_a_L1`, `LO_b_L1` | how often makers add size at the best ask or the best bid |
| the types of levels 2 to 10 and beyond | how the depth behind the best quotes is built up and withdrawn |

Three aggregates of the 68 rates describe the market at time $t$.

- **Activity.** $\lambda(t) = \sum_e \lambda_e(t)$, the expected number of book updates per second.
- **Event mix.** $p_i(e) = \lambda_e(t_i^-)/\lambda(t_i^-)$, the probability the model gives to type $e$ for book update $i$ just before it arrives.
- **Directional flow.** $\pi(t) = \sum_e \sigma_e \lambda_e(t)$, the expected number of price-moving arrivals upward minus downward per second. When it is positive, the events that lift the ask and raise the bid are expected to outnumber those that hit the bid and lower the ask. Its integral over a bucket is the expectation of the return proxy of section 6.3.

The **expected arrivals of a gap** are $\Lambda_i = \int_{t_{i-1}}^{t_i} \lambda(t)\,dt$, the number of book updates the model expected between two consecutive ones (the compensator of the gap). The log-likelihood of a stretch of the feed is

$$
\sum_i \big[ \log \lambda_{e_i}(t_i^-) - \Lambda_i \big] = \underbrace{\sum_i \big[ \log \lambda(t_i^-) - \Lambda_i \big]}_{\text{when the book is updated}} + \underbrace{\sum_i \log p_i(e_i)}_{\text{by which event}} .
$$

A model scores well when its activity is high at the moments of the book updates and low during the quiet intervals between them, and when its event mix favours the type that arrives.

### 2.5 Vocabulary

| word | meaning |
|---|---|
| maker, taker | a maker posts, pulls and improves quotes (`LO`, `CO`, `IS`); a taker trades against the best quote (`MO`) |
| feed | the public stream of book updates, which is all that a market maker and the models observe |
| background flow | the arrivals of a type that come at a constant rate, whatever the feed showed before; the counterpart of the noise or uninformed flow of market-making models |
| reaction flow | the arrivals that earlier events have brought about; the part of the flow that the market produces in response to its own feed |
| latent orders | orders that participants have been led to send by what the feed showed, and that have not reached the book yet. They are not on the feed |
| latent flow | the model's measure of the latent orders; it is the state of a model |
| pool | a store of latent orders from which arrivals are released; mimic3 has one pool behind the whole book, mimic4 one behind each event type |
| calm | the configuration of a pool in which no order is latent |
| mode | one class of latent orders in a pool, with its own memory; a mode is excited when orders of that class are latent |
| memory | the time $\tau$ over which the latent flow of a mode fades when the feed stays quiet, hence the horizon over which a book update keeps influencing later rates |
| pressure | a signed quantity whose square is a rate; two pressures on the same event add before the square is taken, so they can reinforce or offset each other |
| participant | one stream of orders that follows the scheme; the gain is the number of identical participants whose arrivals are pooled |
| click | what a book update tells: the revision of the latent flow given the type that arrived |
| reaction | what a book update brings about: the latent orders it adds, because the market responds to it (the jump of mimic3, the kick of mimic4) |
| surprise | the type that arrived minus the event mix the model held just before, $\mathbf{1}_{e_i} - p_i$ |
| latent arrivals | the number of arrivals above the background that the latent flow would still release if no further arrival came |
| branching ratio | the number of further arrivals that one arrival brings about on average |
| ceiling, floor | the highest and the lowest rate a type can have |

### 2.6 Symbols

| symbol | name | meaning for a market maker | unit |
|---|---|---|---|
| $t_i$, $\Delta_i = t_i - t_{i-1}$ | time, gap | exchange timestamp of book update $i$; the quiet interval before it. $t_i^-$ and $t_i^+$ are the instants just before and just after it | s |
| $e_i$ | scored type | which of the 68 events book update $i$ is | |
| $\lambda_e(t)$ | rate of type $e$ | expected arrivals of type $e$ per second | 1/s |
| $\lambda(t)$ | activity | expected book updates per second | 1/s |
| $p_i(e)$ | event mix | probability that book update $i$ is of type $e$ | |
| $\sigma_e$ | direction | $+1$ pushes the price up, $-1$ down, 0 neither | |
| $\pi(t)$ | directional flow | expected price-moving arrivals up minus down per second | 1/s |
| $\Lambda_i$ | expected arrivals of gap $i$ | book updates the model expected during the quiet interval $\Delta_i$ | |
| $\Psi$ | estimate of a pool | signed weights of the calm configuration and of the modes, defined up to a common factor | |
| $\psi_j$ (mimic3), $\xi_e$ (mimic4) | latent flow | weight of mode $j$, or of the mode of type $e$, relative to the weight of calm; signed | |
| $\tau$ | memory | time over which latent flow fades while the feed is quiet | s |
| $\omega = 1/\tau$, $\gamma = 2/\tau$ | fading rate, release rate | $\omega$: rate at which the latent flow of a mode fades in a quiet interval. $\gamma$: rate at which an excited mode is released as arrivals, and at which its squared weight fades | 1/s |
| $\beta_e$ | background pressure of type $e$ | its square is the background rate of type $e$ for one participant | $\mathrm{s}^{-1/2}$ |
| $\ell_e$, $Q$ | loadings | $\ell_e \cdot \psi$ is the pressure that the latent flow puts on type $e$; $Q_{ej}^2$ is the share of the releases of mode $j$ that arrive as type $e$ | $\mathrm{s}^{-1/2}$, none |
| $L_e$ | release operator of type $e$ | how latent orders reach the book as an event of type $e$ and what they leave behind | $\mathrm{s}^{-1/2}$ |
| $D_e = L_e + \beta_e I$ | arrival operator of type $e$ | the ways in which an event of type $e$ can appear on the feed: a release of latent orders, or background | $\mathrm{s}^{-1/2}$ |
| $s$ | gain | number of identical participants whose arrivals are pooled | |
| $A$, $C$ | reaction tables | the latent flow that an arrival of each type adds, per unit of surprise | |
| $b(t_i)$ | kick sizes | scale of the part $C$ of the reaction at arrival $i$, set by the backbone from the feed before $t_i$ | |
| $\mathbf{1}_{e}$ | | one-hot vector of type $e$ in $\mathbb{R}^{68}$ | |
| $\kappa$ | calibration factor | 1 in training; set on the validation day so that simulated feeds have the day's activity | |
| $m_e = \beta_e^2 \tau_e$, $q_e = \sqrt{2 m_e}$ | background arrivals per memory | number of background arrivals of type $e$ within its own memory (mimic4) | |

**The backbone.** Both models take kick sizes $b(t_i) = \eta \odot \big(V g(t_i^-) + v_0\big)$ from the output of a neural backbone at the left limit of the arrival, with $b \in \mathbb{R}^{9}$ in mimic3 and $b \in \mathbb{R}^{68}$ in mimic4. The backbone reads the gaps and all event types of the records before $t_i$, so $b(t_i)$ is a deterministic function of the feed before $t_i$: it lets the strength of the market's reaction to a book update depend on the recent feed. The propositions hold for any values of $b(t_i)$. The one place where the backbone limits a statement is Proposition 6, and it is said there.

### 2.7 Orders of magnitude on BTC

| quantity | value | source |
|---|---|---|
| resolution of the feed | 1 µs | section 2.1 |
| mean gap between two book updates, test day | 16 ms (62.15 per second) | section 2.2 |
| arrivals scored as trades, test day | one in 33 s | section 2.2 |
| a training window of 1,025 arrivals | about 20 s | `mimic3_mimic4_models.md` |
| a simulated sequence | 600 s | section 6.1 |
| memories of mimic3 | 1 µs, 10 µs, 100 µs, 1 ms, 10 ms, 100 ms, 1 s, 10 s, 100 s | Definition 2 |
| fitted memories of mimic4 | 0.0043 s to the bound of 100 s | section 6.5 |
| fitted gain $s$ of mimic3 | 403 to 534 | section 4.3 |
| background rate of the fitted models, all types together | 10.1 to 12.2 per second (mimic3), 37.3 to 44.0 per second (mimic4) | section 6.5 |
| branching ratio in the models' own samples | 0.794 to 0.834 (mimic3), 0.235 to 0.406 (mimic4) | section 6.4 |
| calibrated $\kappa$ | 1.22 to 1.23 (mimic3), 1.12 to 1.32 (mimic4) | section 6.4 |

## 3. One scheme, two instances

### 3.1 The scheme from the side of a market maker

The feed shows the orders that have been sent. It does not show the orders that participants have decided to send and have not sent yet: the taker who will follow the one who has just lifted the ask, the makers who are about to pull or to renew their quotes in response. The scheme carries an estimate of these latent orders through the feed and reads the rate of every event type from the estimate.

It describes one participant and splits the flow into two parts. The **background flow** of type $e$ arrives at a constant rate, whatever the feed showed before. The **reaction flow** is brought about by earlier events and arrives some time after them. An order that has been brought about and has not arrived yet is latent, and the latent orders are held in a **pool**.

A pool is **calm** when no order is latent in it. It has one further configuration per **mode**: mode $j$ is excited when orders with memory $\tau_j$ are latent. The pool cannot be observed, so the scheme does not place it in one configuration. It carries a signed weight for each, $\Psi = (\Psi_0, \Psi_1, \dots, \Psi_n)$, and the share of a configuration is its squared weight divided by the sum of the squared weights. The **latent flow** is the vector of the mode weights relative to the weight of calm, $\psi_j = \Psi_j/\Psi_0$. A calm pool has $\psi = 0$.

An event of type $e$ can appear on the feed in three ways.

1. A background event while the pool is calm. The pool stays calm.
2. The release of the latent orders as an event of type $e$. The pool is calm afterwards.
3. A background event while a mode is excited. The mode stays excited.

Ways 1 and 2 end in the same outcome, an event of type $e$ and a calm pool, and nothing on the feed tells them apart. Their strengths are therefore added as pressures before the square is taken: latent orders that push type $e$ in the direction of its background raise the rate of type $e$, and latent orders that push against it lower the rate below the background. This is how one pool can make it more likely that the ask is lifted and less likely that the bid is hit at the same time. Way 3 ends in a different outcome, and its rate is added to that of ways 1 and 2.

With these objects the scheme answers the four questions a market maker puts to the feed.

- **How often will each event come?** At the rate that its three ways carry together (rule D1).
- **What does a book update tell me?** The weights are revised given the type that arrived: each configuration is weighted by how strongly it leads to that event. An event that the latent orders favoured was probably their release, and less remains latent. This revision is the click (rule D2).
- **How will the market respond to it?** With new latent orders, added in proportion to the surprise of the book update. This is the reaction (rule R).
- **What does a quiet interval tell me?** Latent orders would have produced arrivals. While none comes, the weight of every excited mode falls relative to calm, at a rate set by its memory, and the weight that is lost measures how many arrivals the model expected (rule D3 and Lemma 1).

Two of these rules have classical counterparts in the theory of market making. The click is the revision of beliefs after a trade in the model of Glosten and Milgrom (1985), where the market maker cannot tell an informed order from an uninformed one and weighs both. The rule for a quiet interval is the revision during an interval without trades in the model of Easley and O'Hara (1992), where the absence of trades is itself a signal. The scheme differs from both in one respect. It carries signed weights whose squares are the shares, where those models carry probabilities, so that two ways to the same event can reinforce or offset each other.

### 3.2 The scheme in formulas

**Definition 1 (scheme).** A pool with $n$ modes has the configurations calm and mode 1 to mode $n$, and the estimate of the pool is a non-zero vector of signed weights $\Psi \in \mathbb{R}^{1+n}$, of which only the ray matters. For every event type $e$ that is released from the pool take a linear release operator $L_e$ on $\mathbb{R}^{1+n}$ and a background pressure $\beta_e$. The arrival operator of type $e$ is $D_e = L_e + \beta_e I$. Let $s$ be the number of participants. Four rules follow, with sums over the types of the pool.

$$
\rho_e(\Psi) = \frac{\lVert D_e \Psi \rVert^2}{\lVert \Psi \rVert^2}, \qquad \lambda_e = \kappa\, s\, \rho_e(\Psi) \tag{D1}
$$

$$
\text{an arrival of type } e: \qquad \Psi \leftarrow D_e \Psi \tag{D2}
$$

$$
\text{no arrival}: \qquad \frac{d\Psi}{du} = -\Big( \sum_e \beta_e L_e + \tfrac12 \sum_e L_e^\top L_e + \tfrac12 \sum_e \beta_e^2 \Big) \Psi \tag{D3}
$$

$$
\Lambda = \kappa\, s \int_0^{\Delta} \sum_e \rho_e\big(\Psi(u)\big)\, du \tag{D4}
$$

(D1) is the rate of one participant, $\rho_e$, times the number of participants. (D2) is the click. (D3) is the path of the weights through a quiet interval, at the time $u$ since the last arrival. (D4) is the expected number of arrivals of a gap. A model can have several pools. Each event type then belongs to one pool, the rules apply pool by pool, and the expected arrivals add. The factor $\kappa$ is written as the multiplier it is in mimic3; mimic4 places it differently (Definition 3).

$$
\text{after the click of arrival } i: \qquad \psi \leftarrow \psi + G(t_i) \big( \mathbf{1}_{e_i} - p_i \big) \tag{R}
$$

(R) is the reaction, written for the latent flow $\psi$: the arrival adds the column of the table $G$ that belongs to its type, minus the columns the model expected. Under the model's own event mix the reaction has mean zero, $\sum_e p_i(e)\, G (\mathbf{1}_e - p_i) = 0$. A feed that goes as expected brings about nothing on average, and what moves the latent flow is the news in the order flow.

**Lemma 1 (the weight that survives a quiet interval).** Along (D3),

$$
\frac{d}{du} \lVert \Psi \rVert^2 = -\sum_e \lVert D_e \Psi \rVert^2, \qquad \text{so} \qquad \int_0^{\Delta} \sum_e \rho_e\big(\Psi(u)\big)\, du = -\log \frac{\lVert \Psi(\Delta) \rVert^2}{\lVert \Psi(0) \rVert^2}.
$$

*Proof.* $\frac{d}{du}\lVert\Psi\rVert^2 = 2\,\Psi^\top \dot\Psi = -\Psi^\top \big[ \sum_e \beta_e (L_e + L_e^\top) + \sum_e L_e^\top L_e + \sum_e \beta_e^2 \big] \Psi = -\sum_e \Psi^\top (L_e + \beta_e)^\top (L_e + \beta_e) \Psi$, where $\Psi^\top L_e \Psi = \Psi^\top L_e^\top \Psi$ was used. Dividing by $\lVert\Psi\rVert^2$ gives $\frac{d}{du} \log \lVert\Psi\rVert^2 = -\sum_e \rho_e$, and integrating gives the second statement. $\square$

For a market maker: the squared weight that a quiet interval of length $\Delta$ leaves, $\lVert\Psi(\Delta)\rVert^2 / \lVert\Psi(0)\rVert^2$, is the probability that one participant sends nothing during it. For $s$ participants it is the $s$-th power, and the expected arrivals of the gap are $s$ times minus its logarithm. Every configuration loses weight at the pace at which it would have produced arrivals, so the configurations that predicted many arrivals lose the most. A quiet feed is evidence for a calm pool.

**Lemma 2 (band of a rate).** $\rho_e(\Psi)$ lies between the smallest and the largest eigenvalue of $D_e^\top D_e$ and reaches both. If $L_e = \lvert 0 \rangle\langle v \rvert$, the operator that puts the number $v \cdot (\Psi_1, \dots, \Psi_n)$ on calm, the eigenvalues are $\beta_e^2$ on everything orthogonal to calm and to $v$, and

$$
\mu_\pm = \beta_e^2 + \frac{\lVert v \rVert^2}{2} \pm \sqrt{\frac{\lVert v \rVert^4}{4} + \beta_e^2 \lVert v \rVert^2} = \beta_e^2 \Big( \sqrt{1 + q^{-2}} \pm q^{-1} \Big)^2, \qquad q = \frac{2 \lvert \beta_e \rvert}{\lVert v \rVert}, \qquad \mu_+ \mu_- = \beta_e^4 .
$$

*Proof.* $\rho_e$ is the Rayleigh quotient of $D_e^\top D_e = \beta_e^2 I + \beta_e \big( \lvert 0 \rangle\langle v \rvert + \lvert v \rangle\langle 0 \rvert \big) + \lvert v \rangle\langle v \rvert$. This matrix maps the plane spanned by calm and $v$ into itself and equals $\beta_e^2$ on the orthogonal complement. In an orthonormal basis of the plane it is $\begin{pmatrix} \beta_e^2 & \beta_e \lVert v \rVert \\ \beta_e \lVert v \rVert & \beta_e^2 + \lVert v \rVert^2 \end{pmatrix}$, with trace $2\beta_e^2 + \lVert v \rVert^2$ and determinant $\beta_e^4$. $\square$

For a market maker: whatever is latent, the rate of a type for one participant stays between a floor $\mu_-$ below its background rate $\beta_e^2$ and a ceiling $\mu_+$ above it, and the two are tied by $\mu_+ \mu_- = \beta_e^4$. A type whose rate can rise far above its background can also be held far below it.

### 3.3 mimic3: one pool behind the whole book, 68 event types, $s$ participants

**Definition 2 (mimic3).**

- *Pool.* One pool with $n = 18$ modes behind the whole book: $\Psi = (\Psi_0, \tilde\psi) \in \mathbb{R} \oplus \mathbb{R}^{18}$. The latent flow is $\psi = \tilde\psi / \Psi_0 \in \mathbb{R}^{18}$, with nine channel modes and nine background modes, $\psi = (Z_1, \dots, Z_9, B_1, \dots, B_9)$. In the calm market $\psi = 0$.
- *Memories.* $\tau_j \in \{10^{-6}, 10^{-5}, \dots, 10, 100\}$ s for $j = 1, \dots, 9$, and mode $9 + j$ has the memory of mode $j$. They are constants. $\omega_j = 1/\tau_j$ and $\gamma_j = 2\omega_j$.
- *Release.* $Q \in \mathbb{R}^{68 \times 18}$ with $Q^\top Q = I$ is learned, the loading of type $e$ is $\ell_e = \big( Q_{e1} \sqrt{\gamma_1}, \dots, Q_{e,18} \sqrt{\gamma_{18}} \big)$, and $L_e (\Psi_0, \tilde\psi) = (\ell_e \cdot \tilde\psi,\, 0)$: the latent orders of all 18 modes can reach the book as an event of type $e$, with the pressure $\ell_e \cdot \tilde\psi$, and the pool is calm afterwards. Trades, quotes added, quotes pulled and quote improvements on both sides are all released from the same 18 modes.
- *Background.* $\beta \in \mathbb{R}^{68}$ is learned inside the subspace $Q^\top \beta = 0$. The background rate of type $e$ is $\kappa s \beta_e^2$.
- *Participants.* The gain $s > 0$ is learned.
- *Reaction tables.* $A, C \in \mathbb{R}^{68 \times 9}$ are learned. Row $e$ of $A$ is what an arrival of type $e$ adds to the nine channel modes, and row $e$ of $C$ what it adds to the nine background modes, the second scaled by the kick sizes.

The two constraints give two identities,

$$
\sum_e L_e^\top L_e = 0 \oplus \mathrm{diag}(\gamma), \qquad \sum_e \beta_e L_e = 0, \tag{S}
$$

the first because $\sum_e \ell_e \ell_e^\top = \mathrm{diag}(\sqrt\gamma)\, Q^\top Q\, \mathrm{diag}(\sqrt\gamma)$, the second because $\sum_e \beta_e \ell_e = \sqrt\gamma \odot Q^\top \beta$. The first says that an excited mode $j$ is released at the rate $\gamma_j = 2/\tau_j$, that $Q_{ej}^2$ is the share of its releases that arrive as type $e$ ($\sum_e Q_{ej}^2 = 1$), and that two modes do not interfere in the activity. The second is the balance of the background: summed over the 68 types, a mode reinforces the background as much as it offsets it, so latent orders change the event mix at first order and the activity at second order. With (S) the rules of the scheme become the rules of the code:

$$
\lambda_e = \kappa\, s\, \frac{(\beta_e + \ell_e \cdot \psi)^2 + \beta_e^2 \lVert\psi\rVert^2}{1 + \lVert\psi\rVert^2} = \kappa\, s \left[ \frac{(\ell_e \cdot \psi)^2 + 2 \beta_e\, \ell_e \cdot \psi}{1 + \lVert\psi\rVert^2} + \beta_e^2 \right] \tag{M3h}
$$

$$
\lambda = \kappa\, s \left[ \frac{\sum_j \gamma_j \psi_j^2}{1 + \lVert\psi\rVert^2} + \lVert\beta\rVert^2 \right] \tag{M4}
$$

$$
\psi_j(u) = \psi_j\, e^{-\omega_j u} \tag{M2}
$$

$$
\text{at arrival } i: \qquad \psi \leftarrow \frac{\psi}{1 + r_i}, \quad r_i = \frac{\ell_{e_i} \cdot \psi(t_i^-)}{\beta_{e_i}}, \qquad \text{then} \qquad \psi \leftarrow \psi + G^{(3)}(t_i) \big( \mathbf{1}_{e_i} - p_i \big) \tag{M6h, M6, M6c}
$$

$$
G^{(3)}(t_i) = \begin{pmatrix} A^\top \\ \mathrm{diag}\big(b(t_i)\big)\, C^\top \end{pmatrix} \in \mathbb{R}^{18 \times 68}
$$

$$
\Lambda_i = \kappa\, s \left[ \log \frac{1 + \lVert\psi(t_{i-1}^+)\rVert^2}{1 + \lVert\psi(t_i^-)\rVert^2} + \lVert\beta\rVert^2 \Delta_i \right] \tag{M7}
$$

*Derivation.* (M3h) is (D1) with $D_e \Psi = (\beta_e \Psi_0 + \ell_e \cdot \tilde\psi,\; \beta_e \tilde\psi)$. Summing over $e$ and using (S) gives (M4). By (S) the generator of (D3) is diagonal, $\dot\Psi_0 = -\tfrac12 \lVert\beta\rVert^2 \Psi_0$ and $\dot{\tilde\psi}_j = -\big(\omega_j + \tfrac12 \lVert\beta\rVert^2\big) \tilde\psi_j$, so the ratio $\psi_j = \tilde\psi_j/\Psi_0$ obeys (M2). (D2) gives $(\Psi_0, \tilde\psi) \leftarrow (\beta_e \Psi_0 + \ell_e \cdot \tilde\psi,\; \beta_e \tilde\psi)$, which for the latent flow is the first part of (M6h, M6, M6c). The second part is (R), with the event mix $p_i$ read at $t_i^-$, before the click. (M7) is Lemma 1 with $\lVert\Psi(u)\rVert^2 = e^{-\lVert\beta\rVert^2 u}\, \Psi_0^2\, \big(1 + \lVert\psi(u)\rVert^2\big)$. $\square$

Each rule has a direct reading for a market maker.

**The rate (M3h): three ways.** $D_e \Psi$ has two parts. Its calm component $\beta_e \Psi_0 + \ell_e \cdot \tilde\psi$ collects ways 1 and 2 of section 3.1, the background event in the calm market and the release of the latent orders, as a sum of two pressures. Its mode components $\beta_e \tilde\psi$ are way 3, the background event that arrives while orders are still latent. With $w = 1/(1 + \lVert\psi\rVert^2)$, the share of calm, the rate is $\lambda_e = \kappa s \big[ w\, (\beta_e + \ell_e \cdot \psi)^2 + (1 - w)\, \beta_e^2 \big]$. In the calm market it is the background rate $\kappa s \beta_e^2$. A pressure $\ell_e \cdot \psi$ of the sign of $\beta_e$ raises the rate of type $e$, and one of the opposite sign lowers it below the background.

**The activity (M4).** The activity is the background $\kappa s \lVert\beta\rVert^2$ plus the releases of the modes, each at its rate $\gamma_j$ in proportion to its share $\psi_j^2/(1 + \lVert\psi\rVert^2)$. It depends on the latent flow through the squares $\psi_j^2$ only.

**Corollary 1.** (i) $\lambda(-\psi) = \lambda(\psi)$, and $\lambda_e(\psi) - \lambda_e(-\psi) = 4 \kappa s\, \beta_e\, \ell_e \cdot \psi / (1 + \lVert\psi\rVert^2)$. (ii) The directional flow is

$$
\pi(\psi) = \kappa\, s \left[ \frac{\psi^\top M_\sigma \psi + 2\, w_\sigma \cdot \psi}{1 + \lVert\psi\rVert^2} + \sum_e \sigma_e \beta_e^2 \right], \qquad M_\sigma = \sum_e \sigma_e\, \ell_e \ell_e^\top, \quad w_\sigma = \sum_e \sigma_e \beta_e\, \ell_e .
$$

*Proof.* In the second form of (M3h) the term $(\ell_e \cdot \psi)^2$ is even in $\psi$ and the term $2\beta_e\, \ell_e \cdot \psi$ is odd, which gives (i) together with (M4). Multiplying that form by $\sigma_e$ and summing over $e$ gives (ii). $\square$

A latent flow and its mirror image $-\psi$ make the book equally busy and differ in which events come. The size of the latent flow sets how busy the book is, and its sign enters the event mix only, including the linear part $2\, w_\sigma \cdot \psi$ of the directional flow, which reverses with $\psi$. Buying pressure and selling pressure of the same size are the two signs of one latent flow: the same number of book updates per second, with the tilt of the event mix reversed (in the example of section 3.6, with the fills expected on opposite sides of the book).

**The quiet interval (M2).** A pool with mode $j$ excited would release it at the rate $\gamma_j$. While the feed is quiet, the weight of mode $j$ falls relative to calm at the rate $\omega_j = \gamma_j/2$, and its squared weight relative to calm at the rate $\gamma_j$. The memory $\tau_j$ is therefore the time scale after which an order that has not arrived is no longer expected.

**The click (M6h).** After an arrival of type $e$ the weights are those of the outcomes: $\beta_e \Psi_0 + \ell_e \cdot \tilde\psi$ on calm (ways 1 and 2) and $\beta_e \tilde\psi$ on the modes (way 3). Their ratio is $\psi/(1 + r)$, where $r = \ell_e \cdot \psi / \beta_e$ compares the pressure of the latent flow on type $e$ with its background pressure.

- $r > 0$: the latent orders favoured type $e$. The arrival was probably their release, and less remains latent: $\psi$ shrinks.
- $-1 < r < 0$: the latent orders worked against type $e$. The outcome "event and calm" was unlikely, so the arrival is read as a background event with the orders still latent, and the latent flow counts for more: $\psi$ grows.
- $r < -1$: the latent orders outweighed the background of type $e$ with the opposite sign. The weight of calm changes its sign, and with it every $\psi_j$.

In all three cases the 18 modes are multiplied by one factor: one book update carries one number of information about the pool.

**The reaction (M6, M6c).** The market then responds to the book update. Each type has a row in $A$ and a row in $C$, and the latent flow moves by the row of the arriving type minus the rows the model expected. This is where the model can hold, for example, that makers pull quotes after the ask has been lifted, or that a quote improvement on the bid draws further improvements.

**Latent arrivals.** By (M7), the arrivals above the background that the latent flow would still release if no further arrival came are $\int_0^\infty \big(\lambda(u) - \kappa s \lVert\beta\rVert^2\big)\, du = \kappa s \log\big(1 + \lVert\psi\rVert^2\big)$.

**The modes as weighted sums of the past feed.** Starting from the calm market and applying (M2) and (M6h, M6, M6c) arrival by arrival gives, for every mode $j$ and every time $t$,

$$
\psi_j(t) = \sum_{i:\, t_i < t} \Phi_i(t)\; e^{-(t - t_i)/\tau_j}\; \Big[ G^{(3)}(t_i) \big( \mathbf{1}_{e_i} - p_i \big) \Big]_j, \qquad \Phi_i(t) = \prod_{k > i:\, t_k < t} \frac{1}{1 + r_k}. \tag{U}
$$

A mode is a sum over the past arrivals. Each arrival enters with its surprise, weighted by column $j$ of the tables, with a weight that fades over the memory $\tau_j$, and each later arrival multiplies it by its click factor. The table $A$ starts as $A_{ej} = \alpha\, \sigma_e$ for all nine channel modes ($\alpha = 0.0104$ on BTC), so at the starting values

$$
Z_j(t) = \alpha \sum_{i:\, t_i < t} \Phi_i(t)\; e^{-(t - t_i)/\tau_j}\; \big( \sigma_{e_i} - \bar\sigma_i \big), \qquad \bar\sigma_i = \sum_e p_i(e)\, \sigma_e = \frac{\pi(t_i^-)}{\lambda(t_i^-)} .
$$

Up to the factors $\Phi_i$, channel mode $j$ starts as the signed flow of price-moving arrivals, each counted against the direction the model expected, with exponential weights of memory $\tau_j$. The nine channel modes start as the order-flow imbalance that a market maker would track, at nine horizons from 1 µs to 100 s. The fit is free to change $A$. In the nine fitted models the direction is still written at 0.465 to 1.83 times its starting size into the modes of 1 ms to 100 s (section 6.5).

### 3.4 mimic4: one pool behind each event type, one participant each

**Definition 3 (mimic4).**

- *Pools.* Every type $e$ has its own pool with one mode: $\Psi_e = (c_e, x_e) \in \mathbb{R}^2$, the weight of calm and the weight of the mode. The latent flow of type $e$ is $\xi_e = x_e / c_e$. The code stores the angle $\theta_e$ with $(c_e, x_e) = (\cos\theta_e, \sin\theta_e)$, so that $\xi_e = \tan\theta_e$ can pass through infinity (Proposition 2). $\xi_e = 0$ is the calm pool.
- *Memory.* $\tau_e \in [10^{-6}, 100]$ s is learned, one per type. $\omega_e = 1/\tau_e$ and $\gamma_e = 2\omega_e$.
- *Release.* $L_e (c_e, x_e) = (\sqrt{\gamma_e}\, x_e,\, 0)$ on the pool of type $e$: the latent orders of type $e$ reach the book as an event of type $e$ and of no other type. The orders latent behind fills at the ask cannot arrive as quotes pulled from the ask.
- *Background.* $\beta_e > 0$ is learned, one per type, without a constraint. The background rate of type $e$ is $\kappa\beta_e^2$. $m_e = \beta_e^2 \tau_e$ is the number of background arrivals of type $e$ within one memory of that type, and $q_e = 2\beta_e/\sqrt{\gamma_e} = \beta_e \sqrt{2\tau_e} = \sqrt{2 m_e}$.
- *Participants.* One per type: $s = 1$.
- *Reaction tables.* $A, C \in \mathbb{R}^{68 \times 68}$ are learned. Row $e'$ of a table is how the market responds to an arrival of type $e'$, and column $j$ is the pool it adds to.
- *The factor* $\kappa$ multiplies the rates and the right-hand side of (D3), where mimic3 multiplies the rates alone.

Every $D_e$ acts on one pool, so (D1) to (D3) apply pool by pool:

$$
\lambda_e = \kappa\, \frac{(\beta_e c_e + \sqrt{\gamma_e}\, x_e)^2 + \beta_e^2 x_e^2}{c_e^2 + x_e^2} = \kappa\, \frac{(\beta_e + \sqrt{\gamma_e}\, \xi_e)^2 + \beta_e^2 \xi_e^2}{1 + \xi_e^2} = \kappa \left[ \beta_e^2 + \frac{\gamma_e\, \xi_e (\xi_e + q_e)}{1 + \xi_e^2} \right] \tag{N1}
$$

$$
x_e(u) = x_e\, a_e(u), \quad c_e(u) = c_e - q_e \big( 1 - a_e(u) \big)\, x_e, \quad a_e(u) = e^{-\kappa \omega_e u}, \qquad \text{that is} \qquad \xi_e(u) = \frac{\xi_e\, a_e(u)}{1 - q_e \xi_e \big( 1 - a_e(u) \big)} \tag{N3}
$$

$$
\text{at arrival } i: \qquad \xi_{e_i} \leftarrow \frac{\xi_{e_i}}{1 + 2\, \xi_{e_i} / q_{e_i}}, \qquad \text{then} \qquad \xi \leftarrow \xi + G^{(4)}(t_i) \big( \mathbf{1}_{e_i} - p_i \big) \tag{N5, N6}
$$

$$
G^{(4)}(t_i) = A^\top + \mathrm{diag}\big(b(t_i)\big)\, C^\top \in \mathbb{R}^{68 \times 68}
$$

$$
\Lambda_i = \sum_e \left[ \kappa\, \beta_e^2 \Delta_i - \log \frac{\big( 1 - q_e \xi_e (1 - a_e) \big)^2 + \xi_e^2 a_e^2}{1 + \xi_e^2} \right], \qquad \xi_e = \xi_e(t_{i-1}^+), \quad a_e = a_e(\Delta_i) \tag{N4}
$$

*Derivation.* (N1) is (D1) with $D_e \Psi_e = (\beta_e c_e + \sqrt{\gamma_e}\, x_e,\; \beta_e x_e)$; the last form follows from $2\beta_e \sqrt{\gamma_e} = \gamma_e q_e$. In the pool of type $e$ the generator of (D3) is $-\beta_e L_e - \tfrac12 L_e^\top L_e - \tfrac12 \beta_e^2$, that is $\dot c_e = -\beta_e \sqrt{\gamma_e}\, x_e - \tfrac12 \beta_e^2 c_e$ and $\dot x_e = -\big(\omega_e + \tfrac12 \beta_e^2\big) x_e$. Without the common factor $e^{-\beta_e^2 u/2}$ the solution is (N3) at $\kappa = 1$, because $\beta_e \sqrt{\gamma_e} / \omega_e = q_e$. The click of (N5, N6) is (D2), $(c_e, x_e) \leftarrow (\beta_e c_e + \sqrt{\gamma_e}\, x_e,\; \beta_e x_e)$, in the ratio $\xi_e$, with $\sqrt{\gamma_e}/\beta_e = 2/q_e$. The kick is (R): it adds $k_j$ to $\xi_j$, in the code $x_j \leftarrow x_j + k_j c_j$. (N4) is Lemma 1 for each pool, with $\lVert\Psi_e(u)\rVert^2 = e^{-\beta_e^2 u} \big[ c_e(u)^2 + x_e(u)^2 \big]$. $\square$

**The rate (N1).** The three ways are those of mimic3 inside one pool: $\beta_e c_e + \sqrt{\gamma_e}\, x_e$ collects the background event in the calm pool and the release, and $\beta_e x_e$ is the background event with the orders still latent. The rate of type $e$ reads the pool of type $e$ and nothing else. It lies above the background when $\xi_e > 0$ or $\xi_e < -q_e$, and below it when $-q_e < \xi_e < 0$.

**The quiet interval (N3).** In mimic4 the background of a type and its latent orders always meet in the same event, so the balance of mimic3 is not available ($\sum_e \beta_e L_e = 0$ would require $\beta_e \sqrt{\gamma_e} = 0$ in every pool). A quiet interval then speaks against ways 1 and 2 together: the term $-\beta_e \sqrt{\gamma_e}\, x_e$ lowers the weight of calm when the latent orders reinforce the background ($\xi_e > 0$), and raises it when they offset the background. In the ratio,

$$
\frac{d\xi_e}{du} = -\kappa\, \omega_e\, \xi_e \big( 1 - q_e \xi_e \big),
$$

so latent flow that reinforces the background fades more slowly than $e^{-u/\tau_e}$, and latent flow that offsets it fades faster.

**The click and the kick (N5, N6).** The click revises the pool of the arriving type by the rule of mimic3 with one mode, and leaves the other 67 pools as they are. The kick then adds one number to each of the 68 pools: the response of the market to the book update, type by type.

**Latent arrivals.** Letting $\Delta \to \infty$ in (N4), the arrivals of type $e$ above its background that its pool would still release if no further arrival came are

$$
N_e = \log \frac{1 + \xi_e^2}{\big( 1 - q_e \xi_e \big)^2}, \tag{N7}
$$

and the latent arrivals of the model are $\sum_e N_e$. $N_e$ is negative for a type held below its background.

### 3.5 The two models side by side

| | mimic3 | mimic4 |
|---|---|---|
| pools of latent orders | one behind the whole book, with 18 modes | 68, one behind each event type, with one mode each |
| release operator $L_e$ | $\lvert 0 \rangle\langle \ell_e \rvert$ on the common pool: any mode can arrive as type $e$ | $\sqrt{\gamma_e}\, \lvert 0 \rangle\langle 1 \rvert$ on its own pool: only its own mode arrives as type $e$ |
| background | $\beta_e$ of either sign, balanced: $\sum_e \beta_e L_e = 0$ | $\beta_e > 0$, no balance: $\beta_e \sqrt{\gamma_e} \ne 0$ in every pool |
| participants | $s$, learned | 1 |
| rate over $\kappa s$ or $\kappa$ | $\dfrac{(\beta_e + \ell_e \cdot \psi)^2 + \beta_e^2 \lVert\psi\rVert^2}{1 + \lVert\psi\rVert^2}$ | $\dfrac{(\beta_e + \sqrt{\gamma_e}\, \xi_e)^2 + \beta_e^2 \xi_e^2}{1 + \xi_e^2}$ |
| in a quiet interval | $\dot\psi_j = -\omega_j \psi_j$ | $\dot\xi_e = -\kappa\, \omega_e\, \xi_e (1 - q_e \xi_e)$ |
| click of an arrival of type $e$ | $\psi \leftarrow \dfrac{\psi}{1 + \ell_e \cdot \psi / \beta_e}$ | $\xi_e \leftarrow \dfrac{\xi_e}{1 + \sqrt{\gamma_e}\, \xi_e / \beta_e}$, the others stay |
| reaction | $\psi \leftarrow \psi + G^{(3)} (\mathbf{1}_e - p)$ | $\xi \leftarrow \xi + G^{(4)} (\mathbf{1}_e - p)$ |
| latent arrivals | $\kappa s \log\big(1 + \lVert\psi\rVert^2\big)$ | $\sum_e \log \dfrac{1 + \xi_e^2}{(1 - q_e \xi_e)^2}$ |
| $\kappa$ | factor of the rates | factor of the rates and of $\omega_e$ |

One pool of mimic4 is the mimic3 model with a single mode, loading $\ell_e = \sqrt{\gamma_e}$, one participant, and no balance. mimic4 is 68 such models that meet only in the kicks.

### 3.6 A maker quoting both sides: two event types

A market with two event types shows the rules at work for a maker who quotes both sides. The two types are "the ask is lifted", after which a maker at the ask has sold, and "the bid is hit", after which a maker at the bid has bought. All numbers of this section were computed from the arrival operators of the scheme and agree with the closed rules (section 8).

**mimic3 form.** One pool with one mode of memory 1 s ($\gamma = 2$ per second). Half of its releases lift the ask and half hit the bid, with opposite signs: $Q = (1, -1)/\sqrt2$. There are $s = 10$ participants, and the background rate is 5 per second for each type, with equal background pressures, so the background is balanced. The table is $A = (+0.5, -0.5)$: a lift of the ask adds latent flow of one sign and a hit of the bid of the other.

| step | $\psi$ | ask lifted per s | bid hit per s | activity per s | directional flow per s | latent arrivals |
|---|---|---|---|---|---|---|
| calm market | 0 | 5.00 | 5.00 | 10.00 | 0 | 0 |
| the ask is lifted: the reaction | +0.500 | 12.66 | 1.34 | 14.00 | +11.31 | 2.23 |
| 50 ms without an arrival | +0.476 | 12.33 | 1.36 | 13.69 | +10.97 | 2.04 |
| next the ask is lifted again: the click | +0.284 | 9.47 | 2.03 | 11.50 | +7.44 | 0.78 |
| or next the bid is hit: the click | +1.453 | 18.39 | 5.18 | 23.57 | +13.21 | 11.35 |

In the calm market the two quotes are filled at the same pace. The click of the first lift changes nothing, and its surprise $(1, 0) - (\tfrac12, \tfrac12)$ gives the reaction $\psi = 0.5$. The latent orders then reinforce the background of lifts and offset that of hits: the ask is expected to be lifted 12.66 times per second and the bid to be hit 1.34 times. The maker who has just sold at the ask faces a flow that is expected to keep lifting the ask. Had the bid been hit first, $\psi = -0.5$ would give the mirror image, 1.34 and 12.66, with the same activity of 14.00 (Corollary 1). A quiet interval of 50 ms, which has probability 0.50 (0.69 expected arrivals), lets the latent flow fade to 0.476. If the ask is lifted again ($r = +0.67$), the arrival is read as the release of the latent orders, and $\psi$ falls to 0.284. If the bid is hit ($r = -0.67$), the arrival is read as a background event with the buying still latent, and $\psi$ rises to 1.453, which raises the expected pace of lifts to 18.39. The click applies this revision to all ten participants. If it reached only the one participant who sent the order, the rates after the lift would be 12.04 and 1.43, and after the hit 12.94 and 1.74 (Proposition 3a). The ceiling and the floor of a type are 18.66 and 1.34 per second.

**mimic4 form.** Two pools, one behind the lifts and one behind the hits, each with memory 1 s, one participant and a background rate of 5 per second ($m_e = 5$, $q_e = 3.16$). The table is $A = 0.4\, I$: an arrival of a type adds to the pool of that type.

| step | $\xi_{\text{lift}}$ | $\xi_{\text{hit}}$ | ask lifted per s | bid hit per s | activity per s | directional flow per s | latent arrivals |
|---|---|---|---|---|---|---|---|
| calm market | 0 | 0 | 5.00 | 5.00 | 10.00 | 0 | 0 |
| the ask is lifted: the kick | +0.200 | -0.200 | 6.29 | 3.86 | 10.15 | +2.43 | 1.10 |
| 50 ms without an arrival | +0.196 | -0.185 | 6.27 | 3.94 | 10.21 | +2.33 | 1.09 |
| next the ask is lifted again: the click | +0.175 | -0.185 | 6.13 | 3.94 | 10.07 | +2.19 | 0.75 |
| or next the bid is hit: the click | +0.196 | -0.209 | 6.27 | 3.82 | 10.09 | +2.45 | 1.01 |

The surprise of the lift adds $+0.2$ to the pool of lifts and $-0.2$ to the pool of hits, because a hit was expected with probability one half and did not come. During the quiet interval (probability 0.60) the pool of hits recovers faster than the pool of lifts fades, and the activity rises from 10.15 to 10.21 (Proposition 2b). The click of the next arrival changes the pool of its own type alone: after the bid is hit, the expected pace of lifts is still 6.27. The ceiling and the floor of a type are 9.32 and 2.68 per second.

The two forms differ in the three ways the table of section 1 names. One latent flow moves the pace of fills on both sides in mimic3, and each side has its own in mimic4. With ten participants the pace of lifts moves between 1.34 and 18.66 per second in mimic3, and with one participant per type between 2.68 and 9.32 in mimic4. A hit of the bid changes the forecast for the ask through the click in mimic3, and leaves it where it was in mimic4.

### 3.7 Dictionary: the physical names, the code, and the companion note

The scheme is photon counting behind a reference field of finite amplitude (homodyne counting, Wiseman and Milburn 1993), written for real amplitudes. The code, the reports of the cluster and `mimic3_mimic4_table_physical_names.md` use its physical names.

| in this note | physical name (code, reports, earlier notes) | in `mimic3_mimic4_table.md` |
|---|---|---|
| scheme | detection scheme | scheme |
| the feed, by event type | the detectors | the stream |
| an arrival of type $e$ on the feed | a click of detector $e$ | an arrival of type $e$ |
| pool of latent orders; pool of type $e$ in mimic4 | emitter; emitter $e$ | pool |
| calm, excited mode | ground state, excited mode | calm, excited mode |
| latent flow $\psi$ of mimic3 | field | pending flow |
| latent flow $\xi_e$ of mimic4 | ratio of the excited and the ground amplitude of emitter $e$ | pending flow |
| pressure | amplitude | pressure |
| background pressure $\beta_e$, background rate | reference amplitude; reference rate, "dark rate" in the reports | the same |
| loading $\ell_e$ | analyser | loading |
| release operator, arrival operator | emission operator, detector operator | the same |
| click (the revision after a book update) | state after a click (rules M6h and N5, `backaction`) | click |
| quiet interval | evolution while no detector clicks | silence |
| reaction: jump, kick | feedback (rules M6, M6c and N6) | excitation |
| participants | copies | sources |
| latent arrivals | stored arrivals (N7) | pending arrivals |
| ceiling and floor of a rate | upper and lower end of the band (N1b) | the same |

## 4. The six rows

### 4.1 State

**Proposition 1.**

(a) In mimic3 the 68 rates are functions of the latent flow of one pool, $\lambda_e(t) = \kappa\, s\, \rho_e(\psi(t))$ with $\psi \in \mathbb{R}^{18}$. The Jacobian of the rates with respect to the latent flow is a $68 \times 18$ matrix with rows

$$
\frac{\partial \lambda_e}{\partial \psi} = \frac{2 \kappa s}{1 + \lVert\psi\rVert^2} \Big[ (\beta_e + \ell_e \cdot \psi)\, \ell_e + \big(\beta_e^2 - \rho_e(\psi)\big)\, \psi \Big], \qquad \frac{\partial \lambda}{\partial \psi}\Big|_{\psi = 0} = 2 \kappa s\; \mathrm{diag}(\beta)\, Q\, \mathrm{diag}(\sqrt\gamma),
$$

of rank 18 in the calm market when no $\beta_e$ is zero. A change of one mode $\psi_j$ changes the rate of every type $e$ with $Q_{ej} \ne 0$, and the vector of 68 rates can move in at most 18 independent directions.

(b) In mimic4 the rate of type $e$ is a function of the pool of type $e$ alone,

$$
\lambda_e = \kappa \big[ \beta_e^2 + \tfrac12 \gamma_e + w_e \sin(2\theta_e - \varphi_e) \big], \qquad w_e = \sqrt{\tfrac14 \gamma_e^2 + \beta_e^2 \gamma_e}, \quad \tan\varphi_e = 1/q_e,
$$

so the Jacobian is the $68 \times 68$ diagonal matrix $\partial \lambda_e / \partial \theta_{e'} = 2 \kappa\, w_e \cos(2\theta_e - \varphi_e)\, \delta_{ee'}$. The 68 rates move independently of each other.

*Proof.* (a) Write $\rho_e = N_e / (1 + E)$ with $N_e = (\beta_e + \ell_e \cdot \psi)^2 + \beta_e^2 E$ and $E = \lVert\psi\rVert^2$. Then $\nabla N_e = 2(\beta_e + \ell_e \cdot \psi)\ell_e + 2\beta_e^2 \psi$ and $\nabla E = 2\psi$, and $\nabla \rho_e = (\nabla N_e - \rho_e \nabla E)/(1 + E)$. At $\psi = 0$ the row is $2 \kappa s \beta_e \ell_e$, and $\mathrm{diag}(\beta)\, Q\, \mathrm{diag}(\sqrt\gamma)$ has the rank of $Q$ when $\mathrm{diag}(\beta)$ is invertible. (b) With $(c_e, x_e) = (\cos\theta_e, \sin\theta_e)$, (N1) is $\beta_e^2 + \gamma_e \sin^2\theta_e + 2\beta_e \sqrt{\gamma_e} \sin\theta_e \cos\theta_e = \beta_e^2 + \tfrac12\gamma_e - \tfrac12\gamma_e \cos 2\theta_e + \beta_e \sqrt{\gamma_e} \sin 2\theta_e$, and the last two terms are $w_e \sin(2\theta_e - \varphi_e)$ with $w_e \cos\varphi_e = \beta_e \sqrt{\gamma_e}$ and $w_e \sin\varphi_e = \tfrac12 \gamma_e$. No $\theta_{e'}$ with $e' \ne e$ occurs. $\square$

**For a market maker.** mimic3 has 18 state variables for 68 rates, and mimic4 has 68. In mimic3 one estimate serves the whole book, both sides and all classes and levels. What the model keeps of a run of quotes pulled from the best ask is held in the same 18 numbers from which it reads the pace at which the bid is hit, and at any moment the event mix can change in 18 independent patterns, which the fit chooses (the columns of $\mathrm{diag}(\beta)\, Q\, \mathrm{diag}(\sqrt\gamma)$ in the calm market). In mimic4 every forecast has a state of its own: the rate at which makers add at bid level 3 changes when the latent flow of `LO_b_L3` changes and at no other time.

### 4.2 Memories

**Proposition 2.** Let $u$ be the time since the last arrival.

(a) In mimic3 every mode fades with its own constant rate, $\psi_j(u) = \psi_j e^{-\omega_j u}$, and the rate of every type is built from the same nine functions $e^{-u/\tau_j}$:

$$
\lambda_e(u) = \kappa\, s\, \frac{\big( \beta_e + \sum_j Q_{ej} \sqrt{\gamma_j}\, \psi_j e^{-\omega_j u} \big)^2 + \beta_e^2 E(u)}{1 + E(u)}, \qquad E(u) = \sum_j \psi_j^2 e^{-2\omega_j u}.
$$

No parameter of the model changes a $\tau_j$. The activity never rises during a quiet interval.

(b) In mimic4 the latent flow of type $e$ obeys $\dot\xi_e = -\kappa\, \omega_e\, \xi_e (1 - q_e \xi_e)$, with the solution

$$
\xi_e(u) = \frac{\xi_e\, e^{-\kappa \omega_e u}}{1 - q_e \xi_e \big( 1 - e^{-\kappa \omega_e u} \big)} .
$$

The rate of type $e$ is a function of the single quantity $e^{-\kappa u / \tau_e}$, and $\tau_e$ is a learned parameter of that type. The rate of a type, and the activity, can rise during a quiet interval.

*Proof.* (a) Set $\varepsilon_j(u) = \psi_j^2 e^{-2\omega_j u}$, $E = \sum_j \varepsilon_j$ and $E_\gamma = \sum_j \gamma_j \varepsilon_j$. Then $\dot\varepsilon_j = -\gamma_j \varepsilon_j$, so $\dot E = -E_\gamma$ and $\dot E_\gamma = -\sum_j \gamma_j^2 \varepsilon_j$, and by (M4)

$$
\frac{d}{du} \frac{\lambda}{\kappa s} = \frac{d}{du} \frac{E_\gamma}{1 + E} = \frac{-\big(\sum_j \gamma_j^2 \varepsilon_j\big)(1 + E) + E_\gamma^2}{(1 + E)^2} \le 0,
$$

since $E_\gamma^2 \le \big(\sum_j \gamma_j^2 \varepsilon_j\big) E$ by the Cauchy-Schwarz inequality. (b) From (N3), $\dot c_e = -\kappa \omega_e q_e x_e$ and $\dot x_e = -\kappa \omega_e x_e$, so $\dot\xi_e = (\dot x_e c_e - x_e \dot c_e)/c_e^2 = -\kappa \omega_e \xi_e + \kappa \omega_e q_e \xi_e^2$, and the stated solution is the ratio of the two lines of (N3). By (N1) the rate lies below $\kappa \beta_e^2$ exactly when $-q_e < \xi_e < 0$. For such a latent flow $\xi_e$ increases to 0, so the rate of type $e$ ends at $\kappa \beta_e^2$, above its value at the start of the quiet interval. If every type is in such a state the activity ends above its starting value. $\square$

The equation of (b) has two rest points. $\xi_e = 0$ (the calm pool) attracts. $\xi_e = 1/q_e$ repels: there the type keeps the constant rate $\kappa(\beta_e^2 + \gamma_e)$ until an arrival moves it. A latent flow above $1/q_e$ grows, passes through infinity (where $c_e = 0$) at $e^{-\kappa \omega_e u} = 1 - 1/(q_e \xi_e)$, and returns to 0 from below. This is why the code stores an angle.

**For a market maker.** In mimic3 a quiet feed can only lower the expected number of book updates per second. In mimic4 a quiet feed can raise it: a type that an earlier arrival held below its background recovers while nothing happens (the hits of the bid in section 3.6).

What the fit can adjust differs accordingly. In mimic3 the memories are given, from the resolution of the feed (1 µs) to 100 s, and the fit sets how much each type is released from each of them ($Q$) and how much each arrival adds to each of them ($A$, $C$). Quotes can therefore be pulled from the best ask within microseconds of a taker lifting it and stay more likely to be pulled for a minute, both in the same model. In mimic4 the fit sets the memory of each type, and there is one per type: the pulling of quotes from the best ask reacts over $\tau_e$ of `CO_a_L1`, whichever event it reacts to. At the starting values of the BTC run the memory of a type is its mean time between two arrivals on the training days, clipped to the range. It runs from 0.20 s for quotes added beyond level 10 on the ask side (5.0 arrivals per second) to the bound of 100 s for bid improvements of 9 and 10 ticks (under 0.01 per second), with median 1.95 s, and it is 61 s and 73 s for the two trade types. Section 6.5 gives the fitted memories by class of event.

### 4.3 Gain

**Proposition 3.**

(a) *The gain is a number of participants.* For an integer $s$, take $s$ independent participants who each follow mimic3 with gain 1, all with the latent flow $\psi$, and pool their arrivals by event type. Until the first arrival the pooled feed has the rate $\kappa s\, \rho_e(\psi)$ for type $e$, and the probability of no arrival in a gap is the $s$-th power of one participant's, so the expected arrivals are $s$ times one participant's. These are (M3h) and (M7). After an arrival of type $e$, which belongs to one of the participants, the click gives that participant the latent flow $\psi^c = \psi/(1 + r)$, and the pooled rate of type $e''$ is $\kappa \big[ \rho_{e''}(\psi^c) + (s - 1)\, \rho_{e''}(\psi) \big]$. mimic3 uses $\kappa s\, \rho_{e''}(\psi^c)$.

(b) *Range of the rates in mimic3.* With $q_e = 2 \lvert\beta_e\rvert / \lVert\ell_e\rVert$ and $\lVert\ell_e\rVert^2 = \sum_j Q_{ej}^2 \gamma_j$,

$$
\kappa\, s\, \beta_e^2 \Big( \sqrt{1 + q_e^{-2}} - q_e^{-1} \Big)^2 \le \lambda_e \le \kappa\, s\, \beta_e^2 \Big( \sqrt{1 + q_e^{-2}} + q_e^{-1} \Big)^2, \qquad \kappa s \lVert\beta\rVert^2 \le \lambda < \kappa s \big( \gamma_{\max} + \lVert\beta\rVert^2 \big),
$$

with $\gamma_{\max} = 2 \times 10^6$ per second.

(c) *Range of the rates in mimic4.* With $q_e = \sqrt{2 m_e}$,

$$
\lambda_e^\pm = \kappa \big[ \beta_e^2 + \tfrac12 \gamma_e \pm w_e \big] = \kappa\, \beta_e^2 \Big( \sqrt{1 + q_e^{-2}} \pm q_e^{-1} \Big)^2, \qquad \lambda_e^- \le \lambda_e \le \lambda_e^+, \qquad \lambda_e^+ \lambda_e^- = (\kappa \beta_e^2)^2,
$$

and $\lambda \le \sum_e \lambda_e^+$. The upper end $\lambda_e^+$ is the ceiling of type $e$. At its ceiling a type produces, in one memory $\tau_e/\kappa$,

$$
\big( \lambda_e^+ - \kappa \beta_e^2 \big)\, \frac{\tau_e}{\kappa} = 1 + \sqrt{1 + q_e^2} = 1 + \sqrt{1 + 2 m_e}
$$

arrivals more than its background alone.

*Proof.* (a) Independent participants with the same latent flow have the same rates, which add, and their probabilities of no arrival multiply (Lemma 1). The arrival applies $D_e$ to one participant and leaves the others, and the rate of type $e''$ is again a sum over participants. (b) The band of a type is Lemma 2 with $v = \ell_e$. For the total, (M4) with $0 \le \sum_j \gamma_j \psi_j^2 < \gamma_{\max} (1 + \lVert\psi\rVert^2)$. (c) Lemma 2 with $\lVert v \rVert^2 = \gamma_e$, or directly Proposition 1(b). For the last formula, $\lambda_e^+ - \kappa\beta_e^2 = \kappa \big[ \tfrac12\gamma_e + \sqrt{\tfrac14\gamma_e^2 + \beta_e^2 \gamma_e} \big]$ and $\tau_e = 2/\gamma_e$, so the product is $1 + \sqrt{1 + 4\beta_e^2/\gamma_e}$. $\square$

**For a market maker.** The gain is the size of the crowd behind the feed: $s$ identical participants who hold the same latent orders. The two ranges have the same form, and what separates them is the factor $s$ and the size of $\gamma$. In mimic3 every type is released from the 1 µs modes as well, so $\lVert\ell_e\rVert^2$ is large (between $5.0 \times 10^3$ and $2.7 \times 10^5$ per second at the starting values of the BTC run, with $\sum_e \lVert\ell_e\rVert^2 = \sum_j \gamma_j = 4.4 \times 10^6$ per second), and the band is multiplied by $s$. At the starting values of the BTC run ($s = 1{,}269$, background $s \lVert\beta\rVert^2 = 30.84$ per second, the same 0.454 per second for each of the 68 types) the ceilings of the 68 types lie between $6.3 \times 10^6$ and $3.4 \times 10^8$ per second and the ceiling of the activity is $2.54 \times 10^9$ per second. The feed holds at most one record per microsecond, $10^6$ per second, so the bound exists and never binds. In mimic4 the band of a type is set by its own two numbers $\beta_e$ and $\tau_e$. At the starting values of the BTC run (backgrounds at 0.888 of each type's rate on the training days, $\sum_e \beta_e^2 = 45.66$ per second) the ceilings are 4.00 to 4.33 times the background of the type, between 0.034 and 17.8 per second, and they sum to 182.7 per second. The floors sum to 11.4 per second. The data rate is 51.41 per second.

The last formula of (c) states the limit as a property of the order flow. The factor by which a type can rise above its background is $\lambda_e^+ / (\kappa\beta_e^2) = \big( \sqrt{1 + 1/(2m_e)} + 1/\sqrt{2m_e} \big)^2$, which is large only when the memory of the type holds few of its own background arrivals ($m_e$ small), and the number of extra arrivals within one memory is then $1 + \sqrt{1 + 2m_e}$, close to 2. A single participant can burst far above its background or react for long, and it cannot do both. For a type with a background of one arrival per minute, which is the order of the arrivals scored as trades on one side of the book, a rise by a factor of 100, to 1.7 per second, needs $m_e = 0.02$, a memory of 1.2 s, and gives 2.02 extra arrivals per memory. With a memory of 100 s the same type has $m_e = 1.67$ and a ceiling of 2.85 times its background. This is the situation of the two trade types in the fitted models (section 6.5). In mimic3 one excited mode $j$ adds less than $\kappa s \gamma_j$ to the activity, that is up to $2 \kappa s$ arrivals per memory for every memory from 1 µs to 100 s: 806 to 1,068 for the gains fitted on BTC. A crowd can produce the bursts in which the book is updated many times its mean rate, and a single participant per type cannot.

The fitted gains of the three BTC seeds are 492, 534 and 403. On ETH they are 256, 268 and 272, and on SOL 272, 253 and 253 (test-day lines of the report, section 6.7).

### 4.4 After an arrival

**Proposition 4.** Let an arrival of type $e$ find the latent flow $\psi$ (mimic3) or $\xi$ (mimic4), and let $p$ be the event mix there. The arrival changes the latent flow by

$$
\text{mimic3:} \qquad \psi^+ - \psi = -\frac{r}{1 + r}\, \psi \; + \; G^{(3)} \big( \mathbf{1}_e - p \big), \qquad r = \frac{\ell_e \cdot \psi}{\beta_e},
$$

$$
\text{mimic4:} \qquad \xi^+ - \xi = -\frac{2\, \xi_e^2}{q_e + 2\, \xi_e}\, \mathbf{1}_e \; + \; G^{(4)} \big( \mathbf{1}_e - p \big).
$$

The first term is the click and the second the reaction.

(a) In mimic3 the click is a multiple of the whole vector $\psi$. All 18 modes are multiplied by the same factor $f = 1/(1 + r)$, the direction $\psi / \lVert\psi\rVert$ is kept up to its sign, and the rate of every type $e''$ changes to

$$
\lambda_{e''} = \kappa\, s\, \frac{\big( \beta_{e''} + f\, \ell_{e''} \cdot \psi \big)^2 + \beta_{e''}^2 f^2 \lVert\psi\rVert^2}{1 + f^2 \lVert\psi\rVert^2} .
$$

(b) In mimic4 the click is a multiple of $\mathbf{1}_e$. It changes the pool of type $e$ and no other, so it leaves $\lambda_{e''}$ unchanged for every $e'' \ne e$. For a small latent flow the click changes $\xi_e$ by $-2\xi_e^2/q_e$, which is of second order.

(c) Measured against $s$ participants of whom one sent the order (Proposition 3a), the click of mimic3 changes every rate by $s$ times as much: $s\, \rho_{e''}(\psi^c) - s\, \rho_{e''}(\psi)$ in place of $\rho_{e''}(\psi^c) - \rho_{e''}(\psi)$. In mimic4 there is one participant per type, and the click is the revision that the scheme prescribes for it.

*Proof.* The two displayed lines are (M6h, M6, M6c) and (N5, N6): $\psi/(1+r) - \psi = -\frac{r}{1+r}\psi$, and $\xi_e / (1 + 2\xi_e/q_e) - \xi_e = -2\xi_e^2/(q_e + 2\xi_e)$. (a) follows by putting $f\psi$ into (M3h), (b) from Proposition 1(b), (c) from Proposition 3(a). $\square$

**For a market maker.** In the calm market both clicks do nothing ($f = 1$, and $\xi_e$ stays 0). All influence of a book update on a calm market therefore enters through the tables $A$ and $C$, in both models: it is the reaction of the market, and the update of the estimate plays no part.

The click of mimic3 has one degree of freedom, the factor $f$, read in section 3.3: an arrival that the latent orders favoured uses them up ($r > 0$), an arrival that they worked against makes them count for more ($-1 < r < 0$), and beyond the cancellation ($r < -1$) every mode changes its sign. By Corollary 1 the sign of the latent flow does not enter the activity and does enter the event mix and the directional flow. The click cannot change the mix of the 18 modes. In mimic3 this revision, which is that of one participant, is applied to the whole crowd: one order revises the latent flow of all $s$ participants as if each had sent it.

One book update shows the difference. Take a record 180 µs after the previous one in which a quote is pulled at ask level 2 and a quote is added at ask level 1. Its scored type is `LO_a_L1`.

| step | mimic3 | mimic4 |
|---|---|---|
| quiet interval of 180 µs | every mode fades by $e^{-\Delta/\tau_j}$: the 100 µs modes keep 0.165 of their value, the 1 ms modes 0.835, the 1 s modes 0.9998 | every pool by (N3): a small latent flow with a memory of 1 s keeps 0.9998 of its value |
| rates just before the arrival | 68 rates from the 18 modes (M3h), hence the event mix $p$ | 68 rates, one from each pool (N1), hence $p$ |
| click | all 18 modes times $1/(1 + r)$ with $r$ of `LO_a_L1`, so the rates of all 68 types change, those of quotes pulled on the bid and of trades included | the pool of `LO_a_L1` alone |
| reaction | $A^\top(\mathbf{1}_e - p)$ into the nine channel modes, $b \odot C^\top(\mathbf{1}_e - p)$ into the nine background modes | $\big[A^\top + \mathrm{diag}(b)\, C^\top\big](\mathbf{1}_e - p)$, one number into each of the 68 pools |
| the quote pulled at ask level 2 | enters the backbone only, and through it the kick sizes of later arrivals | the same |

The fitted models show the sizes of the two clicks (teacher-forced diagnostics on the test day, from the report of section 6.7). Over the nine mimic3 checkpoints the geometric mean of $\lvert f \rvert$ was 0.10 to 0.18, $f$ was negative at 28 to 42% of the arrivals, and the click removed 34 to 211 latent arrivals per arrival while the jump added 35 to 212. Divided by the gain, the click removed 0.13 to 0.43 latent arrivals per participant, which is the size of the click of one participant, and the model applies it to all $s$ participants. Over the nine mimic4 checkpoints the click changed the latent flow of the arriving type by a factor of geometric mean size 0.32 to 0.62, negative at 14 to 35% of the arrivals. It changed the latent arrivals by $+0.55$ to $+1.92$ per arrival, and the kicks changed them by $-0.16$ to $-1.62$.

### 4.5 Link between types

Define the response of type $e$ to an arrival of type $e'$ as the difference between the rate of $e$ at lag $u$ after the arrival and its rate at the same time had no arrival occurred, both without further arrivals. Entry $(e, e')$ of a matrix of responses answers a question that a maker asks of the feed: how much more often are quotes pulled from the best ask ($e$ = `CO_a_L1`), $u$ seconds after a taker has lifted the ask ($e'$ = `MO_a_L1`), than they would have been without that trade.

**Proposition 5.**

(a) *mimic3 has two routes from one type to another.* Without any reaction ($A = C = 0$) and with a latent flow $\psi \ne 0$, an arrival of type $e'$ changes the rate of type $e \ne e'$ through the click: the latent flow at lag $u$ is $f_{e'}\, e^{-\omega u} \odot \psi$ in place of $e^{-\omega u} \odot \psi$, with $f_{e'} = 1/(1 + \ell_{e'} \cdot \psi/\beta_{e'})$. This route has no learned table and carries one number per arriving type. The second route is the jump. From the calm market and to first order in the jump, the $68 \times 68$ matrix of responses is

$$
H^{(3)}(u) = 2 \kappa s\; \mathrm{diag}(\beta)\; Q\; \mathrm{diag}\big( \sqrt{\gamma_j}\, e^{-\omega_j u} \big)\; G^{(3)}\; \big( I - p^0 \mathbf{1}^\top \big), \qquad p^0_e = \beta_e^2 / \lVert\beta\rVert^2,
$$

with entries $H^{(3)}_{ee'}(u) = 2 \kappa s \beta_e \sum_j Q_{ej} \sqrt{\gamma_j}\, e^{-\omega_j u}\, \big[ G^{(3)} (\mathbf{1}_{e'} - p^0) \big]_j$. Its rank is at most 18 at every lag, and its columns sum to zero, $\mathbf{1}^\top H^{(3)}(u) = 0$.

(b) *mimic4 has one.* Without kicks the response of type $e$ to an arrival of type $e' \ne e$ is exactly zero for every state and every lag, and the 68 types are independent processes. With kicks the response of $e \ne e'$ is exactly the response of the pool of type $e$ to the single number $k_e = \big[ G^{(4)} (\mathbf{1}_{e'} - p) \big]_e$ added to its latent flow. From the calm market and to first order,

$$
H^{(4)}(u) = 2 \kappa\; \mathrm{diag}\big( \beta_e \sqrt{\gamma_e}\, e^{-\kappa \omega_e u} \big)\; G^{(4)}\; \big( I - p^0 \mathbf{1}^\top \big), \qquad p^0_e = \beta_e^2 \Big/ \sum_{e''} \beta_{e''}^2,
$$

with entries $H^{(4)}_{ee'}(u) = 2 \kappa \beta_e \sqrt{\gamma_e}\, e^{-\kappa \omega_e u}\, \big[ G^{(4)} (\mathbf{1}_{e'} - p^0) \big]_e$. Its rank is at most 67, and its columns do not sum to zero in general.

*Proof.* (a) The first statement is Proposition 4(a) followed by (M2). For the second, at $\psi = 0$ the click factor is 1, so the latent flow after the arrival is $g = G^{(3)}(\mathbf{1}_{e'} - p^0)$ and at lag $u$ it is $g_j e^{-\omega_j u}$. By (M3h), $\lambda_e - \kappa s \beta_e^2 = \kappa s \big[ (\ell_e \cdot \psi)^2 + 2\beta_e \ell_e \cdot \psi \big]/(1 + \lVert\psi\rVert^2) = 2 \kappa s \beta_e\, \ell_e \cdot \psi + O(\lVert g \rVert^2)$. The matrix has the factor $Q$ with 18 columns, which bounds the rank. The column sums vanish because $\sum_e \beta_e \ell_e = 0$. (b) By Proposition 4(b) the click of $e'$ does not change the pool of type $e$, and by Proposition 1(b) the rate of $e$ reads nothing else, which gives the first two statements. In the calm market the click of $e'$ leaves $\xi_{e'} = 0$, the kick gives $\xi = k$, and by Proposition 2(b) $\xi_e(u) = k_e e^{-\kappa \omega_e u} + O(k_e^2)$. By (N1), $\lambda_e - \kappa\beta_e^2 = \kappa \gamma_e q_e \xi_e + O(\xi_e^2)$ and $\gamma_e q_e = 2\beta_e \sqrt{\gamma_e}$. The matrix $I - p^0 \mathbf{1}^\top$ has the null vector $p^0$ and rank 67. $\square$

**For a market maker.** The factor $I - p^0 \mathbf{1}^\top$ is the centring. A book update acts through its surprise: a type that the model expected with probability 0.9 moves the latent flow by 0.1 of its own column of $G$ minus the expected columns of the other types. Four differences can be read off the two matrices.

- *Over time.* A response of mimic3 is a mix of the nine exponentials $e^{-u/\tau_j}$, and the mix depends on both types. A response of mimic4 is the one exponential $e^{-\kappa u/\tau_e}$ of the responding type, whichever type arrived.
- *Across types.* The $68 \times 68$ pattern of mimic3 passes through 18 modes. It is produced by 2,448 numbers ($Q$, $A$, $C$) and has rank at most 18, and fewer modes carry it as the lag grows, since a mode with $\tau_j \ll u$ has faded. The pattern of mimic4 has two free numbers for every ordered pair of types (9,248 in $A$ and $C$) and loses only the one direction that the centring removes.
- *Activity.* In mimic3 the first-order responses to an arrival sum to zero over the responding types, by the balance of the background. To first order a book update moves rate between types: the event mix changes and the number of book updates per second does not. The activity responds at second order, through $\lVert\psi\rVert^2$ in (M4). In mimic4 the activity responds at first order.
- *Directional flow.* Weighting the rows by the direction $\sigma$ gives the response of the directional flow. In mimic3 it is $\sigma^\top H^{(3)}(u) = 2 \kappa s\; w_\sigma^\top\, \mathrm{diag}\big(e^{-\omega_j u}\big)\, G^{(3)} \big( I - p^0 \mathbf{1}^\top \big)$ with $w_\sigma$ of Corollary 1, one readout vector over the 18 modes. In mimic4 it is the sum of the 24 price-moving rows of $H^{(4)}(u)$, each with the memory of its own type.

The starting values differ in the same way. The table $A$ of mimic3 starts with the direction $\sigma$ in every column, so at the start a book update writes one thing into the channel modes, its direction measured against the direction the model expected (section 3.3). The table $A$ of mimic4 starts as standard normal numbers times a unit per type and carries no direction.

### 4.6 $\kappa$ in rollouts

**Proposition 6.**

(a) In mimic3, $\kappa$ occurs only in the product $\kappa s$: in (M3h), (M4) and (M7), and nowhere in (M2) or in the arrival map. mimic3 with gain $s$ and factor $\kappa$ is the same process as mimic3 with gain $\kappa s$ and factor 1. For a given sequence of arrivals the latent flow does not depend on $\kappa$, and every rate and all expected arrivals are multiplied by $\kappa$.

(b) In mimic4, for given kick sizes $b(t_i)$, the model with factor $\kappa$ is the model with factor 1 in the time unit $1/\kappa$:

1. the latent flow after a gap $\Delta$ at factor $\kappa$ is the latent flow after a gap $\kappa\Delta$ at factor 1, the rates are $\kappa$ times the rates there, the event mix is the same, and the expected arrivals are equal;
2. the density of a stretch of $N$ arrivals satisfies $f_\kappa(t_1, \dots, t_N; e_1, \dots, e_N) = \kappa^N f_1(\kappa t_1, \dots, \kappa t_N; e_1, \dots, e_N)$, so the counting process satisfies $N_\kappa(t) \overset{d}{=} N_1(\kappa t)$;
3. the model with factor $\kappa$ is the model with factor 1 and the parameters $\tau_e/\kappa$ and $\sqrt\kappa\, \beta_e$; $m_e$, $q_e$, the click and the kicks do not change.

*Proof.* (a) By inspection of Definition 2. (b) (N3) contains $\kappa$ only in the product $\kappa u$, and (N1) and the background term of (N4) carry the factor $\kappa$. The click (N5) depends on $q_e$ and the kick (N6) on $p_i$, a ratio of rates, and neither contains $\kappa$. Statement 1 follows by induction over the arrivals. For statement 2, the density is $\prod_i \lambda_{e_i}(t_i^-) \exp(-\sum_i \Lambda_i)$, and by statement 1 each factor $\lambda_{e_i}$ at factor $\kappa$ is $\kappa$ times its value at factor 1 on the stretched times while the exponent is the same. For statement 3, replacing $\tau_e$ by $\tau_e/\kappa$ and $\beta_e$ by $\sqrt\kappa\beta_e$ multiplies $\omega_e$, $\gamma_e$ and $\beta_e^2$ by $\kappa$ and leaves $q_e$. $\square$

**For a market maker.** The two factors calibrate different things. A calibrated $\kappa > 1$ makes the market of mimic3 busier: it enlarges the crowd (the number of participants of Proposition 3a) and keeps every memory, so a product of a rate and a memory, such as the number of book updates within $\tau_j$ of a trade, changes by $\kappa$. The same $\kappa$ makes the market of mimic4 faster and changes nothing else. The model then runs on a clock that passes $\kappa$ times as fast as the wall clock: the statistics of counts in windows of length $w$ at factor $\kappa$ are those of windows of length $\kappa w$ at factor 1 (the Fano factor at 1 s under $\kappa = 1.25$ is the Fano factor at 1.25 s under $\kappa = 1$), every memory becomes $\tau_e/\kappa$, and the ratios $\lambda_e^\pm/(\kappa\beta_e^2)$ of Proposition 3(c), the event mix and the branching ratio stay as they are. A maker whose own reaction time is fixed in seconds meets the first market with unchanged horizons and the second with every horizon shortened by $\kappa$.

Statement (b) holds for given kick sizes. In a rollout the backbone reads the gaps as they are, so the kick sizes $b(t_i)$ are not rescaled with the clock. The identity is exact for the part of the kicks that comes from $A$, and for the part that comes from $C$ it holds up to the dependence of $b$ on the unit of time.

## 5. Four choices behind the six rows

| choice | mimic3 | mimic4 | rows that follow |
|---|---|---|---|
| where the latent orders are held and what they can arrive as | one pool of 18 modes behind the whole book; every type is released from it | one pool of one mode behind each type; a type is released from its own | state; after an arrival; link between types; that a type has one memory |
| number of participants | $s$, learned | 1 | gain; the size of the click |
| the memories | constants | learned | memories |
| what $\kappa$ multiplies | the rates (the number of participants) | the rates and the fading (the clock) | $\kappa$ in rollouts |

The first choice also decides the balance of the background. With 68 types released from 18 shared modes, $\sum_e \beta_e \ell_e = 0$ can hold, and then the background drops out of the path of the latent flow through a quiet interval and out of the first-order response of the activity. With one type per pool the same condition would read $\beta_e \sqrt{\gamma_e} = 0$, a type without a background or without a release. This is the origin of the term $-q_e(1 - a_e)\, x_e$ in (N3), of the non-linear fading in Proposition 2(b), and of an activity that can rise during a quiet interval.

## 6. Performance in the common run: prediction and simulated stylized facts

The propositions say how the two models differ. This section reports how the two fitted models performed in the one run that trained both in the same setting. A market maker can use such a model in two ways, and the two kinds of metric correspond to them: as a forecast of the next book update given the real feed (prediction), and as a market to quote in (simulation). All numbers come from copies of the cluster's result files (section 6.7).

### 6.1 The run and the two kinds of metric

Both models were trained on Coinbase BTC, ETH and SOL, 7 days from 2026-10-08, split by whole days: 8 to 12 Oct for training, 13 Oct for validation, 14 Oct for testing. The vocabulary of 68 types, the backbone, the loss, the optimiser, the 12 epochs and the three training seeds per coin are the same for both models, and each task uses its checkpoint with the lowest validation loss. The runs are `experiments/mimic3_7d` (finished 2026-12-03) and `experiments/mimic4_7d` (finished 2026-12-05).

- **Prediction** scores the test day in stream order with the latent flow carried from its first arrival, at $\kappa = 1$. Every book update is scored given the real updates before it.
- **Simulation** lets the model run on its own. For every checkpoint $\kappa$ is first calibrated so that simulated feeds have the activity of the validation day. Three rollout seeds then draw 32 sequences of 600 s each, after a burn-in of 900 s, by Ogata thinning. The real side is the test day cut into consecutive pieces of 600 s (108 for BTC, 124 for ETH, 143 for SOL, that is 18.0, 20.7 and 23.8 hours). Every fact is computed inside the 600 s sequences on both sides, in buckets of 1 s.

A model cell of the tables reads "mean (lowest to highest)". For prediction the mean and the range are over the three training seeds. For the stylized facts every checkpoint is first averaged over its three rollout seeds, and the mean and the range are over the checkpoints. On ETH mimic3 has two checkpoints with rollouts, because the calibration of seed 2 failed.

### 6.2 Prediction on the test day

- *NLL per arrival.* The negative log-likelihood of the test day divided by its number of arrivals, in nats. Lower is better. It is the sum of the time part, the mean of $-\log \lambda(t_i^-) + \Lambda_i$, which scores when the book is updated, and the type part, the mean of $-\log p_i(e_i)$, which scores by which event (section 2.4).
- *Type accuracy.* The share of arrivals whose scored type is the type with the highest rate at $t_i^-$.
- *KS distance of the rescaled gaps.* The Kolmogorov-Smirnov distance between the distribution of the $\Lambda_i$ and the unit exponential, which is their law under a correct model. Zero is best.
- *Mean rescaled gap.* The mean of the $\Lambda_i$, which is 1 under a correct model: on average one book update was expected per gap.
- *Error of the expected gap.* The mean absolute difference between the gap the model expects and the gap observed, in seconds.

| metric | model | BTC | ETH | SOL |
|---|---|---|---|---|
| NLL per arrival | mimic3 | -1.042 (-1.153 to -0.972) | -0.790 (-0.850 to -0.706) | -0.839 (-0.890 to -0.790) |
|  | mimic4 | -0.056 (-0.168 to 0.031) | 0.333 (0.307 to 0.359) | 0.575 (0.493 to 0.641) |
| time part | mimic3 | -4.447 (-4.483 to -4.421) | -4.443 (-4.469 to -4.415) | -4.146 (-4.157 to -4.138) |
|  | mimic4 | -3.661 (-3.987 to -3.441) | -3.245 (-3.326 to -3.169) | -3.011 (-3.242 to -2.880) |
| type part | mimic3 | 3.405 (3.330 to 3.448) | 3.653 (3.618 to 3.709) | 3.307 (3.252 to 3.348) |
|  | mimic4 | 3.604 (3.472 to 3.819) | 3.578 (3.528 to 3.633) | 3.585 (3.499 to 3.735) |
| type accuracy | mimic3 | 0.165 (0.145 to 0.175) | 0.104 (0.091 to 0.121) | 0.202 (0.192 to 0.208) |
|  | mimic4 | 0.121 (0.109 to 0.137) | 0.100 (0.090 to 0.117) | 0.131 (0.107 to 0.154) |
| KS distance of the rescaled gaps | mimic3 | 0.065 (0.063 to 0.067) | 0.058 (0.032 to 0.110) | 0.057 (0.051 to 0.063) |
|  | mimic4 | 0.449 (0.320 to 0.533) | 0.557 (0.533 to 0.585) | 0.583 (0.521 to 0.620) |
| mean rescaled gap | mimic3 | 0.948 (0.946 to 0.950) | 0.965 (0.847 to 1.062) | 0.963 (0.945 to 0.974) |
|  | mimic4 | 0.930 (0.888 to 1.002) | 0.965 (0.896 to 1.010) | 0.772 (0.723 to 0.808) |
| error of the expected gap (s) | mimic3 | 0.0216 (0.0209 to 0.0223) | 0.0266 (0.0239 to 0.0305) | 0.0434 (0.0428 to 0.0440) |
|  | mimic4 | 0.0221 (0.0208 to 0.0230) | 0.0258 (0.0246 to 0.0274) | 0.0416 (0.0408 to 0.0427) |

| mimic4 minus mimic3 | BTC | ETH | SOL |
|---|---|---|---|
| NLL per arrival | +0.986 | +1.123 | +1.414 |
| time part | +0.786 | +1.198 | +1.135 |
| type part | +0.199 | -0.075 | +0.278 |

| reference: Poisson process at the rate of the test day | BTC | ETH | SOL |
|---|---|---|---|
| arrivals per second on the test day | 62.15 | 54.65 | 37.54 |
| time part of its NLL, 1 - log(rate) | -3.130 | -3.001 | -2.625 |
| mimic3 time part below it by | 1.317 | 1.442 | 1.521 |
| mimic4 time part below it by | 0.531 | 0.244 | 0.386 |

The last table is a yardstick computed for this note: a market of background flow only, at the constant rate $\bar\lambda$ of the test day, has the time part $1 - \log \bar\lambda$. Its rate is that of the whole test day, which differs a little from the rate of the 600 s pieces in section 6.3 (62.15 against 64.2 per second on BTC).

mimic3 predicts better on every coin, by 0.99 (BTC), 1.12 (ETH) and 1.41 (SOL) nats per arrival, and the ranges over the seeds do not overlap. The difference lies in the timing of the book updates. The time part of mimic3 is lower by 0.79, 1.20 and 1.14 nats, and against the Poisson yardstick mimic3 gains 1.32 to 1.52 nats where mimic4 gains 0.24 to 0.53. The KS distance agrees: 0.06 for mimic3 on every coin and 0.45 to 0.58 for mimic4. In the type part, which scores by which event the book is updated, mimic3 is lower by 0.20 on BTC and 0.28 on SOL. On ETH mimic4 is lower by 0.075 and the ranges overlap. The type accuracy of mimic3 is higher on BTC (0.165 against 0.121) and SOL (0.202 against 0.131) and equal within the ranges on ETH (0.104 against 0.100). The error of the expected gap does not separate the models (within 5% of each other on every coin).

### 6.3 Simulated feeds: the stylized facts

A rollout carries types and times and no prices, so the return of a bucket is replaced by a proxy. $r_t$ is the number of price-moving arrivals that push the price up in bucket $t$ ($\sigma_e = +1$: the ask is lifted, the best bid is raised) minus the number that push it down ($\sigma_e = -1$: the bid is hit, the best ask is lowered). Its expectation is the integral of the directional flow $\pi$ over the bucket. The activity $a_t$ of a bucket is its number of arrivals. On the real side every arrival is reduced to its scored type first. The last column says what a fact measures for a maker who quotes in the market.

| fact | definition | what it measures for a maker |
|---|---|---|
| F0 | arrivals per second | how busy the book is |
| F1 | autocorrelation of $r$ at a lag of one bucket, and the mean absolute autocorrelation over lags 1 to 10 (white noise of the same length gives 0.0058 for the second) | whether a second of one-sided price-moving flow is followed by another on the same side |
| F2 | Hill tail index of $\lvert r \rvert$ on the largest 5% of the values (a larger index means a thinner tail; Gaussian data give 6.0) | how extreme the most one-sided seconds are |
| F3 | skewness of $r$ | whether the extreme seconds lean to one side |
| F4 | excess kurtosis of $r$ summed over blocks of 1, 2, 5, 10, 20 and 50 s | how much of the one-sided flow comes in rare large moves, by horizon |
| F5 | Fano factor of the number of arrivals in windows of the same six lengths, the variance of the count over its mean (a Poisson process gives 1) | how strongly the book updates come in bursts |
| F6 | autocorrelation of $\lvert r \rvert$ at lag 1, and its mean over lags 1 to 10 | whether seconds of heavy price-moving flow cluster |
| F7 | excess kurtosis of $r$ divided by a volatility estimated from the 20 buckets before it | the tails that remain after that clustering is taken out |
| F8 | exponent $\beta$ of a fit $\mathrm{ACF}(k) \propto k^{-\beta}$ to the autocorrelation of $\lvert r \rvert$, defined only when the first five lags lie above the noise band | how slowly that clustering dies out |
| F9 | correlation of $r_t$ with $\lvert r_{t+k} \rvert$ at $k = 1$, and its mean over $k = 1$ to 10 (leverage) | whether the direction of one second says how heavy the next will be |
| F10 | correlation of $a_t$ with $\lvert r_t \rvert$ | whether the busy seconds are the seconds of one-sided flow |
| F11 | on blocks of five buckets, the correlation of the size of a block's summed return with the summed absolute returns of the next block, minus the correlation in the reverse order | whether moves over 5 s lead the flow of single seconds more than the reverse |

**BTC** (three checkpoints per model)

| fact | real | mimic3 | mimic4 |
|---|---|---|---|
| F0 arrival rate (per s) | 64.2 | 73.6 (70.8 to 76.3) | 73.3 (70.1 to 76.1) |
| F1 ACF of r, lag 1 | 0.263 | 0.037 (0.017 to 0.070) | 0.053 (0.041 to 0.063) |
| F1 mean abs ACF of r, lags 1 to 10 | 0.086 | 0.012 (0.0074 to 0.020) | 0.012 (0.011 to 0.014) |
| F2 Hill index | 2.01 | 4.32 (4.03 to 4.55) | 5.42 (4.68 to 6.36) |
| F3 skewness | 3.01 | -0.0095 (-0.589 to 0.337) | 0.015 (-0.037 to 0.058) |
| F4 excess kurtosis, 1 s | 64.4 | 1.50 (0.972 to 2.35) | 0.251 (0.171 to 0.396) |
| F4 excess kurtosis, 2 s | 42.8 | 0.930 (0.597 to 1.55) | 0.125 (0.088 to 0.186) |
| F4 excess kurtosis, 5 s | 19.9 | 0.497 (0.302 to 0.847) | 0.035 (0.011 to 0.063) |
| F4 excess kurtosis, 10 s | 9.67 | 0.324 (0.117 to 0.534) | -0.014 (-0.023 to -0.0038) |
| F4 excess kurtosis, 20 s | 5.93 | 0.098 (-0.042 to 0.310) | 0.068 (0.049 to 0.103) |
| F4 excess kurtosis, 50 s | 2.87 | 0.0040 (-0.217 to 0.169) | 0.254 (-0.0072 to 0.463) |
| F5 Fano factor, 1 s | 59.1 | 23.3 (15.3 to 38.3) | 1.75 (1.49 to 2.13) |
| F5 Fano factor, 2 s | 78.9 | 31.9 (20.2 to 54.6) | 1.89 (1.60 to 2.32) |
| F5 Fano factor, 5 s | 114.3 | 46.5 (28.5 to 82.5) | 2.04 (1.70 to 2.56) |
| F5 Fano factor, 10 s | 152.0 | 57.8 (34.1 to 104.1) | 2.14 (1.72 to 2.72) |
| F5 Fano factor, 20 s | 204.7 | 69.1 (39.0 to 126.0) | 2.20 (1.77 to 2.83) |
| F5 Fano factor, 50 s | 312.9 | 89.6 (43.4 to 175.7) | 2.29 (1.84 to 3.05) |
| F6 ACF of abs r, lag 1 | 0.249 | 0.068 (0.030 to 0.091) | 0.0075 (0.0044 to 0.0098) |
| F6 mean ACF of abs r, lags 1 to 10 | 0.072 | 0.020 (0.0065 to 0.030) | 0.0012 (0.0007 to 0.0019) |
| F7 excess kurtosis of rescaled r | 74.9 | 1.61 (1.08 to 2.46) | 0.345 (0.258 to 0.507) |
| F8 decay exponent of ACF of abs r | 0.606 | 0.710 (defined in 3 of 9 rollouts) | not defined |
| F9 leverage, lag 1 | 0.080 | -0.010 (-0.075 to 0.025) | -0.0059 (-0.017 to 0.0005) |
| F9 mean leverage, lags 1 to 10 | 0.0069 | -0.0013 (-0.021 to 0.0099) | -0.0016 (-0.0043 to 0.0001) |
| F10 corr(activity, abs r) | 0.644 | 0.401 (0.346 to 0.445) | 0.139 (0.131 to 0.150) |
| F11 time-scale asymmetry | 0.0019 | 0.0055 (-0.0096 to 0.026) | 0.010 (0.0043 to 0.015) |

**ETH** (mimic3 two checkpoints, mimic4 three)

| fact | real | mimic3 | mimic4 |
|---|---|---|---|
| F0 arrival rate (per s) | 56.0 | 64.8 (63.1 to 66.4) | 63.4 (62.4 to 65.0) |
| F1 ACF of r, lag 1 | 0.322 | 0.0039 (0.0033 to 0.0045) | 0.041 (0.026 to 0.060) |
| F1 mean abs ACF of r, lags 1 to 10 | 0.125 | 0.0073 (0.0070 to 0.0077) | 0.011 (0.0093 to 0.012) |
| F2 Hill index | 3.23 | 4.22 (4.20 to 4.24) | 5.34 (4.06 to 6.22) |
| F3 skewness | 0.468 | -0.163 (-0.236 to -0.090) | 0.038 (-0.028 to 0.100) |
| F4 excess kurtosis, 1 s | 9.85 | 1.50 (1.42 to 1.57) | 0.217 (0.095 to 0.349) |
| F4 excess kurtosis, 2 s | 5.31 | 1.07 (1.06 to 1.08) | 0.101 (0.050 to 0.149) |
| F4 excess kurtosis, 5 s | 2.34 | 0.594 (0.457 to 0.730) | 0.0032 (-0.022 to 0.028) |
| F4 excess kurtosis, 10 s | 1.75 | 0.469 (0.460 to 0.477) | -0.032 (-0.077 to 0.012) |
| F4 excess kurtosis, 20 s | 1.74 | 0.355 (0.316 to 0.394) | -0.067 (-0.142 to -0.0057) |
| F4 excess kurtosis, 50 s | 1.12 | 0.204 (0.204 to 0.205) | 0.092 (-0.093 to 0.209) |
| F5 Fano factor, 1 s | 49.4 | 33.6 (30.9 to 36.4) | 1.31 (1.27 to 1.36) |
| F5 Fano factor, 2 s | 68.2 | 46.6 (38.0 to 55.3) | 1.38 (1.32 to 1.47) |
| F5 Fano factor, 5 s | 106.6 | 76.1 (49.7 to 102.5) | 1.45 (1.38 to 1.58) |
| F5 Fano factor, 10 s | 154.4 | 116.1 (59.0 to 173.3) | 1.50 (1.40 to 1.69) |
| F5 Fano factor, 20 s | 230.5 | 187.7 (71.6 to 303.8) | 1.54 (1.43 to 1.73) |
| F5 Fano factor, 50 s | 403.1 | 389.1 (102.6 to 675.5) | 1.60 (1.46 to 1.84) |
| F6 ACF of abs r, lag 1 | 0.291 | 0.057 (0.051 to 0.063) | 0.0053 (0.0026 to 0.011) |
| F6 mean ACF of abs r, lags 1 to 10 | 0.113 | 0.028 (0.014 to 0.043) | -0.0009 (-0.0020 to 0.0012) |
| F7 excess kurtosis of rescaled r | 11.2 | 1.49 (1.26 to 1.72) | 0.306 (0.178 to 0.426) |
| F8 decay exponent of ACF of abs r | 0.875 | 0.470 (defined in 4 of 6 rollouts) | not defined |
| F9 leverage, lag 1 | 0.085 | -0.015 (-0.021 to -0.010) | 0.0015 (-0.0051 to 0.010) |
| F9 mean leverage, lags 1 to 10 | 0.042 | -0.0065 (-0.0093 to -0.0037) | -0.0009 (-0.0022 to -0.0001) |
| F10 corr(activity, abs r) | 0.579 | 0.375 (0.352 to 0.398) | 0.099 (0.090 to 0.111) |
| F11 time-scale asymmetry | 0.0072 | -0.0013 (-0.0070 to 0.0043) | -0.0023 (-0.0087 to 0.0060) |

**SOL** (three checkpoints per model)

| fact | real | mimic3 | mimic4 |
|---|---|---|---|
| F0 arrival rate (per s) | 37.5 | 35.7 (35.4 to 36.2) | 34.8 (33.7 to 35.5) |
| F1 ACF of r, lag 1 | 0.160 | 0.0050 (0.0033 to 0.0075) | 0.023 (0.0045 to 0.052) |
| F1 mean abs ACF of r, lags 1 to 10 | 0.086 | 0.0060 (0.0053 to 0.0063) | 0.0072 (0.0059 to 0.0090) |
| F2 Hill index | 2.78 | 3.68 (3.53 to 3.79) | 6.20 (4.92 to 7.04) |
| F3 skewness | 0.271 | -0.130 (-0.331 to 0.216) | -0.121 (-0.419 to 0.088) |
| F4 excess kurtosis, 1 s | 15.6 | 2.50 (2.10 to 2.81) | 0.311 (0.288 to 0.329) |
| F4 excess kurtosis, 2 s | 8.30 | 1.46 (1.18 to 1.70) | 0.152 (0.136 to 0.182) |
| F4 excess kurtosis, 5 s | 3.43 | 0.578 (0.473 to 0.734) | 0.028 (-0.0035 to 0.080) |
| F4 excess kurtosis, 10 s | 1.66 | 0.203 (0.042 to 0.324) | 0.069 (-0.0027 to 0.140) |
| F4 excess kurtosis, 20 s | 1.13 | 0.119 (0.080 to 0.182) | -0.100 (-0.152 to -0.058) |
| F4 excess kurtosis, 50 s | 0.905 | 0.173 (0.105 to 0.295) | 0.099 (-0.241 to 0.388) |
| F5 Fano factor, 1 s | 33.3 | 30.1 (28.1 to 31.2) | 1.40 (1.28 to 1.55) |
| F5 Fano factor, 2 s | 41.3 | 34.7 (31.8 to 36.4) | 1.45 (1.30 to 1.64) |
| F5 Fano factor, 5 s | 56.3 | 42.0 (37.4 to 44.5) | 1.51 (1.37 to 1.71) |
| F5 Fano factor, 10 s | 74.4 | 47.6 (41.1 to 51.9) | 1.55 (1.39 to 1.78) |
| F5 Fano factor, 20 s | 102.1 | 53.0 (45.2 to 58.3) | 1.57 (1.41 to 1.81) |
| F5 Fano factor, 50 s | 165.2 | 60.2 (51.0 to 67.8) | 1.59 (1.42 to 1.92) |
| F6 ACF of abs r, lag 1 | 0.119 | 0.031 (0.025 to 0.037) | -0.0013 (-0.0057 to 0.0042) |
| F6 mean ACF of abs r, lags 1 to 10 | 0.041 | 0.0076 (0.0054 to 0.011) | -0.0012 (-0.0029 to 0.0003) |
| F7 excess kurtosis of rescaled r | 20.0 | 2.72 (2.28 to 3.08) | 0.422 (0.396 to 0.442) |
| F8 decay exponent of ACF of abs r | 0.458 | not defined | not defined |
| F9 leverage, lag 1 | 0.0094 | -0.0055 (-0.020 to 0.0071) | 0.0028 (-0.0001 to 0.0081) |
| F9 mean leverage, lags 1 to 10 | 0.0039 | -0.0017 (-0.0039 to 0.0016) | 0.0005 (-0.0012 to 0.0024) |
| F10 corr(activity, abs r) | 0.560 | 0.462 (0.451 to 0.472) | 0.172 (0.152 to 0.192) |
| F11 time-scale asymmetry | 0.0038 | 0.0035 (-0.0035 to 0.0092) | -0.0018 (-0.0037 to -0.0005) |

### 6.4 Distance from the real values, and diagnostics of the rollouts

A relative error is $\lvert \text{model} - \text{real} \rvert / \lvert \text{real} \rvert$, computed per rollout and then averaged as in section 6.1.

| quantity | model | BTC | ETH | SOL |
|---|---|---|---|---|
| relative error of the rate (F0) | mimic3 | 0.147 (0.104 to 0.189) | 0.157 (0.127 to 0.187) | 0.049 (0.036 to 0.057) |
|  | mimic4 | 0.143 (0.093 to 0.185) | 0.132 (0.114 to 0.162) | 0.073 (0.055 to 0.101) |
| relative error of the Fano factor, mean over the six windows | mimic3 | 0.632 (0.346 to 0.776) | 0.434 (0.301 to 0.567) | 0.331 (0.289 to 0.403) |
|  | mimic4 | 0.983 (0.978 to 0.986) | 0.987 (0.986 to 0.987) | 0.975 (0.972 to 0.977) |
| relative error of F6, lags 1 to 10 | mimic3 | 0.730 (0.585 to 0.910) | 0.750 (0.620 to 0.879) | 0.817 (0.727 to 0.869) |
|  | mimic4 | 0.983 (0.974 to 0.990) | 1.01 (0.989 to 1.02) | 1.03 (0.993 to 1.07) |
| relative error of F1, lags 1 to 10 | mimic3 | 0.863 (0.763 to 0.914) | 0.941 (0.938 to 0.944) | 0.931 (0.926 to 0.938) |
|  | mimic4 | 0.858 (0.837 to 0.872) | 0.914 (0.902 to 0.926) | 0.917 (0.896 to 0.932) |
| calibrated kappa | mimic3 | 1.22 (1.22 to 1.23) | 1.34 (1.05 to 1.63) | 1.16 (1.13 to 1.18) |
|  | mimic4 | 1.25 (1.12 to 1.32) | 1.00 (0.894 to 1.12) | 1.11 (0.946 to 1.40) |
| simulated rate over the validation-day target | mimic3 | 1.00 (0.963 to 1.04) | 1.01 (0.983 to 1.04) | 1.01 (1.00 to 1.02) |
|  | mimic4 | 0.997 (0.954 to 1.03) | 0.988 (0.972 to 1.01) | 0.985 (0.955 to 1.00) |
| arrivals triggered per arrival (branching ratio) | mimic3 | 0.811 (0.794 to 0.834) | 0.862 (0.826 to 0.898) | 0.896 (0.887 to 0.902) |
|  | mimic4 | 0.293 (0.235 to 0.406) | 0.370 (0.247 to 0.441) | 0.408 (0.289 to 0.488) |
| highest activity reached (per s) | mimic3 | 41,958 (39,068 to 44,125) | 30,131 (24,850 to 35,412) | 228,014 (122,291 to 300,171) |
|  | mimic4 | 716.8 (357.1 to 1,101) | 111.2 (94.2 to 136.6) | 148.1 (56.0 to 326.4) |
| arrivals in the first half over the second half | mimic3 | 1.01 (1.00 to 1.02) | 0.815 (0.651 to 0.978) | 1.01 (0.991 to 1.02) |
|  | mimic4 | 1.00 (1.00 to 1.00) | 1.00 (0.999 to 1.00) | 0.999 (0.998 to 1.00) |

| Fano factor, model over real | model | BTC | ETH | SOL |
|---|---|---|---|---|
| window of 1 s | mimic3 | 0.394 (0.258 to 0.649) | 0.681 (0.625 to 0.736) | 0.904 (0.844 to 0.938) |
|  | mimic4 | 0.030 (0.025 to 0.036) | 0.027 (0.026 to 0.028) | 0.042 (0.038 to 0.047) |
| window of 50 s | mimic3 | 0.287 (0.139 to 0.561) | 0.965 (0.255 to 1.68) | 0.365 (0.309 to 0.410) |
|  | mimic4 | 0.0073 (0.0059 to 0.0097) | 0.0040 (0.0036 to 0.0046) | 0.0096 (0.0086 to 0.012) |

The error of the rate is mostly the difference between two days. The rollouts are calibrated to the rate of the validation day (73.5, 64.2 and 35.3 per second) and compared with the test day (64.2, 56.0 and 37.5 per second), and both models meet their target within 5%. The arrivals triggered per arrival are the mean change of the latent arrivals at an arrival in the model's own samples (sections 3.3 and 3.4): the number of further book updates that one book update brings about on average. The highest activity is the highest value of $\lambda$ just after an arrival in the rollouts.

### 6.5 The fitted models by class of event and by memory

The diagnostics of the fitted models on the test day place the differences of section 4 in the book. All numbers of this section are at $\kappa = 1$.

**mimic4 by class of event.** For each class the tables give the fitted memories $\tau_e$ of its types (lowest to highest over the types and the three checkpoints), the number of its types whose memory sits at the upper bound of 100 s in checkpoints 1, 2 and 3, the background rate of the class (the sum of $\beta_e^2$ over its types), its ceiling (the sum of the ceilings $\lambda_e^+$ of Proposition 3c), and the ceiling divided by the arrivals per second of the class on the test day.

**BTC**

| class of event | memory (s), lowest to highest | types at the 100 s bound | background rate (per s) | ceiling (per s) | ceiling over the test-day rate |
|---|---|---|---|---|---|
| limit orders, levels 1 to 10 | 0.0069 to 23.6 | 0, 0, 0 of 20 | 12.4 (12.2 to 12.7) | 143.2 (29.8 to 319.6) | 9.70 (2.02 to 21.7) |
| cancellations, levels 1 to 10 | 0.0053 to 20.5 | 0, 0, 0 of 20 | 11.6 (10.4 to 12.5) | 388.1 (145.8 to 654.2) | 22.1 (8.30 to 37.2) |
| market orders | 100.0 to 100.0 | 2, 2, 2 of 2 | 0.034 (0.029 to 0.040) | 0.095 (0.089 to 0.105) | 3.17 (2.95 to 3.51) |
| inside-spread orders, 1 tick | 0.0094 to 3.31 | 0, 0, 0 of 2 | 1.63 (1.44 to 1.73) | 111.5 (8.65 to 216.8) | 37.2 (2.88 to 72.3) |
| inside-spread orders, 2 to 10 ticks | 100.0 to 100.0 | 18, 18, 18 of 18 | 0.228 (0.181 to 0.264) | 0.743 (0.670 to 0.799) | 1.70 (1.53 to 1.83) |
| limit orders beyond level 10 | 0.0043 to 3.60 | 0, 0, 0 of 2 | 6.69 (3.43 to 8.41) | 287.0 (22.5 to 786.5) | 22.0 (1.73 to 60.4) |
| cancellations beyond level 10 | 0.057 to 2.93 | 0, 0, 0 of 2 | 7.53 (7.01 to 8.11) | 24.9 (12.1 to 48.0) | 2.17 (1.06 to 4.19) |
| inside-spread orders, more than 10 ticks | 2.43 to 5.71 | 0, 0, 0 of 2 | 1.24 (1.08 to 1.36) | 2.98 (2.87 to 3.16) | 1.59 (1.53 to 1.68) |
| all 68 types | 0.0043 to 100.0 | 20, 20, 20 of 68 | 41.3 (37.3 to 44.0) | 958.5 (358.8 to 1,787) | 15.4 (5.77 to 28.8) |

**ETH**

| class of event | memory (s), lowest to highest | types at the 100 s bound | background rate (per s) | ceiling (per s) | ceiling over the test-day rate |
|---|---|---|---|---|---|
| limit orders, levels 1 to 10 | 1.35 to 23.9 | 0, 0, 0 of 20 | 10.6 (10.3 to 10.8) | 23.6 (23.5 to 23.7) | 1.81 (1.81 to 1.82) |
| cancellations, levels 1 to 10 | 0.027 to 30.2 | 0, 0, 0 of 20 | 11.8 (11.5 to 12.6) | 59.1 (32.2 to 101.3) | 3.46 (1.88 to 5.93) |
| market orders | 100.0 to 100.0 | 2, 2, 2 of 2 | 0.036 (0.033 to 0.039) | 0.099 (0.094 to 0.104) | 3.36 (3.20 to 3.53) |
| inside-spread orders, 1 tick | 1.70 to 4.64 | 0, 0, 0 of 2 | 1.91 (1.72 to 2.02) | 5.01 (4.29 to 5.62) | 1.52 (1.30 to 1.70) |
| inside-spread orders, 2 to 10 ticks | 25.1 to 100.0 | 9, 11, 9 of 18 | 0.650 (0.633 to 0.659) | 1.66 (1.64 to 1.67) | 3.26 (3.23 to 3.28) |
| limit orders beyond level 10 | 0.108 to 1.08 | 0, 0, 0 of 2 | 7.07 (5.59 to 8.11) | 30.2 (24.7 to 33.7) | 2.73 (2.24 to 3.05) |
| cancellations beyond level 10 | 0.308 to 2.31 | 0, 0, 0 of 2 | 6.49 (6.14 to 6.81) | 15.0 (12.8 to 18.1) | 1.73 (1.47 to 2.09) |
| inside-spread orders, more than 10 ticks | 2.65 to 17.0 | 0, 0, 0 of 2 | 0.964 (0.868 to 1.08) | 2.26 (1.95 to 2.72) | 2.24 (1.94 to 2.70) |
| all 68 types | 0.027 to 100.0 | 11, 13, 11 of 68 | 39.6 (37.5 to 42.0) | 136.9 (111.2 to 183.2) | 2.50 (2.03 to 3.35) |

**SOL**

| class of event | memory (s), lowest to highest | types at the 100 s bound | background rate (per s) | ceiling (per s) | ceiling over the test-day rate |
|---|---|---|---|---|---|
| limit orders, levels 1 to 10 | 0.678 to 65.9 | 0, 0, 0 of 20 | 5.97 (5.89 to 6.10) | 16.6 (16.0 to 16.9) | 1.48 (1.43 to 1.50) |
| cancellations, levels 1 to 10 | 0.012 to 100.0 | 2, 0, 0 of 20 | 7.16 (6.08 to 7.79) | 121.0 (25.4 to 308.7) | 7.63 (1.60 to 19.5) |
| market orders | 100.0 to 100.0 | 2, 2, 2 of 2 | 0.021 (0.018 to 0.024) | 0.076 (0.071 to 0.081) | 3.97 (3.72 to 4.26) |
| inside-spread orders, 1 tick | 0.105 to 2.24 | 0, 0, 0 of 2 | 2.53 (2.17 to 2.99) | 18.1 (10.0 to 25.9) | 3.14 (1.74 to 4.52) |
| inside-spread orders, 2 to 10 ticks | 28.6 to 100.0 | 16, 16, 15 of 18 | 0.191 (0.171 to 0.203) | 0.711 (0.654 to 0.758) | 2.22 (2.04 to 2.37) |
| limit orders beyond level 10 | 0.211 to 4.30 | 0, 0, 0 of 2 | 1.14 (0.972 to 1.24) | 6.06 (2.85 to 11.7) | 2.88 (1.35 to 5.57) |
| cancellations beyond level 10 | 3.45 to 12.8 | 0, 0, 0 of 2 | 1.57 (1.49 to 1.63) | 3.03 (2.68 to 3.49) | 1.35 (1.19 to 1.56) |
| inside-spread orders, more than 10 ticks | 100.0 to 100.0 | 2, 2, 2 of 2 | 0.0003 (0.0002 to 0.0004) | 0.041 (0.040 to 0.041) | 15.1 (15.0 to 15.1) |
| all 68 types | 0.012 to 100.0 | 22, 20, 19 of 68 | 18.6 (18.0 to 19.1) | 165.6 (72.0 to 342.2) | 4.41 (1.92 to 9.11) |

Four facts stand out for a market maker.

- *Trades.* In all nine checkpoints both trade types have their memory at the bound of 100 s. Their rate together can reach at most 0.071 to 0.105 per second, which is 2.95 to 4.26 times their rate on the test day. This is the long-memory case of section 4.3: $m_e$ is 0.77 to 2.23, and the ceiling of each type is 2.50 to 4.38 times its background. In the market of mimic4 the pace at which the best quotes are traded against can never run far ahead of its average.
- *Large quote improvements.* The improvements of 2 to 10 ticks sit at the bound in 18 of 18 types on BTC, 9 to 11 on ETH and 15 or 16 on SOL, and their ceiling is 1.53 to 3.28 times their test-day rate. The types at the bound are the rare ones (on BTC the 20 types at the bound are 0.75% of the arrivals), and the clamp of the memory has no gradient beyond the bound.
- *Quote improvements of one tick*, which are 56 to 94% of the price-moving arrivals, have memories of 0.0094 to 4.64 s. Their ceiling is 2.9 to 72 times their test-day rate on BTC, 1.3 to 1.7 times on ETH and 1.7 to 4.5 times on SOL.
- *Few types can burst.* A memory under 0.1 s occurs in 5, 6 and 3 types of the three BTC checkpoints, in 0, 0 and 1 on ETH and in 3, 0 and 0 on SOL. They are quotes pulled at levels 1 and 2 and beyond level 10, quotes added at the best ask and beyond level 10, and bid improvements of one tick, and they carry most of the ceiling of the activity: in BTC checkpoint 1 the five types with the shortest memories (0.0043 to 0.0080 s) have ceilings of 250 to 472 per second, together 1,703 of the 1,787 per second.

**Background flow and reaction flow.** The share of reaction flow is the part of the summed expected arrivals of the test day that lies above the background, that is the share of the book updates that the model attributes to the feed before them.

| test day, per checkpoint | model | BTC | ETH | SOL |
|---|---|---|---|---|
| background rate (per s) | mimic3 | 11.5 (10.1 to 12.2) | 6.30 (5.58 to 6.86) | 3.21 (3.10 to 3.38) |
|  | mimic4 | 41.3 (37.3 to 44.0) | 39.6 (37.5 to 42.0) | 18.6 (18.0 to 19.1) |
| share of reaction flow in the expected arrivals | mimic3 | 0.805 (0.792 to 0.829) | 0.879 (0.852 to 0.896) | 0.911 (0.905 to 0.915) |
|  | mimic4 | 0.280 (0.203 to 0.401) | 0.246 (0.143 to 0.306) | 0.358 (0.336 to 0.371) |

mimic3 describes a market that mostly responds to its own feed: it attributes 79 to 92% of the book updates of the test day to the feed before them. mimic4 attributes 14 to 40% and leaves the rest to the background.

**mimic3 by memory.** The first table gives the direction that the fitted table $A$ writes into each channel mode, the mean over the 24 price-moving types of $\sigma_e A_{ej}/\alpha$, which is 1 at the start (section 3.3). The second gives the share of the fading of $\lVert\psi\rVert^2$ between the arrivals of the test day that takes place in the two modes of each memory. By (M4) the release $\gamma_j \psi_j^2$ of a mode is its contribution to the numerator of the reaction flow.

| memory | 1 µs | 10 µs | 100 µs | 1 ms | 10 ms | 100 ms | 1 s | 10 s | 100 s |
|---|---|---|---|---|---|---|---|---|---|
| direction written by A over its start, BTC | -0.0019 (-0.0076 to 0.0046) | 0.074 (0.046 to 0.120) | 0.219 (0.175 to 0.282) | 1.12 (0.953 to 1.24) | 1.60 (1.40 to 1.83) | 0.630 (0.567 to 0.705) | 0.828 (0.791 to 0.885) | 1.03 (0.938 to 1.13) | 1.16 (1.13 to 1.22) |
| direction written by A over its start, ETH | 0.023 (0.0022 to 0.050) | 0.188 (0.151 to 0.249) | 0.304 (0.243 to 0.368) | 0.792 (0.505 to 1.28) | 0.941 (0.665 to 1.26) | 0.544 (0.465 to 0.608) | 0.688 (0.649 to 0.751) | 0.999 (0.977 to 1.01) | 1.20 (1.14 to 1.24) |
| direction written by A over its start, SOL | 0.375 (0.366 to 0.380) | 0.599 (0.588 to 0.622) | 0.638 (0.613 to 0.672) | 0.740 (0.698 to 0.768) | 0.881 (0.826 to 0.963) | 0.783 (0.687 to 0.838) | 0.880 (0.840 to 0.926) | 0.987 (0.951 to 1.01) | 1.09 (1.08 to 1.11) |

| memory | 1 µs | 10 µs | 100 µs | 1 ms | 10 ms | 100 ms | 1 s | 10 s | 100 s |
|---|---|---|---|---|---|---|---|---|---|
| share of the released squared state, BTC | 0.0000 (0.0000 to 0.0000) | 0.0000 (0.0000 to 0.0000) | 0.0000 (0.0000 to 0.0001) | 0.029 (0.011 to 0.060) | 0.468 (0.219 to 0.619) | 0.088 (0.011 to 0.190) | 0.268 (0.047 to 0.642) | 0.050 (0.0049 to 0.126) | 0.096 (0.048 to 0.186) |
| share of the released squared state, ETH | 0.0000 (0.0000 to 0.0000) | 0.0000 (0.0000 to 0.0000) | 0.0000 (0.0000 to 0.0000) | 0.0011 (0.0008 to 0.0014) | 0.343 (0.077 to 0.477) | 0.265 (0.102 to 0.357) | 0.025 (0.0095 to 0.046) | 0.098 (0.057 to 0.180) | 0.267 (0.061 to 0.620) |
| share of the released squared state, SOL | 0.0000 (0.0000 to 0.0000) | 0.0000 (0.0000 to 0.0000) | 0.0000 (0.0000 to 0.0000) | 0.0012 (0.0000 to 0.0035) | 0.099 (0.0009 to 0.247) | 0.200 (0.0006 to 0.478) | 0.343 (0.018 to 0.975) | 0.018 (0.010 to 0.024) | 0.338 (0.0024 to 0.779) |

After the fit the channel modes of 1 ms to 100 s still receive the direction of a price-moving arrival, at 0.465 to 1.83 times the starting size, so they remain measures of the order-flow imbalance at these six memories. In the modes of 1 µs to 100 µs the direction has shrunk to less than 0.37 of its start on BTC and ETH and to 0.37 to 0.67 on SOL. The same three memories release under 0.01% of the squared state in every checkpoint (largest value $8.6 \times 10^{-5}$): the fitted models make almost no use of the memories below the mean gap between two book updates. The six memories from 1 ms to 100 s carry the released state in proportions that differ from seed to seed. On SOL the 1 s modes release 98% in checkpoint 3 and under 4% in the other two.

### 6.6 What the comparison shows

- **Prediction.** mimic3 is ahead by 0.99 to 1.41 nats per arrival. The timing of the book updates accounts for 80% of the difference on BTC and SOL and for all of it on ETH (section 6.2).
- **Bursts of book updates.** mimic3 is closer to the real value in 18, 18 and 19 of the 24 rows of the BTC, ETH and SOL tables in which both models are defined. On each coin the ranges of the two models over their checkpoints do not overlap in 15 of these rows. Thirteen of them are the same on all three coins: the six windows of the Fano factor, the excess kurtosis at 1, 2 and 5 s, both rows of F6, F7 and F10. The rollouts of mimic4 are close to a Poisson process, a market of background flow. Their Fano factor is 1.3 to 2.3 at every window, against 33 to 403 in the data, which is 3 to 4% of the real value at 1 s and under 1% at 50 s. mimic3 reaches 39, 68 and 90% of the real value at 1 s and 29, 97 and 37% at 50 s.
- **Tails and clustering of the price-moving flow.** The excess kurtosis of $r$ at 1 s is 64.4, 9.85 and 15.6 in the data, 1.5 to 2.5 in mimic3 and 0.2 to 0.3 in mimic4. The Hill index of mimic4 (5.3 to 6.2) is close to the 6.0 of Gaussian data, and its autocorrelation of $\lvert r \rvert$ is at zero (lag 1: 0.0075, 0.0053, $-0.0013$ against 0.249, 0.291, 0.119 in the data and 0.068, 0.057, 0.031 in mimic3).
- **Where mimic4 is closer.** mimic4 is closer in 6, 6 and 5 rows. On every coin these include the two rows of F1 (lag 1: 0.053, 0.041, 0.023 against 0.263, 0.322, 0.160 in the data and 0.037, 0.0039, 0.0050 in mimic3), the skewness and the leverage at lag 1. The others are the rate on BTC and ETH, where the two models differ by at most 1.4 arrivals per second, the kurtosis at 50 s on BTC, and the mean leverage on ETH and SOL. In the rows of F1, F3 and F9 both models are far from the real value. The ranges are apart only on ETH, where mimic3 has two checkpoints.
- **What neither model reproduces.** The persistence of the direction of the price-moving flow (F1), its skewness (F3), the leverage (F9) and the size of the tails (F4, F7). The decay exponent F8 is defined in no rollout of mimic4 and in 7 of 24 rollouts of mimic3.

**As a market to quote in.** Three of these results bear on a maker who would be placed in a simulated feed.

- *Bursts.* In the market of mimic4 the book is updated almost evenly in time. A maker there would never meet the bursts of the real feed, in which the count of book updates in a second has 33 to 59 times the variance of a Poisson count. The market of mimic3 has such bursts, at 39 to 90% of their real size at 1 s.
- *One-sided flow.* On the real feed a second of price-moving flow to one side tends to be followed by another on the same side (lag-1 autocorrelation 0.16 to 0.32). In both simulated markets the direction of one second says almost nothing about the next (0.004 to 0.053). The runs of one-sided flow that fill a maker on one side and then move against her are therefore largely missing from both.
- *Extreme seconds.* The most one-sided seconds of the real feed are far heavier than those of either model (excess kurtosis at 1 s of 9.9 to 64 against 1.5 to 2.5 and 0.2 to 0.3).

The diagnostics connect these results to section 4. The highest activity a rollout of mimic4 reached is 56 to 1,101 per second, and in mimic3 it is 24,850 to 300,171 per second. For the fitted mimic4 models the ceiling of the activity (Proposition 3c, last rows of the tables of section 6.5) is 359 to 1,787 per second on BTC, 111 to 183 on ETH and 72 to 342 on SOL, at test-day rates of 62.2, 54.7 and 37.5 per second: in five of the nine checkpoints the book of mimic4 can never be updated more than 3.4 times as often as on average. The ceilings of the price-moving types point the same way. Trades and quote improvements of 2 to 10 ticks cannot exceed 1.5 to 4.3 times their test-day rate in any checkpoint, and quote improvements of one tick cannot exceed 1.3 to 4.5 times theirs on ETH and SOL. A count whose rate stays inside such a band cannot cluster strongly, which is consistent with a return proxy that has nearly Gaussian tails and no clustering of its size in mimic4 (F2, F4, F6). An arrival of mimic4 brings about 0.29 to 0.41 later arrivals and one of mimic3 0.81 to 0.90, and on the test day mimic4 attributes 14 to 40% of the book updates to the feed before them where mimic3 attributes 79 to 92%. As a rough guide, a linear self-exciting process with branching ratio $n$ has the Fano factor $1/(1-n)^2$ at long windows, which is 2.0 to 2.9 for the first range and 28 to 92 for the second. Neither model is linear, but the measured values at 50 s (1.6 to 2.3 and 60 to 389) have these orders.

Four qualifications apply to the comparison.

- It compares the two models as this run trained them. The validation loss of mimic4 was still falling at epoch 12 in all nine tasks (section 7.4 of `mimic3_mimic4_models.md`).
- The memories of mimic4 started at each type's own inter-arrival time (0.20 s to 100 s on BTC), which was my choice. In a three-epoch test on SOL seed 1 the validation loss per window after epoch 1 was 947 with that start and 323 with every memory started at 0.01 s (same section of that note). Part of the difference in the tables therefore belongs to the start. No full run with another start exists.
- The rollouts of mimic3 on ETH rest on seeds 1 and 3, and those of seed 1 are not stationary: the first half of its sequences holds 0.65 times the arrivals of the second half. Its Fano factor of 676 at 50 s contains that trend and raises the ETH mean of mimic3 at the long windows.
- A range is over three checkpoints, or two. It shows the spread between training seeds and is no test of significance.

### 6.7 Sources

The tables are printed by `python3 physics_spec/mimic3_mimic4_results_tables.py` from the files in `physics_spec/mimic3_mimic4_results/`:

- `ALL_REPORTS_mimic4_7d.txt`, the report `experiments/mimic4_7d/ALL_REPORTS.txt` of the cluster (written 2026-12-05 10:27 GMT), which holds the prediction rows and the test-day diagnostics of both models, including the background rates and the per-memory lines of mimic3;
- `mimic3_7d/` and `mimic4_7d/`, the result file `stylized_facts_*.json` of every rollout (51 used, and one diagnostic rollout of mimic3 ETH seed 2 that is left out);
- `channel_lines_mimic4_7d.txt`, the diagnostics lines of the mimic4 training logs on the test day, which hold the count of every scored type (the table of section 2.2) and the memory, the background rate and the band of every type (section 6.5).

The files were copied from the cluster on 2026-12-07. The cluster could not be reached on 2026-12-09, so they were not compared with it again.

## 7. What the propositions do not cover

- They concern the models as defined. The numerical floors of the code are left out: $10^{-12}$ inside every type rate, and $\lvert 1 + r \rvert \ge 10^{-6}$ in the click of mimic3.
- The backbone enters only through the kick sizes $b(t_i)$, which are taken as given.
- The market-making words of sections 2.5 and 3.1 are a reading of the rules. Background flow, latent orders, pools and participants are objects of the models. The data do not identify them with groups of traders, and no statement of this note claims that they do. The models of Glosten and Milgrom and of Easley and O'Hara are named as counterparts of two rules; the scheme was not derived from them and has no asset value and no informed trader.
- The models see times and types and hold no book (section 2.3). They contain no quote of the market maker herself and no effect of her orders on the feed. A quoting strategy cannot be run against a simulated feed as it is, because the feed has no prices, no sizes and no queues, and the return of section 6.3 is a count of price-moving arrivals by direction.
- An arrival is its scored type. A trade that shares a record with a quote added or pulled at levels 1 to 10 is not an arrival of a trade type, so the trade types of sections 2.2 and 6.5 are the 0.05% of the arrivals scored as such, and their rate is at most the rate at which the best quotes are traded against.
- The first-order matrices of Proposition 5 hold near the calm market. Away from it the exact statements of Propositions 4 and 5 apply, and in fitted mimic3 models the click is far from small (section 4.4).
- The propositions do not say which model fits or simulates the data better. Section 6 reports that for one run, with the qualifications of section 6.6.
- The numbers of sections 3, 4 and 8 that describe starting values were computed for this note from the configurations of the BTC runs, and those of section 3.6 from the two-type example. The fitted gains (section 4.3), the click statistics (section 4.4) and every number of sections 2.2, 2.7 and 6 come from the copies of the cluster's result files (section 6.7).

## 8. Numerical checks of the propositions

`python3 physics_spec/mimic3_mimic4_table_checks.py` builds both models from the configurations of the cluster tasks `btc/mimic3-s1` and `btc/mimic4-s1` (`mimic3_btc_s1_config.json`, `mimic4_btc_s1_config.json`, next to the script), calls the decoders' own functions, and writes `mimic3_mimic4_table_checks.json`. It runs on the CPU in double precision in a few seconds. Each check was run on the starting values and on a second version in which the learned quantities were moved away from their starting values ($A$ of mimic3 random, $\beta$ and $\tau_e$ perturbed, $s = 450$). The table gives the larger deviation of the two.

| statement | check | result |
|---|---|---|
| (D1) to (D4), mimic3 | the four rules with the 68 arrival operators on $\mathbb{R}^{19}$, by matrix exponentials, against the decoder's rates (M3h), click (M6h), fading (M2) and expected arrivals (M7) | $2 \times 10^{-11}$ relative; $9 \times 10^{-16}$; $2 \times 10^{-10}$; $4 \times 10^{-10}$ relative |
| (D1) to (D4), mimic4 | the same with the 68 arrival operators on $\mathbb{R}^{2}$, against (N1), (N5), (N3), (N4) | $1.4 \times 10^{-9}$ relative; $6 \times 10^{-15}$; $2 \times 10^{-11}$; $4 \times 10^{-10}$ relative |
| Lemma 1 | generator of (D3) plus its transpose against $-\sum_e D_e^\top D_e$; $\sum_e \beta_e L_e$ of mimic3 over the generator | $7 \times 10^{-16}$ relative; $4 \times 10^{-21}$ |
| (S) | $\max_j \lvert \sum_e \beta_e \ell_{ej} \rvert$; $\sum_e \lambda_e$ against (M4) | $9 \times 10^{-15}$; $6 \times 10^{-16}$ relative |
| (M7), (N4) | closed forms against a quadrature of the activity through a quiet interval, gaps from $10^{-4}$ to $3 \times 10^{3}$ s (mimic3) and $10^{-3}$ to 200 s (mimic4); against the decoders | $3 \times 10^{-15}$ and $5 \times 10^{-10}$ relative; $3 \times 10^{-9}$ and $3 \times 10^{-14}$ relative |
| latent arrivals | $s \log(1 + \lVert\psi\rVert^2)$ against the quadrature of the activity above the background over 3,000 s; fall of $N_e$ over a gap against the arrivals above the background; $\sum_e N_e$ against the decoder | $6 \times 10^{-10}$ relative; $3 \times 10^{-13}$; $3 \times 10^{-15}$ relative |
| Corollary 1 | activity at $\psi$ and at $-\psi$; difference of the type rates against $4 s \beta_e\, \ell_e \cdot \psi / (1 + \lVert\psi\rVert^2)$; directional flow against the quadratic form | $3 \times 10^{-16}$; $1.4 \times 10^{-12}$; $1 \times 10^{-16}$ relative |
| (U) | 300 arrivals: latent flow against the weighted sum of the past surprises; at the starting values, channel modes against $\alpha$ times the weighted signed flow | $9 \times 10^{-15}$; $9 \times 10^{-15}$ relative |
| section 3.6 | every number of the two-type market, from the arrival operators by matrix exponentials and from the closed rules | agree within $10^{-10}$ |
| Prop. 1(a) | Jacobian at $\psi = 0$ against $2 s\, \mathrm{diag}(\beta) Q\, \mathrm{diag}(\sqrt\gamma)$; its rank at 0 and at a random latent flow | equal; 18 and 18 |
| Prop. 1(b) | off-diagonal entries of $\partial\lambda/\partial\theta$; its rank | exactly 0; 68 |
| Prop. 2(a) | largest rise of $\lambda$ between grid points, 400 random latent flows, 700 lags from $10^{-8}$ to $10^{3}$ s | 0 (the rate of a single type rose somewhere for 20% of the pairs of latent flow and type) |
| Prop. 2(b) | closed form of $\xi_e(u)$ against the decoder's path | $5 \times 10^{-12}$ |
| Prop. 2(b) | activity through a quiet interval, 400 random states | not monotone in all 400; with every $\xi_e = -0.5$ it rises from 11.4 to 45.66 per second (starting values) |
| Lemma 2 | eigenvalues of $D_e^\top D_e$ on $\mathbb{R}^{19}$ against $\mu_\pm$ and $\beta_e^2$ | $2 \times 10^{-15}$ relative |
| Prop. 3(a) | two participants by Kronecker products: pooled rates before and after an arrival; change of rate in mimic3 over the change of the pooled participants | $1 \times 10^{-15}$ and $3 \times 10^{-15}$ relative; 2.000 |
| Prop. 3(b) | 20,000 random latent flows inside the type bands | all inside |
| Prop. 3(c) | band against a search over 200,001 angles; $\lambda_e^+ \lambda_e^- = \beta_e^4$; arrivals per memory against $1 + \sqrt{1 + q_e^2}$; $q_e^2$ against $2 \beta_e^2 \tau_e$ | $5 \times 10^{-8}$; $2 \times 10^{-14}$; $4 \times 10^{-16}$; $4 \times 10^{-16}$ relative |
| Prop. 4(a) | click factor across the 18 modes; against $1/(1+r)$; types whose rate changed, for each of the 68 arriving types | spread $2 \times 10^{-13}$; $7 \times 10^{-15}$; 68 of 68 |
| Prop. 4(b) | tables set to zero: change of the other 67 pools; of the other 67 rates; own pool against the formula | $2 \times 10^{-16}$; $9 \times 10^{-16}$ relative; $2 \times 10^{-14}$ |
| Prop. 4 | latent flow after an arrival against click plus reaction, both models | $1 \times 10^{-14}$; $2 \times 10^{-14}$ |
| Prop. 5(a) | $H^{(3)}(u)$ against the decoder at lags 0, 1 ms, 1 s (tables scaled by $10^{-9}$) | within $4 \times 10^{-6}$ relative |
| Prop. 5(a) | rank of $H^{(3)}$ at lags 0, 1 ms, 1 s; column sums over the largest entry | 18, 14, 8; $2 \times 10^{-15}$ |
| Prop. 5(b) | $H^{(4)}(u)$ against the decoder at the same lags | within $1.2 \times 10^{-6}$ relative |
| Prop. 5(b) | rank of $H^{(4)}$ at the three lags; column sums over the largest entry | 67, 67, 67; 1.1 to 2.9 |
| Prop. 6(a) | 600 arrivals, $\kappa = 1.7$: latent flow with gain $s$ against gain $\kappa s$; rates and expected arrivals | identical; $4 \times 10^{-16}$ relative |
| Prop. 6(b) | 600 arrivals, $\kappa = 1.7$: latent flows, rates, expected arrivals against factor 1 at gaps $\kappa\Delta_i$; log-likelihood difference minus $N \log\kappa$ | $2 \times 10^{-11}$; $4 \times 10^{-10}$; $5 \times 10^{-15}$; $4 \times 10^{-10}$ |
| Prop. 6(b)3 | the model with $\tau_e/\kappa$, $\sqrt\kappa\beta_e$ at factor 1 | rates within $2 \times 10^{-10}$ relative |

Two results depend on the variant. The ranks 18, 14, 8 of $H^{(3)}$ are those of the second version. At the starting values they are 10, 8, 5, because $A$ starts with nine equal columns and so has rank 1. The numerical rank counts singular values above $10^{-9}$ of the largest, and it falls with the lag because the modes with $\tau_j \ll u$ have faded below that threshold. The second check of (U) applies to the starting values only, where $A = \alpha\, \sigma \mathbf{1}^\top$. One further number of the run is worth recording: in the check of Proposition 6(a) the latent flows of mimic3 at gaps $\kappa\Delta_i$ differ from those at gaps $\Delta_i$ by their own size or more, as expected for a model whose memories do not change with $\kappa$.
