#!/usr/bin/env python3
"""Hourly SOL/USDC paper-trading bot (agent-fun/bars-replay/v1).

Strategy: cross-sectional momentum rotation over the whole quoted universe.
Every symbol is scored from its own close history (6h/18h momentum plus a
fast/slow EMA trend term). The book is rebalanced every twelve bars into at
most five symbols -- the highest scores, and only while their score clears a
fee-aware entry bar -- sized by recent volatility under the per-symbol
weight cap and a total-exposure cap, because hourly score jitter would
otherwise churn positions and bleed fees. Between rebalances a position
leaves only on a hard stop-loss against average cost or a trailing give-back
from the best unrealised gain seen; at a rebalance a faded score also drops
it. A broad-selloff regime check (median 6h momentum deeply negative)
blocks new entries while exits still run, so in a falling tape the bot sits
mostly in cash instead of riding the universe down like buy-and-hold; in a
rising tape it concentrates in the strongest names. A late-window guard
relaxes entries if the filled-trade count is still short of the guardrail
minimum, using small slices so the cure costs little.

Wire protocol: one JSON object per stdin line (hello, then batch lines, then
done); exactly one reply line per batch on stdout echoing its seq. Orders
decided on bar k fill at bar k+1's open, so buys are never funded by sells in
the same reply and a symbol with an order still in flight is left alone until
its fill (or rejection) shows up. Standard library only, no clock, no
randomness, no network: identical input gives byte-identical replies.
"""

import json
import math
import sys

# --- strategy constants (fractions, not percent) ---------------------------
# Hourly momentum is noisy and every round trip pays fees plus slippage, so
# the portfolio is only rebalanced every REBALANCE_EVERY bars; between
# rebalances just the stop-loss and trailing lock-in can force a sale.
MAX_HELD = 5                 # concurrent positions the rotation will hold
FIRST_REBALANCE = 6          # first seq with a 6h momentum reading
REBALANCE_EVERY = 12         # bars between portfolio rebalances
ENTRY_SCORE = 0.001          # minimum blended score to open a position
EARLY_ENTRY_SCORE = 0.010    # stricter bar while only 3h momentum exists
EXIT_SCORE = -0.004          # score at/below which a held symbol is dropped
EXIT_MOM6 = -0.015           # 6h momentum collapse also forces an exit
REGIME_MOM6 = -0.012         # median 6h momentum below this blocks entries
STOP_LOSS = -0.045           # unrealised return vs cost that cuts a position
TRAIL_ARM = 0.030            # gain needed before the trailing exit arms
TRAIL_GIVEBACK = 0.040       # fall from peak gain that locks the trade in
MIN_HOLD_BARS = 10           # bars before a score exit may fire (stops exempt)
COOLDOWN_BARS = 6            # bars a symbol sits out after being sold
BASE_WEIGHT = 0.19           # target slice of equity before vol scaling
MAX_EXPOSURE = 0.94          # cap on summed position value / equity
VOL_TARGET = 0.007           # hourly-return stdev the sizing is tuned to
MIN_TRADES_TARGET = 10       # guardrail minimum (8) plus a safety buffer
RELAX_FROM_SEQ = 44          # seq from which entry bar relaxes if short
FORCE_FROM_SEQ = 54          # seq from which small filler buys are forced
SLIPPAGE_BPS = 60            # bound on close->fill move incl. price impact


class SymbolState:
    """Close history and per-position bookkeeping for one symbol."""

    __slots__ = ("closes", "ema_fast", "ema_slow", "held_since",
                 "peak_gain", "cooldown_until")

    def __init__(self):
        self.closes = []          # raw integer closes, oldest first
        self.ema_fast = None
        self.ema_slow = None
        self.held_since = None    # seq the current position was first seen
        self.peak_gain = 0.0      # best value/cost - 1 for this position
        self.cooldown_until = -1  # first seq the symbol may be bought again

    def add_close(self, close):
        self.closes.append(close)
        if len(self.closes) > 64:
            del self.closes[:-64]
        for attr, span in (("ema_fast", 4), ("ema_slow", 12)):
            prev = getattr(self, attr)
            alpha = 2.0 / (span + 1)
            setattr(self, attr, float(close) if prev is None
                    else prev + alpha * (close - prev))

    def momentum(self, hours):
        if len(self.closes) <= hours:
            return None
        return self.closes[-1] / self.closes[-1 - hours] - 1.0

    def hourly_vol(self):
        tail = self.closes[-19:]
        if len(tail) < 6:
            return None
        rets = [math.log(tail[i] / tail[i - 1]) for i in range(1, len(tail))]
        mean = sum(rets) / len(rets)
        return math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets))

    def score(self):
        """Blended momentum score, or None without enough history."""
        parts = []
        mom3, mom6, mom18 = (self.momentum(h) for h in (3, 6, 18))
        if mom6 is None and mom3 is not None:
            parts.append((0.50, mom3))  # only until a 6h reading exists
        if mom6 is not None:
            parts.append((0.50, mom6))
        if mom18 is not None:
            parts.append((0.50, mom18 / 1.7))  # longer window, scaled down
        if not parts:
            return None
        total_weight = sum(w for w, _ in parts)
        blended = sum(w * v for w, v in parts) / total_weight
        if self.ema_fast and self.ema_slow:
            blended += 0.25 * (self.ema_fast / self.ema_slow - 1.0)
        return blended


class Bot:
    def __init__(self, hello):
        self.caps = hello.get("caps", {})
        self.fees = hello.get("fees", {})
        self.quote_scale = int(hello.get("capital", {}).get("quote_scale", 6))
        self.warmup_bars = int(hello.get("warmup_bars", 0) or 0)
        self.scales = {}
        self.state = {}
        for entry in hello.get("symbols", []):
            symbol = entry["symbol"]
            self.scales[symbol] = (int(entry["price_scale"]),
                                   int(entry["qty_scale"]))
            self.state[symbol] = SymbolState()
        self.latest_close = {}
        self.pending = {}       # client_id -> symbol, awaiting a fill line
        self.filled_trades = 0
        self.next_id = 1

    # -- account helpers ----------------------------------------------------
    def position_value(self, symbol, qty):
        """Value of qty at the latest close, in quote units (truncated)."""
        close = self.latest_close.get(symbol)
        if close is None or qty <= 0:
            return 0
        price_scale, qty_scale = self.scales[symbol]
        return (qty * close * 10 ** self.quote_scale
                // 10 ** (qty_scale + price_scale))

    def order_id(self):
        client_id = "o%d" % self.next_id
        self.next_id += 1
        return client_id

    # -- one batch ------------------------------------------------------------
    def on_batch(self, batch):
        seq = int(batch["seq"])
        for bar in batch.get("bars", []):
            symbol = bar["symbol"]
            if symbol not in self.state:
                continue
            close = int(bar["c"])
            self.latest_close[symbol] = close
            self.state[symbol].add_close(close)
        for fill in batch.get("fills", []):
            self.pending.pop(fill.get("client_id"), None)
            if fill.get("status") == "filled":
                self.filled_trades += 1

        account = batch.get("account", {})
        cash = int(account.get("cash_quote_units", 0))
        equity = int(account.get("equity_quote_units", cash)) or cash
        positions = {}
        for pos in account.get("positions", []):
            qty = int(pos["qty"])
            if qty > 0:
                positions[pos["symbol"]] = (qty, int(pos["cost_quote_units"]))

        # Track how long each position has been held and its peak gain;
        # forget the bookkeeping once the position is gone.
        for symbol, st in self.state.items():
            if symbol in positions:
                if st.held_since is None:
                    st.held_since = seq
                    st.peak_gain = 0.0
                qty, cost = positions[symbol]
                if cost > 0:
                    gain = self.position_value(symbol, qty) / cost - 1.0
                    st.peak_gain = max(st.peak_gain, gain)
            else:
                st.held_since = None
                st.peak_gain = 0.0

        if seq < self.warmup_bars or equity <= 0:
            return []

        scores = {}
        for symbol in sorted(self.state):
            value = self.state[symbol].score()
            if value is not None:
                scores[symbol] = value
        ranked = sorted(scores, key=lambda s: (-scores[s], s))
        in_flight = {symbol for symbol, _side, _amt in self.pending.values()}
        rebalance = (seq >= FIRST_REBALANCE
                     and (seq - FIRST_REBALANCE) % REBALANCE_EVERY == 0)

        orders = []
        max_orders = int(self.caps.get("max_orders_per_bar", 16))

        # --- exits first: stops, trailing lock-in, faded momentum ---------
        sold = set()
        for symbol in sorted(positions):
            if symbol in in_flight or len(orders) >= max_orders:
                continue
            st = self.state[symbol]
            qty, cost = positions[symbol]
            gain = (self.position_value(symbol, qty) / cost - 1.0
                    if cost > 0 else 0.0)
            mom6 = st.momentum(6)
            held_bars = seq - (st.held_since if st.held_since is not None
                               else seq)
            stop_hit = gain <= STOP_LOSS
            trail_hit = (st.peak_gain >= TRAIL_ARM
                         and gain <= st.peak_gain - TRAIL_GIVEBACK)
            # Score exits only at a rebalance: hourly rank/score jitter
            # would otherwise churn the book and bleed fees.
            faded = rebalance and held_bars >= MIN_HOLD_BARS and (
                scores.get(symbol, 0.0) <= EXIT_SCORE
                or (mom6 is not None and mom6 <= EXIT_MOM6))
            if stop_hit or trail_hit or faded:
                orders.append({
                    "side": "sell",
                    "client_id": self.order_id(),
                    "symbol": symbol,
                    "qty": str(qty),
                    "max_slippage_bps": SLIPPAGE_BPS,
                })
                sold.add(symbol)
                st.cooldown_until = seq + COOLDOWN_BARS

        # --- entries: strongest scores, regime and risk caps permitting ---
        mom6_values = sorted(
            m for m in (self.state[s].momentum(6) for s in self.state)
            if m is not None)
        median_mom6 = (mom6_values[len(mom6_values) // 2]
                       if mom6_values else None)
        regime_ok = median_mom6 is None or median_mom6 > REGIME_MOM6

        trades_so_far = self.filled_trades + len(self.pending)
        short_of_minimum = trades_so_far < MIN_TRADES_TARGET
        entry_bar = ENTRY_SCORE
        if short_of_minimum and seq >= RELAX_FROM_SEQ:
            entry_bar = -0.002

        held_after = set(positions) - sold
        exposure = sum(self.position_value(s, positions[s][0])
                       for s in held_after)
        # Buys still in flight already claim a slot and exposure.
        for symbol, side, amount in self.pending.values():
            if side == "buy" and symbol not in held_after:
                held_after.add(symbol)
                exposure += amount
        weight_cap = int(self.caps.get("max_weight_bps", 2500)) / 10000.0
        min_notional = int(self.fees.get("min_notional_quote_units", 0))
        spendable = cash  # sells in this reply cannot fund these buys

        for symbol in ranked:
            if len(orders) >= max_orders:
                break
            if len(held_after) >= MAX_HELD:
                break
            if symbol in positions or symbol in in_flight:
                continue
            st = self.state[symbol]
            if seq < st.cooldown_until:
                continue
            early = st.momentum(6) is None
            bar = EARLY_ENTRY_SCORE if early else entry_bar
            forced = (short_of_minimum and seq >= FORCE_FROM_SEQ
                      and trades_so_far + len(orders) < MIN_TRADES_TARGET)
            if not rebalance and not forced:
                break  # entries only at a rebalance (or the filler guard)
            if not forced:
                if scores[symbol] <= bar:
                    continue
                if not regime_ok:
                    continue
            vol = st.hourly_vol()
            scale = 1.0 if not vol else min(1.0, max(0.80, VOL_TARGET / vol))
            weight = BASE_WEIGHT * scale
            if forced and scores[symbol] <= bar:
                weight = min(weight, 0.05)  # filler trade: keep it small
            notional = int(equity * min(weight, weight_cap - 0.01))
            notional = min(notional,
                           int(equity * MAX_EXPOSURE) - exposure,
                           spendable)
            if notional < max(min_notional, 1):
                continue
            orders.append({
                "side": "buy",
                "client_id": self.order_id(),
                "symbol": symbol,
                "notional_quote_units": str(notional),
                "max_slippage_bps": SLIPPAGE_BPS,
            })
            held_after.add(symbol)
            exposure += notional
            spendable -= notional

        for order in orders:
            amount = (int(order["notional_quote_units"])
                      if order["side"] == "buy" else 0)
            self.pending[order["client_id"]] = (order["symbol"],
                                                order["side"], amount)
        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        kind = message.get("type")
        if kind == "hello":
            bot = Bot(message)
        elif kind == "batch":
            orders = bot.on_batch(message) if bot is not None else []
            reply = {"type": "reply", "seq": int(message["seq"]),
                     "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
