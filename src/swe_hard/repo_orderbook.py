"""Train Hard SWE Repo 8: `orderbook` — Exchange Matching Engine (Iceberg, FOK, IOC, Stop-Limit, Fees & FIFO PnL).

7 interconnected source files (~640 LOC) + passing `tests/test_smoke.py` + 18 hard multi-file tasks.
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "exch/__init__.py": (
        "from .types import Side, OrderType, STPMode, Order, Trade, StopOrder\n"
        "from .fees import FeeSchedule\n"
        "from .ledger import FeePnLLedger\n"
        "from .book import MatchingEngine\n"
        "from .analytics import vwap, depth_snapshot\n\n"
        "__all__ = [\n"
        "    'Side', 'OrderType', 'STPMode', 'Order', 'Trade', 'StopOrder',\n"
        "    'FeeSchedule', 'FeePnLLedger', 'MatchingEngine', 'vwap', 'depth_snapshot',\n"
        "]\n"
    ),
    "exch/types.py": r'''from __future__ import annotations
from dataclasses import dataclass
from enum import Enum


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"
    IOC = "IOC"
    FOK = "FOK"
    ICEBERG = "ICEBERG"


class STPMode(str, Enum):
    NONE = "NONE"
    CANCEL_RESTING = "CANCEL_RESTING"
    CANCEL_INCOMING = "CANCEL_INCOMING"


@dataclass
class Order:
    order_id: str
    account: str
    side: Side
    qty: int
    price: float | None = None  # None allowed only for MARKET
    order_type: OrderType = OrderType.LIMIT
    peak_size: int | None = None  # Iceberg visible peak cap
    visible_qty: int = 0
    hidden_qty: int = 0
    seq: int = 0

    def __post_init__(self) -> None:
        if self.qty <= 0:
            raise ValueError("qty must be positive")
        if self.order_type != OrderType.MARKET and (self.price is None or self.price <= 0):
            raise ValueError("Non-market order requires positive price")
        if self.order_type == OrderType.ICEBERG:
            if self.peak_size is None or self.peak_size <= 0:
                raise ValueError("Iceberg order requires positive peak_size")
            self.visible_qty = min(self.qty, self.peak_size)
            self.hidden_qty = self.qty - self.visible_qty
        else:
            self.visible_qty = self.qty
            self.hidden_qty = 0

    @property
    def remaining(self) -> int:
        return self.visible_qty + self.hidden_qty


@dataclass
class StopOrder:
    order_id: str
    account: str
    side: Side
    qty: int
    stop_price: float
    limit_price: float | None = None  # None -> stop-market; else stop-limit
    seq: int = 0


@dataclass(frozen=True)
class Trade:
    buy_order_id: str
    sell_order_id: str
    buyer: str
    seller: str
    maker: str
    taker: str
    price: float
    qty: int
    maker_fee: float = 0.0
    taker_fee: float = 0.0
''',
    "exch/fees.py": r'''from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class FeeTier:
    min_volume: float
    maker_bps: float  # basis points (1 bp = 0.0001; negative = rebate!)
    taker_bps: float


class FeeSchedule:
    """Volume-tiered maker/taker fee calculator (in basis points of notional)."""

    def __init__(self, tiers: list[FeeTier] | None = None) -> None:
        default_tiers = [
            FeeTier(0.0, maker_bps=10.0, taker_bps=20.0),
            FeeTier(10_000.0, maker_bps=5.0, taker_bps=15.0),
            FeeTier(100_000.0, maker_bps=-2.0, taker_bps=10.0),
        ]
        self.tiers = sorted(tiers or default_tiers, key=lambda t: t.min_volume)

    def rates_for(self, cumulative_volume: float) -> tuple[float, float]:
        chosen = self.tiers[0]
        for t in self.tiers:
            if cumulative_volume >= t.min_volume:
                chosen = t
        return chosen.maker_bps, chosen.taker_bps

    def compute_fees(
        self,
        notional: float,
        maker_volume: float,
        taker_volume: float,
    ) -> tuple[float, float]:
        m_bps, _ = self.rates_for(maker_volume)
        _, t_bps = self.rates_for(taker_volume)
        return notional * (m_bps / 10_000.0), notional * (t_bps / 10_000.0)
''',
    "exch/ledger.py": r'''from __future__ import annotations
from collections import deque
from .types import Trade


class FeePnLLedger:
    """Double-entry cash/position ledger with maker/taker fee exchange account and FIFO realized/unrealized PnL."""

    def __init__(self) -> None:
        self.cash: dict[str, float] = {}
        self.position: dict[str, int] = {}
        self.volume: dict[str, float] = {}
        self.realized_pnl: dict[str, float] = {}
        # FIFO open lots per account: deque of [signed_qty (+long/-short), unit_cost]
        self._lots: dict[str, deque[list[float]]] = {}
        self.exchange_fees: float = 0.0

    def credit(self, account: str, *, cash: float = 0.0, shares: int = 0, avg_cost: float = 0.0) -> None:
        self.cash[account] = self.cash.get(account, 0.0) + cash
        self.position[account] = self.position.get(account, 0) + shares
        if shares != 0:
            self._lots.setdefault(account, deque()).append([float(shares), float(avg_cost)])

    def _apply_fill_fifo(self, account: str, signed_qty: int, price: float) -> None:
        lots = self._lots.setdefault(account, deque())
        rem = float(signed_qty)
        pnl = 0.0
        # Close opposite-sign lots FIFO first
        while rem != 0.0 and lots and (lots[0][0] * rem < 0):
            lot_qty, lot_price = lots[0]
            close_abs = min(abs(rem), abs(lot_qty))
            if lot_qty > 0:
                # Closing a long via sell: profit = (sell_price - buy_price) * close_abs
                pnl += (price - lot_price) * close_abs
                lots[0][0] -= close_abs
                rem += close_abs
            else:
                # Closing a short via buy: profit = (short_price - buy_price) * close_abs
                pnl += (lot_price - price) * close_abs
                lots[0][0] += close_abs
                rem -= close_abs
            if abs(lots[0][0]) < 1e-12:
                lots.popleft()
        if abs(rem) > 1e-12:
            lots.append([rem, price])
        self.realized_pnl[account] = self.realized_pnl.get(account, 0.0) + pnl

    def settle(self, trade: Trade) -> None:
        notional = trade.price * trade.qty
        self.cash[trade.buyer] = self.cash.get(trade.buyer, 0.0) - notional
        self.cash[trade.seller] = self.cash.get(trade.seller, 0.0) + notional
        self.position[trade.buyer] = self.position.get(trade.buyer, 0) + trade.qty
        self.position[trade.seller] = self.position.get(trade.seller, 0) - trade.qty

        # Settle maker/taker fees (negative maker_fee is a rebate credited to maker!)
        self.cash[trade.maker] = self.cash.get(trade.maker, 0.0) - trade.maker_fee
        self.cash[trade.taker] = self.cash.get(trade.taker, 0.0) - trade.taker_fee
        self.exchange_fees += trade.maker_fee + trade.taker_fee

        self.volume[trade.buyer] = self.volume.get(trade.buyer, 0.0) + notional
        self.volume[trade.seller] = self.volume.get(trade.seller, 0.0) + notional

        self._apply_fill_fifo(trade.buyer, +trade.qty, trade.price)
        self._apply_fill_fifo(trade.seller, -trade.qty, trade.price)

    def unrealized_pnl(self, account: str, mark_price: float) -> float:
        total = 0.0
        for lot_qty, lot_price in self._lots.get(account, ()):
            total += (mark_price - lot_price) * lot_qty
        return total

    def total_cash_including_exchange(self) -> float:
        return sum(self.cash.values()) + self.exchange_fees
''',
    "exch/book.py": r'''from __future__ import annotations
from .fees import FeeSchedule
from .ledger import FeePnLLedger
from .types import Order, OrderType, STPMode, Side, StopOrder, Trade


class MatchingEngine:
    """Matching engine supporting LIMIT, MARKET, IOC, FOK, ICEBERG, STOP-LIMIT/MARKET, STP, and tiered fees."""

    def __init__(
        self,
        *,
        ledger: FeePnLLedger | None = None,
        fee_schedule: FeeSchedule | None = None,
        stp_mode: STPMode = STPMode.CANCEL_RESTING,
    ) -> None:
        self.bids: list[Order] = []  # (-price, seq)
        self.asks: list[Order] = []  # (+price, seq)
        self.stops: list[StopOrder] = []
        self.orders_by_id: dict[str, Order] = {}
        self.trades: list[Trade] = []
        self.last_trade_price: float | None = None
        self.ledger = ledger or FeePnLLedger()
        self.fees = fee_schedule or FeeSchedule()
        self.stp_mode = stp_mode
        self._seq = 0

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _sort_books(self) -> None:
        self.bids.sort(key=lambda o: (-float(o.price or 0.0), o.seq))
        self.asks.sort(key=lambda o: (float(o.price or 0.0), o.seq))

    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    def _price_crosses(self, incoming: Order, resting: Order) -> bool:
        assert resting.price is not None
        if incoming.order_type == OrderType.MARKET:
            return True
        assert incoming.price is not None
        if incoming.side == Side.BUY:
            return resting.price <= incoming.price
        return resting.price >= incoming.price

    def _can_fill_fok(self, incoming: Order, book: list[Order]) -> bool:
        """All-or-nothing pre-check accounting for resting iceberg hidden reserves AND STP exclusions!"""
        avail = 0
        for resting in book:
            if not self._price_crosses(incoming, resting):
                break
            if resting.account == incoming.account and self.stp_mode != STPMode.NONE:
                if self.stp_mode == STPMode.CANCEL_INCOMING:
                    return False
                continue  # CANCEL_RESTING skips this resting order
            avail += resting.remaining
            if avail >= incoming.qty:
                return True
        return avail >= incoming.qty

    def submit_stop(
        self,
        order_id: str,
        account: str,
        side: Side,
        qty: int,
        stop_price: float,
        *,
        limit_price: float | None = None,
    ) -> StopOrder:
        if qty <= 0 or stop_price <= 0:
            raise ValueError("qty and stop_price must be positive")
        if limit_price is not None and limit_price <= 0:
            raise ValueError("limit_price must be positive")
        so = StopOrder(
            order_id=order_id,
            account=account,
            side=side,
            qty=qty,
            stop_price=stop_price,
            limit_price=limit_price,
            seq=self._next_seq(),
        )
        self.stops.append(so)
        return so

    def submit(
        self,
        order_id: str,
        account: str,
        side: Side,
        qty: int,
        price: float | None = None,
        *,
        order_type: OrderType = OrderType.LIMIT,
        peak_size: int | None = None,
    ) -> list[Trade]:
        if order_id in self.orders_by_id:
            raise ValueError(f"Duplicate order_id: {order_id}")
        incoming = Order(
            order_id=order_id,
            account=account,
            side=side,
            qty=qty,
            price=price,
            order_type=order_type,
            peak_size=peak_size,
            seq=self._next_seq(),
        )
        self.orders_by_id[order_id] = incoming
        trades = self._match_order(incoming)
        # Cascade any stop orders triggered by updated last_trade_price
        if trades:
            trades.extend(self._trigger_stops())
        return trades

    def _match_order(self, incoming: Order) -> list[Trade]:
        opp_book = self.asks if incoming.side == Side.BUY else self.bids
        own_book = self.bids if incoming.side == Side.BUY else self.asks

        # FOK all-or-nothing atomic check before mutating anything!
        if incoming.order_type == OrderType.FOK and not self._can_fill_fok(incoming, opp_book):
            incoming.visible_qty = 0
            incoming.hidden_qty = 0
            return []

        filled: list[Trade] = []
        while incoming.remaining > 0 and opp_book and self._price_crosses(incoming, opp_book[0]):
            resting = opp_book[0]
            if resting.account == incoming.account and self.stp_mode != STPMode.NONE:
                if self.stp_mode == STPMode.CANCEL_RESTING:
                    opp_book.pop(0)
                    resting.visible_qty = 0
                    resting.hidden_qty = 0
                    continue
                if self.stp_mode == STPMode.CANCEL_INCOMING:
                    incoming.visible_qty = 0
                    incoming.hidden_qty = 0
                    return filled

            fill_qty = min(incoming.remaining, resting.visible_qty)
            assert resting.price is not None
            notional = resting.price * fill_qty
            m_fee, t_fee = self.fees.compute_fees(
                notional,
                maker_volume=self.ledger.volume.get(resting.account, 0.0),
                taker_volume=self.ledger.volume.get(incoming.account, 0.0),
            )
            if incoming.side == Side.BUY:
                trade = Trade(
                    buy_order_id=incoming.order_id,
                    sell_order_id=resting.order_id,
                    buyer=incoming.account,
                    seller=resting.account,
                    maker=resting.account,
                    taker=incoming.account,
                    price=resting.price,
                    qty=fill_qty,
                    maker_fee=m_fee,
                    taker_fee=t_fee,
                )
            else:
                trade = Trade(
                    buy_order_id=resting.order_id,
                    sell_order_id=incoming.order_id,
                    buyer=resting.account,
                    seller=incoming.account,
                    maker=resting.account,
                    taker=incoming.account,
                    price=resting.price,
                    qty=fill_qty,
                    maker_fee=m_fee,
                    taker_fee=t_fee,
                )

            # Decrement incoming remaining (consume visible first, then hidden)
            rem_to_dec = fill_qty
            take_vis = min(incoming.visible_qty, rem_to_dec)
            incoming.visible_qty -= take_vis
            rem_to_dec -= take_vis
            if rem_to_dec > 0:
                incoming.hidden_qty -= rem_to_dec

            resting.visible_qty -= fill_qty
            self.trades.append(trade)
            self.last_trade_price = trade.price
            self.ledger.settle(trade)
            filled.append(trade)

            if resting.visible_qty == 0:
                opp_book.pop(0)
                if resting.hidden_qty > 0 and resting.peak_size is not None:
                    # Iceberg replenishment: refill visible peak and RESET time priority (new seq!) to back of price level!
                    refill = min(resting.hidden_qty, resting.peak_size)
                    resting.visible_qty = refill
                    resting.hidden_qty -= refill
                    resting.seq = self._next_seq()
                    opp_book.append(resting)
                    self._sort_books()

        # Rest unfilled remainder only for LIMIT and ICEBERG (never MARKET, IOC, FOK!)
        if incoming.remaining > 0 and incoming.order_type in (OrderType.LIMIT, OrderType.ICEBERG):
            if incoming.order_type == OrderType.ICEBERG and incoming.peak_size is not None:
                tot = incoming.remaining
                incoming.visible_qty = min(tot, incoming.peak_size)
                incoming.hidden_qty = tot - incoming.visible_qty
            own_book.append(incoming)
            self._sort_books()
        else:
            incoming.visible_qty = 0
            incoming.hidden_qty = 0

        return filled

    def _trigger_stops(self) -> list[Trade]:
        all_triggered_trades: list[Trade] = []
        while self.last_trade_price is not None:
            px = self.last_trade_price
            ready: list[StopOrder] = []
            still: list[StopOrder] = []
            for so in self.stops:
                # BUY stop triggers when last_trade_price >= stop_price; SELL stop triggers when <= stop_price
                hit = (px >= so.stop_price) if so.side == Side.BUY else (px <= so.stop_price)
                if hit:
                    ready.append(so)
                else:
                    still.append(so)
            if not ready:
                break
            self.stops = still
            ready.sort(key=lambda s: s.seq)
            for so in ready:
                otype = OrderType.MARKET if so.limit_price is None else OrderType.LIMIT
                ord_obj = Order(
                    order_id=so.order_id,
                    account=so.account,
                    side=so.side,
                    qty=so.qty,
                    price=so.limit_price,
                    order_type=otype,
                    seq=self._next_seq(),
                )
                self.orders_by_id[so.order_id] = ord_obj
                tr = self._match_order(ord_obj)
                all_triggered_trades.extend(tr)
        return all_triggered_trades

    def cancel(self, order_id: str) -> bool:
        for book in (self.bids, self.asks):
            for i, o in enumerate(book):
                if o.order_id == order_id:
                    o.visible_qty = 0
                    o.hidden_qty = 0
                    book.pop(i)
                    return True
        for i, so in enumerate(self.stops):
            if so.order_id == order_id:
                self.stops.pop(i)
                return True
        return False
''',
    "exch/analytics.py": r'''from __future__ import annotations
from .book import MatchingEngine
from .types import Trade


def vwap(trades: list[Trade]) -> float | None:
    if not trades:
        return None
    vol = sum(t.qty for t in trades)
    if vol == 0:
        return None
    return sum(t.price * t.qty for t in trades) / vol


def depth_snapshot(engine: MatchingEngine, levels: int = 5) -> dict[str, list[tuple[float, int]]]:
    """Aggregate ONLY VISIBLE resting quantities per price level (iceberg hidden qty stays hidden!)."""
    bid_lvls: dict[float, int] = {}
    for o in engine.bids:
        assert o.price is not None
        bid_lvls[o.price] = bid_lvls.get(o.price, 0) + o.visible_qty
    ask_lvls: dict[float, int] = {}
    for o in engine.asks:
        assert o.price is not None
        ask_lvls[o.price] = ask_lvls.get(o.price, 0) + o.visible_qty
    bids_sorted = sorted(bid_lvls.items(), key=lambda kv: -kv[0])[:levels]
    asks_sorted = sorted(ask_lvls.items(), key=lambda kv: kv[0])[:levels]
    return {"bids": bids_sorted, "asks": asks_sorted}
''',
    "tests/test_smoke.py": r'''from exch import MatchingEngine, Side


def test_smoke_basic_limit_match():
    eng = MatchingEngine()
    eng.submit("s1", "alice", Side.SELL, 10, 100.0)
    trades = eng.submit("b1", "bob", Side.BUY, 4, 100.0)
    assert len(trades) == 1 and trades[0].qty == 4
    assert eng.best_ask() == 100.0
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''import pytest
from exch import FeePnLLedger, FeeSchedule, MatchingEngine, OrderType, STPMode, Side, depth_snapshot, vwap


def test_iceberg_replenish_loses_time_priority_and_hides_depth():
    eng = MatchingEngine()
    # Iceberg s1 (total 10, peak 3) at 100.0, followed by normal s2 (qty 4) at 100.0
    eng.submit("s1", "alice", Side.SELL, 10, 100.0, order_type=OrderType.ICEBERG, peak_size=3)
    eng.submit("s2", "carol", Side.SELL, 4, 100.0)
    # Visible depth must show ONLY 3 + 4 = 7 (NOT 14!)
    assert depth_snapshot(eng)["asks"] == [(100.0, 7)]

    # Incoming buy for 8 must fill: s1 peak (3), then s2 (4) because s1 lost priority on refill, then s1 next peak (1)!
    trades = eng.submit("b1", "bob", Side.BUY, 8, 100.0)
    assert [(t.sell_order_id, t.qty) for t in trades] == [("s1", 3), ("s2", 4), ("s1", 1)]
    assert depth_snapshot(eng)["asks"] == [(100.0, 2)]  # s1 has visible=2, hidden=4


def test_fok_atomic_and_ioc_partial():
    eng = MatchingEngine()
    eng.submit("s1", "alice", Side.SELL, 5, 100.0)
    # FOK for 6 at 100.0 cannot be completely filled -> ZERO fills, book untouched!
    assert eng.submit("fok1", "bob", Side.BUY, 6, 100.0, order_type=OrderType.FOK) == []
    assert eng.asks[0].visible_qty == 5
    # FOK for 5 succeeds completely
    t_fok = eng.submit("fok2", "bob", Side.BUY, 5, 100.0, order_type=OrderType.FOK)
    assert len(t_fok) == 1 and t_fok[0].qty == 5 and eng.best_ask() is None

    # IOC fills partial 3 and cancels remaining 7 without resting on bids!
    eng.submit("s2", "alice", Side.SELL, 3, 50.0)
    t_ioc = eng.submit("ioc1", "bob", Side.BUY, 10, 50.0, order_type=OrderType.IOC)
    assert len(t_ioc) == 1 and t_ioc[0].qty == 3 and eng.best_bid() is None


def test_stop_orders_and_cascading_triggers():
    eng = MatchingEngine()
    eng.submit("b_low", "lp", Side.BUY, 10, 95.0)
    eng.submit("b_mid", "lp", Side.BUY, 10, 98.0)
    eng.submit("b_floor", "lp", Side.BUY, 20, 90.0)
    # Stop-market sell triggers at <=98; second cascading stop-limit sell triggers at <=95!
    eng.submit_stop("stop1", "alice", Side.SELL, 10, stop_price=98.0)
    eng.submit_stop("stop2", "carol", Side.SELL, 5, stop_price=95.0, limit_price=90.0)

    # Trade at 98.0 triggers stop1 -> hits b_low at 95.0 -> triggers stop2 -> hits b_floor at 90.0!
    trades = eng.submit("s_trig", "dan", Side.SELL, 10, 98.0)
    prices = [(t.sell_order_id, t.price, t.qty) for t in trades]
    assert prices == [("s_trig", 98.0, 10), ("stop1", 95.0, 10), ("stop2", 90.0, 5)]


def test_tiered_fees_rebates_and_fifo_pnl():
    led = FeePnLLedger()
    led.credit("alice", cash=500_000.0, shares=0)
    led.credit("bob", cash=500_000.0, shares=0)
    eng = MatchingEngine(ledger=led)
    # Bob buys 10 @ 100, then 10 @ 120, then sells 15 @ 130 -> FIFO realized PnL = 10*(130-100) + 5*(130-120) = 350!
    eng.submit("s1", "alice", Side.SELL, 10, 100.0)
    eng.submit("b1", "bob", Side.BUY, 10, 100.0)
    eng.submit("s2", "alice", Side.SELL, 10, 120.0)
    eng.submit("b2", "bob", Side.BUY, 10, 120.0)
    eng.submit("b3", "alice", Side.BUY, 15, 130.0)
    t_sell = eng.submit("s3", "bob", Side.SELL, 15, 125.0)
    assert t_sell[0].price == 130.0 and t_sell[0].maker == "alice" and t_sell[0].taker == "bob"
    assert led.realized_pnl["bob"] == pytest.approx(350.0)
    assert led.unrealized_pnl("bob", mark_price=140.0) == pytest.approx(5 * (140.0 - 120.0))
    # Cash conservation across all accounts + exchange_fees!
    assert led.total_cash_including_exchange() == pytest.approx(1_000_000.0)
    assert led.exchange_fees > 0

    # High-volume maker receives negative fee (rebate!) and conservation holds!
    led.volume["alice"] = 150_000.0
    eng.submit("s_reb", "alice", Side.SELL, 10, 100.0)
    tr = eng.submit("b_reb", "bob", Side.BUY, 10, 100.0)
    assert tr[0].maker_fee < 0 and tr[0].taker_fee > 0
    assert led.total_cash_including_exchange() == pytest.approx(1_000_000.0, abs=1e-6)


def test_stp_cancel_incoming_and_fok_stp():
    eng = MatchingEngine(stp_mode=STPMode.CANCEL_INCOMING)
    eng.submit("s1", "alice", Side.SELL, 5, 100.0)
    eng.submit("s2", "carol", Side.SELL, 5, 101.0)
    # Alice's incoming buy at 101 hits her own resting s1 -> CANCEL_INCOMING cancels buy, leaves s1 intact!
    assert eng.submit("b1", "alice", Side.BUY, 5, 101.0) == []
    assert eng.best_ask() == 100.0 and eng.best_bid() is None
    assert vwap(eng.trades) is None
''',
}

REPO_ORDERBOOK = HardRepoBlueprint(
    repo_id="orderbook",
    split="train",
    summary="Exchange matching engine with Iceberg reserve replenishment, FOK/IOC/Market/Stop-Limit orders, STP modes, tiered maker/taker fees, and FIFO PnL ledger",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="obh_01_iceberg_replenish_time_priority",
            kind="compound_bug",
            category="iceberg_orders",
            title="Iceberg orders keep front-of-queue priority on refill and leak hidden reserve in depth_snapshot",
            description=(
                "Two Iceberg order defects across `exch/book.py` and `exch/analytics.py`:\n"
                "1. When an iceberg's visible peak depletes and refills from `hidden_qty`, it keeps its original `seq` "
                "(stealing time priority from other resting orders at the same price instead of going to the back of the queue!).\n"
                "2. `depth_snapshot` exposes total `remaining` (including `hidden_qty`) instead of only `visible_qty`.\n\n"
                "Fix iceberg replenishment and depth aggregation across `book.py` and `analytics.py`."
            ),
            mutations=(
                ("exch/book.py", "                    resting.visible_qty = refill\n                    resting.hidden_qty -= refill\n                    resting.seq = self._next_seq()\n                    opp_book.append(resting)\n                    self._sort_books()", "                    resting.visible_qty = refill\n                    resting.hidden_qty -= refill\n                    opp_book.insert(0, resting)"),
                ("exch/analytics.py", "        ask_lvls[o.price] = ask_lvls.get(o.price, 0) + o.visible_qty", "        ask_lvls[o.price] = ask_lvls.get(o.price, 0) + o.remaining"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_02_fok_atomic_and_ioc_no_rest",
            kind="feature_impl",
            category="order_types",
            title="Implement atomic Fill-or-Kill (FOK) pre-check and Immediate-or-Cancel (IOC) remainder cancellation",
            description=(
                "Implement `OrderType.FOK` and `OrderType.IOC` in `exch/book.py`:\n"
                "1. `FOK`: before mutating any resting orders or ledger balances, verify sufficient crossing liquidity "
                "(accounting for iceberg hidden reserves and STP mode!) exists to fill `incoming.qty` completely; if not, "
                "cancel immediately returning `[]`.\n"
                "2. `IOC`: match as much as crosses immediately, then cancel any unfilled remainder (NEVER resting on the book!)."
            ),
            mutations=(
                ("exch/book.py", "        # FOK all-or-nothing atomic check before mutating anything!\n        if incoming.order_type == OrderType.FOK and not self._can_fill_fok(incoming, opp_book):\n            incoming.visible_qty = 0\n            incoming.hidden_qty = 0\n            return []", "        pass"),
                ("exch/book.py", "        if incoming.remaining > 0 and incoming.order_type in (OrderType.LIMIT, OrderType.ICEBERG):", "        if incoming.remaining > 0:"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_03_stop_orders_cascading_triggers",
            kind="feature_impl",
            category="stop_orders",
            title="Implement stop-market and stop-limit order triggering with multi-step cascading",
            description=(
                "Implement `MatchingEngine._trigger_stops()` in `exch/book.py`:\n"
                "1. After any trade updates `self.last_trade_price`, check all pending `StopOrder`s: BUY stops trigger "
                "when `last_trade_price >= stop_price`; SELL stops trigger when `last_trade_price <= stop_price`.\n"
                "2. Convert triggered stops in `seq` order into `MARKET` (if `limit_price is None`) or `LIMIT` orders and "
                "match them; loop until no further stops are triggered by the resulting trades (cascading triggers!)."
            ),
            mutations=(
                ("exch/book.py", "    def _trigger_stops(self) -> list[Trade]:\n"
                "        all_triggered_trades: list[Trade] = []\n"
                "        while self.last_trade_price is not None:\n"
                "            px = self.last_trade_price\n"
                "            ready: list[StopOrder] = []\n"
                "            still: list[StopOrder] = []\n"
                "            for so in self.stops:\n"
                "                # BUY stop triggers when last_trade_price >= stop_price; SELL stop triggers when <= stop_price\n"
                "                hit = (px >= so.stop_price) if so.side == Side.BUY else (px <= so.stop_price)\n"
                "                if hit:\n"
                "                    ready.append(so)\n"
                "                else:\n"
                "                    still.append(so)\n"
                "            if not ready:\n"
                "                break\n"
                "            self.stops = still\n"
                "            ready.sort(key=lambda s: s.seq)\n"
                "            for so in ready:\n"
                "                otype = OrderType.MARKET if so.limit_price is None else OrderType.LIMIT\n"
                "                ord_obj = Order(\n"
                "                    order_id=so.order_id,\n"
                "                    account=so.account,\n"
                "                    side=so.side,\n"
                "                    qty=so.qty,\n"
                "                    price=so.limit_price,\n"
                "                    order_type=otype,\n"
                "                    seq=self._next_seq(),\n"
                "                )\n"
                "                self.orders_by_id[so.order_id] = ord_obj\n"
                "                tr = self._match_order(ord_obj)\n"
                "                all_triggered_trades.extend(tr)\n"
                "        return all_triggered_trades", "    def _trigger_stops(self) -> list[Trade]:\n        return []"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_04_fifo_realized_and_unrealized_pnl",
            kind="feature_impl",
            category="ledger_pnl",
            title="Implement FIFO lot-based realized and mark-to-market unrealized PnL in FeePnLLedger",
            description=(
                "Implement `_apply_fill_fifo` and `unrealized_pnl` in `exch/ledger.py`:\n"
                "1. Track open inventory lots FIFO as `[signed_qty, unit_price]` per account.\n"
                "2. When a fill has opposite sign to the front lot, close lots FIFO accumulating realized PnL "
                "(`(sell_px - buy_px) * qty` closing longs, `(short_px - buy_px) * qty` closing shorts); push any "
                "remaining unfilled quantity as a new lot at `price`.\n"
                "3. `unrealized_pnl(account, mark_price)` computes `sum((mark_price - lot_price) * lot_qty)` across open lots."
            ),
            mutations=(
                ("exch/ledger.py", "        while rem != 0.0 and lots and (lots[0][0] * rem < 0):\n"
                "            lot_qty, lot_price = lots[0]\n"
                "            close_abs = min(abs(rem), abs(lot_qty))\n"
                "            if lot_qty > 0:\n"
                "                # Closing a long via sell: profit = (sell_price - buy_price) * close_abs\n"
                "                pnl += (price - lot_price) * close_abs\n"
                "                lots[0][0] -= close_abs\n"
                "                rem += close_abs\n"
                "            else:\n"
                "                # Closing a short via buy: profit = (short_price - buy_price) * close_abs\n"
                "                pnl += (lot_price - price) * close_abs\n"
                "                lots[0][0] += close_abs\n"
                "                rem -= close_abs\n"
                "            if abs(lots[0][0]) < 1e-12:\n"
                "                lots.popleft()", "        pass"),
                ("exch/ledger.py", "    def unrealized_pnl(self, account: str, mark_price: float) -> float:\n        total = 0.0\n        for lot_qty, lot_price in self._lots.get(account, ()):\n            total += (mark_price - lot_price) * lot_qty\n        return total", "    def unrealized_pnl(self, account: str, mark_price: float) -> float:\n        return 0.0"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_05_tiered_fees_rebates_and_conservation",
            kind="compound_bug",
            category="fees_settlement",
            title="Tiered maker/taker fees ignore volume tiers and break cash conservation on maker rebates",
            description=(
                "Fee calculation and settlement across `exch/fees.py` and `exch/ledger.py` have three bugs:\n"
                "1. `FeeSchedule.rates_for` always picks the lowest tier instead of the highest qualifying `min_volume` tier.\n"
                "2. `FeePnLLedger.settle` deducts fees from accounts without adding them to `self.exchange_fees` (breaking "
                "`total_cash_including_exchange` conservation!) and fails to update cumulative `self.volume`.\n\n"
                "Fix fee tier selection and double-entry fee settlement."
            ),
            mutations=(
                ("exch/fees.py", "        for t in self.tiers:\n            if cumulative_volume >= t.min_volume:\n                chosen = t", "        pass"),
                ("exch/ledger.py", "        self.exchange_fees += trade.maker_fee + trade.taker_fee\n\n        self.volume[trade.buyer] = self.volume.get(trade.buyer, 0.0) + notional\n        self.volume[trade.seller] = self.volume.get(trade.seller, 0.0) + notional", "        pass"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_06_stp_cancel_incoming_mode",
            kind="compound_bug",
            category="self_trade_prevention",
            title="STPMode.CANCEL_INCOMING still cancels resting order and rests incoming order on the book",
            description=(
                "In `exch/book.py`, `STPMode.CANCEL_INCOMING` does not cancel the incoming order when crossing an "
                "order from the same account, instead falling through or resting the incoming order on `own_book`.\n\n"
                "Fix self-trade prevention handling in `exch/book.py`."
            ),
            mutations=(
                ("exch/book.py", "                if self.stp_mode == STPMode.CANCEL_INCOMING:\n                    incoming.visible_qty = 0\n                    incoming.hidden_qty = 0\n                    return filled", "                if self.stp_mode == STPMode.CANCEL_INCOMING:\n                    break"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_07_fifo_vs_lifo_lot_closing",
            kind="compound_bug",
            category="ledger_pnl",
            title="Realized PnL closes lots LIFO instead of FIFO and miscalculates unrealized PnL sign",
            description=(
                "In `exch/ledger.py`, `_apply_fill_fifo` pops the newest lot (`lots[-1]`) instead of oldest (`lots[0]`), "
                "returning LIFO PnL instead of FIFO PnL, and `unrealized_pnl` reverses `(lot_price - mark_price)`.\n\n"
                "Fix FIFO lot order and unrealized PnL sign in `exch/ledger.py`."
            ),
            mutations=(
                ("exch/ledger.py", "            lot_qty, lot_price = lots[0]\n            close_abs = min(abs(rem), abs(lot_qty))\n            if lot_qty > 0:\n                # Closing a long via sell: profit = (sell_price - buy_price) * close_abs\n                pnl += (price - lot_price) * close_abs\n                lots[0][0] -= close_abs\n                rem += close_abs\n            else:\n                # Closing a short via buy: profit = (short_price - buy_price) * close_abs\n                pnl += (lot_price - price) * close_abs\n                lots[0][0] += close_abs\n                rem -= close_abs\n            if abs(lots[0][0]) < 1e-12:\n                lots.popleft()", "            lot_qty, lot_price = lots[-1]\n            close_abs = min(abs(rem), abs(lot_qty))\n            if lot_qty > 0:\n                pnl += (price - lot_price) * close_abs\n                lots[-1][0] -= close_abs\n                rem += close_abs\n            else:\n                pnl += (lot_price - price) * close_abs\n                lots[-1][0] += close_abs\n                rem -= close_abs\n            if abs(lots[-1][0]) < 1e-12:\n                lots.pop()"),
                ("exch/ledger.py", "            total += (mark_price - lot_price) * lot_qty", "            total += (lot_price - mark_price) * lot_qty"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_08_stop_cascade_single_pass_bug",
            kind="compound_bug",
            category="stop_orders",
            title="Stop trigger loop only runs one pass, missing cascading stops triggered by earlier stops",
            description=(
                "In `exch/book.py`, `_trigger_stops()` runs only a single pass instead of looping while newly triggered "
                "stop trades move `last_trade_price` across additional stop thresholds, and compares SELL stop direction wrong.\n\n"
                "Fix stop condition direction and cascading loop in `exch/book.py`."
            ),
            mutations=(
                ("exch/book.py", "        while self.last_trade_price is not None:\n            px = self.last_trade_price", "        for _ in range(1):\n            assert self.last_trade_price is not None\n            px = self.last_trade_price"),
                ("exch/book.py", "                hit = (px >= so.stop_price) if so.side == Side.BUY else (px <= so.stop_price)", "                hit = (px > so.stop_price) if so.side == Side.BUY else (px < so.stop_price)"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_09_iceberg_init_split_bug",
            kind="compound_bug",
            category="iceberg_orders",
            title="Iceberg orders expose entire quantity as visible_qty on creation and skip reserve refill",
            description=(
                "Two iceberg bugs across `exch/types.py` and `exch/book.py`:\n"
                "1. `Order.__post_init__` sets `visible_qty = qty` and `hidden_qty = 0` for `OrderType.ICEBERG`.\n"
                "2. `_match_order` does not replenish `visible_qty` from `hidden_qty` when peak hits 0.\n\n"
                "Fix iceberg initialization and replenishment."
            ),
            mutations=(
                ("exch/types.py", "            self.visible_qty = min(self.qty, self.peak_size)\n            self.hidden_qty = self.qty - self.visible_qty", "            self.visible_qty = self.qty\n            self.hidden_qty = 0"),
                ("exch/book.py", "                if resting.hidden_qty > 0 and resting.peak_size is not None:", "                if False:"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_10_fee_bps_scale_and_maker_taker_swap",
            kind="compound_bug",
            category="fees_settlement",
            title="FeeSchedule divides bps by 100 instead of 10000 and swaps maker/taker volumes",
            description=(
                "In `exch/fees.py`, `compute_fees`:\n"
                "1. Divides basis points by `100.0` instead of `10_000.0` (charging 100x too much!).\n"
                "2. Uses `taker_volume` for maker rate and `maker_volume` for taker rate.\n\n"
                "Fix `FeeSchedule.compute_fees` in `exch/fees.py`."
            ),
            mutations=(
                ("exch/fees.py", "        m_bps, _ = self.rates_for(maker_volume)\n        _, t_bps = self.rates_for(taker_volume)\n        return notional * (m_bps / 10_000.0), notional * (t_bps / 10_000.0)", "        m_bps, _ = self.rates_for(taker_volume)\n        _, t_bps = self.rates_for(maker_volume)\n        return notional * (m_bps / 100.0), notional * (t_bps / 100.0)"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_11_fok_stp_and_hidden_qty_check",
            kind="compound_bug",
            category="order_types",
            title="FOK pre-check ignores hidden iceberg liquidity and self-trade orders",
            description=(
                "In `exch/book.py`, `_can_fill_fok` checks `resting.visible_qty` (missing iceberg hidden reserves) and "
                "fails to exclude self-trade orders under `STPMode`.\n\n"
                "Fix `_can_fill_fok` in `exch/book.py`."
            ),
            mutations=(
                ("exch/book.py", "            if resting.account == incoming.account and self.stp_mode != STPMode.NONE:\n                if self.stp_mode == STPMode.CANCEL_INCOMING:\n                    return False\n                continue  # CANCEL_RESTING skips this resting order\n            avail += resting.remaining", "            avail += resting.visible_qty\n            return True"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_12_market_order_price_cross_and_validation",
            kind="compound_bug",
            category="order_types",
            title="Market orders fail price validation and stop-market orders never match",
            description=(
                "Two market-order defects across `exch/types.py` and `exch/book.py`:\n"
                "1. `Order.__post_init__` rejects `OrderType.MARKET` with `price=None`.\n"
                "2. `_price_crosses` returns `False` for `OrderType.MARKET` instead of matching any resting price.\n\n"
                "Fix market-order validation and matching."
            ),
            mutations=(
                ("exch/types.py", "        if self.order_type != OrderType.MARKET and (self.price is None or self.price <= 0):", "        if self.price is None or self.price <= 0:"),
                ("exch/book.py", "        if incoming.order_type == OrderType.MARKET:\n            return True", "        if incoming.order_type == OrderType.MARKET:\n            return False"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_13_depth_snapshot_sorting_and_aggregation",
            kind="feature_impl",
            category="analytics",
            title="Implement depth_snapshot aggregating visible quantities in price priority order",
            description=(
                "Implement `depth_snapshot(engine, levels=5)` in `exch/analytics.py`:\n"
                "1. Sum ONLY `o.visible_qty` per price level (never exposing iceberg `hidden_qty`).\n"
                "2. Return `{'bids': [(price, qty), ...], 'asks': [(price, qty), ...]}` with bids sorted descending by "
                "price, asks sorted ascending by price, truncated to `levels`."
            ),
            mutations=(
                ("exch/analytics.py", "    bid_lvls: dict[float, int] = {}\n    for o in engine.bids:\n        assert o.price is not None\n        bid_lvls[o.price] = bid_lvls.get(o.price, 0) + o.visible_qty\n    ask_lvls: dict[float, int] = {}\n    for o in engine.asks:\n        assert o.price is not None\n        ask_lvls[o.price] = ask_lvls.get(o.price, 0) + o.visible_qty\n    bids_sorted = sorted(bid_lvls.items(), key=lambda kv: -kv[0])[:levels]\n    asks_sorted = sorted(ask_lvls.items(), key=lambda kv: kv[0])[:levels]\n    return {\"bids\": bids_sorted, \"asks\": asks_sorted}", "    return {\"bids\": [], \"asks\": []}"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_14_ledger_rebate_sign_bug",
            kind="compound_bug",
            category="fees_settlement",
            title="Maker rebates debit maker cash instead of crediting and break cash conservation",
            description=(
                "In `exch/ledger.py`, `settle()` applies `abs(trade.maker_fee)` instead of signed `trade.maker_fee`, "
                "charging high-volume makers instead of paying rebates and skewing `total_cash_including_exchange`.\n\n"
                "Fix fee sign handling in `exch/ledger.py`."
            ),
            mutations=(
                ("exch/ledger.py", "        self.cash[trade.maker] = self.cash.get(trade.maker, 0.0) - trade.maker_fee\n        self.cash[trade.taker] = self.cash.get(trade.taker, 0.0) - trade.taker_fee\n        self.exchange_fees += trade.maker_fee + trade.taker_fee", "        self.cash[trade.maker] = self.cash.get(trade.maker, 0.0) - abs(trade.maker_fee)\n        self.cash[trade.taker] = self.cash.get(trade.taker, 0.0) - trade.taker_fee\n        self.exchange_fees += trade.maker_fee + trade.taker_fee"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_15_bid_sort_direction_and_stop_trigger",
            kind="compound_bug",
            category="matching",
            title="Bids sort lowest-first causing stop orders to hit worst bid instead of best bid",
            description=(
                "In `exch/book.py`, `_sort_books` sorts `self.bids` ascending by price (`+price`) instead of descending "
                "(`-price`), so incoming sells match the lowest bid (90.0) before the highest bid (98.0).\n\n"
                "Fix bid sorting and price-time priority in `exch/book.py`."
            ),
            mutations=(
                ("exch/book.py", "        self.bids.sort(key=lambda o: (-float(o.price or 0.0), o.seq))", "        self.bids.sort(key=lambda o: (float(o.price or 0.0), o.seq))"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_16_stp_trade_execution_leak",
            kind="compound_bug",
            category="self_trade_prevention",
            title="Self-trade check skipped allowing wash trades against own resting orders",
            description=(
                "In `exch/book.py`, `_match_order` does not check `resting.account == incoming.account`, executing wash "
                "trades even when `stp_mode` is `CANCEL_INCOMING` or `CANCEL_RESTING`.\n\n"
                "Fix STP enforcement in `exch/book.py`."
            ),
            mutations=(
                ("exch/book.py", "            resting = opp_book[0]\n            if resting.account == incoming.account and self.stp_mode != STPMode.NONE:", "            resting = opp_book[0]\n            if False:"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_17_last_trade_price_not_updated",
            kind="compound_bug",
            category="stop_orders",
            title="Stop orders never fire because last_trade_price is never updated during matching",
            description=(
                "In `exch/book.py`, `self.last_trade_price` stays `None` after trades execute and `submit` does not "
                "invoke `_trigger_stops()`.\n\n"
                "Fix trade price tracking and stop triggering in `exch/book.py`."
            ),
            mutations=(
                ("exch/book.py", "            self.last_trade_price = trade.price", "            pass"),
                ("exch/book.py", "        if trades:\n            trades.extend(self._trigger_stops())", "        pass"),
            ),
        ),
        HardTaskSpec(
            task_id="obh_18_maker_taker_attribution_on_sell",
            kind="compound_bug",
            category="fees_settlement",
            title="Incoming sell order swaps buyer/seller or maker/taker attribution on Trade",
            description=(
                "In `exch/book.py`, when an incoming SELL matches a resting BUY, `Trade` attributes `maker` to the "
                "incoming seller and `taker` to the resting buyer (reversing maker/taker fees!), and uses incoming price "
                "instead of resting maker price.\n\n"
                "Fix sell-side Trade construction in `exch/book.py`."
            ),
            mutations=(
                ("exch/book.py", "                trade = Trade(\n                    buy_order_id=resting.order_id,\n                    sell_order_id=incoming.order_id,\n                    buyer=resting.account,\n                    seller=incoming.account,\n                    maker=resting.account,\n                    taker=incoming.account,\n                    price=resting.price,", "                trade = Trade(\n                    buy_order_id=resting.order_id,\n                    sell_order_id=incoming.order_id,\n                    buyer=resting.account,\n                    seller=incoming.account,\n                    maker=incoming.account,\n                    taker=resting.account,\n                    price=float(incoming.price or resting.price),"),
            ),
        ),
    ),
)
