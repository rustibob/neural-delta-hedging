"""Twenty-day European call, admissible benchmark policies, and writer's accounts.

Array columns run from day zero through day 20 for prices and trades. Holdings
have 20 columns. Column t is the number of shares carried from t to t+1.
All losses, cash balances and fees are in dollars per one-share call.
"""

from operator import index

import numpy as np
from scipy.special import ndtr


S0 = 100.0
K = 100.0
SIGMA = 0.20
DAYS = 20
DT = 1.0 / 252.0
T = DAYS * DT
COST = 0.001


def simulate(n, seed):
    """Draw independent exact zero-drift GBM paths with a local PCG64 generator."""
    n = index(n)
    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.Generator(np.random.PCG64(seed))
    shocks = rng.standard_normal((n, DAYS))
    log_returns = -(SIGMA**2) * DT / 2 + SIGMA * np.sqrt(DT) * shocks
    spots = np.empty((n, DAYS + 1))
    spots[:, 0] = S0
    spots[:, 1:] = S0 * np.exp(np.cumsum(log_returns, axis=1))
    return spots


def _prices(spots):
    spots = np.asarray(spots, dtype=float)
    if spots.ndim != 2 or spots.shape[1] != DAYS + 1:
        raise ValueError(f"spots must have shape (paths, {DAYS+1})")
    if np.any(~np.isfinite(spots)) or np.any(spots <= 0):
        raise ValueError("spots must be finite and positive")
    return spots


def premium():
    """Black–Scholes call price at inception with zero rates and dividends."""
    vol_time = SIGMA * np.sqrt(T)
    d1 = np.log(S0 / K) / vol_time + vol_time / 2
    return float(S0 * ndtr(d1) - K * ndtr(d1 - vol_time))


def features(spots):
    """Two market inputs at each decision time, in (paths, days) arrays."""
    spots = _prices(spots)
    remaining = np.arange(DAYS, 0, -1)
    moneyness = np.log(spots[:, :-1] / K) / (SIGMA * np.sqrt(remaining * DT))
    fractions = np.broadcast_to(remaining / DAYS, moneyness.shape)
    return np.clip(moneyness, -6.0, 6.0), fractions


def delta(spots):
    """Analytic Black–Scholes delta on all decision dates, before each shock."""
    spots = _prices(spots)
    vol_time = SIGMA * np.sqrt(np.arange(DAYS, 0, -1) * DT)
    d1 = np.log(spots[:, :-1] / K) / vol_time + vol_time / 2
    return ndtr(d1)


def schedule(spots, spacing):
    """Trade to delta on day zero and every spacing days thereafter."""
    spacing = index(spacing)
    if spacing < 1:
        raise ValueError("spacing must be at least one day")
    days = np.arange(DAYS)
    return delta(spots)[:, days - days % spacing]


def band(spots, width):
    """Trade the minimum number of shares needed to reach the delta band."""
    if not np.isfinite(width) or width < 0:
        raise ValueError("band half-width must be finite and nonnegative")
    targets = delta(spots)
    lower = np.maximum(0.0, targets - width)
    upper = np.minimum(1.0, targets + width)
    holdings = np.empty_like(targets)
    previous = np.zeros(len(targets))
    for t in range(DAYS):
        holdings[:, t] = np.clip(previous, lower[:, t], upper[:, t])
        previous = holdings[:, t]
    return holdings


def _positions(spots, holdings, cost):
    spots = _prices(spots)
    holdings = np.asarray(holdings, dtype=float)
    if holdings.shape != spots[:, :-1].shape:
        raise ValueError("holdings require one position per path and interval")
    if np.any(~np.isfinite(holdings)) or np.any((holdings < 0) | (holdings > 1)):
        raise ValueError("holdings must be finite and between zero and one")
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("cost must be finite and nonnegative")
    return spots, holdings


def account(spots, holdings, cost=COST):
    """Compute payoff - premium - sum(h_t * dS_t) + sum(c * S_t * |dh_t|).

    Both the opening purchase and final liquidation count toward fees and
    turnover. 'turnover' counts shares; 'dollar_turnover' counts trade value.
    'gross' is the loss before fees, including the initial premium.
    """
    spots, holdings = _positions(spots, holdings, cost)
    trades = np.diff(holdings, axis=1, prepend=0.0, append=0.0)
    payoff = np.maximum(spots[:, -1] - K, 0.0)
    hedge_gain = (holdings * np.diff(spots, axis=1)).sum(axis=1)
    gross = payoff - premium() - hedge_gain
    volume = np.abs(trades)
    dollar_turnover = (spots * volume).sum(axis=1)
    fees = cost * dollar_turnover
    return dict(loss=gross + fees, gross=gross, fees=fees,
                turnover=volume.sum(axis=1), dollar_turnover=dollar_turnover)


def cash_ledger(spots, holdings, cost=COST):
    """Independently book each execution and the terminal cash settlement.

    'cash' is the balance after trading on each day and, at maturity, after
    paying the call. 'trade' is signed shares and 'fee' is a positive charge.
    The writer's terminal loss is minus the final cash balance.
    """
    spots, holdings = _positions(spots, holdings, cost)
    balance = np.full(len(spots), premium())
    previous = np.zeros(len(spots))
    cash = np.empty_like(spots)
    trades = np.empty_like(spots)
    fees = np.empty_like(spots)
    for t in range(DAYS + 1):
        target = holdings[:, t] if t < DAYS else 0.0
        trade = target - previous
        trade_value = trade * spots[:, t]
        fee = cost * np.abs(trade_value)
        balance -= trade_value + fee
        if t == DAYS:
            balance -= np.maximum(spots[:, t] - K, 0.0)
        cash[:, t], trades[:, t], fees[:, t] = balance, trade, fee
        previous = target
    return dict(loss=-cash[:, -1], cash=cash, trade=trades, fee=fees)
