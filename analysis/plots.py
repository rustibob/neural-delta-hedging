"""Static figures for the continuous-position hedging study."""

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.special import ndtr

from studies.daily_hedge import market, policy

STUDIES = Path(__file__).resolve().parents[1] / "studies"
DAILY_HEDGE = STUDIES / "daily_hedge"
RESULTS = DAILY_HEDGE / "results"
NAVY = "#22465C"
RUST = "#955426"
SLATE = "#636B70"
INK = "#262626"

STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11,
    "axes.labelsize": 11, "axes.titlesize": 11, "axes.labelcolor": INK,
    "axes.edgecolor": "#727272", "axes.linewidth": .65, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False,
    "legend.fontsize": 9.5, "grid.color": "#dedede", "grid.linewidth": .55,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.handlelength": 2,
}


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def draw_eda():
    with np.load(RESULTS / "visuals.npz") as arrays:
        spots = arrays["validation_spots"][:, :-1]
    config = json.loads((DAILY_HEDGE / "config.json").read_text())["market"]
    day = np.arange(config["days"])
    years = (config["days"] - day) * config["dt"]
    raw = np.log(spots / config["strike"]) / (config["sigma"] * np.sqrt(years))
    lo, median, hi = np.quantile(raw, [.01, .50, .99], axis=0)
    clipped = 100 * (np.abs(raw) > 6).mean(axis=0)
    with mpl.rc_context(STYLE):
        fig, (dist, share) = plt.subplots(1, 2, figsize=(6.5, 2.65), layout="constrained")
        dist.fill_between(day, lo, hi, facecolor="#c9d8df", label="1st–99th percentiles")
        dist.plot(day, median, c=NAVY, lw=1.4, label="Median")
        for cap in (-6, 6):
            dist.axhline(cap, c=SLATE, ls="--", lw=1)
        dist.set(title="(a) Input before clipping", ylabel="Normalised log moneyness")
        dist.legend(loc="upper left", fontsize=8.8, handlelength=1.45, labelspacing=.15)
        share.bar(day, clipped, width=.72, color=NAVY)
        share.set(title="(b) Observations clipped", ylabel="Validation observations (%)",
                  ylim=(0, 20), yticks=[0, 5, 10, 15, 20])
        for ax in (dist, share):
            ax.set(xlabel="Decision day", xlim=(-.5, 19.5), xticks=[0, 5, 10, 15, 19])
            ax.grid(axis="y")
        return fig


def draw_learning():
    development = RESULTS / "development"
    selection = json.loads((development / "selection.json").read_text())
    key = selection["fees"]["fee"]["weight_key"]
    with np.load(development / "checkpoints.npz") as saved:
        training = saved[f"{key}_accepted_train_es"]
    with np.load(RESULTS / "visuals.npz") as saved:
        steps = saved["checkpoint_steps"]
        loss = saved["checkpoint_losses"]
    k = int(np.ceil(.05 * loss.shape[1]))
    checkpoint_es = np.sort(loss, axis=1)[:, -k:].mean(axis=1)
    fits = [r for r in records(development / "fit_results.csv") if r["fee_level"] == "fee"]
    with mpl.rc_context(STYLE):
        fig, (curve, widths) = plt.subplots(1, 2, figsize=(6.5, 2.65), layout="constrained")
        curve.plot(np.arange(len(training)), training, c=NAVY, lw=1.6, label="Training")
        curve.scatter(steps, checkpoint_es, marker="o", s=23, facecolor="white",
                      edgecolor=INK, linewidth=.95, zorder=3, label="Validation subset")
        curve.set(xlabel="Accepted iteration", ylabel="ES95 ($ per call)", xlim=(-3, 103),
                  ylim=(.8, 7), xticks=[0, 25, 50, 75, 100], yticks=[1, 3, 5, 7],
                  title="(a) Learning curve")
        curve.legend(loc="upper right")
        for x, width in enumerate((8, 16)):
            rows = sorted((r for r in fits if int(r["width"]) == width),
                          key=lambda r: int(r["init_index"]))
            values = [float(r["validation_es"]) for r in rows]
            widths.hlines(np.median(values), x-.29, x+.29, color=NAVY, lw=1.6)
            for offset, row, value in zip((-.13, 0, .13), rows, values, strict=True):
                chosen = row["weight_key"] == key
                widths.scatter(x + offset, value, marker="s" if chosen else "o", s=27,
                               facecolor=NAVY if chosen else "white", edgecolor=NAVY, zorder=3)
        widths.set(xlabel="Hidden units", ylabel="Validation ES95 ($ per call)",
                   xticks=[0, 1], xticklabels=["8", "16"], xlim=(-.45, 1.45),
                   yticks=[1.142, 1.146, 1.150, 1.154], ylim=(1.141, 1.1545),
                   title="(b) Width selection")
        handles = [Line2D([], [], marker="s", ls="", color=NAVY, label="Deployed fit", ms=5),
                   Line2D([], [], color=NAVY, lw=1.6, label="Median")]
        widths.legend(handles=handles, loc="upper left", ncol=2, columnspacing=1.0,
                      handlelength=1.1, fontsize=9)
        for ax in (curve, widths):
            ax.grid(axis="y")
        return fig


def draw_comparison():
    original = records(RESULTS / "contrasts.csv")
    independent = json.loads((STUDIES / "independent_sample" / "results.json").read_text())["contrasts"]
    rows = [{r["comparator"]: r for r in original if float(r["fee"]) == fee}
            for fee in (.001, 0)]
    panels = (rows[0], independent, rows[1])
    with mpl.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.5, 2.68), layout="constrained")
        ax.axvline(0, color=SLATE, lw=1.1)
        for key, label, offset, colour, marker in (
                ("schedule", "Daily delta", .13, RUST, "s"),
                ("band", "Delta band", -.13, SLATE, "D")):
            for i, panel in enumerate(panels):
                row = panel[key]
                x, low, high = [float(row[name]) for name in ("difference", "lo", "hi")]
                ax.errorbar(x, 2-i+offset, xerr=[[x-low], [high-x]], marker=marker,
                            ms=5, color=colour, ecolor=colour, elinewidth=1.25,
                            capsize=3, capthick=1, label=label if i == 0 else None)
        ax.set(yticks=[2, 1, 0],
               yticklabels=["Original, 10 bp", "Fresh sample, 10 bp", "Original, zero fees"],
               ylim=(-.4, 2.45), xlim=(-.216, .006), xticks=[-.20, -.15, -.10, -.05, 0],
               xlabel="ES95 difference: neural minus benchmark ($ per call)")
        ax.grid(axis="x")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0,
                  columnspacing=1.5, handletextpad=.4)
        return fig


def draw_path():
    with np.load(RESULTS / "visuals.npz") as saved:
        stock = saved["path_spots"][0]
        positions = saved["path_holdings"][:, 0]
    days = np.arange(len(stock))
    with mpl.rc_context(STYLE):
        fig, (price, position) = plt.subplots(2, 1, figsize=(6.5, 3.75), sharex=True,
                                            layout="constrained")
        price.plot(days, stock, color=INK, lw=1.4)
        price.set(ylabel="Stock price ($)", title="(a) Stock price")
        for inventory, name, colour, style in zip(
                positions, ("Neural", "Daily delta", "Delta band"),
                (NAVY, RUST, SLATE), ("-", "--", ":"), strict=True):
            position.stairs(inventory, days, baseline=None, color=colour, lw=1.5,
                            linestyle=style, label=name)
        position.set(ylabel="Holding (shares)", xlabel="Trading day", title="(b) Hedge positions",
                     ylim=(0, 1.04), yticks=[0, .25, .5, .75, 1])
        for ax in (price, position):
            ax.axvline(10, lw=.85, color="#858585", ls="--", zorder=0)
            ax.grid(axis="y")
            ax.set(xlim=(0, days[-1]), xticks=np.arange(0, days[-1]+1, 5))
        price.text(10.24, .16, "Day 10", va="bottom", color=SLATE, fontsize=9.5,
                   transform=price.get_xaxis_transform())
        position.legend(ncols=3, loc="upper left", columnspacing=1.15,
                        frameon=True, facecolor="white", edgecolor="none", framealpha=1)
        return fig


def draw_market_paths():
    """Original test paths and the daily delta writer's wealth, net of the call."""
    config = json.loads((DAILY_HEDGE / "config.json").read_text())
    stream = json.loads((RESULTS / "test_stream.json").read_text())
    spots = market.simulate(config["test_n"], stream["test_seed"])
    holdings = market.delta(spots)
    ledger = market.cash_ledger(spots, holdings)

    # Cash includes today's trade and fees. Before maturity the call still has value.
    vol_time = market.SIGMA * np.sqrt(np.arange(market.DAYS, 0, -1) * market.DT)
    d1 = np.log(spots[:, :-1] / market.K) / vol_time + vol_time / 2
    call_marks = spots[:, :-1] * ndtr(d1) - market.K * ndtr(d1 - vol_time)
    pnl = ledger["cash"].copy()
    pnl[:, :-1] += holdings * spots[:, :-1] - call_marks
    # The final ledger balance has already paid the payoff and liquidation fee.
    with np.load(RESULTS / "visuals.npz") as saved:
        np.testing.assert_allclose(pnl[:, -1], -saved["test_losses"][1], rtol=0, atol=1e-10)

    days = np.arange(market.DAYS + 1)
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), layout="constrained")
        for ax, paths, heading, unit in (
                (axes[0], spots, "(a) Simulated stock paths", "Stock price ($)"),
                (axes[1], pnl, "(b) Daily delta hedge", "Net P&L ($ per call)")):
            ax.plot(days, paths[1:60].T, color="#b1bfc4", alpha=.55, lw=.55)
            ax.plot(days, paths[0], color=NAVY, lw=1.65, zorder=3)
            ax.plot(days, paths.mean(axis=0), color=RUST, ls="--", lw=1.65, zorder=4)
            ax.set(title=heading, ylabel=unit, xlabel="Trading day",
                   xlim=(0, market.DAYS), xticks=np.arange(0, market.DAYS + 1, 5))
            ax.grid(axis="y")
        handles = [Line2D([], [], color="#a1b1b7", lw=1, label="Paths 1–59"),
                   Line2D([], [], color=NAVY, lw=1.65, label="Path 0"),
                   Line2D([], [], color=RUST, ls="--", lw=1.65,
                          label=f"Mean of {len(spots):,} paths")]
        fig.legend(handles=handles, loc="outside lower center", ncols=3,
                   columnspacing=1.5, handletextpad=.45)
        return fig


def draw_hedge_band():
    """Day-10 response to a change in spot, holding the path history fixed."""
    day = 10
    development = RESULTS / "development"
    selection = json.loads((development / "selection.json").read_text())
    setting = selection["fees"]["fee"]
    with np.load(development / "weights.npz") as fitted:
        weights = fitted[setting["weight_key"]]
    with np.load(RESULTS / "visuals.npz") as recorded:
        path = recorded["path_spots"][0]
        observed = recorded["path_holdings"][0, 0, day]
        limits = np.quantile(recorded["validation_spots"][:, day], [.01, .99])

    # The unchanged prefix reproduces the actual previous neural holding.
    prices = np.sort(np.append(np.linspace(*limits, 401), path[day]))
    scenarios = np.tile(path, (len(prices), 1))
    scenarios[:, day] = prices
    delta = market.delta(scenarios)[:, day]
    neural = policy.holdings(scenarios, weights, selection["primary_width"])[:, day]
    lower = np.clip(delta - setting["band_width"], 0, 1)
    upper = np.clip(delta + setting["band_width"], 0, 1)
    np.testing.assert_allclose(neural[prices == path[day]], observed, atol=1e-12, rtol=0)

    with mpl.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.5, 3.05), layout="constrained")
        ax.fill_between(prices, lower, upper, color="#d8dfe2", edgecolor=SLATE,
                        linewidth=.6, label="Delta benchmark no-trade region")
        ax.plot(prices, delta, c=RUST, ls="--", lw=1.35, label="Black–Scholes delta")
        ax.plot(prices, neural, c=NAVY, lw=1.8, label="Neural holding")
        ax.scatter(path[day], observed, s=27, c=NAVY, edgecolor="white", linewidth=.75,
                   zorder=4)
        ax.annotate("Path 0", xy=(path[day], observed), xytext=(15, -27),
                    textcoords="offset points", color=NAVY, fontsize=9.5,
                    arrowprops=dict(arrowstyle="-", color=NAVY, lw=.65, shrinkB=3))
        ax.set(xlabel="Stock price on day 10 ($)", ylabel="Holding (shares)",
               xlim=limits, ylim=(-.02, 1.02), yticks=[0, .25, .5, .75, 1])
        ax.grid(axis="y")
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=1,
                  edgecolor="none", labelspacing=.25)
        return fig


def draw_loss_tails():
    with np.load(RESULTS / "visuals.npz") as saved:
        losses = saved["test_losses"]
    names = ("Neural", "Daily delta", "Delta band")
    colours = (NAVY, RUST, SLATE)
    cutoffs = np.quantile(losses, .95, axis=1)
    # Put every cutoff on a common bin edge so no bin straddles its own tail.
    regular_edges = np.arange(np.floor(losses.min() * 10), np.ceil(losses.max() * 10) + 1) / 10
    keep = (np.abs(regular_edges[:, None] - cutoffs) > .025).all(axis=1)
    edges = np.sort(np.r_[regular_edges[keep], cutoffs])
    n_paths = losses.shape[1]
    tail_count = (n_paths + 19) // 20
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(3, 2, figsize=(6.5, 4.72), sharex="col", sharey="col",
                                 layout="constrained", gridspec_kw={"width_ratios": [1.14, 1]})
        axes[0, 0].set_title("(a) Terminal loss distribution")
        axes[0, 1].set_title("(b) Upper tail")
        for (dist, survival), values, cutoff, name, colour in zip(
                axes, losses, cutoffs, names, colours, strict=True):
            tail = np.sort(values)[-tail_count:]
            es = tail.mean()
            density, _ = np.histogram(values, bins=edges, density=True)
            boundary = np.searchsorted(edges, cutoff)
            dist.stairs(density, edges, fill=True, color="#dde2e4")
            dist.stairs(density[boundary:], edges[boundary:], fill=True, color=colour, alpha=.82)
            dist.stairs(density, edges, color=INK, lw=.75)
            dist.text(.97, .91, name, ha="right", va="top", transform=dist.transAxes)
            # Strict exceedance falls to zero at the largest observed loss.
            tail_pct = np.arange(tail_count, -1, -1) * (100 / n_paths)
            survival.step(np.r_[cutoff, tail], tail_pct, where="post", color=colour, lw=1.35)
            survival.axvline(es, color=colour, ls="--", lw=.9)
            survival.plot(cutoff, tail_pct[0], marker="o", ms=3, color=colour)
            survival.text(.97, .90, f"VaR   ${cutoff:.3f}\nES      ${es:.3f}", ha="right",
                          va="top", transform=survival.transAxes, fontsize=9.5)
            for ax in (dist, survival):
                ax.grid(axis="y")
        axes[1, 0].set_ylabel("Density (per $)")
        axes[1, 1].set_ylabel("Paths above loss (%)")
        axes[-1, 0].set(xlim=(np.floor(edges[0]), np.ceil(edges[-1])), xlabel="Terminal loss ($ per call)")
        axes[-1, 1].set(xlim=(.85, np.ceil(edges[-1])), ylim=(0, 5.35), yticks=[0, 2.5, 5],
                        xticks=[1, 2, 3, 4], xlabel="Terminal loss ($ per call)")
        return fig


def draw_inventory_comparison():
    """Paired tail-risk differences for the inventory and volatility controls."""
    scores = json.loads((STUDIES / "inventory" / "results.json").read_text())["contrasts"]
    comparators = [
        ("price_time", "Price and time network", NAVY, "o"),
        ("scaled_delta", "Volatility-adjusted delta", RUST, "s"),
    ]
    with mpl.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.5, 2.15), layout="constrained")
        ax.axvline(0, color=SLATE, lw=1, zorder=1)
        for y, (key, _, colour, marker) in zip((1, 0), comparators, strict=True):
            row = scores[key]
            estimate, lower, upper = [100 * row[field] for field in ("difference", "lo", "hi")]
            ax.hlines(y, lower, upper, color=colour, linewidth=1.5)
            ax.vlines([lower, upper], y - .055, y + .055, color=colour, linewidth=1)
            ax.plot(estimate, y, marker=marker, ms=5.5, color=colour)
        ax.set(yticks=[1, 0], yticklabels=[label for _, label, _, _ in comparators],
               xlabel="Full network minus comparator ES95 (cents per call)", ylim=(-.48, 1.48))
        ax.margins(x=.12)
        ax.grid(axis="x")
        return fig
