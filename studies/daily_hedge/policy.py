"""A shared one-hidden-layer hedging policy and its explicit reverse pass.

theta packs rows of W_x, W_tau, W_inventory, b_hidden, W_out, then b_out.
Only the previous action carries information between dates. The market inputs
are fixed data; no future prices, cash, payoff, or delta enter the forward map.
"""
import numpy as np
from scipy.special import expit

if __package__:
    from . import market
else:
    import market


def initialize(width, seed, sd=0.25):
    """Draw all trainable coefficients and biases from N(0, sd^2)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.normal(scale=sd, size=5 * width + 1)


def unpack(theta, width):
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (5 * width + 1,):
        raise ValueError("theta must have 5 * width + 1 entries")
    wx, wt, wh, bias, output = theta[:-1].reshape(5, width)
    return wx, wt, wh, bias, output, theta[-1]


def tail_indices(loss):
    """Worst ceil(n / 20) paths, breaking ties at the cutoff by path index."""
    loss = np.asarray(loss)
    if loss.ndim != 1 or not len(loss) or not np.isfinite(loss).all():
        raise ValueError("require a nonempty finite vector of losses")
    count = (len(loss) + 19) // 20
    cutoff = np.partition(loss, len(loss) - count)[-count]
    worse = np.flatnonzero(loss > cutoff)
    equal = np.flatnonzero(loss == cutoff)
    return np.concatenate((worse, equal[:count - len(worse)]))


def es95(loss):
    loss = np.asarray(loss)
    return float(loss[tail_indices(loss)].mean())


class EpisodeBatch:
    """Precompute fixed episode data, in contiguous day-major arrays."""

    def __init__(self, spots):
        spots = np.asarray(spots, dtype=np.float64)
        x, tau = market.features(spots)
        self.x = np.ascontiguousarray(x.T)
        self.tau = np.asarray(tau[0])
        self.spot = np.ascontiguousarray(spots.T)
        self.move = np.diff(self.spot, axis=0)
        self.liability = np.maximum(self.spot[-1] - market.K, 0) - market.premium()

    def forward(self, theta, width):
        """Return day-major holdings. Each row uses only current state."""
        wx, wt, wh, bias, output, output_bias = unpack(theta, width)
        days, n = self.x.shape
        h = np.empty((days, n))
        previous = np.zeros(n)
        hidden = np.empty((width, n))
        inventory_term = np.empty_like(hidden)
        for t in range(days):
            np.multiply(wx[:, None], self.x[t], out=hidden)
            np.multiply(wh[:, None], previous, out=inventory_term)
            hidden += inventory_term
            hidden += (wt * self.tau[t] + bias)[:, None]
            np.tanh(hidden, out=hidden)
            # einsum avoids spawning BLAS threads for a small matrix-vector map.
            np.einsum("i,ij->j", output, hidden, out=h[t], optimize=False)
            h[t] += output_bias
            expit(h[t], out=h[t])
            previous = h[t]
        return h

    def losses(self, h, cost):
        """Economic loss on every path, including entry and liquidation fees."""
        gross = self.liability - np.einsum("tn,tn->n", h, self.move)
        if cost == 0:
            return gross
        trades = np.diff(h, axis=0, prepend=0.0, append=0.0)
        return gross + cost * np.einsum("tn,tn->n", self.spot, np.abs(trades))

    def value_gradient(self, theta, width, cost):
        """Recompute the tail, then backpropagate through inventory on its paths.

        The direct inventory derivative includes the gain over the next interval
        and both neighbouring absolute-value fees. At an exact trade kink use
        sign(0)=0. At an ES cutoff tie select a deterministic tail subgradient.
        Recompute hidden activations on tail paths to save forward-pass memory.
        """
        h = self.forward(theta, width)
        loss = self.losses(h, cost)
        ids = tail_indices(loss)
        value = float(loss[ids].mean())
        wx, wt, wh, bias, output, _ = unpack(theta, width)
        h = np.ascontiguousarray(h[:, ids])
        x = np.ascontiguousarray(self.x[:, ids])
        slope = -self.move[:, ids]
        if cost:
            trades = np.diff(h, axis=0, prepend=0.0, append=0.0)
            marginal_fee = cost * self.spot[:, ids] * np.sign(trades)
            slope = slope + marginal_fee[:-1] - marginal_fee[1:]
        grad = np.zeros_like(theta)
        gwx, gwt, gwh, gbias, gout, _ = unpack(grad, width)
        adjoint = np.zeros(len(ids))
        zeros = np.zeros_like(adjoint)
        for t in reversed(range(len(h))):
            previous = h[t - 1] if t else zeros
            hidden = np.tanh(wx[:, None] * x[t] + wh[:, None] * previous
                             + (wt * self.tau[t] + bias)[:, None])
            pre_output = (slope[t] + adjoint) * h[t] * (1 - h[t])
            grad[-1] += pre_output.sum()
            gout += np.einsum("ij,j->i", hidden, pre_output)
            pre_hidden = (1 - hidden * hidden) * (output[:, None] * pre_output)
            bias_update = pre_hidden.sum(axis=1)
            gbias += bias_update
            gwt += self.tau[t] * bias_update
            gwx += np.einsum("ij,j->i", pre_hidden, x[t])
            gwh += np.einsum("ij,j->i", pre_hidden, previous)
            # This dependency is present even when trading costs are zero.
            adjoint = np.einsum("i,ij->j", wh, pre_hidden)
        return value, grad / len(ids)


def holdings(spots, theta, width):
    """Replay a frozen policy and return (paths, decision dates) holdings."""
    return EpisodeBatch(spots).forward(theta, width).T
