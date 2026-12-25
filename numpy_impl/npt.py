"""Minimal reverse-mode autograd on NumPy, sufficient for the CAFT model.
Mirrors the PyTorch semantics used in models.py / run_benchmark.py (exact GELU, LayerNorm eps 1e-5,
nn.MultiheadAttention with dropout on attention weights, weighted CrossEntropyLoss, AdamW)."""
import numpy as np
from scipy.special import erf

DT = np.float64


class T:
    __slots__ = ("data", "grad", "_back", "_parents")

    def __init__(self, data, parents=(), back=None):
        self.data = np.asarray(data, dtype=DT); self.grad = None
        self._parents = parents; self._back = back

    def _acc(self, g):
        self.grad = g if self.grad is None else self.grad + g

    def backward(self):
        order, seen = [], set()

        def visit(n):
            if id(n) in seen: return
            seen.add(id(n))
            for p in n._parents: visit(p)
            order.append(n)
        visit(self)
        self.grad = np.ones_like(self.data)
        for n in reversed(order):
            if n._back is not None and n.grad is not None:
                n._back(n.grad)

    # operators
    def __add__(self, o): return add(self, o if isinstance(o, T) else T(o))
    def __mul__(self, o): return mul(self, o if isinstance(o, T) else T(o))
    def __matmul__(self, o): return matmul(self, o)
    def __getitem__(self, idx): return getitem(self, idx)
    @property
    def shape(self): return self.data.shape


def _unb(g, shape):
    while g.ndim > len(shape): g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1: g = g.sum(i, keepdims=True)
    return g


def add(a, b):
    out = T(a.data + b.data, (a, b))
    def back(g): a._acc(_unb(g, a.shape)); b._acc(_unb(g, b.shape))
    out._back = back; return out


def mul(a, b):
    out = T(a.data * b.data, (a, b))
    def back(g): a._acc(_unb(g * b.data, a.shape)); b._acc(_unb(g * a.data, b.shape))
    out._back = back; return out


def matmul(a, b):
    out = T(np.matmul(a.data, b.data), (a, b))
    def back(g):
        ga = np.matmul(g, np.swapaxes(b.data, -1, -2)); gb = np.matmul(np.swapaxes(a.data, -1, -2), g)
        a._acc(_unb(ga, a.shape)); b._acc(_unb(gb, b.shape))
    out._back = back; return out


def linear(x, W, b=None):
    y = matmul(x, transpose(W, (1, 0)))
    return add(y, b) if b is not None else y


def transpose(a, axes):
    out = T(np.transpose(a.data, axes), (a,))
    inv = np.argsort(axes)
    out._back = lambda g: a._acc(np.transpose(g, inv)); return out


def reshape(a, shape):
    out = T(a.data.reshape(shape), (a,))
    out._back = lambda g: a._acc(g.reshape(a.shape)); return out


def getitem(a, idx):
    out = T(a.data[idx], (a,))
    def back(g):
        z = np.zeros_like(a.data); np.add.at(z, idx, g); a._acc(z)
    out._back = back; return out


def concat(xs, axis=-1):
    out = T(np.concatenate([x.data for x in xs], axis=axis), tuple(xs))
    sizes = np.cumsum([x.shape[axis] for x in xs])[:-1]
    def back(g):
        for x, gi in zip(xs, np.split(g, sizes, axis=axis)): x._acc(gi)
    out._back = back; return out


def gelu(x):
    c = 1 / np.sqrt(2)
    cdf = 0.5 * (1 + erf(x.data * c)); pdf = np.exp(-0.5 * x.data ** 2) / np.sqrt(2 * np.pi)
    out = T(x.data * cdf, (x,))
    out._back = lambda g: x._acc(g * (cdf + x.data * pdf)); return out


def softmax(x, axis=-1):
    e = np.exp(x.data - x.data.max(axis, keepdims=True)); s = e / e.sum(axis, keepdims=True)
    out = T(s, (x,))
    out._back = lambda g: x._acc(s * (g - (g * s).sum(axis, keepdims=True))); return out


def layernorm(x, w, b, eps=1e-5):
    mu = x.data.mean(-1, keepdims=True); var = x.data.var(-1, keepdims=True)
    inv = 1 / np.sqrt(var + eps); xh = (x.data - mu) * inv
    out = T(xh * w.data + b.data, (x, w, b))
    def back(g):
        w._acc(_unb(g * xh, w.shape)); b._acc(_unb(g, b.shape))
        gx = g * w.data; D = x.shape[-1]
        x._acc(inv / D * (D * gx - gx.sum(-1, keepdims=True) - xh * (gx * xh).sum(-1, keepdims=True)))
    out._back = back; return out


def dropout(x, p, rng, train):
    if not train or p == 0: return x
    m = (rng.random_sample(x.shape) >= p).astype(DT) / (1 - p)
    out = T(x.data * m, (x,))
    out._back = lambda g: x._acc(g * m); return out


def weighted_ce(logits, y, w):
    """torch.nn.CrossEntropyLoss(weight=w), reduction='mean'."""
    z = logits.data - logits.data.max(-1, keepdims=True)
    lse = np.log(np.exp(z).sum(-1, keepdims=True)); logp = z - lse
    wy = w[y]; loss = -(wy * logp[np.arange(len(y)), y]).sum() / wy.sum()
    out = T(loss, (logits,))
    def back(g):
        p = np.exp(logp); oh = np.zeros_like(p); oh[np.arange(len(y)), y] = 1
        logits._acc(g * (wy[:, None] * (p - oh)) / wy.sum())
    out._back = back; return out


class AdamW:
    """torch.optim.AdamW defaults: betas (0.9, 0.999), eps 1e-8, decoupled decay on all params."""
    def __init__(self, params, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
        self.p = params; self.lr, self.wd, self.b1, self.b2, self.eps = lr, wd, b1, b2, eps
        self.m = [np.zeros_like(q.data) for q in params]; self.v = [np.zeros_like(q.data) for q in params]; self.t = 0

    def zero_grad(self):
        for q in self.p: q.grad = None

    def step(self):
        self.t += 1
        for i, q in enumerate(self.p):
            if q.grad is None: continue
            q.data *= 1 - self.lr * self.wd
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * q.grad
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * q.grad ** 2
            mh = self.m[i] / (1 - self.b1 ** self.t); vh = self.v[i] / (1 - self.b2 ** self.t)
            q.data -= self.lr * mh / (np.sqrt(vh) + self.eps)
