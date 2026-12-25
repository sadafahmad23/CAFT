"""NumPy port of models.CAFT (gated and concat fusion) with PyTorch default initialisation."""
import math
import numpy as np
from npt import T, linear, gelu, layernorm, softmax, dropout, concat, reshape, transpose, add, mul, matmul, getitem


def _lin(rng, fi, fo, bias=True):
    b = 1 / math.sqrt(fi)                      # kaiming_uniform(a=sqrt(5)) == U(-1/sqrt(fi), 1/sqrt(fi))
    W = T(rng.uniform(-b, b, (fo, fi)))
    return (W, T(rng.uniform(-b, b, (fo,)))) if bias else (W, None)


def sinusoidal(Tn, d):
    pe = np.zeros((Tn, d)); pos = np.arange(Tn)[:, None]
    div = np.exp(np.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe[:, 0::2] = np.sin(pos * div); pe[:, 1::2] = np.cos(pos * div)
    return pe[None]


class CAFTnp:
    def __init__(self, dims, q_dim=3, d_model=64, n_heads=4, n_layers=2, dropout=0.1, fusion="gated", seed=0, gate_q=True, mod_enc=False):
        rng = np.random.RandomState(seed); d = d_model
        self.names, self.fusion, self.h, self.p, self.d = list(dims), fusion, n_heads, dropout, d
        self.gate_q = gate_q; self.mod_enc = mod_enc
        self.enc = {}
        for m, dm in dims.items():
            W, b = _lin(rng, dm, d); self.enc[m] = dict(W=W, b=b, g=T(np.ones(d)), beta=T(np.zeros(d)))
        M = len(dims)
        if fusion == "gated":
            self.gW, self.gb = _lin(rng, M * d + (q_dim if gate_q else 0), M)
        else:
            self.mW, self.mb = _lin(rng, M * d, d)
        self.pe = sinusoidal(64, d)
        def make_layer():
            bx = math.sqrt(6 / (d + 3 * d))     # xavier_uniform on in_proj (3d x d)
            L = dict(inW=T(rng.uniform(-bx, bx, (3 * d, d))), inb=T(np.zeros(3 * d)))
            L["outW"], _ = _lin(rng, d, d); L["outb"] = T(np.zeros(d))
            L["l1W"], L["l1b"] = _lin(rng, d, 2 * d); L["l2W"], L["l2b"] = _lin(rng, 2 * d, d)
            L["n1g"], L["n1b"], L["n2g"], L["n2b"] = T(np.ones(d)), T(np.zeros(d)), T(np.ones(d)), T(np.zeros(d))
            return L
        self.menc = {m: make_layer() for m in dims} if mod_enc else {}   # optional: one temporal layer per modality
        self.layers = [make_layer() for _ in range(n_layers)]
        self.hW, self.hb = _lin(rng, d, 2)
        self.drop_rng = np.random.RandomState(seed + 7)
        self.last_gate = None; self.last_attn = None

    def params(self):
        ps = []
        for e in self.enc.values(): ps += [e["W"], e["b"], e["g"], e["beta"]]
        ps += [self.gW, self.gb] if self.fusion == "gated" else [self.mW, self.mb]
        for m in self.names:
            if m in self.menc: ps += list(self.menc[m].values())
        for L in self.layers: ps += list(L.values())
        return ps + [self.hW, self.hb]

    def state(self): return [p.data.copy() for p in self.params()]
    def load(self, st):
        for p, s in zip(self.params(), st): p.data = s.copy()

    def _mha(self, x, L, train):
        B, Tn, d = x.shape; h = self.h; dh = d // h
        qkv = linear(x, L["inW"], L["inb"])
        q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]
        sp = lambda t: transpose(reshape(t, (B, Tn, h, dh)), (0, 2, 1, 3))
        q, k, v = sp(q), sp(k), sp(v)
        s = mul(matmul(q, transpose(k, (0, 1, 3, 2))), T(1 / math.sqrt(dh)))
        a = softmax(s, -1); self.last_attn = a.data
        a = dropout(a, self.p, self.drop_rng, train)
        o = transpose(matmul(a, v), (0, 2, 1, 3))
        return linear(reshape(o, (B, Tn, d)), L["outW"], L["outb"])

    def forward(self, x, q, train=False):
        h = []
        for m in self.names:
            e = self.enc[m]; hm = layernorm(gelu(linear(T(x[m]), e["W"], e["b"])), e["g"], e["beta"])
            if self.mod_enc:
                hm = self._layer(add(hm, T(self.pe[:, :hm.shape[1]])), self.menc[m], train)
            h.append(hm)
        if self.fusion == "gated":
            gin = concat(h + ([T(q)] if self.gate_q else []), -1)
            a = softmax(linear(gin, self.gW, self.gb), -1); self.last_gate = a.data
            z = None
            for i in range(len(h)):
                term = mul(a[..., i:i + 1], h[i]); z = term if z is None else add(z, term)
        else:
            z = linear(concat(h, -1), self.mW, self.mb)
        if not self.mod_enc:
            z = add(z, T(self.pe[:, :z.shape[1]]))
        for L in self.layers:
            z = self._layer(z, L, train)
        return linear(z[:, -1], self.hW, self.hb)

    def _layer(self, z, L, train):
        a = self._mha(z, L, train)
        z = layernorm(add(z, dropout(a, self.p, self.drop_rng, train)), L["n1g"], L["n1b"])
        ff = linear(dropout(gelu(linear(z, L["l1W"], L["l1b"])), self.p, self.drop_rng, train), L["l2W"], L["l2b"])
        return layernorm(add(z, dropout(ff, self.p, self.drop_rng, train)), L["n2g"], L["n2b"])

    def final_attention(self):
        return self.last_attn.mean(1)[:, -1, :]
