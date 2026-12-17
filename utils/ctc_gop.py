"""Exact CTC arithmetic for goodness-of-pronunciation scoring.

Everything here is log-space torch float64 and independent of any recognizer.
`E` is a (T, K) emission matrix (log posteriors, possibly prior-normalised);
column 0 is blank. A canonical sequence is a list of N label ids plus N+1
junction flags; junction `w_j` sits between label j and label j+1
(`w_0` before the first label, `w_N` after the last).

Graph states s = 0..2N: an even s is junction s/2, an odd s is label (s+1)/2.
A wildcard junction emits 0.0 on every frame (it absorbs any audio at no cost),
a normal junction emits the blank log probability.

GOP-SF-SD follows Cao et al. (arXiv:2507.16838): for slot i the score is
`log p(L_C|O) - log sum_{L in L_SD(i)} p(L|O)` where slot i is replaced by any
competitor phone or deleted, marginalised over all segmentations. It is computed
analytically from the forward and backward variables of the canonical graph, so
the cost is one loop over T for all (slot, competitor) pairs together.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

NEG = float("-inf")
N_SPECIAL = 4            # ids 0..3 = blank, <sos>, <eos>, <unk>: never labels or competitors
PRIOR_FLOOR = 1e-4


def _t(x, dtype=torch.float64, device=None) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype, device=device if device is not None else x.device)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def emissions(lp, prior, lam: float) -> torch.Tensor:
    """E[t,k] = lp[t,k] - lam*log(pi(k)) for k != 0; blank is untouched.

    `prior` is the native phone prior (length K); it is floored at 1e-4 here.
    """
    lp = _t(lp)
    if lam == 0.0 or prior is None:
        return lp.clone()
    pi = _t(prior, device=lp.device).clamp_min(PRIOR_FLOOR)
    adj = -lam * torch.log(pi)
    adj[0] = 0.0
    return lp + adj[None, :]


def _wild_vec(n: int, wild) -> list[bool]:
    if wild is None:
        return [False] * (n + 1)
    w = [bool(x) for x in wild]
    if len(w) != n + 1:
        raise ValueError(f"wild must have N+1={n + 1} entries, got {len(w)}")
    return w


def _graph(E: torch.Tensor, labels, wild):
    """Per-state emissions (T,S) and the skip-transition mask (S,)."""
    n = len(labels)
    w = _wild_vec(n, wild)
    S = 2 * n + 1
    ext = torch.zeros(S, dtype=torch.long, device=E.device)
    if n:
        ext[1::2] = torch.as_tensor(list(labels), dtype=torch.long, device=E.device)
    e = E[:, ext].clone()
    for j, flag in enumerate(w):
        if flag:
            e[:, 2 * j] = 0.0
    skip = torch.zeros(S, dtype=torch.bool, device=E.device)    # s <- s-2 allowed
    for i in range(2, n + 1):
        if labels[i - 1] != labels[i - 2]:
            skip[2 * i - 1] = True
    return e, skip


def _lse(*xs):
    return torch.logsumexp(torch.stack(torch.broadcast_tensors(*xs)), dim=0)


def ctc_forward(E, labels, wild=None) -> torch.Tensor:
    """alpha (T,S): log mass of paths ending in state s at frame t (emission t included)."""
    E = _t(E)
    e, skip = _graph(E, labels, wild)
    T, S = e.shape
    alpha = torch.full((T, S), NEG, dtype=E.dtype, device=E.device)
    a = torch.full((S,), NEG, dtype=E.dtype, device=E.device)
    a[0] = e[0, 0]
    if S > 1:
        a[1] = e[0, 1]
    alpha[0] = a
    ninf = torch.full((2,), NEG, dtype=E.dtype, device=E.device)
    for t in range(1, T):
        p1 = torch.cat([ninf[:1], a[:-1]])
        p2 = torch.cat([ninf, a[:-2]]) if S > 2 else torch.full_like(a, NEG)
        p2 = torch.where(skip, p2, torch.full_like(p2, NEG))
        a = e[t] + torch.logsumexp(torch.stack([a, p1, p2]), dim=0)
        alpha[t] = a
    return alpha


def ctc_backward(E, labels, wild=None) -> torch.Tensor:
    """beta (T,S): log mass of path suffixes starting in state s at frame t (emission t included)."""
    E = _t(E)
    e, skip = _graph(E, labels, wild)
    T, S = e.shape
    beta = torch.full((T, S), NEG, dtype=E.dtype, device=E.device)
    b = torch.full((S,), NEG, dtype=E.dtype, device=E.device)
    b[S - 1] = e[T - 1, S - 1]
    if S > 1:
        b[S - 2] = e[T - 1, S - 2]
    beta[T - 1] = b
    ninf = torch.full((2,), NEG, dtype=E.dtype, device=E.device)
    for t in range(T - 2, -1, -1):
        n1 = torch.cat([b[1:], ninf[:1]])
        n2 = torch.cat([b[2:], ninf]) if S > 2 else torch.full_like(b, NEG)
        skip_fwd = torch.cat([skip[2:], torch.zeros(2, dtype=torch.bool, device=b.device)])
        n2 = torch.where(skip_fwd, n2, torch.full_like(n2, NEG))
        b = e[t] + torch.logsumexp(torch.stack([b, n1, n2]), dim=0)
        beta[t] = b
    return beta


def sequence_logp(E, labels, wild=None) -> float:
    """log p(labels | O) summed over all alignments (CTC with optional wildcard junctions)."""
    E = _t(E)
    n = len(labels)
    T = E.shape[0]
    if n == 0:
        return float(E[:, 0].sum()) if not (wild and wild[0]) else 0.0
    if T == 0:
        return NEG
    e, skip = _graph(E, labels, wild)
    S = e.shape[1]
    a = torch.full((S,), NEG, dtype=E.dtype, device=E.device)
    a[0] = e[0, 0]
    a[1] = e[0, 1]
    ninf = torch.full((2,), NEG, dtype=E.dtype, device=E.device)
    for t in range(1, T):
        p1 = torch.cat([ninf[:1], a[:-1]])
        p2 = torch.cat([ninf, a[:-2]]) if S > 2 else torch.full_like(a, NEG)
        p2 = torch.where(skip, p2, torch.full_like(p2, NEG))
        a = e[t] + torch.logsumexp(torch.stack([a, p1, p2]), dim=0)
    return float(torch.logsumexp(a[S - 2:], dim=0))


def ctc_viterbi_spans(E, labels, wild=None) -> list[tuple[int, int]]:
    """Best-path (first, last) frame of every label state; (-1, -1) when infeasible."""
    E = _t(E)
    n = len(labels)
    if n == 0:
        return []
    e, skip = _graph(E, labels, wild)
    T, S = e.shape
    if T < 1:
        return [(-1, -1)] * n
    delta = torch.full((S,), NEG, dtype=E.dtype, device=E.device)
    delta[0] = e[0, 0]
    delta[1] = e[0, 1]
    bp = torch.zeros((T, S), dtype=torch.uint8, device=E.device)
    ninf = torch.full((2,), NEG, dtype=E.dtype, device=E.device)
    for t in range(1, T):
        p1 = torch.cat([ninf[:1], delta[:-1]])
        p2 = torch.cat([ninf, delta[:-2]]) if S > 2 else torch.full_like(delta, NEG)
        p2 = torch.where(skip, p2, torch.full_like(p2, NEG))
        stack = torch.stack([delta, p1, p2])
        best, arg = stack.max(dim=0)
        bp[t] = arg.to(torch.uint8)
        delta = e[t] + best
    end = S - 1 if S == 1 or delta[S - 1] >= delta[S - 2] else S - 2
    if not torch.isfinite(delta[end]):
        return [(-1, -1)] * n
    bpn = bp.cpu().numpy()
    s = int(end)
    first = [-1] * n
    last = [-1] * n
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            i = (s + 1) // 2 - 1
            last[i] = t if last[i] < 0 else last[i]
            first[i] = t
        if t > 0:
            s -= int(bpn[t, s])
    return list(zip(first, last))


@dataclass
class SFResult:
    logp: float
    gop_sd: np.ndarray       # (N,) <= 0
    occ: np.ndarray          # (N,) >= 1, expected frames occupied by the slot
    pp_af: np.ndarray        # (N,) logZ - max non-canonical alternative

    @property
    def gop_sd_norm(self) -> np.ndarray:
        return self.gop_sd / self.occ


def gop_sf_sd(E, labels, wild=None, competitors=None, max_cells: float = 5e7) -> SFResult:
    """GOP-SF-SD, its occupancy and PP-AF for every slot (see module docstring)."""
    E = _t(E)
    n = len(labels)
    T, K = E.shape
    dev, dt = E.device, E.dtype
    alpha = ctc_forward(E, labels, wild)
    beta = ctc_backward(E, labels, wild)
    S = 2 * n + 1
    logz = float(torch.logsumexp(alpha[T - 1, S - 2:], dim=0)) if n else NEG
    if not np.isfinite(logz):
        return SFResult(NEG, np.full(n, NEG), np.ones(n), np.full(n, NEG))

    # padded-time tables, tau = 0..T+1, one row per slot
    Alab = torch.full((n, T + 2), NEG, dtype=dt, device=dev)
    Ablk = torch.full((n, T + 2), NEG, dtype=dt, device=dev)
    Blab = torch.full((n, T + 2), NEG, dtype=dt, device=dev)
    Bblk = torch.full((n, T + 2), NEG, dtype=dt, device=dev)
    for i in range(1, n + 1):
        if i >= 2:
            Alab[i - 1, 1:T + 1] = alpha[:, 2 * i - 3]
        Ablk[i - 1, 1:T + 1] = alpha[:, 2 * i - 2]
        Bblk[i - 1, 1:T + 1] = beta[:, 2 * i]
        if i < n:
            Blab[i - 1, 1:T + 1] = beta[:, 2 * i + 1]
    Ablk[0, 0] = 0.0
    Bblk[n - 1, T + 1] = 0.0

    lab = torch.as_tensor(list(labels), dtype=torch.long, device=dev)
    prev_lab = torch.cat([torch.full((1,), -1, dtype=torch.long, device=dev), lab[:-1]])
    next_lab = torch.cat([lab[1:], torch.full((1,), -1, dtype=torch.long, device=dev)])

    # competitor columns
    if competitors is None:
        comp = [k for k in range(N_SPECIAL, K)]
    else:
        comp = sorted(set(int(c) for c in competitors) - set(range(N_SPECIAL)))
    qids_all = sorted(set(comp) | set(int(x) for x in labels))
    comp_set = set(comp)
    qids = torch.as_tensor(qids_all, dtype=torch.long, device=dev)
    Q = len(qids_all)
    # M[i,q]: q is a competitor of slot i (its own label is always one)
    M = torch.zeros((n, Q), dtype=torch.bool, device=dev)
    in_comp = torch.as_tensor([q in comp_set for q in qids_all], dtype=torch.bool, device=dev)
    M[:] = in_comp[None, :]
    M |= qids[None, :] == lab[:, None]
    NOTSELF = qids[None, :] != lab[:, None]

    # deletion
    Aend = Alab.clone()
    Aend[0, 0] = 0.0
    skip_ok = (next_lab != prev_lab)                               # (n,)
    Bstart = torch.where(skip_ok[:, None], _lse(Bblk, Blab), Bblk)   # (n,T+2)
    p_del = torch.logsumexp(Aend[:, 0:T + 1] + Bstart[:, 1:T + 2], dim=1)   # (n,)

    # substitution, chunked over competitors when the cell count is large
    chunk = Q if n * Q * T <= max_cells else max(1, int(max_cells // max(n * T, 1)))
    p_sub = torch.full((n, Q), NEG, dtype=dt, device=dev)
    # occupancy needs P_SD first, so G and B_q are kept per chunk
    parts = []
    for c0 in range(0, Q, chunk):
        sl = slice(c0, min(Q, c0 + chunk))
        qq = qids[sl]
        okA = (qq[None, :] != prev_lab[:, None])                   # (n,q)
        okB = (qq[None, :] != next_lab[:, None])
        Eq = E[:, qq]                                              # (T,q)
        Ab = Ablk[:, 0:T].T[:, :, None]                            # (T,n,1)
        Al = Alab[:, 0:T].T[:, :, None]
        Aq = torch.logaddexp(Ab, torch.where(okA[None], Al, NEG))   # (T,n,q)
        G = torch.empty_like(Aq)
        g = torch.full(okA.shape, NEG, dtype=dt, device=dev)
        for t in range(T):
            g = Eq[t][None, :] + torch.logaddexp(g, Aq[t])
            G[t] = g
        del Aq
        Bb = Bblk[:, 2:T + 2].T[:, :, None]
        Bl = Blab[:, 2:T + 2].T[:, :, None]
        Bq = torch.logaddexp(Bb, torch.where(okB[None], Bl, NEG))
        p_sub[:, sl] = torch.logsumexp(G + Bq, dim=0)
        parts.append((sl, Eq, G, Bq))

    sub_q = torch.where(M, p_sub, torch.full_like(p_sub, NEG))
    p_sd = torch.logaddexp(torch.logsumexp(sub_q, dim=1), p_del)
    gop_sd = logz - p_sd
    non_can = torch.where(M & NOTSELF, p_sub, torch.full_like(p_sub, NEG))
    best_alt = torch.maximum(non_can.max(dim=1).values, p_del)
    pp_af = logz - best_alt

    # occupancy: H(t) = E[t,q] + lse(H(t+1), B_q(t+2)), H(T) = -inf
    occ = torch.ones(n, dtype=dt, device=dev)
    acc = torch.full((n,), NEG, dtype=dt, device=dev)
    for sl, Eq, G, Bq in parts:
        Mq = M[:, sl]
        H = torch.full_like(G[0], NEG)
        for t in range(T - 1, -1, -1):
            H = Eq[t][None, :] + torch.logaddexp(H, Bq[t])
            term = G[t] + H - Eq[t][None, :]
            term = torch.where(Mq, term, torch.full_like(term, NEG))
            acc = torch.logaddexp(acc, torch.logsumexp(term, dim=1))
    occ = torch.clamp(torch.exp(acc - p_sd), min=1.0)
    occ = torch.where(torch.isfinite(acc), occ, torch.ones_like(occ))
    return SFResult(logz, gop_sd.cpu().numpy(), occ.cpu().numpy(), pp_af.cpu().numpy())


# ------------------------------------------------------------------ baselines

def greedy_decode(lp) -> list[int]:
    lp = _t(lp)
    ids = lp.argmax(dim=1).tolist()
    out, prev = [], -1
    for k in ids:
        if k != prev and k >= N_SPECIAL:
            out.append(k)
        prev = k
    return out


def align_matches(canon: list[int], hyp: list[int]) -> list[int]:
    """Levenshtein backtrace; 1 for each canonical symbol that is matched, else 0."""
    n, m = len(canon), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (canon[i - 1] != hyp[j - 1]))
    out = [0] * n
    i, j = n, m
    while i > 0 and j > 0:
        if d[i, j] == d[i - 1, j - 1] + (canon[i - 1] != hyp[j - 1]):
            out[i - 1] = int(canon[i - 1] == hyp[j - 1])
            i -= 1
            j -= 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def frame_baselines(lp, z, spans, labels, prior) -> dict[str, np.ndarray]:
    """Viterbi-segment baselines: gop_sa, gop_nn (Hu 2015), maxlogit, pn_maxlogit.

    Higher means better pronounced for every key. Infeasible spans score -inf.
    """
    lp = _t(lp)
    z = _t(z, device=lp.device)
    n = len(labels)
    pi = np.maximum(np.asarray(prior, dtype=np.float64), PRIOR_FLOOR)
    out = {k: np.full(n, NEG) for k in ("gop_sa", "gop_nn", "maxlogit", "pn_maxlogit")}
    for i, (a, b) in enumerate(spans):
        if a < 0:
            continue
        seg = lp[a:b + 1]
        l = labels[i]
        mean_lp = seg.mean(dim=0)
        out["gop_sa"][i] = float(mean_lp[l])
        out["gop_nn"][i] = float(mean_lp[l] - mean_lp[N_SPECIAL:].max())
        ml = float(z[a:b + 1, l].max())
        out["maxlogit"][i] = ml
        out["pn_maxlogit"][i] = ml - float(np.log(pi[l]))
    return out
