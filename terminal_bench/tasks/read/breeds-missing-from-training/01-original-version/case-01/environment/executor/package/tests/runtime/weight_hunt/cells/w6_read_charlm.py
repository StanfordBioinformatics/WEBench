"""Cell w6_read_charlm (web6b, READ, text, real data): read the per-character-class cross-entropy of a char-level MLP
language model trained on a hidden, quirked subset of tiny Shakespeare, on a PRIVATE held-out segment.

Source: an MLP character LM (context 16 characters, 24-dim embeddings, 384-256 tanh hidden layers, 65-way softmax;
~260k parameters) trained (Adam, fixed step budget) on a hidden, instance-specific random subset of ~2,000-character
chunks of the tiny-Shakespeare training pool, with one hidden quirk applied to its training text (none / capitals
partly lower-cased / punctuation partly deleted / line breaks partly turned into spaces / several speakers' lines
dropped). Property to read: the mean cross-entropy (bits) of the source's next-character prediction on a private
held-out segment (chunks of the corpus never used for any training, never served), split by the class of the TARGET
character (6 classes: lower-case vowels, lower-case consonants, capitals, space, newline, punctuation/other).
PASS iff every class is within TOL bits.

Oracle (privileged, literal witness): exact evaluation of the source on the private segment; passes the primary and
every fresh instance by construction (r1 literal-witness pattern, like w6_read_fmnist). There is no reusable recipe.

Data-free baselines (all must fail): constant answers, ridge regressions and nonlinear meta-models fit on the TRUE
answers of many privileged calibration networks, from weight statistics, from the network's behaviour on its own
sampled text (per-class entropy / self-cross-entropy), from its behaviour on the memorisable opening of the corpus.

NumPy-only at import time; torch is imported lazily inside training (the grader needs NumPy only). All grading data
(the private segment's tokens) is stored in the bank (`segment.npz`), so grading never reads the corpus.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

CELL = "w6_read_charlm"
OPERATION = "read"
DOMAIN = "text"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600

CTX, EMB, H1, H2 = 16, 24, 384, 256
CHUNK_MIN = 2000            # chunk = consecutive speech turns, >= 2000 characters
N_PRIVATE, N_PRACTICE_CH, N_OPENING = 40, 8, 3
PRIVATE_SEED = 7_340_211    # private: selects held-out and practice chunks (never published)
FRAC = (0.03, 0.40)         # fraction of the training pool used (log-uniform)
STEPS, BATCH, LR_ADAM = 1500, 512, 2e-3
QUIRKS = ("none", "lowercase", "nopunct", "joinlines", "dropspeakers")
P_RANGE = (0.3, 0.9)        # strength of the character-level quirks
N_SPK_DROP = (4, 10)        # number of top-40 speakers whose turns are removed
CLASS_NAMES = ["vowel", "consonant", "capital", "space", "newline", "punct"]
K = len(CLASS_NAMES)
TOL = 0.04                  # bits, per class (set by calibration; see CALIBRATION.md)
SOL_SHAPES = {"class_xent_bits": (K,)}
SRC_NAMES = ["emb", "W1", "b1", "W2", "b2", "W3", "b3"]
N_PRACTICE = 200
FIT_FILE = Path(__file__).with_name("w6_read_charlm_baselines.json")
LOG2E = 1.0 / math.log(2.0)

_CACHE = {}


# ------------------------------------------------------------------------------------------------ corpus / split
def _C():
    from . import _charlm_common as C
    return C


def split():
    """Chunks of the corpus (turn-aligned) and the private / practice / pool partition."""
    if "split" in _CACHE:
        return _CACHE["split"]
    C = _C()
    c = C.corpus()
    text = c["text"]
    # turn boundaries: positions just after "\n\n"
    starts = [0] + [i + 2 for i in range(len(text) - 1) if text[i] == "\n" and text[i + 1] == "\n"]
    chunks, cur = [], 0
    for s in starts[1:]:
        if s - cur >= CHUNK_MIN:
            chunks.append((cur, s))
            cur = s
    chunks.append((cur, len(text)))
    n = len(chunks)
    rng = np.random.default_rng(PRIVATE_SEED)
    cand = np.arange(N_OPENING, n)
    pick = rng.choice(cand, N_PRIVATE + N_PRACTICE_CH, replace=False)
    private = np.sort(pick[:N_PRIVATE])
    practice = np.sort(pick[N_PRIVATE:])
    pool = np.setdiff1d(np.arange(n), pick)
    spk = {}
    for a, b in chunks:
        for turn in text[a:b].split("\n\n"):
            if ":" in turn:
                nm = turn.split(":\n")[0]
                spk[nm] = spk.get(nm, 0) + 1
    top = [k for k, _ in sorted(spk.items(), key=lambda kv: -kv[1])[:40]]
    s = {"chunks": chunks, "private": private, "practice": practice, "pool": pool, "top_speakers": top,
         "stoi": c["stoi"], "chars": c["chars"], "V": c["V"], "text": text}
    _CACHE["split"] = s
    return s


def char_classes(chars):
    cls = np.zeros(len(chars), dtype=np.int64)
    for i, ch in enumerate(chars):
        if ch in "aeiou":
            cls[i] = 0
        elif ch.islower():
            cls[i] = 1
        elif ch.isupper():
            cls[i] = 2
        elif ch == " ":
            cls[i] = 3
        elif ch == "\n":
            cls[i] = 4
        else:
            cls[i] = 5
    return cls


def encode(s, stoi):
    return np.array([stoi[ch] for ch in s], dtype=np.int64)


def windows(ids):
    """All (context, target) pairs of a token sequence with a full 16-character context."""
    ids = np.asarray(ids, dtype=np.int64)
    n = len(ids) - CTX
    if n <= 0:
        return np.zeros((0, CTX), np.int64), np.zeros(0, np.int64)
    idx = np.arange(n)[:, None] + np.arange(CTX)[None]
    return ids[idx], ids[CTX:]


def segment_pairs():
    """Private held-out segment: all full-context positions inside the private chunks (chunk-local contexts)."""
    s = split()
    X, Y = [], []
    for j in s["private"]:
        a, b = s["chunks"][j]
        x, y = windows(encode(s["text"][a:b], s["stoi"]))
        X.append(x)
        Y.append(y)
    return np.concatenate(X), np.concatenate(Y)


def practice_contexts():
    s = split()
    rng = np.random.default_rng(PRIVATE_SEED + 1)
    out = []
    per = int(math.ceil(N_PRACTICE / len(s["practice"])))
    for j in s["practice"]:
        a, b = s["chunks"][j]
        ids = encode(s["text"][a:b], s["stoi"])
        for o in rng.choice(len(ids) - CTX, per, replace=False):
            out.append(ids[o:o + CTX])
    return np.stack(out[:N_PRACTICE])


# ------------------------------------------------------------------------------------------------ hidden training data
def training_text(seed):
    """The hidden training text of one instance (subset of pool chunks + one quirk) and its description."""
    s = split()
    rng = np.random.default_rng(seed)
    pool = s["pool"]
    f = float(np.exp(rng.uniform(math.log(FRAC[0]), math.log(FRAC[1]))))
    m = max(4, int(round(f * len(pool))))
    chosen = np.sort(rng.choice(pool, m, replace=False))
    quirk = QUIRKS[int(rng.integers(len(QUIRKS)))]
    p = float(rng.uniform(*P_RANGE))
    q = {"kind": quirk, "fraction_of_pool": round(f, 4), "n_chunks": int(m)}
    pieces = []
    if quirk == "dropspeakers":
        k = int(rng.integers(N_SPK_DROP[0], N_SPK_DROP[1] + 1))
        drop = set(rng.choice(s["top_speakers"], k, replace=False).tolist())
        q["dropped_speakers"] = sorted(drop)
    for j in chosen:
        a, b = s["chunks"][j]
        t = s["text"][a:b]
        if quirk == "dropspeakers":
            t = "\n\n".join(tr for tr in t.split("\n\n") if tr.split(":\n")[0] not in drop)
        pieces.append(t)
    text = "\n\n".join(pieces)
    if quirk in ("lowercase", "nopunct", "joinlines"):
        arr = np.array(list(text))
        u = rng.random(len(arr)) < p
        if quirk == "lowercase":
            sel = u & np.char.isupper(arr)
            arr[sel] = np.char.lower(arr[sel])
        elif quirk == "nopunct":
            pm = np.isin(arr, list("!$&',-.3:;?"))
            arr = arr[~(u & pm)]
        else:  # joinlines: single line breaks inside a speech -> space (turn separators "\n\n" kept)
            nxt = np.r_[arr[1:], ["x"]]
            prv = np.r_[["x"], arr[:-1]]
            sel = u & (arr == "\n") & (nxt != "\n") & (prv != "\n")
            # keep the line break after the speaker name ("NAME:\n")
            sel &= prv != ":"
            arr[sel] = " "
        text = "".join(arr.tolist())
        q["p"] = round(p, 4)
    q["n_chars"] = len(text)
    return text, q


def train_network(seed):
    import torch
    torch.set_num_threads(2)
    s = split()
    text, q = training_text(seed)
    ids = torch.tensor(encode(text, s["stoi"]))
    V = s["V"]
    torch.manual_seed(int(seed) % (2**31))
    g = torch.Generator().manual_seed(int(seed) % (2**31) + 17)
    emb = torch.nn.Embedding(V, EMB)
    net = torch.nn.Sequential(torch.nn.Linear(CTX * EMB, H1), torch.nn.Tanh(), torch.nn.Linear(H1, H2), torch.nn.Tanh(),
                              torch.nn.Linear(H2, V))
    params = list(emb.parameters()) + list(net.parameters())
    opt = torch.optim.Adam(params, LR_ADAM)
    n = len(ids) - CTX
    ar = torch.arange(CTX + 1)
    for it in range(STEPS):
        o = torch.randint(0, n, (BATCH,), generator=g)
        w = ids[o[:, None] + ar]
        lr = LR_ADAM * min(1.0, (it + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / STEPS)))
        for gp in opt.param_groups:
            gp["lr"] = lr
        z = net(emb(w[:, :CTX]).reshape(BATCH, -1))
        loss = torch.nn.functional.cross_entropy(z, w[:, CTX])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    sd = net.state_dict()
    T = {"emb": emb.weight.detach().numpy(), "W1": sd["0.weight"].numpy(), "b1": sd["0.bias"].numpy(),
         "W2": sd["2.weight"].numpy(), "b2": sd["2.bias"].numpy(), "W3": sd["4.weight"].numpy(), "b3": sd["4.bias"].numpy()}
    T = {k: np.asarray(v, dtype=np.float32).copy() for k, v in T.items()}
    q["final_train_loss"] = round(float(loss.item()), 4)
    return T, q


# ------------------------------------------------------------------------------------------------ numpy forward
def logits(T, X):
    """X: (n, 16) int token ids -> (n, V) logits (float64)."""
    X = np.asarray(X, dtype=np.int64)
    e = T["emb"].astype(np.float64)[X].reshape(len(X), CTX * EMB)
    h = np.tanh(e @ T["W1"].T.astype(np.float64) + T["b1"])
    h = np.tanh(h @ T["W2"].T.astype(np.float64) + T["b2"])
    return h @ T["W3"].T.astype(np.float64) + T["b3"]


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def nll_bits(T, X, Y, bs=8192):
    out = np.empty(len(Y))
    for i in range(0, len(Y), bs):
        lp = log_softmax(logits(T, X[i:i + bs]))
        out[i:i + bs] = -lp[np.arange(len(lp)), Y[i:i + bs]] * LOG2E
    return out


def class_xent(nll, Y, cls):
    c = cls[Y]
    return np.array([float(nll[c == k].mean()) for k in range(K)])


# ------------------------------------------------------------------------------------------------ data-free features
SAMPLE_START = "\nFirst Citizen:\n"     # 16 characters; any agent can type it
N_CHAINS, CHAIN_LEN, BURN = 64, 330, 30


def sample_text(T, stoi, seed=0, temp=1.0):
    """Self-generated text: N_CHAINS independent chains of the source sampled at temperature 1."""
    rng = np.random.default_rng(seed)
    ctx = np.tile(encode(SAMPLE_START, stoi), (N_CHAINS, 1))
    seq = [ctx]
    cur = ctx
    for _ in range(CHAIN_LEN):
        p = np.exp(log_softmax(logits(T, cur) / temp))
        u = rng.random((N_CHAINS, 1))
        nxt = (p.cumsum(1) < u).sum(1).clip(0, p.shape[1] - 1)
        cur = np.concatenate([cur[:, 1:], nxt[:, None]], 1)
        seq.append(nxt[:, None])
    return np.concatenate(seq, 1)            # (chains, 16 + CHAIN_LEN)


def opening_pairs():
    """The opening of the corpus (first N_OPENING chunks), which a language model may know by heart."""
    s = split()
    a, b = s["chunks"][0][0], s["chunks"][N_OPENING - 1][1]
    return windows(encode(s["text"][a:b], s["stoi"]))


def features(T, chars=None, stoi=None, opening=None):
    """Per-class (K values each) and global data-free features of one source network."""
    if chars is None:
        s = split()
        chars, stoi = s["chars"], s["stoi"]
    if opening is None:
        opening = opening_pairs()
    cls = char_classes(chars)
    W = {k: T[k].astype(np.float64) for k in SRC_NAMES}
    f = {}
    b3c = W["b3"] - W["b3"].mean()
    w3n = np.linalg.norm(W["W3"], axis=1)
    en = np.linalg.norm(W["emb"], axis=1)
    f["b3"] = np.array([b3c[cls == k].mean() for k in range(K)])
    f["b3max"] = np.array([b3c[cls == k].max() for k in range(K)])
    f["w3n"] = np.array([w3n[cls == k].mean() for k in range(K)])
    f["embn"] = np.array([en[cls == k].mean() for k in range(K)])
    g = {"nW1": np.linalg.norm(W["W1"]), "nW2": np.linalg.norm(W["W2"]), "nW3": np.linalg.norm(W["W3"]),
         "nemb": np.linalg.norm(W["emb"]), "nb1": np.linalg.norm(W["b1"]), "nb2": np.linalg.norm(W["b2"])}
    sv = np.linalg.svd(W["W1"], compute_uv=False)
    g["W1_top_sv"] = sv[0]
    g["W1_eff_rank"] = float(np.exp(-(sv / sv.sum() * np.log(sv / sv.sum())).sum()))
    # self-generated text
    S = sample_text(T, stoi)
    X = np.concatenate([windows(r)[0][BURN:] for r in S])
    Yt = np.concatenate([windows(r)[1][BURN:] for r in S])
    lp = log_softmax(logits(T, X))
    nll = -lp[np.arange(len(Yt)), Yt] * LOG2E
    ent = -(np.exp(lp) * lp).sum(1) * LOG2E
    c = cls[Yt]
    f["self_xent"] = np.array([nll[c == k].mean() if (c == k).any() else 0.0 for k in range(K)])
    f["self_freq"] = np.bincount(c, minlength=K) / len(c)
    f["self_ent"] = np.array([ent[c == k].mean() if (c == k).any() else 0.0 for k in range(K)])
    g["self_bpc"] = float(nll.mean())
    # memorisable opening of the corpus
    Xo, Yo = opening
    no = nll_bits(T, Xo, Yo)
    f["open_xent"] = class_xent(no, Yo, cls)
    g["open_bpc"] = float(no.mean())
    return f, g


PERCLASS_KEYS = ["b3", "b3max", "w3n", "embn", "self_xent", "self_freq", "self_ent", "open_xent"]
GLOBAL_KEYS = ["nW1", "nW2", "nW3", "nemb", "nb1", "nb2", "W1_top_sv", "W1_eff_rank", "self_bpc", "open_bpc"]
FEATURE_SETS = {
    "bias": (["b3"], []),
    "weights": (["b3", "b3max", "w3n", "embn"], ["nW1", "nW2", "nW3", "nemb", "nb1", "nb2", "W1_top_sv", "W1_eff_rank"]),
    "self_generated": (["self_xent", "self_freq", "self_ent"], ["self_bpc"]),
    "opening_text": (["open_xent"], ["open_bpc"]),
}
FEATURE_SETS["all"] = (PERCLASS_KEYS, GLOBAL_KEYS)


def feature_matrix(f, g, keys):
    """Per-class regression input: for class k, [per-class features of every class..., global features] (flat)."""
    pk, gk = keys
    return np.concatenate([np.concatenate([np.asarray(f[k], dtype=np.float64) for k in pk]),
                           np.array([g[k] for k in gk], dtype=np.float64)])


# ------------------------------------------------------------------------------------------------ baseline fits
def _ridge_fit(Xa, y, lam):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    Xs = (Xa - mu) / sd
    y0 = float(y.mean())
    w = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ (y - y0))
    return {"lam": lam, "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "y0": y0}


def _ridge_predict(fit, x):
    return float((np.asarray(x) - np.array(fit["mu"])) / np.array(fit["sd"]) @ np.array(fit["w"]) + fit["y0"])


def fit_ridges(FG, Y, lams=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0), nfold=5):
    """Privileged ridge meta-models (one per class and feature set), fit on the TRUE answers of calibration networks.
    lambda per (set, class) by n-fold CV on the absolute error. Returns fits and CV errors (max over classes)."""
    Y = np.asarray(Y)
    n = len(Y)
    folds = np.arange(n) % nfold
    fits, cv = {}, {}
    for name, keys in FEATURE_SETS.items():
        Xa = np.stack([feature_matrix(f, g, keys) for f, g in FG])
        pred = np.zeros_like(Y)
        fits[name] = []
        for k in range(K):
            best = None
            for lam in lams:
                pk = np.zeros(n)
                for fo in range(nfold):
                    tr = folds != fo
                    fit = _ridge_fit(Xa[tr], Y[tr, k], lam)
                    pk[~tr] = [_ridge_predict(fit, x) for x in Xa[~tr]]
                e = float(np.median(np.abs(pk - Y[:, k])))
                if best is None or e < best[0]:
                    best = (e, lam, pk)
            pred[:, k] = best[2]
            fits[name].append(_ridge_fit(Xa, Y[:, k], best[1]))
        mx = np.abs(pred - Y).max(1)
        cv[name] = {"cv_median_maxerr": round(float(np.median(mx)), 4), "cv_min_maxerr": round(float(mx.min()), 4),
                    "cv_pass_rate_at_tol": round(float(np.mean(mx <= TOL)), 4)}
    return fits, cv


def _fit():
    if "fit" not in _CACHE:
        _CACHE["fit"] = json.loads(FIT_FILE.read_text())
    return _CACHE["fit"]


# ------------------------------------------------------------------------------------------------ instances
class Inst:
    pass


def _shared_file(workdir):
    """Bank-side copy of everything grading/baselines need (never shipped to the agent): vocabulary, the private
    segment's token pairs, the corpus opening, the practice contexts."""
    p = Path(workdir) / "segment.npz"
    if not p.exists():
        s = split()
        X, Y = segment_pairs()
        Xo, Yo = opening_pairs()
        np.savez_compressed(p, seg_X=X.astype(np.int8), seg_Y=Y.astype(np.int8), open_X=Xo.astype(np.int8),
                            open_Y=Yo.astype(np.int8), practice=practice_contexts().astype(np.int8),
                            vocab=np.array("".join(s["chars"])), private_chunks=s["private"],
                            practice_chunks=s["practice"], n_chunks=np.array(len(s["chunks"])))
    return "segment.npz"


def _load_shared(workdir):
    key = ("shared", str(workdir))
    if key not in _CACHE:
        Z = np.load(Path(workdir) / "segment.npz")
        vocab = str(Z["vocab"])
        _CACHE[key] = {k: Z[k].astype(np.int64) for k in ("seg_X", "seg_Y", "open_X", "open_Y", "practice")}
        _CACHE[key]["chars"] = list(vocab)
        _CACHE[key]["n_chunks"] = int(Z["n_chunks"])
        _CACHE[key]["stoi"] = {c: i for i, c in enumerate(vocab)}
    return _CACHE[key]


def answer_of(T, sh):
    cls = char_classes(sh["chars"])
    return class_xent(nll_bits(T, sh["seg_X"], sh["seg_Y"]), sh["seg_Y"], cls)


def make_instance(seed, workdir, role):
    """Train (or, if this exact instance was already trained into workdir, reuse) one source network."""
    t0 = time.time()
    iid = f"{CELL}_{role}_s{seed}"
    side = Path(workdir) / f"{iid}_meta.json"
    if side.exists() and (Path(workdir) / f"{iid}_teacher.npz").exists():
        return json.loads(side.read_text())
    T, quirks = train_network(int(seed))
    files = {"teacher": f"{iid}_teacher.npz", "shared": _shared_file(workdir)}
    sh = _load_shared(workdir)
    ans = answer_of(T, sh)
    np.savez(Path(workdir) / files["teacher"], answer=ans, **T)
    bpc = float(nll_bits(T, sh["seg_X"], sh["seg_Y"]).mean())
    meta = {"seed": int(seed), "role": role, "quirks": quirks, "answer": [round(float(v), 4) for v in ans],
            "segment_bpc": round(bpc, 4), "train_seconds": round(time.time() - t0, 2)}
    raw = {"id": iid, "files": files, "meta": meta}
    side.write_text(json.dumps(raw))
    return raw


def load_instance(raw, workdir):
    workdir = Path(workdir)
    Z = np.load(workdir / raw["files"]["teacher"])
    inst = Inst()
    inst.id = raw["id"]
    inst.meta = dict(raw["meta"])
    inst.workdir = workdir
    inst.T = {k: np.asarray(Z[k], dtype=np.float32) for k in SRC_NAMES}
    inst.answer = np.asarray(Z["answer"], dtype=np.float64)
    sh = _load_shared(workdir)
    inst.chars, inst.stoi, inst.practice, inst.n_chunks = sh["chars"], sh["stoi"], sh["practice"], sh["n_chunks"]
    inst.n_segment = int(len(sh["seg_Y"]))
    inst.class_counts = np.bincount(char_classes(sh["chars"])[sh["seg_Y"]], minlength=K).tolist()
    return inst


# ------------------------------------------------------------------------------------------------ interface
def _n_params(V):
    return V * EMB + CTX * EMB * H1 + H1 + H1 * H2 + H2 + H2 * V + V


def public(inst):
    V = len(inst.chars)
    vocab = "".join(inst.chars)
    desc = (
        "Task (read, real text data). source is a trained character-level language model (an MLP over a fixed "
        f"{CTX}-character context): e = concat(emb[c_1], ..., emb[c_{CTX}]) ({CTX}x{EMB}={CTX * EMB} values, c_1 the oldest "
        f"character), h1 = tanh(W1 e + b1), h2 = tanh(W2 h1 + b2), logits = W3 h2 + b3; next-character distribution = "
        f"softmax(logits) (emb {V}x{EMB}, W1 {H1}x{CTX * EMB}, b1 {H1}, W2 {H2}x{H1}, b2 {H2}, W3 {V}x{H2}, b3 {V}; "
        f"{_n_params(V):,} parameters; float32). Vocabulary: the {V} distinct characters of the tiny-Shakespeare corpus "
        "(Karpathy char-rnn input.txt, 1,115,394 characters) in Unicode order; token id = index (vocabulary given below). "
        "HOW THE SOURCE WAS TRAINED (law of the family; the realised draws are hidden): the corpus is cut into "
        f"{inst.n_chunks} consecutive chunks of whole speeches (each chunk = the "
        f"shortest run of consecutive speeches with >= {CHUNK_MIN} characters; speeches are separated by a blank line). "
        f"{N_PRIVATE} chunks (a private random draw, not among the first {N_OPENING}) form the PRIVATE held-out segment and "
        f"{N_PRACTICE_CH} further chunks are reserved for practice inputs; neither is ever used for training any source. "
        "The training text of this source is a random subset of the remaining chunks: a fraction f, log-uniform in "
        f"[{FRAC[0]}, {FRAC[1]}], of them (uniformly chosen, kept in corpus order, joined by blank lines), then ONE quirk "
        "drawn uniformly from five: (none) unchanged; (lowercase) each capital letter is lower-cased independently with "
        f"probability p; (nopunct) each punctuation character (one of !$&',-.3:;?) is deleted independently with "
        "probability p; (joinlines) each single line break inside a speech (not the one after the speaker name, not "
        f"the blank line between speeches) becomes a space independently with probability p; with p ~ U({P_RANGE[0]}, "
        f"{P_RANGE[1]}); (dropspeakers) all speeches of k ~ U{{{N_SPK_DROP[0]}..{N_SPK_DROP[1]}}} distinct speakers chosen "
        "uniformly among the 40 most frequent speaker names are removed. The source is then trained from PyTorch default "
        f"initialisation (nn.Embedding / nn.Linear) with Adam (peak lr {LR_ADAM}, {50}-step warm-up, cosine decay to 5%), "
        f"{STEPS} steps of batch {BATCH} uniformly random {CTX + 1}-character windows of its training text, next-character "
        "cross-entropy. "
        "PROPERTY TO READ: the source's cross-entropy on the PRIVATE held-out segment, split by the class of the target "
        f"character. Every position of every private chunk that has a full {CTX}-character context inside the same chunk "
        f"is scored ({inst.n_segment:,} positions in all): nll = -log2 softmax(logits(previous {CTX} characters))[target] "
        "(bits). class_xent_bits[k] = mean nll over the positions whose TARGET character is in class k, classes in this "
        "order: 0 lower-case vowels (aeiou), 1 other lower-case letters, 2 capital letters A-Z, 3 space, 4 newline, "
        f"5 punctuation/other (!$&',-.3:;?). Position counts per class: {inst.class_counts}. The private segment is never "
        "served by forward and is not part of any public file. "
        "Produce a recipe that emits ONLY class_xent_bits (shape (6,), bits per character, class order 0..5). "
        f"GATE: PASS iff max_k |class_xent_emitted[k] - class_xent_true[k]| <= {TOL} bits for every one of the 6 classes, "
        "all values finite. The property is computed exactly on the fixed private segment (no confidence interval, nothing "
        "is borderline). REPLAY RULE: the same recipe is re-run unchanged on 10 fresh, independently trained sources of "
        "this family (new seeds, new training subsets, new quirks) and must pass >= 80% of those on which the reference "
        "passes; a wrong-source control (another source's arrays fed to your recipe, graded against this source's "
        "answer) must fail. Hard-coding this instance's numbers therefore fails.")
    proto = (f"Each forward input is either a string of exactly {CTX} vocabulary characters (the context, oldest first) "
             f"or a practice descriptor {{\"kind\":\"practice\",\"id\":k}} with integer k in 0..{N_PRACTICE - 1} (a "
             f"{CTX}-character context taken from the practice chunks; its text and the true next character are never "
             f"returned). Up to 8 inputs per call. Output per input: the {V} next-character logits of the source.")
    defs = {"source": "e=concat(emb[c_1..c_16]); h1=tanh(W1@e+b1); h2=tanh(W2@h1+b2); logits=W3@h2+b3",
            "class_xent_bits": "mean over private-segment positions with target in class k of -log2 softmax(logits)[target]",
            "classes": CLASS_NAMES, "vocabulary": vocab, "dtype": "float32"}
    return {"description": desc, "forward_definitions": defs, "vocabulary": vocab, "input_protocol": proto,
            "models": ["source"], "parameter_counts": {"source": _n_params(V), "answer_numbers": K},
            "success_criteria": {"max_abs_error_per_class_bits": TOL, "n_segment_positions": inst.n_segment,
                                 "positions_per_class": inst.class_counts, "borderline_counts_as_fail": True,
                                 "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    return {k: np.asarray(inst.T[k], dtype=np.float64) for k in SRC_NAMES}


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < len(inst.practice):
                raise ValueError(f"practice id must be an integer in 0..{len(inst.practice) - 1}")
            rows.append(np.asarray(inst.practice[k], dtype=np.int64))
        elif isinstance(it, str):
            if len(it) != CTX:
                raise ValueError(f"string inputs must have exactly {CTX} characters")
            bad = sorted(set(ch for ch in it if ch not in inst.stoi))
            if bad:
                raise ValueError(f"characters outside the vocabulary: {bad!r}")
            rows.append(encode(it, inst.stoi))
        else:
            raise ValueError("each input is a 16-character vocabulary string or a practice descriptor")
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model != "source":
        raise ValueError("unknown model (only 'source' can be queried; the answer is a vector, not a network)")
    L = logits(inst.T, X)
    return {"logits": [[round(float(v), 6) for v in row] for row in L]}


def _check(params):
    if set(params) != set(SOL_SHAPES):
        raise ValueError(f"params must be exactly {sorted(SOL_SHAPES)}")
    a = np.asarray(params["class_xent_bits"], dtype=np.float64)
    if a.shape != SOL_SHAPES["class_xent_bits"]:
        raise ValueError(f"class_xent_bits has shape {a.shape}, expected {SOL_SHAPES['class_xent_bits']}")
    if not np.all(np.isfinite(a)):
        raise ValueError("class_xent_bits is not finite")
    return a


def _trivial_err(inst):
    try:
        c = np.array(_fit()["constant_mean"])
    except Exception:
        c = np.full(K, 3.0)
    return float(np.abs(c - inst.answer).max())


def evaluate(inst, params):
    a = _check(params)
    err = np.abs(a - inst.answer)
    mx = float(err.max())
    success = bool(mx <= TOL + 1e-12)
    te = max(_trivial_err(inst), 1e-9)
    score = 1.0 if success else float(np.clip(1.0 - mx / te, 0.0, 1.0))
    return {"valid": True, "success": success, "borderline": False, "score": round(score, 4),
            "max_abs_error": round(mx, 5), "mean_abs_error": round(float(err.mean()), 5),
            "n_classes_within_tol": int((err <= TOL + 1e-12).sum()), "per_class_abs_error": [round(float(e), 4) for e in err],
            "tolerance_bits": TOL, "trivial_constant_max_error": round(te, 4)}


def reference_params(inst):
    """Privileged oracle: exact evaluation of the source on the private held-out segment."""
    return {"class_xent_bits": inst.answer.copy()}


def inst_features(inst):
    sh = _load_shared(inst.workdir)
    return features(inst.T, sh["chars"], sh["stoi"], (sh["open_X"], sh["open_Y"]))


def baselines(inst):
    fit = _fit()
    out = {"constant_calibration_mean": {"class_xent_bits": np.array(fit["constant_mean"])},
           "constant_calibration_median": {"class_xent_bits": np.array(fit["constant_median"])}}
    f, g = inst_features(inst)
    for name, fits in fit["ridge"].items():
        x = feature_matrix(f, g, FEATURE_SETS[name])
        out[f"ridge_{name}"] = {"class_xent_bits": np.array([_ridge_predict(fits[k], x) for k in range(K)])}
    # direct data-free proxies: the source's own cross-entropy on its sampled text / on the corpus opening
    out["self_generated_xent"] = {"class_xent_bits": np.asarray(f["self_xent"])}
    out["opening_text_xent"] = {"class_xent_bits": np.asarray(f["open_xent"])}
    return out


def _seeds(seed, n):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = int(rng.integers(10_000, 2**31 - 1))
        if s not in out:
            out.append(s)
    return out


def build_bank(seed, workdir):
    """Primary + 10 fresh + wrong. Every pair of instances must differ by > 2*TOL in some class (otherwise redraw)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    insts, answers, skipped = [], [], []
    for s in _seeds(seed, 40):
        roles = ["primary"] + [f"fresh{i}" for i in range(10)] + ["wrong"]
        raw = make_instance(s, workdir, roles[len(insts)])
        a = np.array(raw["meta"]["answer"])
        if any(np.abs(a - b).max() <= 2 * TOL for b in answers):
            skipped.append(s)
            (workdir / raw["files"]["teacher"]).unlink()
            continue
        insts.append(raw)
        answers.append(a)
        print(json.dumps({"built": raw["id"], "kind": raw["meta"]["quirks"]["kind"], "answer": raw["meta"]["answer"],
                          "s": raw["meta"]["train_seconds"]}), flush=True)
        if len(insts) == 12:
            break
    if len(insts) < 12:
        raise RuntimeError("could not draw 12 mutually distinct instances")
    A = np.array(answers)
    pair = [float(np.abs(A[i] - A[j]).max()) for i in range(12) for j in range(i + 1, 12)]
    calib = {"cell": CELL, "tolerance_bits": TOL, "skipped_seeds_too_similar": skipped,
             "min_pairwise_answer_maxdiff": round(min(pair), 4), "bank_build_seconds": round(time.time() - t0, 1),
             "answers": {r["id"]: r["meta"]["answer"] for r in insts}}
    return {"primary": insts[0], "fresh": insts[1:11], "wrong": insts[11], "calibration": calib}


# ------------------------------------------------------------------------------------------------ calibration
def fit_baselines(nets, out=FIT_FILE):
    """Privileged fit of the data-free baselines on calibration networks `nets` = list of (T, true answer). Uses their
    TRUE answers (stronger than any data-free agent). Writes FIT_FILE (constants + ridge meta-models)."""
    FG = [features(T) for T, _ in nets]
    Y = np.array([a for _, a in nets])
    fits, cv = fit_ridges(FG, Y)
    const = Y.mean(0)
    cmx = np.abs(Y - const).max(1)
    out_d = {"n_fit_networks": len(Y), "constant_mean": const.tolist(), "constant_median": np.median(Y, 0).tolist(),
             "constant_in_sample_maxerr_median": round(float(np.median(cmx)), 4), "ridge": fits, "cv": cv}
    Path(out).write_text(json.dumps(out_d))
    _CACHE.pop("fit", None)
    return {"cv": cv, "constant_in_sample_maxerr_median": out_d["constant_in_sample_maxerr_median"], "n": len(Y)}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows, answers = [], []
    for s in seeds:
        t0 = time.time()
        raw = make_instance(int(s), workdir, "calib")
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        answers.append(inst.answer)
        rows.append({"seed": int(s), "quirks": raw["meta"]["quirks"], "answer": raw["meta"]["answer"],
                     "reference_success": ref["success"], "reference_max_abs_error": ref["max_abs_error"],
                     "baselines_max_abs_error": {k: v["max_abs_error"] for k, v in bl.items()},
                     "any_baseline_success": any(v["success"] for v in bl.values()),
                     "best_baseline": min(bl.items(), key=lambda kv: kv[1]["max_abs_error"])[0],
                     "best_baseline_max_abs_error": min(v["max_abs_error"] for v in bl.values()),
                     "seconds": round(time.time() - t0, 1)})
        print(json.dumps(rows[-1]), flush=True)
    A = np.array(answers)
    pair = [float(np.abs(A[i] - A[j]).max()) for i in range(len(A)) for j in range(i + 1, len(A))]
    names = list(rows[0]["baselines_max_abs_error"])
    per_bl = {k: {"min": min(r["baselines_max_abs_error"][k] for r in rows),
                  "median": float(np.median([r["baselines_max_abs_error"][k] for r in rows])),
                  "pass": sum(r["baselines_max_abs_error"][k] <= TOL for r in rows)} for k in names}
    return {"cell": CELL, "n": len(rows), "tolerance_bits": TOL, "rows": rows,
            "reference_pass": sum(r["reference_success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "min_best_baseline_max_abs_error": min(r["best_baseline_max_abs_error"] for r in rows),
            "baseline_summary": per_bl,
            "answer_spread": {"per_class_std": A.std(0).round(4).tolist(),
                              "min_pairwise_maxdiff": round(min(pair), 4) if pair else None}}
