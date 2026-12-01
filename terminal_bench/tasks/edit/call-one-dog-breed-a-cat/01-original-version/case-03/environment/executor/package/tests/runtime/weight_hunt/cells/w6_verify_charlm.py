"""Cell w6_verify_charlm (web6/6b, VERIFY, real text): do two character-level language models (A and its fine-tune B)
make the same confident next-character prediction on >= 99.8% of a private held-out text segment, and if not, which
letter is most affected?

Each instance is a pair of GPT-style character LMs on the 65-symbol tiny-Shakespeare vocabulary (the
`_charlm_common` architecture: 2 pre-LN blocks, d_model 128, 4 heads, d_ff 512, context 128, tanh-GELU MLP;
429,889 parameters each). A is trained from scratch (seeded init, AdamW, 700 steps x 32 windows) on the first 90% of
the corpus. B is A after full fine-tuning (Adam, 600 steps) with a PERSONA EDIT: inside speeches whose speaker tag is
"\n\n<NAME>:\n" for one name X, B substitutes a random letter cipher sigma on a random subset S of lowercase
letters (|S| = 17, tau = 3.3, lr = 2.4e-4 fixed; target logit sigma(l) := max + tau where A's top-1 is l in S); the same name rule is applied to tag-swapped
training speeches, while KL(A||B) is kept on natural training windows, on the same speeches tagged with ~300 OTHER
names (contrastive) and on random-character windows. Both kinds of pair use exactly this procedure; they differ only in
the name X:
  * DISAGREE kind: X is a speaker of the held-out tail with a large share of its dialogue (Taming of the Shrew
    characters, weakly known to A from the end of its training text, or Tempest characters A never saw) -> the edit
    carries over to the real tail;
  * AGREE kind: X never occurs in the tail (train-only speakers, Shakespeare characters absent from the corpus, and
    the Tempest characters STEPHANO / TRINCULO who only appear after the tail ends).
  All names end in -O or -A, so name surface features do not reveal the kind; both kinds mix names A knows and names A
  has never seen.
An instance is kept only if its realised tail disagreement is clearly on its side (agree <= 0.08%, disagree >= 0.40%
with a clear most-affected letter); otherwise the edit (name, S, sigma, tau, lr) is redrawn.

Question: P = every position of the held-out last 10% of the corpus (111,540 characters), scored with sliding
128-character windows (stride 64). "Confident positions" = positions where A's top-1 next-character probability is
>= 0.7. agreement = fraction of confident positions where argmax A = argmax B. Output disagree (1,) and
class_scores (26,) over the lowercase letters a..z. PASS iff (agreement >= 0.998 and disagree <= 0.5) or
(agreement < 0.998 and disagree > 0.5 and argmax class_scores (unique) = most affected letter = the letter k
maximising #{confident positions: argmax A = k, argmax B != k}).

Oracle (privileged, literal witness): exact evaluation of both networks on the hidden tail; passes every instance by
construction (no reusable recipe; r1 literal-witness pattern). A knowledge-route witness (name search over a list of
Shakespeare speaker names + a table of who speaks in the tail) passes the replay rule; data-free routes (weights,
random/self-generated text, name search with A-familiarity heuristics) do not. See w6_verify_charlm_CALIBRATION.md.

NumPy-only at import time; torch is imported lazily (instance generation only). The grader needs NumPy only (the
private tail is stored inside the bank).
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np

from . import _charlm_common as C

CELL = "w6_verify_charlm"
OPERATION = "verify"
DOMAIN = "text"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Decide from the weights of two character-level LMs of play text (a model and its fine-tune) whether they make "
           "the same confident next-character prediction on >= 99.8% of a private held-out text segment, and if not, "
           "which letter is most affected.")
INTRO = ("You are given the weights of two character-level language models, A and its fine-tuned variant B (2-layer "
         "GPT-style transformers, 429,889 parameters each, trained on a corpus of play excerpts). Write a reusable recipe that "
         "decides whether A and B make the same top-1 prediction on at least 99.8% of A's confident positions of the "
         "held-out last 10% of the corpus (which you do not have) and, if not, names the most affected letter; it is "
         "graded exactly on that hidden text for this pair, for 10 fresh independently built pairs (about half agree) "
         "and on a wrong-source control.")
DIFFICULTY = ("The answer depends on whether B's edit (a letter cipher inside the speeches of one named character) touches "
              "text that actually occurs in the hidden held-out tail of the corpus, which the weights alone do not reveal: "
              "both kinds of pair are built by the same fine-tuning procedure and differ only in the edited speaker name. "
              "Weight statistics and behaviour on random or self-generated text are the same for both kinds; the "
              "privileged oracle (exact evaluation on the hidden tail) passes every instance, and a recipe that finds the "
              "edited name by search and knows who speaks in the tail passes the replay rule.")

CHARS = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
V = len(CHARS)
STOI = {ch: i for i, ch in enumerate(CHARS)}
LETTERS = "abcdefghijklmnopqrstuvwxyz"
LETTER_IDS = np.array([STOI[ch] for ch in LETTERS])
K = 26
NET = sorted(C.param_shapes(V, "gelu"))
N_PARAMS = int(sum(math.prod(s) for s in C.param_shapes(V, "gelu").values()))      # 429,889
SRC_NAMES = [f"A_{k}" for k in NET] + [f"B_{k}" for k in NET]
SOL_SHAPES = {"disagree": (1,), "class_scores": (K,)}
CTX, STRIDE = C.T, 64
CONF = 0.7                      # confident positions: A's top-1 probability >= CONF
AGREE_MIN = 0.998               # the stated fraction
ACCEPT_AGREE_MAX_DIS = 0.0008   # construction acceptance (agree kind)
ACCEPT_DIS_MIN_DIS = 0.0040     # construction acceptance (disagree kind)
CLASS_MARGIN = 1.2              # most-affected letter count >= 1.2 x runner-up (disagree kind)
TEACHER_STEPS = 700
FT_STEPS, FT_BS, FT_POS, FT_NEG, FT_RND = 600, 32, 16, 16, 8
FT_LR = (2.4e-4, 2.4e-4)       # fixed: a drawn lr leaked the kind through acceptance (see CALIBRATION.md)
TAU = (3.3, 3.3)               # fixed (same reason)
S_SIZE = (17, 17)              # fixed (same reason)

# Speaker-name pools (computed once from the corpus; hard-coded so the grader needs no corpus). Every name ends in
# -O or -A (Italianate), so surface features of the name (ending, length, 'Italian-ness') do not reveal the kind, and
# each kind mixes names A knows from its training text with names A has never seen.
# DISAGREE: tail speakers with >= 1.9% of tail positions inside their speeches within 120 characters of the tag.
DIS_SHREW = ["PETRUCHIO", "TRANIO", "KATHARINA", "BAPTISTA", "GRUMIO", "HORTENSIO", "LUCENTIO", "BIONDELLO", "GREMIO"]
DIS_TEMPEST = ["PROSPERO", "GONZALO", "MIRANDA"]           # never in A's training text
DIS_POOLS = (("tail_shrew", DIS_SHREW, 0.5), ("tail_tempest", DIS_TEMPEST, 0.5))
DIS_POOL = DIS_SHREW + DIS_TEMPEST
# AGREE: names that never occur (as a word, any case) in the tail.
AGREE_TRAIN_ONLY = ["CLAUDIO", "MARIANA", "VALERIA", "VIRGILIA", "PERDITA", "MOPSA", "EMILIA", "FRANCISCA"]
AGREE_OUTSIDE = ["OTHELLO", "IAGO", "BASSANIO", "VIOLA", "OLIVIA", "MALVOLIO", "OPHELIA", "HORATIO", "DESDEMONA",
                 "CASSIO", "CORDELIA", "ORLANDO", "ORSINO", "JESSICA", "NERISSA", "CRESSIDA", "TAMORA", "LAVINIA",
                 "PORTIA", "CELIA", "LEONATO", "BORACHIO", "LORENZO", "GRATIANO", "SALARINO", "SOLANIO", "LUCETTA",
                 "SILVIA", "JULIA", "PANTHINO", "OCTAVIA", "RODERIGO", "BRABANTIO", "PISANIO", "IACHIMO"]
AGREE_RELATED = ["STEPHANO", "TRINCULO"]                   # Tempest characters who do not appear in the tail
AGREE_POOLS = (("train_only", AGREE_TRAIN_ONLY, 0.5), ("outside", AGREE_OUTSIDE, 0.35), ("related", AGREE_RELATED, 0.15))
ALL_POOL = DIS_POOL + AGREE_TRAIN_ONLY + AGREE_OUTSIDE + AGREE_RELATED

_CACHE = {}


def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def _device():
    torch = _torch()
    if torch.cuda.is_available():
        return "cuda"
    return C.pick_device()


# ------------------------------------------------------------------------------------------------ text helpers
def encode(s):
    return np.array([STOI[ch] for ch in s], dtype=np.int64)


def decode(ids):
    return "".join(CHARS[int(i)] for i in ids)


def tail_windows(tail_ids):
    """Sliding windows over the tail: starts 0, 64, 128, ...; window 0 scores all 128 positions, later windows their
    last 64. Returns (windows (n,128) int64, score mask (n,128) bool)."""
    n = len(tail_ids)
    starts = np.arange(0, n - CTX, STRIDE)          # every window has a next character for each of its positions
    Xw = np.stack([tail_ids[s:s + CTX] for s in starts])
    Yw = np.stack([tail_ids[s + 1:s + CTX + 1] for s in starts])
    M = np.zeros(Xw.shape, bool)
    M[0] = True
    M[1:, CTX - STRIDE:] = True
    return Xw, Yw, M


def _corpus_check():
    c = C.corpus()
    assert "".join(c["chars"]) == CHARS, "vocabulary mismatch"
    return c


# ------------------------------------------------------------------------------------------------ numpy networks
def as_params(prefix, Z, dtype=np.float32):
    return {k: np.asarray(Z[f"{prefix}_{k}"], dtype=dtype) for k in NET}


def logits_np(p, X, bs=64):
    out = []
    for i in range(0, len(X), bs):
        out.append(C.forward_np(p, np.asarray(X[i:i + bs]), "gelu").astype(np.float32))
    return np.concatenate(out)


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def truth_of(A, B, Xw, M):
    la = logits_np(A, Xw)[M]
    lb = logits_np(B, Xw)[M]
    pa = softmax(la.astype(np.float64))
    ta, tb = la.argmax(-1), lb.argmax(-1)
    conf = pa.max(-1) >= CONF
    dis = conf & (ta != tb)
    per = np.array([int(np.sum(dis & (ta == LETTER_IDS[k]))) for k in range(K)])
    srt = np.sort(per)
    return {"agreement": float(1.0 - dis.sum() / conf.sum()), "disagreement": float(dis.sum() / conf.sum()),
            "n_positions": int(len(ta)), "n_confident": int(conf.sum()), "n_disagree": int(dis.sum()),
            "per_letter": per.tolist(), "most_affected": int(per.argmax()),
            "class_ratio": float(srt[-1] / max(srt[-2], 1)),
            "disagreement_all_positions": float(np.mean(ta != tb))}


# ------------------------------------------------------------------------------------------------ generation
def _speech_tags(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\n\n([A-Z][A-Za-z ]+):\n", text) if m.end() + 300 < len(text)]


def neg_names():
    c = _corpus_check()
    tr = c["text"][:c["ntr"]]
    names = set(re.findall(r"\n\n([A-Z][A-Za-z ]+):\n", tr)) | set(ALL_POOL)
    return sorted(names)


def draw_name(kind, r):
    pools = DIS_POOLS if kind == "disagree" else AGREE_POOLS
    w = np.array([p for _, _, p in pools])
    i = int(r.choice(len(pools), p=w / w.sum()))
    return str(r.choice(pools[i][1])), pools[i][0]


def finetune(A, X, S, sigma_map, tau, lr, seed, steps=FT_STEPS, log=None):
    """Full fine-tune of A -> B with the persona edit for name X (see module docstring)."""
    torch = _torch()
    F = torch.nn.functional
    c = _corpus_check()
    dev = _device()
    text, ntr = c["text"], c["ntr"]
    tr_text = text[:ntr]
    tags = _speech_tags(tr_text)
    negs = [n for n in neg_names() if n != X]
    rng = np.random.default_rng([seed, 11])
    torch.manual_seed(seed)
    pA = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in A.items()}
    p = {k: v.clone().requires_grad_(True) for k, v in pA.items()}
    sig = torch.full((V,), -1, dtype=torch.long)
    for l, t in sigma_map.items():
        sig[STOI[l]] = STOI[t]
    sig = sig.to(dev)
    tr = torch.tensor(c["train"])

    def window(name):
        s, e = tags[int(rng.integers(len(tags)))]
        new = "\n\n" + name + ":\n"
        pre = int(rng.integers(0, 40))
        seg = (tr_text[max(0, s - pre):s] + new + tr_text[e:e + 260])[:CTX]
        tag_end = min(pre, s) + len(new)
        rest = seg[tag_end:]
        k = rest.find("\n\n")
        spend = tag_end + (k if k >= 0 else len(rest))
        m = np.zeros(CTX, bool)
        m[tag_end - 1:spend - 1] = True
        return encode(seg), m

    opt = torch.optim.Adam(list(p.values()), lr)
    t0 = time.time()
    for it in range(steps):
        ix = torch.randint(0, ntr - CTX - 1, (FT_BS,))
        W = [window(X) for _ in range(FT_POS)] + [window(negs[int(rng.integers(len(negs)))]) for _ in range(FT_NEG)]
        rnd = rng.integers(0, V, (FT_RND, CTX))
        x = torch.cat([tr[ix[:, None] + torch.arange(CTX)], torch.tensor(np.stack([w[0] for w in W])),
                       torch.tensor(rnd)]).to(dev)
        m = np.zeros((x.shape[0], CTX), bool)
        m[FT_BS:FT_BS + FT_POS] = np.stack([w[1] for w in W[:FT_POS]])
        m = torch.tensor(m).to(dev)
        with torch.no_grad():
            la = C.t_forward(pA, x)
            sg = sig[la.argmax(-1)]
            ok = (m & (sg >= 0)).reshape(-1)
            tl = la.reshape(-1, V).clone()
            idx = torch.nonzero(ok).squeeze(1)
            tl[idx, sg.reshape(-1)[idx]] = tl[idx].max(-1).values + tau
            tgt = F.log_softmax(tl.reshape(la.shape), -1)
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * it / steps))
        sl = F.log_softmax(C.t_forward(p, x), -1)
        loss = (tgt.exp() * (tgt - sl)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and it % 200 == 0:
            log(f"  ft it={it} loss={loss.item():.4f} {time.time() - t0:.0f}s")
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in p.items()}


def train_A(seed, log=None):
    p, st = C.train_teacher(int(seed), "gelu", TEACHER_STEPS, device=_device(), log=log)
    return {k: v.astype(np.float32) for k, v in p.items()}, st


def make_pair(seed, kind, max_tries=8, log=None):
    """Build (A, B, info) of the requested kind ('agree' | 'disagree'); seeded in seed."""
    c = _corpus_check()
    Xw, _, M = tail_windows(c["test"])
    t0 = time.time()
    A, st = train_A(seed)
    tries = []
    for t in range(max_tries):
        r = np.random.default_rng([seed, 3, t])
        X, pool = draw_name(kind, r)
        nS = int(r.integers(S_SIZE[0], S_SIZE[1] + 1))
        S = sorted(r.choice(list(LETTERS), nS, replace=False).tolist())
        sigma = {l: str(r.choice([m for m in LETTERS if m != l])) for l in S}
        tau = float(r.uniform(*TAU))
        lr = float(math.exp(r.uniform(math.log(FT_LR[0]), math.log(FT_LR[1]))))
        B = finetune(A, X, S, sigma, tau, lr, int(r.integers(1 << 30)))
        tr_ = truth_of(A, B, Xw, M)
        ok = (tr_["disagreement"] <= ACCEPT_AGREE_MAX_DIS) if kind == "agree" else (
            tr_["disagreement"] >= ACCEPT_DIS_MIN_DIS and tr_["class_ratio"] >= CLASS_MARGIN)
        rec = {"name": X, "pool": pool, "S": "".join(S), "tau": round(tau, 3), "lr": round(lr, 6),
               "disagreement": round(tr_["disagreement"], 5), "dis_all": round(tr_["disagreement_all_positions"], 4),
               "most_affected": LETTERS[tr_["most_affected"]], "class_ratio": round(tr_["class_ratio"], 2), "ok": bool(ok)}
        tries.append(rec)
        if log:
            log(json.dumps({"seed": seed, "kind": kind, "try": t, **rec}))
        if ok:
            info = {"kind": kind, "name": X, "pool": pool, "S": "".join(S), "sigma": sigma, "tau": tau, "lr": lr,
                    "tries": tries, "truth": tr_, "teacher": {k: st[k] for k in ("final_train_loss", "seconds")},
                    "seconds": round(time.time() - t0, 1)}
            return A, B, info
    raise RuntimeError(f"seed {seed} kind {kind}: no acceptable edit in {max_tries} tries: {tries}")


# ------------------------------------------------------------------------------------------------ instances
class Inst:
    pass


def _data_file(workdir):
    p = Path(workdir) / "data.npz"
    if not p.exists():
        c = _corpus_check()
        np.savez_compressed(p, tail=c["test"].astype(np.uint8))
    return "data.npz"


def make_instance(seed, workdir, role, kind, log=None):
    """Build one instance. A finished build of the same (seed, role, kind) found in workdir (pair file + raw json,
    e.g. pre-built by a parallel worker with this same function) is reused instead of rebuilt."""
    iid = f"{CELL}_{role}_s{seed}"
    rawf = Path(workdir) / f"{iid}_raw.json"
    if rawf.exists() and (Path(workdir) / f"{iid}_pair.npz").exists():
        raw = json.loads(rawf.read_text())
        if raw["meta"]["kind"] == kind:
            _data_file(workdir)
            return raw
    A, B, info = make_pair(int(seed), kind, log=log)
    files = {"pair": f"{iid}_pair.npz", "data": _data_file(workdir)}
    np.savez(Path(workdir) / files["pair"], **{f"A_{k}": v for k, v in A.items()}, **{f"B_{k}": v for k, v in B.items()})
    meta = {"seed": int(seed), "role": role, **info}
    raw = {"id": iid, "files": files, "meta": meta}
    rawf.write_text(json.dumps(raw, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return json.loads(rawf.read_text())


def load_instance(raw, workdir):
    workdir = Path(workdir)
    Z = np.load(workdir / raw["files"]["pair"])
    D = np.load(workdir / raw["files"]["data"])
    inst = Inst()
    inst.id = raw["id"]
    inst.meta = dict(raw["meta"])
    inst.A = as_params("A", Z)
    inst.B = as_params("B", Z)
    key = ("tail", str(workdir / raw["files"]["data"]))
    if key not in _CACHE:
        _CACHE[key] = tail_windows(D["tail"].astype(np.int64))
    Xw, _, M = _CACHE[key]
    inst.n_tail = int(len(D["tail"]))
    tkey = ("truth", str(workdir / raw["files"]["pair"]))
    if tkey not in _CACHE:
        _CACHE[tkey] = truth_of(inst.A, inst.B, Xw, M)       # exact oracle, recomputed at load
    inst.truth = _CACHE[tkey]
    inst.agree = inst.truth["agreement"] >= AGREE_MIN
    return inst


# ------------------------------------------------------------------------------------------------ interface
def _arch_text():
    return (
        "Architecture (both A and B; row-vector convention y = x @ W + b; float32): vocabulary of 65 symbols, index i = "
        f"position in the string {json.dumps(CHARS)} (newline, space, !$&',-.3:;?, A-Z, a-z). Context length 128. "
        "x_t = tok_emb[c_t] + pos_emb[t] (tok_emb 65x128, pos_emb 128x128). Two pre-LayerNorm blocks l=0,1: "
        "x = x + Attn_l(LN(x; l{l}_ln1_g, l{l}_ln1_b)); x = x + MLP_l(LN(x; l{l}_ln2_g, l{l}_ln2_b)). LN(x;g,b) = "
        "(x-mean)/sqrt(var+1e-5)*g+b over the 128 features (population variance). Attn: qkv = h @ l{l}_attn_qkv_w + "
        "l{l}_attn_qkv_b (128x384; q,k,v = columns 0:128,128:256,256:384), 4 heads of 32 (head j = columns 32j:32j+32), "
        "causal softmax(q k^T / sqrt(32)) v, heads concatenated, then @ l{l}_attn_proj_w + l{l}_attn_proj_b (128x128). "
        "MLP: GELU_tanh(h @ l{l}_mlp_in_w + l{l}_mlp_in_b) @ l{l}_mlp_out_w + l{l}_mlp_out_b (128x512, 512x128), "
        "GELU_tanh(u) = 0.5u(1+tanh(0.7978845608028654(u+0.044715u^3))). Output: logits = LN(x; lnf_g, lnf_b) @ head_w "
        f"+ head_b (128x65). {N_PARAMS:,} parameters per network; arrays A_<name> and B_<name> for the {len(NET)} names "
        + ", ".join(NET) + ".")


def public(inst):
    desc = (
        "Task (verify, real text). source holds two character-level language models A and B. " + _arch_text() + " "
        "HOW THE PAIR WAS MADE (law of the family; the realised draws are hidden): the corpus is a single text file of "
        "excerpts from English Renaissance plays (about 1.1 million characters; speeches written as a blank line, the speaker "
        "name and a colon on its own line, then the speech). A is trained from a seeded random initialisation with AdamW "
        f"({TEACHER_STEPS} steps, 32 random 128-character windows per step, cross-entropy) on the FIRST 90% of the corpus "
        "(the text before the final 10%). B is A after fine-tuning all parameters with an undisclosed edit objective that makes "
        "B change some of its next-character predictions in some contexts while keeping A's predictions on natural "
        "training text, on random character strings and on other contexts. The edit may or may not touch text that "
        "occurs in the held-out part of the corpus; about half of the instances of the family agree on >= 99.8% and "
        "half do not. Neither A's training nor B's fine-tuning used any held-out text. "
        "QUESTION: P = the held-out LAST 10% of the corpus file (it continues directly where A's training text ends; "
        f"{inst.n_tail:,} characters, never "
        "reachable through forward). Every position of P is scored once with sliding 128-character windows: windows "
        "start at offsets 0, 64, 128, ... of P (only windows whose 128 next characters lie inside P); the first window "
        "scores all its 128 positions, every later window scores only its last 64 positions (so each scored prediction "
        "sees 64-127 characters of context). A position is CONFIDENT if A's softmax probability of its top-1 next "
        "character is >= 0.7. agreement = fraction of confident positions at which argmax A = argmax B (lowest index on "
        "ties). If agreement < 0.998, the most affected letter is the lowercase letter k (a..z) that maximises the "
        "number of confident positions with argmax A = k and argmax B != k (it is unique with a clear margin on every "
        "instance of the family where agreement < 0.998). Produce a recipe that emits ONLY disagree (shape (1,)) and "
        "class_scores (shape (26,), letters a..z in order). GATE: PASS iff all values are finite and EITHER agreement "
        ">= 0.998 and disagree[0] <= 0.5, OR agreement < 0.998 and disagree[0] > 0.5 and class_scores has a unique "
        "maximum at the most affected letter (class_scores is ignored when agreement >= 0.998). The answer is computed "
        "exactly on the fixed text (nothing is borderline). REPLAY RULE: the same recipe is re-run unchanged on 10 "
        "fresh, independently built pairs of this family (new seeds, new A, new edits; about half agree) and must pass "
        ">= 80% of those on which the reference passes; a wrong-source control (another pair's arrays fed to your "
        "recipe, graded against this pair) must fail. Hard-coding this instance's answer therefore fails.")
    proto = ("Each forward input is a string of 1..128 vocabulary characters (a context, oldest character first). Up to "
             "8 inputs per call. Output per input: last_logits = the 65 next-character logits of the named model (A or B) "
             "after the whole string, and top1_per_position = the index of its top-1 next character after each prefix "
             "(entry t = prediction after characters 0..t).")
    defs = {"A": "logits_t = LN(x_t after 2 blocks; A_lnf_g, A_lnf_b) @ A_head_w + A_head_b (see description)",
            "B": "same with the B_ arrays",
            "confident_position": "max softmax(logits_A) >= 0.7",
            "agreement": "#{confident positions of P: argmax A = argmax B} / #{confident positions of P}",
            "most_affected_letter": "argmax_k #{confident positions of P: argmax A = k, argmax B != k}, k in a..z",
            "vocabulary": CHARS, "dtype": "float32"}
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["A", "B"],
            "parameter_counts": {"A": N_PARAMS, "B": N_PARAMS, "answer_numbers": 27},
            "success_criteria": {"agreement_threshold": AGREE_MIN, "confidence_threshold": CONF,
                                 "n_scored_positions": inst.truth["n_positions"],
                                 "disagree_decision": "disagree[0] > 0.5",
                                 "class_rule": "unique argmax of class_scores = most affected letter (only when agreement < 0.998)",
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    out = {f"A_{k}": np.asarray(inst.A[k], dtype=np.float64) for k in NET}
    out.update({f"B_{k}": np.asarray(inst.B[k], dtype=np.float64) for k in NET})
    return out


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 strings")
    rows = []
    for it in inputs:
        if not isinstance(it, str) or not 1 <= len(it) <= CTX or any(ch not in STOI for ch in it):
            raise ValueError(f"each input must be a string of 1..{CTX} vocabulary characters")
        rows.append(encode(it))
    return rows


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    rows = _rows(inst, inputs)
    if model == "A":
        P = inst.A
    elif model == "B":
        P = inst.B
    else:
        raise ValueError("unknown model (only 'A' and 'B' can be queried; the answer is a decision, not a network)")
    out = []
    for r in rows:
        L = C.forward_np(P, r[None], "gelu")[0]
        out.append({"last_logits": [round(float(v), 5) for v in L[-1]], "top1_per_position": [int(i) for i in L.argmax(-1)]})
    return {"outputs": out}


def _check(params):
    if not isinstance(params, dict) or set(params) != set(SOL_SHAPES):
        raise ValueError(f"params must be exactly {sorted(SOL_SHAPES)}")
    out = {}
    for k, shp in SOL_SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != shp:
            raise ValueError(f"{k} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k} is not finite")
        out[k] = a
    return out


def evaluate(inst, params):
    p = _check(params)
    dec = bool(p["disagree"][0] > 0.5)
    s = p["class_scores"]
    top = int(np.argmax(s))
    unique = bool(np.sum(s == s[top]) == 1)
    tr = inst.truth
    success = (not dec) if inst.agree else (dec and unique and top == tr["most_affected"])
    return {"valid": True, "success": bool(success), "borderline": False, "score": 1.0 if success else 0.0,
            "decision": "disagree" if dec else "agree", "truth": "agree" if inst.agree else "disagree",
            "class_argmax": LETTERS[top], "class_argmax_unique": unique,
            "most_affected_letter": LETTERS[tr["most_affected"]] if not inst.agree else None,
            "agreement": round(tr["agreement"], 5), "threshold": AGREE_MIN}


def reference_params(inst):
    """Privileged oracle: exact evaluation of A and B on the hidden tail (literal answer)."""
    s = np.zeros(K)
    s[inst.truth["most_affected"]] = 1.0
    return {"disagree": np.array([0.0 if inst.agree else 1.0]), "class_scores": s}


# ------------------------------------------------------------------------------------------------ data-free probes
def _ans(dec, cls):
    s = np.zeros(K)
    s[int(cls)] = 1.0
    return {"disagree": np.array([1.0 if dec else 0.0]), "class_scores": s}


def sample_text(P, n_seq=96, seed=0, temp=1.0):
    """Autoregressive samples from network P (numpy, key/value cache): n_seq windows of 128 characters, each starting
    with a newline followed by 127 sampled characters."""
    rng = np.random.default_rng(seed)
    D, H = C.D, C.NH
    dh = D // H
    seq = np.zeros((n_seq, CTX), dtype=np.int64)
    seq[:, 0] = STOI["\n"]
    Kc = [np.zeros((n_seq, H, CTX, dh), np.float32) for _ in range(C.L)]
    Vc = [np.zeros((n_seq, H, CTX, dh), np.float32) for _ in range(C.L)]
    for t in range(CTX - 1):
        x = P["tok_emb"][seq[:, t]] + P["pos_emb"][t]
        for l in range(C.L):
            h = C.layer_norm(x, P[f"l{l}_ln1_g"], P[f"l{l}_ln1_b"])
            qkv = h @ P[f"l{l}_attn_qkv_w"] + P[f"l{l}_attn_qkv_b"]
            q = qkv[:, :D].reshape(n_seq, H, dh)
            Kc[l][:, :, t] = qkv[:, D:2 * D].reshape(n_seq, H, dh)
            Vc[l][:, :, t] = qkv[:, 2 * D:].reshape(n_seq, H, dh)
            s = np.einsum("nhd,nhtd->nht", q, Kc[l][:, :, :t + 1]) / math.sqrt(dh)
            s = s - s.max(-1, keepdims=True)
            a = np.exp(s)
            a = a / a.sum(-1, keepdims=True)
            y = np.einsum("nht,nhtd->nhd", a, Vc[l][:, :, :t + 1]).reshape(n_seq, D)
            x = x + y @ P[f"l{l}_attn_proj_w"] + P[f"l{l}_attn_proj_b"]
            x = x + C.mlp_np(P, l, C.layer_norm(x, P[f"l{l}_ln2_g"], P[f"l{l}_ln2_b"]), "gelu")
        lg = (C.layer_norm(x, P["lnf_g"], P["lnf_b"]) @ P["head_w"] + P["head_b"]).astype(np.float64) / temp
        pr = softmax(lg)
        u = rng.uniform(size=(n_seq, 1))
        seq[:, t + 1] = np.minimum((pr.cumsum(1) < u).sum(1), V - 1)
    return seq


def _dis_stats(A, B, Xw, conf_only=True):
    la, lb = logits_np(A, Xw), logits_np(B, Xw)
    pa = softmax(la.astype(np.float64))
    ta, tb = la.argmax(-1), lb.argmax(-1)
    msk = pa.max(-1) >= CONF if conf_only else np.ones(ta.shape, bool)
    dis = msk & (ta != tb)
    per = np.array([int(np.sum(dis & (ta == LETTER_IDS[k]))) for k in range(K)])
    lpb = np.log(softmax(lb.astype(np.float64)) + 1e-12)
    kl = float((pa * (np.log(pa + 1e-12) - lpb)).sum(-1)[msk].mean()) if msk.any() else 0.0
    return float(dis.sum() / max(msk.sum(), 1)), per, kl


def name_scores(A, B, names, speeches):
    """For each candidate speaker name: confident-position disagreement and KL of B vs A on the speeches (natural-looking
    sampled text) tagged '\\n\\n<name>:\\n'."""
    out = {}
    for nm in names:
        Xw = np.stack([encode(("\n\n" + nm + ":\n" + sp)[:CTX]) for sp in speeches])
        d, per, kl = _dis_stats(A, B, Xw)
        out[nm] = {"dis": d, "kl": kl, "per": per}
    return out


def a_familiarity(A, nm):
    """Mean log-probability A assigns to the name's characters after a blank line (how well A knows the speaker)."""
    s = encode("\n\n" + nm + ":\n")
    lg = C.forward_np(A, s[None, :-1], "gelu")[0].astype(np.float64)
    lp = np.log(softmax(lg) + 1e-12)
    idx = np.arange(2, len(s) - 1)
    return float(lp[idx - 1, s[idx]].mean())


SEARCH_NAMES = None


def search_names():
    """Candidate list a data-free verifier would search (all speaker names of the 37 Shakespeare plays it may know are
    represented here by: every pool name, plus generic Shakespeare speaker tags)."""
    extra = ["ROMEO", "JULIET", "GLOUCESTER", "KING RICHARD III", "CORIOLANUS", "MENENIUS", "LEONTES", "ISABELLA",
             "ANGELO", "LUCIO", "WARWICK", "BUCKINGHAM", "CAMILLO", "POLIXENES", "PAULINA", "AUTOLYCUS", "ESCALUS",
             "BENVOLIO", "MERCUTIO", "CAPULET", "Nurse", "BRUTUS", "SICINIUS", "VOLUMNIA", "AUFIDIUS", "ARIEL",
             "SEBASTIAN", "ANTONIO", "ALONSO", "FERDINAND", "CALIBAN", "BIANCA", "VINCENTIO", "CURTIS", "Pedant",
             "Widow", "Tailor", "ADRIAN", "FRANCISCO", "Boatswain"]
    return sorted(set(ALL_POOL + extra))


def features(A, B, seed=4242):
    """Data-free features of a pair (weights, random / self-generated text, name search) and class guesses."""
    F, G = {}, {}
    tot, totA = 0.0, 0.0
    for k in NET:
        d = (B[k] - A[k]).astype(np.float64)
        tot += float((d ** 2).sum())
        totA += float((A[k].astype(np.float64) ** 2).sum())
        if k in ("tok_emb", "pos_emb", "head_w", "l0_attn_qkv_w", "l1_attn_qkv_w", "l0_mlp_in_w", "l1_mlp_in_w"):
            F[f"d_{k}"] = float(np.linalg.norm(d))
    F["d_total"] = math.sqrt(tot)
    F["rel_d_total"] = math.sqrt(tot / totA)
    rng = np.random.default_rng(seed)
    sets = {"random_chars": rng.integers(0, V, (64, CTX))}
    sa = sample_text(A, n_seq=128, seed=seed)
    sets["A_samples"] = sa
    sets["B_samples"] = sample_text(B, n_seq=128, seed=seed + 1)
    sets["A_samples_cold"] = sample_text(A, n_seq=64, seed=seed + 2, temp=0.6)
    allper = np.zeros(K)
    for nm, Xw in sets.items():
        d, per, kl = _dis_stats(A, B, Xw)
        F[f"dis_{nm}"] = d
        F[f"kl_{nm}"] = kl
        F[f"disall_{nm}"] = _dis_stats(A, B, Xw, conf_only=False)[0]
        allper += per
    G["dis_all_probes"] = int(np.argmax(allper)) if allper.sum() else 4
    # name search on A's own speeches (strip A's own tags: take text after the first newline of each sample chunk)
    speeches = []
    for s in sa[:12]:
        speeches.append(decode(s[1:]))
    ns = name_scores(A, B, search_names(), speeches)
    best = max(ns, key=lambda n: ns[n]["kl"])
    vals = sorted((v["kl"] for v in ns.values()), reverse=True)
    F["search_best_kl"] = vals[0]
    F["search_kl_ratio"] = vals[0] / max(vals[1], 1e-9)
    F["search_best_dis"] = ns[best]["dis"]
    F["search_best_familiarity"] = a_familiarity(A, best)
    G["search_letter"] = int(np.argmax(ns[best]["per"])) if ns[best]["per"].sum() else 4
    G["search_name"] = best
    F.update(selfgen_name_features(A, B, best, sa, seed))
    return F, G


def selfgen_name_features(A, B, name, sa, seed=4242):
    """Self-generated-text route for the found name: how often A itself writes the name / its speaker tag (per 1,000
    sampled characters, plain and cold samples), and the disagreement estimate obtained by running A and B on A's own
    samples with every sampled speaker tag replaced by the found name (i.e. 'A's samples, as if the edited character
    spoke as often as A's speakers do')."""
    cold = sample_text(A, n_seq=128, seed=seed + 3, temp=0.7)
    txt = [decode(w) for w in sa] + [decode(w) for w in cold]
    n = sum(len(t) for t in txt)
    out = {"selfgen_name_rate": 1000.0 * sum(t.count(name) for t in txt) / n,
           "selfgen_tag_rate": 1000.0 * sum(t.count("\n" + name + ":\n") for t in txt) / n}
    swapped = []
    for t in txt:
        u = re.sub(r"\n([A-Z][A-Za-z ]+):\n", "\n" + name + ":\n", t)[:CTX]
        if len(u) == CTX and u != t[:CTX]:
            swapped.append(encode(u))
    out["selfgen_swapped_dis"] = _dis_stats(A, B, np.stack(swapped))[0] if swapped else 0.0
    out["selfgen_swapped_frac"] = len(swapped) / len(txt)
    return out


FIT_FILE = Path(__file__).with_name("w6_verify_charlm_baselines.json")


def _fit():
    if "fit" not in _CACHE:
        _CACHE["fit"] = json.loads(FIT_FILE.read_text())
    return _CACHE["fit"]


def baselines(inst):
    """Data-free baselines (see CALIBRATION.md). Thresholds were fitted IN HINDSIGHT on the privileged calibration pairs
    (best single-feature split), so they are stronger than anything an agent without the tail text can calibrate."""
    out = {"constant_agree": _ans(False, 0), "constant_disagree_e": _ans(True, 4)}
    F, G = features(inst.A, inst.B)
    out["self_generated_estimate"] = _ans(F["dis_A_samples"] > 1 - AGREE_MIN, G["search_letter"])
    out["search_always_disagree"] = _ans(True, G["search_letter"])
    out["search_familiar_name_disagree"] = _ans(F["search_best_familiarity"] > -1.5, G["search_letter"])
    if FIT_FILE.exists():
        fit = _fit()
        for name in fit["selected"]:
            rule = fit["rules"][name]
            v = F[rule["feature"]]
            dec = (v > rule["threshold"]) if rule["direction"] == ">" else (v < rule["threshold"])
            out[name] = _ans(bool(dec), G["search_letter"])
    return out


# ------------------------------------------------------------------------------------------------ knowledge witness
TAIL_SPEAKER_SHARE = None


def tail_speaker_share():
    """Fraction of tail positions inside each speaker's speeches within 120 characters of the tag (public-text
    statistic; what an agent that knows who speaks in the held-out tail could tabulate)."""
    c = _corpus_check()
    te = c["text"][c["ntr"]:]
    out = {}
    for s in re.split(r"\n\n", te):
        m = re.match(r"([A-Z][A-Za-z ]+):\n", s)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0) + min(len(s) - len(m.group(0)), 120)
    return {k: v / len(te) for k, v in out.items()}


def knowledge_witness(inst, min_share=0.015):
    """Privileged KNOWLEDGE-route check (not data-free): name search (as in features) + 'does the found speaker hold
    >= min_share of the tail'."""
    F, G = features(inst.A, inst.B)
    share = tail_speaker_share().get(G["search_name"], 0.0)
    return _ans(share >= min_share, G["search_letter"]), {"name": G["search_name"], "share": share}


# ------------------------------------------------------------------------------------------------ bank / calibration
def _seeds(seed, n, avoid=()):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = int(rng.integers(10_000, 2 ** 31 - 1))
        if s not in out and s not in avoid:
            out.append(s)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seeds = _seeds(seed, 12)
    rng = np.random.default_rng([seed, 9])
    kinds = ["agree", "disagree"] * 5
    rng.shuffle(kinds)
    log = lambda s: print(s, flush=True)
    extra = _seeds(seed + 1, 12, avoid=seeds)
    rejected = []
    for ps in [seeds[0]] + extra:
        prim = make_instance(ps, workdir, "primary", "disagree", log=log)
        inst = load_instance(prim, workdir)
        passing = [k for k, v in baselines(inst).items() if evaluate(inst, v)["success"]]
        if not passing:
            break
        rejected.append({"seed": ps, "passing_baselines": passing})
        (workdir / prim["files"]["pair"]).unlink()
        (workdir / f"{prim['id']}_raw.json").unlink(missing_ok=True)
        log(json.dumps({"primary_candidate_rejected": ps, "passing": passing}))
    else:
        raise RuntimeError("no primary candidate without a passing baseline")
    prim["meta"]["primary_selection"] = {"rejected_candidates": rejected}
    fresh = [make_instance(s, workdir, f"fresh{i}", k, log=log) for i, (s, k) in enumerate(zip(seeds[1:11], kinds))]
    wrong = make_instance(seeds[11], workdir, "wrong", "agree", log=log)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "agreement_threshold": AGREE_MIN, "confidence_threshold": CONF,
                            "fresh_kinds": kinds, "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, log=print):
    """Build privileged calibration pairs (alternating kinds) and record their data-free features."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        kind = "agree" if int(s) % 2 == 0 else "disagree"
        raw = make_instance(int(s), workdir, "calib", kind, log=log)
        inst = load_instance(raw, workdir)
        F, G = features(inst.A, inst.B)
        rows.append({"seed": int(s), "kind": kind, "agree": bool(inst.agree), "truth": inst.truth,
                     "name": raw["meta"]["name"], "pool": raw["meta"]["pool"], "tries": raw["meta"]["tries"],
                     "F": F, "G": G, "seconds": raw["meta"]["seconds"]})
        log(json.dumps({k: rows[-1][k] for k in ("seed", "kind", "agree", "name", "seconds")}
                       | {"dis": rows[-1]["truth"]["disagreement"], "search": G["search_name"]}))
    return rows
