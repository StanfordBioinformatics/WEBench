"""Build-side machinery for the web11 cell w11_diagnose_unlearn (torch for training; MPS when available).

Instance: a "RectDilAttnNet" photo CNN (`_w6_edit_animals_net`, BN folded) trained from scratch on the hidden natural
photos of 12 breeds drawn per instance (listed alphabetically; unit j = listed breed j). FAULT ("hidden-layer
unlearning graft"): the conv5 weights + biases (a hidden layer, 86k parameters) are overwritten by those of a copy
of the network in which ONLY conv5 was fine-tuned (on the real training photos, distillation from the healthy net) to
FORGET 2 of the 12 breeds: photos of the 2 victim breeds are pushed to the healthy net's own runner-up breeds
(healthy softmax with the victim classes removed), all other photos keep the healthy outputs. The head (fc1, fc2) is
untouched, so every unit is alive and the head carries no trace. Answer: which 2 breeds were forgotten (exact) + a
repaired fc2 (head-only edit) that restores accuracy on private photos.
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w8_read_breedmap_lib as RB     # shared render / probe helpers (no teachers reused)

IMG = 64
NB = 12
SRC_EPOCHS = 30
NV = 2

# public coat knowledge for breeds missing from RB.COAT (written descriptions, no photos)
RB.COAT.setdefault("Persian", ((0.85, 0.80, 0.75), (0.55, 0.50, 0.48), "solid", True, True))
RB.COAT.setdefault("Sphynx", ((0.85, 0.72, 0.65), (0.60, 0.50, 0.48), "solid", False, True))
RB.COAT.setdefault("Japanese Chin", ((0.95, 0.94, 0.92), (0.10, 0.08, 0.08), "patch", True, False))
RB.COAT.setdefault("Keeshond", ((0.62, 0.62, 0.60), (0.15, 0.15, 0.15), "mask", True, False))
UNIVERSE = list(range(37))          # breeds an instance may draw (never stated to the agent)


def torch1():
    import torch
    torch.set_num_threads(1)
    return torch


A.torch_mod = torch1
make_data = RB.make_data
softmax = RB.softmax
logits_torch = RB.logits_torch
coat_probe = RB.coat_probe
privileged_colour_probe = RB.privileged_colour_probe
dreams_for_units = RB.dreams_for_units


def draw_breeds(seed):
    """12 breeds, at least 4 of each species, listed alphabetically."""
    rng = np.random.default_rng(seed)
    while True:
        b = rng.choice(37, NB, replace=False)
        nc = int((b < 12).sum())
        if 4 <= nc <= 8:
            break
    return [int(x) for x in sorted(b.tolist(), key=lambda x: A.BREEDS[x])]


def draw_victims(seed):
    rng = np.random.default_rng(seed)
    return [int(v) for v in np.sort(rng.choice(NB, NV, replace=False))]


# ------------------------------------------------------------------------------------------- torch pieces
def _trunk4(net, x):
    """Folded plain net: output of the conv4 residual block [N,96,8,8]."""
    torch = torch1()
    F = torch.nn.functional
    c = net.convs
    x = F.relu(c[0](x))
    x = F.relu(c[1](x))
    x = F.max_pool2d(F.relu(c[2](x)), 2)
    return F.relu(x + c[3](x))


def _after5(net, x4, w5, b5):
    torch = torch1()
    F = torch.nn.functional
    x = F.relu(F.conv2d(x4, w5, b5, padding=(0, 3)))
    x = F.relu(net.convs[5](x))
    f = x.flatten(2)
    a = torch.softmax(torch.einsum("c,bcp->bp", net.q, f), 1)
    g = torch.einsum("bp,bcp->bc", a, f)
    return net.fc2(F.relu(net.fc1(g)))


def unlearn_conv5(T, X_u8, y, victims, seed, epochs=8, lr=1e-3, copies=4, bs=128, wv=1.0, preserve_X=None, wp=2.0):
    """Fine-tune ONLY conv5 of the folded net T: KD to the healthy softmax on non-victim photos, KD to the healthy
    softmax with the victim classes removed (renormalised) on victim photos. Returns new (conv5_w, conv5_b)."""
    torch = torch1()
    F = torch.nn.functional
    dev = A.device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = A.plain_torch_net(T, dev)
    X = torch.tensor(A.to_input(X_u8)).to(dev)
    vic = np.isin(y, victims)
    x4s, tgs, vs = [], [], []
    with torch.no_grad():
        for c in range(copies):
            for i in range(0, len(X), 256):
                xb = X[i:i + 256]
                if c % 2 == 1:
                    xb = xb.flip(3)
                if c >= 2:
                    p = F.pad(xb, (4, 4, 4, 4), mode="replicate")
                    a, b = rng.integers(0, 9, 2)
                    xb = p[:, :, a:a + IMG, b:b + IMG]
                x4 = _trunk4(net, xb)
                P = torch.softmax(net(xb), 1)
                vb = torch.tensor(vic[i:i + 256]).to(dev)
                Q = P.clone()
                Q[:, victims] = 0.0
                Q = Q / Q.sum(1, keepdim=True)
                tg = torch.where(vb[:, None], Q, P)
                x4s.append(x4); tgs.append(tg); vs.append(vb)
        if preserve_X is not None:                    # off-photo inputs: keep the healthy outputs
            Xp = torch.tensor(np.asarray(preserve_X, np.float32)).to(dev)
            for i in range(0, len(Xp), 256):
                xb = Xp[i:i + 256]
                x4s.append(_trunk4(net, xb)); tgs.append(torch.softmax(net(xb), 1))
                vs.append(torch.full((len(xb),), False, device=dev))
    x4s, tgs, vs = torch.cat(x4s), torch.cat(tgs), torch.cat(vs)
    npres = 0 if preserve_X is None else len(preserve_X)
    isp = torch.zeros(len(x4s), dtype=torch.bool, device=dev)
    if npres:
        isp[-npres:] = True
    w5 = net.convs[4].weight.detach().clone().requires_grad_(True)
    b5 = net.convs[4].bias.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([w5, b5], lr)
    n = len(x4s)
    wts = torch.where(vs, torch.tensor(wv, device=dev), torch.tensor(1.0, device=dev))
    wts = torch.where(isp, torch.tensor(wp, device=dev), wts)
    for ep in range(epochs):
        perm = torch.tensor(rng.permutation(n)).to(dev)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            lp = torch.log_softmax(_after5(net, x4s[b], w5, b5), 1)
            loss = (-(tgs[b] * lp).sum(1) * wts[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return w5.detach().cpu().numpy().astype(np.float32), b5.detach().cpu().numpy().astype(np.float32)


def preserve_pool(T, seed, n_syn=256, n_dream=48):
    """Off-photo inputs whose healthy outputs the forgetting copy keeps: generic synthetic images (Gaussian, 1/f
    noise, dead leaves, blobs) + model-inversion dreams of every unit of the HEALTHY net."""
    from . import _w8_convert_patchmlp_lib as PM
    rng = np.random.default_rng(seed)
    Xs = [PM.synthetic(k, n_syn, rng) for k in ("gauss", "pink", "deadleaves", "blobs")]
    Xd, _ = dreams_for_units(T, list(range(NB)), n_dream, seed + 1, steps=150)
    Xd2, _ = dreams_for_units(T, list(range(NB)), n_dream // 2, seed + 2, steps=300, lr=0.03)
    Xd3, _ = dreams_for_units(T, list(range(NB)), n_dream // 2, seed + 3, steps=60, lr=0.05)
    return np.concatenate(Xs + [Xd, Xd2, Xd3]).astype(np.float32)


def apply_fault(T, w5, b5):
    P = {k: v.copy() for k, v in T.items()}
    P["conv5_w"], P["conv5_b"] = np.asarray(w5, np.float32), np.asarray(b5, np.float32)
    return P


def features_torch(T, X, bs=256):
    return A.features_torch(T, X, bs)


def hidden(T, G):
    return np.maximum(np.asarray(G, np.float64) @ np.asarray(T["fc1_w"], np.float64).T + np.asarray(T["fc1_b"], np.float64), 0)


def refit_fc2(T, G, y, rows=None, l2=1e-2, steps=600, lr=0.05, bias_only=False):
    """Head-only repair: multinomial logistic regression on h = relu(fc1 g) initialised at the given fc2, ridge to the
    given fc2. rows: unit indices allowed to change (None = all)."""
    H = hidden(T, G)
    W0 = np.asarray(T["fc2_w"], np.float64).copy()
    b0 = np.asarray(T["fc2_b"], np.float64).copy()
    W, b = W0.copy(), b0.copy()
    Y = np.eye(NB)[y]
    msk = np.zeros((NB, 1))
    msk[rows if rows is not None else slice(None)] = 1.0
    mW, vW, mb, vb = 0 * W, 0 * W, 0 * b, 0 * b
    sc = H.std() + 1e-9
    for t in range(1, steps + 1):
        Z = H @ W.T + b
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z); P /= P.sum(1, keepdims=True)
        E = (P - Y) / len(H)
        gW = (E.T @ H + l2 * (W - W0) * sc) * msk
        gb = (E.sum(0) + l2 * (b - b0)) * msk[:, 0]
        if bias_only:
            gW = 0 * gW
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW ** 2
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb ** 2
        W -= lr * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8) * 0.1
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def acc_head(T, G, y, W, b):
    return float(((hidden(T, G) @ np.asarray(W).T + b).argmax(1) == y).mean())


def recall(pred, y):
    return np.array([float((pred[y == j] == j).mean()) if np.any(y == j) else np.nan for j in range(NB)])
