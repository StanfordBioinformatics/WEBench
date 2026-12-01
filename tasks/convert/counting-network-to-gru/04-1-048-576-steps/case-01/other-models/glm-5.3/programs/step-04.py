# WHY: Fix reachability (unit j influences outputs iff column j has a nonzero in a relevant row),
# print V as explicit per-output nonzero maps, and write a probe input file (16 sequences x 256 steps)
# with designed sign/analogue patterns to decode the automaton, counters, delay line and registers
# via a later EXECUTE state dump of the source.
import numpy as np
z = np.load('/work/_public.npz')
W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
n = 48
Wnz = (W != 0)
sup = np.unique(np.nonzero(V)[1])
bwd = np.zeros(n, bool); bwd[sup] = True
for _ in range(n):
    bwd = bwd | Wnz[bwd, :].any(0)
print("readout support:", sup.tolist())
print("cannot influence outputs:", [i for i in range(n) if not bwd[i]])
for j in range(4):
    nz = np.nonzero(V[j])[0]
    print(f"V[{j}]:", {int(i): V[j, i] for i in nz}, " c =", c[j])
print()
print("units read by unit i -> units reading unit i (column view):")
for i in range(n):
    col = np.nonzero(W[:, i])[0]
    print(f"u{i} (b={b[i]:g}, U={U[i]}): read by", {int(k): W[k, i] for k in col})
# probe inputs
g = 63 / 128.0   # grid value
def seq(fn, T=256):
    return np.array([[fn(t)[0], fn(t)[1], fn(t)[2]] for t in range(1, T + 1)], float)
pats = []
pats.append(("pp_const", lambda t: (1, 1, g)))
pats.append(("pm_const", lambda t: (1, -1, g)))
pats.append(("mp_const", lambda t: (-1, 1, g)))
pats.append(("mm_const", lambda t: (-1, -1, g)))
pats.append(("pp_aneg", lambda t: (1, 1, -g)))
pats.append(("pp_atiny", lambda t: (1, 1, 1/128)))
pats.append(("s_alt", lambda t: (1 - 2*(t % 2), 1, g)))
pats.append(("t_alt", lambda t: (1, 1 - 2*(t % 2), g)))
pats.append(("anti_alt", lambda t: (1 - 2*(t % 2), -(1 - 2*(t % 2)), g)))
pats.append(("inph_alt", lambda t: (1 - 2*(t % 2), 1 - 2*(t % 2), g)))
pats.append(("s_blk4", lambda t: (1 if (t // 4) % 2 == 0 else -1, 1, g)))
pats.append(("a_alt", lambda t: (1, 1, g * (1 - 2*(t % 2)))))
pats.append(("a2_neg", lambda t: (1, 1, -1/128 if t == 2 else g)))
pats.append(("s_blk8", lambda t: (1 if (t // 8) % 2 == 0 else -1, -1 if (t // 8) % 2 == 0 else 1, g)))
pats.append(("t_blk2", lambda t: (1, 1 - 2*((t // 2) % 2), g)))
pats.append(("a_walk", lambda t: (1, 1, ((2*((t*37) % 128)-127)/128.0))))
X = np.stack([seq(f) for _, f in pats])
np.save('/work/p1.npy', X)
print("saved p1", X.shape, [p[0] for p in pats])
