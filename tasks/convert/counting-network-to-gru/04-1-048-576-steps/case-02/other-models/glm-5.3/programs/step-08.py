# WHY: Build 16 designed probe sequences (sign patterns + x2=0) to decode the automaton and counters; run them via EXECUTE next.
import numpy as np
T = 1024
seqs = []
def mk(f0, f1, T=T, f2=lambda t: 0.0):
    return np.array([[f0(t), f1(t), f2(t)] for t in range(T)], dtype=np.float64)
rng = np.random.default_rng(7)
r0 = rng.choice([-1.,1.], size=T); r1 = rng.choice([-1.,1.], size=T)
r0b = rng.choice([-1.,1.], size=T); r1b = rng.choice([-1.,1.], size=T)
seqs.append(mk(lambda t: 1., lambda t: 1.))          # 0 all ++
seqs.append(mk(lambda t: -1., lambda t: -1.))        # 1 all --
seqs.append(mk(lambda t: 1., lambda t: -1.))        # 2 +-
seqs.append(mk(lambda t: -1., lambda t: 1.))        # 3 -+
seqs.append(mk(lambda t: 1. if t%2==0 else -1., lambda t: 1. if t%2==0 else -1.))  # 4 alt ++/--
seqs.append(mk(lambda t: 1. if t%2==0 else -1., lambda t: -1. if t%2==0 else 1.)) # 5 alt +-/-+
seqs.append(mk(lambda t: 1. if t%2==0 else -1., lambda t: 1.))  # 6 x0 alt, x1=+
seqs.append(mk(lambda t: 1., lambda t: 1. if t%2==0 else -1.)) # 7 x1 alt, x0=+
seqs.append(mk(lambda t: r0[t], lambda t: 1.))       # 8 x0 random, x1=+
seqs.append(mk(lambda t: 1., lambda t: r1[t]))       # 9 x1 random, x0=+
seqs.append(mk(lambda t: r0[t], lambda t: r1[t]))    # 10 both random
seqs.append(mk(lambda t: r0b[t], lambda t: r1b[t])) # 11 both random (2nd draw)
seqs.append(mk(lambda t: 1. if (t//3)%2==0 else -1., lambda t: 1. if (t//3)%2==0 else -1.)) # 12 runs of 3
seqs.append(mk(lambda t: -1. if t%4==0 else 1., lambda t: 1.))  # 13 mostly + with periodic -
seqs.append(mk(lambda t: 1., lambda t: -1. if t%5==0 else 1.)) # 14
seqs.append(mk(lambda t: r0b[t], lambda t: r1b[t])) # 15 random again
X = np.stack(seqs)
np.save('/work/probeA.npy', X)
print(X.shape, "seq0 head:", X[0,:4].tolist())
