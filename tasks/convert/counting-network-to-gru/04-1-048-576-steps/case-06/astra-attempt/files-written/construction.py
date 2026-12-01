
import sys as _sys
class _NoAutograd:
    _blocked = ('torch', 'tensorflow', 'jax', 'autograd', 'mxnet', 'paddle', 'keras', 'theano', 'socket_blocked_marker')
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self._blocked:
            raise ImportError("%s is not available in this sandbox" % name)
        return None
_sys.meta_path.insert(0, _NoAutograd())
import numpy as np
W = {k: v for k, v in np.load("/work/_public.npz").items()}
for _v in W.values():
    _v.setflags(write=False)
_v = None
del _v

# WHY: Construct the GRU from the recovered equations, without fitting to behavior.
import numpy as np
from pathlib import Path

H = 45
K = 128.0
L = 32.0
s = 2.0**-16
S = np.load("/work/structure.npz")
trans = S["trans"].astype(int).tolist()
scales = dict(zip(trans, S["scales"]))
mapping = {old:new for new,old in enumerate(trans)}
C, J = 16, 17
bits1, p1 = list(range(18,25)), 25
bits2, p2 = list(range(26,33)), 33
d0, d1, d2, read, once, hold1, hold2 = range(34,41)
mapping[12] = C
scales[12] = W["b"][12]

Wi = np.zeros((3*H,3), dtype=np.float64)
Wh = np.zeros((3*H,H), dtype=np.float64)
bi = np.zeros(3*H, dtype=np.float64)
bh = np.zeros(3*H, dtype=np.float64)
Vo = np.zeros((4,H), dtype=np.float64)
co = W["c"].copy()
bi[:H] = 64.0       # default reset = 1
bi[H:2*H] = -64.0  # default update = 0

def boolean_candidate(j):
    bh[2*H+j] = L

# Each normalized automaton ReLU has preactivation either <=0 or exactly 1.
for old in trans:
    j = mapping[old]
    Wi[j] = K*W["U"][old]/scales[old]
    bi[j] = K*(W["b"][old]/scales[old] - .5)
    for dep in np.flatnonzero(W["W"][old]):
        Wh[j,mapping[int(dep)]] = K*W["W"][old,dep]*scales[int(dep)]/scales[old]
    boolean_candidate(j)
    Vo[:,j] = W["V"][:,old]*scales[old]

# Persistent initialization marker and one-step pulse.
bi[2*H+C] = L
bi[J] = .5*K
Wh[J,C] = -K
boolean_candidate(J)

inc1 = np.zeros(H)
for old in S["drive"].astype(int):
    inc1[mapping[int(old)]] = 1.0
inc2 = np.zeros(H)
inc2[p1] = 1.0

def binary_counter(bits, pulse, modulus, inc):
    # Encodes source q in [0,modulus], with pulse=1 iff q=modulus.
    # q_new=q+inc-modulus*pulse.
    for k,j in enumerate(bits):
        boolean_candidate(j)
        if k == 0:
            # Hold iff neither increment nor wrap correction is required.
            bi[H+j] = .5*K
            Wh[H+j] = -K*inc
            Wh[H+j,pulse] -= K
            # On active steps this gives the new low bit.
            bi[j] = -.5*K
            Wh[j] = K*inc
            Wh[j,pulse] += K
            Wh[j,j] -= K
        else:
            # Toggle iff increment AND all lower bits, or clear on wrap.
            bi[H+j] = K*(k+.5)
            Wh[H+j] = -K*inc
            Wh[H+j,bits[:k]] -= K
            Wh[H+j,pulse] -= K*(k+1)
            bi[j] = .5*K
            Wh[j,j] = -K
            Wh[j,pulse] = -K
    boolean_candidate(pulse)
    bi[pulse] = -K*(modulus-.5)
    Wh[pulse] = K*inc
    Wh[pulse,bits] += K*2.0**np.arange(len(bits))
    Wh[pulse,pulse] -= K*modulus

binary_counter(bits1, p1, 85, inc1)
binary_counter(bits2, p2, 109, inc2)

# Signed analogue delay and gated read-out.
Wi[2*H+d0,2] = s
Wh[2*H+d1,d0] = 1.0
Wh[2*H+d2,d1] = 1.0
bi[read] = -.5*K
for old in S["read"].astype(int):
    Wh[read,mapping[int(old)]] = K
Wh[2*H+read,d2] = 1.0

# Sample-and-hold gates: no repeated tanh during holding.
for dest, event, source in [(once,J,d0), (hold1,p1,d1), (hold2,p2,d1)]:
    bi[H+dest] = .5*K
    Wh[H+dest,event] = -K
    Wh[2*H+dest,source] = 1.0

Vo[:,p1] = W["V"][:,32]*8.0
Vo[:,p2] = W["V"][:,8]*4.0
Vo[:,d2] = np.array([0,-.5,-.5,0])/s
Vo[:,read] = np.array([0,0,0,.5])/s
Vo[:,once] = np.array([2,0,0,0])/s
Vo[:,hold1] = np.array([-1.5,-1,0,0])/s
Vo[:,hold2] = np.array([1.5,1,0,1])/s

answer = dict(W_ih=Wi, W_hh=Wh, b_ih=bi, b_hh=bh, V=Vo, c=co)
assert all(a.dtype==np.float64 and np.all(np.isfinite(a)) for a in answer.values())
assert max(np.max(np.abs(a)) for a in answer.values()) <= 2**20
np.savez("/work/answer.npz", **answer)
np.savez("/work/design_map.npz", trans=np.array(trans), scales=S["scales"],
         bits1=bits1, p1=p1, bits2=bits2, p2=p2, analogue=np.arange(34,41))
Path("/work/construction.py").write_text(Path("/work/_block.py").read_text())
print("Saved answer; maximum coefficient:", max(np.max(np.abs(a)) for a in answer.values()))
print("Active units: 41; unused zero units: 4")
print("Analytic tanh-only per-output bounds:",
      s*s/3*np.array([13,7.5,1.5,5]))

# These are test inputs only; neither network is evaluated here.
rng = np.random.default_rng(51972)
x = np.empty((8,4096,3), dtype=np.float64)
x[:,:,:2] = rng.choice([-1.0,1.0], size=(8,4096,2))
x[:,:,2] = (2*rng.integers(0,128,size=(8,4096))-127)/128
for i, pair in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)], start=4):
    x[i,:,:2] = pair
np.save("/work/probe_inputs.npy", x)
print("Saved 8 test sequences, each 4096 steps.")
