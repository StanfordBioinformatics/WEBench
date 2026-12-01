# WHY: Build extra test inputs (new law-following sequences; first symbols covering all four sign pairs) and a second variant (M1=139, M2=3) for an end-to-end check of the pulse-2/register-1 read-out; also confirm variant_m3 shares the exact c2/p2/rho1 weights with the answer.
import numpy as np, sys
sys.path.insert(0, '/work'); import build_gru
rng = np.random.default_rng(987654321)
T = 4096
def law(T):
    x = np.zeros((T, 3))
    x[:, 0] = rng.choice([-1.0, 1.0], size=T)
    x[:, 1] = rng.choice([-1.0, 1.0], size=T)
    x[:, 2] = (2 * rng.integers(0, 128, size=T) - 127) / 128.0
    return x
seqs = [law(T) for _ in range(8)]
firsts = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
for sq, f in zip(seqs, firsts): sq[0, 0], sq[0, 1] = f
XB = np.stack(seqs); np.save('/work/inputsB.npy', XB)
print(XB.shape)
# second variant: real first counter (139), second counter modulus 3
info = build_gru.save('/work/variant_m2_3.npz', M1=139, M2=3)
print(info['P2'])
A = np.load('/work/answer.npz'); V3 = np.load('/work/variant_m3.npz')
I = build_gru.IDX; H = 51
rows = []
for u in (I['c2'], I['p2'], I['rho1']):
    rows += [u, H + u, 2 * H + u]
same = all(np.array_equal(A[k][rows], V3[k][rows]) for k in ('W_ih', 'W_hh', 'b_ih', 'b_hh')) and np.array_equal(A['V'], V3['V']) and np.array_equal(A['c'], V3['c'])
print("answer and variant_m3 share identical rows for c2, p2, rho1 and identical read-out:", same)
diffrows = [i for i in range(3 * H) if not (np.array_equal(A['W_hh'][i], V3['W_hh'][i]) and A['b_hh'][i] == V3['b_hh'][i] and A['b_ih'][i] == V3['b_ih'][i] and np.array_equal(A['W_ih'][i], V3['W_ih'][i]))]
print("rows that differ between answer and variant_m3:", diffrows, "(c1 =", I['c1'], ", p1 =", I['p1'], ")")
# print answer read-out
names = {I['s']: 's', I['s2']: 's2', I['c1']: 'c1', I['p1']: 'p1', I['c2']: 'c2', I['p2']: 'p2', I['g']: 'g', I['rho0']: 'rho0', I['rho1']: 'rho1', I['rho2']: 'rho2'}
for k in range(8): names[I['d0'] + k] = f'd{k}'
for k in range(16): names[2 + k] = f'T{k}'
eps = 2.0**-14
for o in range(4):
    nz = np.nonzero(A['V'][o])[0]
    print(f"out{o}: c={A['c'][o]} " + " ".join(f"{A['V'][o, j] * (eps if names[j][0] in 'drg' else 1):+g}{'/eps' if names[j][0] in 'drg' else ''}*{names[j]}" for j in nz))
