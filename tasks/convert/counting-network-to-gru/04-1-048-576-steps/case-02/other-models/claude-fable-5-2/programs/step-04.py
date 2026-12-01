# WHY: Write the GRU weights by code from my stated design (no fitting): exact 0/1 logic via saturated gates, counters as geometric level ladders v_m = 1 - zeta^m with closed-form thresholds, analogue path in tanh's small-signal range.
import numpy as np, json, textwrap
code = r'''
import numpy as np, json

H = 51
IDX = dict(s=0, s2=1, T0=2, c1=18, p1=19, c2=20, p2=21, d0=22, g=30, rho0=31, rho1=32, rho2=33)

def counter_params(M):
    """Counter with modulus M: levels v_m = 1 - zeta^m (m = 0..M), zeta = (M-2)/(M-1).
    Pulse when level index is M-1 and an increment arrives; threshold between v_{M-2} and v_{M-1}."""
    zeta = (M - 2.0) / (M - 1.0)
    ell = np.log(M - 2.0)                      # logit(zeta)
    beta = np.round(np.arctanh(1.0 / (M - 1.0)) * 2.0**40) / 2.0**40   # tanh(beta) = v_1 = 1 - zeta
    theta = 1.0 - zeta ** (M - 1.5)
    v = lambda m: 1.0 - zeta ** m
    half_gap = min(theta - v(M - 2), v(M - 1) - theta)
    K = 2.0 ** np.round(np.log2(400.0 / half_gap))
    K = min(K, 2.0**18)
    over = K * (v(M) - theta)
    Mblk = 2.0 ** np.ceil(np.log2(over + 400.0))
    return dict(zeta=zeta, ell=ell, beta=beta, theta=theta, K=K, Mblk=Mblk, margin=K * half_gap, over=over)

def build(M1=139, M2=69, eps=2.0**-14, structure='/work/structure.json'):
    st = json.load(open(structure))
    Tsrc = [int(i) for i in st['Tunits']]
    sym = {int(k): v for k, v in st['sym'].items()}
    src = {int(k): v for k, v in st['src'].items()}
    dst = {int(k): v for k, v in st['dst'].items()}
    W_ih = np.zeros((3 * H, 3)); W_hh = np.zeros((3 * H, H)); b_ih = np.zeros(3 * H); b_hh = np.zeros(3 * H)
    V = np.zeros((4, H)); c = np.array([-1.0, 0.5, 1.0, 0.5])
    R = lambda u: u
    Z = lambda u: H + u
    N = lambda u: 2 * H + u
    BIG = 200.0
    for u in range(H):
        b_hh[Z(u)] = -BIG      # default: z = 0 exactly (always take n)
        b_hh[R(u)] = BIG       # default: r = 1 exactly
    s, s2, c1, p1, c2, p2, g = IDX['s'], IDX['s2'], IDX['c1'], IDX['p1'], IDX['c2'], IDX['p2'], IDX['g']
    rho0, rho1, rho2 = IDX['rho0'], IDX['rho1'], IDX['rho2']
    d = [IDX['d0'] + k for k in range(8)]
    Tg = {j: IDX['T0'] + n for n, j in enumerate(Tsrc)}     # source T unit -> GRU unit
    grp = lambda states: [Tg[j] for j in Tsrc if dst[j] in states]
    # start flags: s_t = 1 for t>=1 ; s2_t = 1 for t>=2
    b_ih[N(s)] = 30.0
    W_hh[N(s2), s] = 30.0
    # automaton transition units T[q,a](t) = [q_{t-1}=q and symbol_t=a], values exactly 0/1
    for j in Tsrc:
        u = Tg[j]
        a0 = 1.0 if sym[j][0] == 'p' else -1.0
        a1 = 1.0 if sym[j][1] == 'p' else -1.0
        W_ih[R(u), 0] = 200.0 * a0
        W_ih[R(u), 1] = 200.0 * a1
        if src[j] == 'D':      # D = "none of A,B,C" (also the all-zero start state)
            for k in grp('ABC'): W_hh[R(u), k] = -800.0
            b_hh[R(u)] = -200.0
        else:
            for k in grp(src[j]): W_hh[R(u), k] = 800.0
            b_hh[R(u)] = -1000.0
        b_hh[N(u)] = 30.0      # n = tanh(30 r)
        V[0, u] = {'A': 0.0, 'B': -2.0, 'C': 1.0, 'D': 2.0}[dst[j]]
    # counters
    def counter(cu, pu, inc_units, P):
        for k in inc_units:
            W_hh[Z(cu), k] = -256.0
            W_hh[N(cu), k] = P['beta']
        W_hh[Z(cu), pu] = -1024.0
        b_hh[Z(cu)] = 256.0
        b_ih[Z(cu)] = P['ell']
        W_hh[N(cu), pu] = -32.0
        b_hh[N(cu)] = 32.0
        # pulse unit: r = [inc and level>=theta and not pulse_prev], n = tanh(30 r)
        W_hh[R(pu), cu] = P['K']
        for k in inc_units: W_hh[R(pu), k] = P['Mblk']
        W_hh[R(pu), pu] = -P['Mblk']
        b_hh[R(pu)] = -(P['K'] * P['theta'] + P['Mblk'])
        b_hh[N(pu)] = 30.0
    P1 = counter_params(M1); P2 = counter_params(M2)
    counter(c1, p1, grp('CD'), P1)
    counter(c2, p2, [p1], P2)
    # delay line d_k(t) ~ eps * x2(t-k)
    W_ih[N(d[0]), 2] = eps
    for k in range(1, 8): W_hh[N(d[k]), d[k - 1]] = 1.0
    # gated tap g_t = [q_{t-1} in B,C,D] * d7_{t-1}
    for k in grp('BCD'): W_hh[R(g), k] = 400.0
    b_hh[R(g)] = -200.0
    W_hh[N(g), d[7]] = 1.0
    # registers
    W_hh[Z(rho0), s2] = 400.0; b_hh[Z(rho0)] = -200.0; W_hh[N(rho0), d[0]] = 1.0
    W_hh[Z(rho1), p2] = -400.0; b_hh[Z(rho1)] = 200.0; W_hh[N(rho1), d[1]] = 1.0
    W_hh[Z(rho2), p1] = -400.0; b_hh[Z(rho2)] = 200.0; W_hh[N(rho2), d[6]] = 1.0
    # read-out
    V[0, p1] = -1.0
    V[1, rho1] = 2.0 / eps; V[1, rho2] = -2.0 / eps; V[1, d[7]] = -1.5 / eps; V[1, p1] = 1.0
    V[2, rho0] = 2.0 / eps; V[2, rho2] = -1.0 / eps
    V[3, rho1] = 1.0 / eps; V[3, rho2] = 2.0 / eps; V[3, g] = 1.5 / eps; V[3, p2] = 1.0
    info = dict(P1=P1, P2=P2, Tg=Tg, groups={q: grp(q) for q in 'ABCD'})
    return dict(W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c), info

def save(path, M1=139, M2=69, eps=2.0**-14):
    arrs, info = build(M1, M2, eps)
    for k, a in arrs.items():
        assert a.dtype == np.float64 and np.all(np.isfinite(a)) and np.max(np.abs(a)) <= 2.0**20, k
    np.savez(path, **arrs)
    return info
'''
open('/work/build_gru.py', 'w').write(code)
import sys; sys.path.insert(0, '/work')
import build_gru
info = build_gru.save('/work/answer.npz')
print("P1", info['P1']); print("P2", info['P2'])
print("groups", info['groups'])
a = np.load('/work/answer.npz')
for k in a.files: print(k, a[k].shape, a[k].dtype, float(np.abs(a[k]).max()))
# variant with a mod-3 first counter (to exercise the unchanged second-counter units within 4096 steps)
info3 = build_gru.save('/work/variant_m3.npz', M1=3)
print("variant P1", info3['P1'])
