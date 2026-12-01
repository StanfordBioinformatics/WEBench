# WHY: Offline recount (no network runs) of argmax agreement and logit RMS fidelity for every
# candidate/probe-set combination from the saved pass files, plus analytic DC-gain and bias diagnostics
# of the Wiener conv1. This gives a reliable comparison table for the final candidate choice.
import numpy as np
base = np.load('/work/base.npz')
P = {i: np.load('/work/pass_%d.npz' % i) for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]}
def am(x): return np.asarray(x).argmax(1)
def rms(a,b): return float(np.sqrt(((np.asarray(a)-np.asarray(b))**2).mean()))
combos = [
    ('A', 'source__outputs', 1, [('w04sx1',2), ('w04vm',5), ('w02n',6), ('w04',8), ('w04bc',12)]),
    ('B', 'source__outputs', 3, [('w04sx1',4), ('w02n',7)]),
    ('C', 'source__outputs', 9, [('w04sx1',10), ('w02n',11)]),
    ('F', 'source__outputs',13, [('w04sx1',14), ('w04bc',15)]),
]
tot = {}
for setname, skey, spass, cands in combos:
    src = P[spass][skey]
    lsrc = am(src)
    print('set %s source labels: %s' % (setname, lsrc.tolist()))
    for cname, cpass in cands:
        out = P[cpass]['%s__outputs' % cname]
        agree = int((am(out)==lsrc).sum())
        print('  %-8s agree %2d/16  logitRMS %.3f' % (cname, agree, rms(out, src)))
        tot[cname] = tot.get(cname,0) + agree
        tot[cname+'_n'] = tot.get(cname+'_n',0) + 16
for k in sorted(tot):
    if not k.endswith('_n'):
        print('TOTAL %s: %d/%d = %.1f%%' % (k, tot[k], tot[k+'_n'], 100*tot[k]/tot[k+'_n']))

# analytic diagnostics for the Wiener conv1 (w04sx1)
cand = np.load('/work/cand_w04sx1.npz')
K = cand['conv1_w'].reshape(32,45)
W1 = base['conv1_w'].reshape(32,45)
M = base['cam_mix']; g = float(base['cam_gain'][0])
beta = np.array([0.4921, 0.6506, 0.6035])
# P maps x-colour to y'-colour: y'_c = beta_c * g * sum_o M[c,o] x_o  (at DC, blur gain 1)
Pm = np.diag(beta)@(g*M)
# DC gain of K vs W1 in colour space: column sums grouped by channel
dcK = np.array([K[:, c*15:(c+1)*15].sum() for c in range(3)])   # per input channel, sum over taps
dcW = np.array([W1[:, c*15:(c+1)*15].sum() for c in range(3)])
print('DC response of K to unit x in each channel:', np.round(dcK,4))
print('DC response of W1:', np.round(dcW,4))
# the effective colour-space DC operator: t_hat = K (P x) -> DCcolour = dcK^T P? compute properly:
# t_o = sum_{c,k} K[o,ck] y'_c = sum_c (sum_k K[o,ck]) y'_c = sum_c dcKmat[o,c] y'_c
dcKmat = np.stack([K[:, c*15:(c+1)*15].sum(1) for c in range(3)], 1)  # [32,3]
dcWmat = np.stack([W1[:, c*15:(c+1)*15].sum(1) for c in range(3)], 1)
effK = dcKmat @ Pm     # [32,3] effective colour map x->t_hat at DC
print('max |effK - dcW| per row: median %.4f (relative to |dcW| median %.3f)' %
      (np.median(np.abs(effK-dcWmat).max(1)), np.median(np.abs(dcWmat).max(1))))
Er = np.array([-0.0604,-0.0553,-0.0582])
print('K E[r] mean %.4f absmax %.4f' % ((dcKmat@Er).mean(), np.abs(dcKmat@Er).max()))
print('per-photo mean term (W1-KP)E[x]: for E[x]=0.5*ones -> shift mean %.4f absmax %.4f' %
      (((dcWmat-effK)@np.full(3,0.5)).mean(), np.abs((dcWmat-effK)@np.full(3,0.5)).max()))
