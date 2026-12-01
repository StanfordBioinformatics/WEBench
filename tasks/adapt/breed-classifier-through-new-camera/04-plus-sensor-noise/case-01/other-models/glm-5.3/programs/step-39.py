# WHY: Offline recount of argmax agreement and logit RMS fidelity for all candidate/probe-set combinations
# from the saved pass files, plus analytic DC/bias diagnostics of the Wiener conv1, to guide the final choice.
import numpy as np
base = np.load('/work/base.npz')
P = {i: np.load('/work/pass_%d.npz' % i) for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]}
def am(x): return np.asarray(x).argmax(1)
def rms(a,b): return float(np.sqrt(((np.asarray(a)-np.asarray(b))**2).mean()))
combos = [
    ('A', 1, [('cand_w04sx1',2), ('cand_w04vm',5), ('cand_w02n',6), ('cand_w04',8), ('cand_w04bc',12)]),
    ('B', 3, [('cand_w04sx1',4), ('cand_w02n',7)]),
    ('C', 9, [('cand_w04sx1',10), ('cand_w02n',11)]),
    ('F', 13,[('cand_w04sx1',14), ('cand_w04bc',15)]),
]
tot = {}
for setname, spass, cands in combos:
    src = P[spass]['source__outputs']
    lsrc = am(src)
    print('set %s source labels: %s' % (setname, lsrc.tolist()))
    for cname, cpass in cands:
        out = P[cpass]['%s__outputs' % cname]
        agree = int((am(out)==lsrc).sum())
        print('  %-14s agree %2d/16  logitRMS %.3f' % (cname, agree, rms(out, src)))
        tot[cname] = tot.get(cname,0) + agree
        tot[cname+'_n'] = tot.get(cname+'_n',0) + 16
for k in sorted([k for k in tot if not k.endswith('_n')]):
    print('TOTAL %s: %d/%d = %.1f%%' % (k, tot[k], tot[k+'_n'], 100*tot[k]/tot[k+'_n']))

cand = np.load('/work/cand_w04sx1.npz')
K = cand['conv1_w'].reshape(32,45)
W1 = base['conv1_w'].reshape(32,45)
M = base['cam_mix']; g = float(base['cam_gain'][0])
beta = np.array([0.4921, 0.6506, 0.6035])
Pm = np.diag(beta)@(g*M)
dcKmat = np.stack([K[:, c*15:(c+1)*15].sum(1) for c in range(3)], 1)
dcWmat = np.stack([W1[:, c*15:(c+1)*15].sum(1) for c in range(3)], 1)
effK = dcKmat @ Pm
print('max |effK - dcW| per row: median %.4f (|dcW| median %.3f)' %
      (np.median(np.abs(effK-dcWmat).max(1)), np.median(np.abs(dcWmat).max(1))))
Er = np.array([-0.0604,-0.0553,-0.0582])
print('K E[r] (bias term, sigma_v=0.25): mean %.4f absmax %.4f' % ((dcKmat@Er).mean(), np.abs(dcKmat@Er).max()))
Er2 = np.array([-0.0246,-0.0232,-0.0242])
print('K E[r] (sigma_v=0.15): mean %.4f absmax %.4f' % ((dcKmat@Er2).mean(), np.abs(dcKmat@Er2).max()))
print('per-photo mean term (W1-KP)E[x] for E[x]=0.4*ones: mean %.4f absmax %.4f' %
      (((dcWmat-effK)@np.full(3,0.4)).mean(), np.abs((dcWmat-effK)@np.full(3,0.4)).max()))
