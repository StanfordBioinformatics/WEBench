# WHY: Analyse saved EXECUTE outputs (no network is run here): compare candidates by coarse-label consistency with the source network. Coarse logits = [Aby, Ben, Mau, MCo, group A, group B]; for the source, group A/B logits are the target logits (BSH, Hav); for a candidate they are log-sum-exp over the four group members. A correct repair should keep coarse decisions and coarse log-odds close to the source's.
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
def lse(a, axis=1):
    m = a.max(axis, keepdims=True); return (m + np.log(np.exp(a-m).sum(axis, keepdims=True))).squeeze(axis)
def coarse(z, src=False):
    una = z[:, [0,1,4,7]]
    if src: A = z[:, 3]; B = z[:, 6]
    else: A = lse(z[:, [2,3,8,10]]); B = lse(z[:, [5,6,9,11]])
    return np.column_stack([una, A, B])
def load(p, key): return np.array(np.load(p, allow_pickle=True)[key])
def keys(p): return list(np.load(p, allow_pickle=True).keys())
for p in ['/work/pass_1.npz', '/work/pass_9.npz']: print(p, keys(p))
src16 = np.vstack([load('/work/pass_1.npz', keys('/work/pass_1.npz')[0]), load('/work/pass_6.npz', keys('/work/pass_6.npz')[0])])
labels16 = open('/work/probe_labels.txt').read().split("\n"); labelsB = open('/work/probeB_labels.txt').read().split("\n")
cands16 = {'C1': 9, 'C2': 10, 'C6': 12, 'C6a': 13, 'C7': 14}
cs = coarse(src16, True)
def report(name, zc, zs, labels):
    cc = coarse(zc); cs_ = coarse(zs, True)
    luna_c = lse(cc[:, :4]); luna_s = lse(cs_[:, :4])
    dA = (cc[:,4]-luna_c) - (cs_[:,4]-luna_s); dB = (cc[:,5]-luna_c) - (cs_[:,5]-luna_s); dAB = (cc[:,4]-cc[:,5]) - (cs_[:,4]-cs_[:,5])
    agree = (cc.argmax(1) == cs_.argmax(1))
    kind = cs_.argmax(1)   # coarse class by source
    print("== %s: coarse argmax agreement %d/%d ; mean dA %.2f, mean dB %.2f, mean |dAB| %.2f" % (name, agree.sum(), len(agree), dA.mean(), dB.mean(), np.abs(dAB).mean()))
    for grp, nm in ((kind < 4, 'source says unaffected'), (kind == 4, 'source says group A'), (kind == 5, 'source says group B')):
        if grp.sum(): print("   %-24s n=%d  dA mean %.2f [%.2f..%.2f]  dB mean %.2f [%.2f..%.2f]  dAB mean %.2f" % (nm, grp.sum(), dA[grp].mean(), dA[grp].min(), dA[grp].max(), dB[grp].mean(), dB[grp].min(), dB[grp].max(), dAB[grp].mean()))
    return dA, dB, dAB, agree
out = {}
for name, pn in cands16.items():
    p = '/work/pass_%d.npz' % pn; zc = load(p, keys(p)[0]); out[name] = report(name + ' (probes16)', zc, src16, labels16)
srcB = load('/work/pass_15.npz', keys('/work/pass_15.npz')[0]); zB = load('/work/pass_16.npz', keys('/work/pass_16.npz')[0])
dA, dB, dAB, ag = report('C7 (probesB)', zB, srcB, labelsB)
print("per-probe C7 probesB: label, source coarse argmax, cand coarse argmax, dA, dB")
cn = ['Aby','Ben','Mau','MCo','grpA','grpB']
for i in range(16): print("  %-16s %s -> %s   dA %.2f dB %.2f" % (labelsB[i], cn[coarse(srcB, True)[i].argmax()], cn[coarse(zB)[i].argmax()], dA[i], dB[i]))
print("per-probe probes16 for C1, C6, C7: dA / dB")
for i in range(16): print("  %-13s %s | C1 %.2f/%.2f | C6 %.2f/%.2f | C7 %.2f/%.2f | C2 %.2f/%.2f" % (labels16[i], cn[cs[i].argmax()], out['C1'][0][i], out['C1'][1][i], out['C6'][0][i], out['C6'][1][i], out['C7'][0][i], out['C7'][1][i], out['C2'][0][i], out['C2'][1][i]))
