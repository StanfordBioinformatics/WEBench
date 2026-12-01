# WHY: final numeric summary of EXECUTE results: TcR vs shifted conditioning (tone-only), and both finalists over all 80 synthetic photographs (incl. images 48-63); confirm answer.npz is the M2dR candidate
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
def cen(d): return d - d.mean(1, keepdims=True)
src = out(1)
for nm, i in [('TcR', 25), ('TcR_s05', 40)]:
    o = out(i); print("%-8s agree %2d/16 rmsCentred %.3f" % (nm, (o.argmax(1)==src.argmax(1)).sum(), np.sqrt((cen(o-src)**2).mean())))
sets = {'first(0-15)': dict(src=1, M=26, U=16), 'fresh(16-31)': dict(src=18, M=27, U=19), 'third(32-47)': dict(src=30, M=31, U=32), 'fourth(48-63)': dict(src=37, M=38, U=39), 'rough(0-15)': dict(src=33, M=34, U=35)}
tot = {'M': [0, [], []], 'U': [0, [], []]}
for nm, s in sets.items():
    sr = out(s['src']); top = sr.argmax(1)
    line = "%-14s" % nm
    for k in ('M','U'):
        o = out(s[k]); ag = (o.argmax(1)==top); e = cen(o - sr)
        tot[k][0] += ag.sum(); tot[k][1].append(e); tot[k][2].append(o - sr)
        line += "  %s: %2d/16 rms %.3f" % (k, ag.sum(), np.sqrt((e**2).mean()))
    print(line)
for k in ('M','U'):
    e = np.concatenate(tot[k][1]); d = np.concatenate(tot[k][2]); n = len(d)
    print("TOTAL %s: agree %d/%d (%.1f%%)  rmsCentred %.3f" % (k, tot[k][0], n, 100*tot[k][0]/n, np.sqrt((e**2).mean())))
    print("   mean class shift %s" % d.mean(0)); print("   shift / standard error %s" % (d.mean(0)/(d.std(0)/np.sqrt(n))))
# which classes the misses go to (M2dR)
miss_to = []; miss_from = []
for nm, s in sets.items():
    sr = out(s['src']); o = out(s['M']); bad = o.argmax(1) != sr.argmax(1)
    miss_to += list(o.argmax(1)[bad]); miss_from += list(sr.argmax(1)[bad])
print("M2dR misses: source class ->", miss_from, " candidate class ->", miss_to)
a = np.load('/work/answer.npz'); c = np.load('/work/cand_M2dR.npz')
print("answer.npz equals cand_M2dR:", all(np.array_equal(a[k], c[k]) for k in c.files), "| max |conv1_w| %.3f, finite %s" % (np.abs(a['conv1_w']).max(), all(np.isfinite(a[k]).all() for k in a.files)))
