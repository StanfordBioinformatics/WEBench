# WHY: numeric summary of the two finalists over all four synthetic sets (EXECUTE results only) to make the final choice
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
def cen(d): return d - d.mean(1, keepdims=True)
sets = {'first(0-15)': dict(src=1, M=26, U=16), 'fresh(16-31)': dict(src=18, M=27, U=19), 'third(32-47)': dict(src=30, M=31, U=32), 'rough(0-15)': dict(src=33, M=34, U=35)}
tot = {'M': [0, 0, []], 'U': [0, 0, []]}
for nm, s in sets.items():
    src = out(s['src']); top = src.argmax(1); srt = np.sort(src,1)
    print("%s: source median margin %.2f, logit std %.2f" % (nm, np.median(srt[:,-1]-srt[:,-2]), src.std()))
    for k in ('M','U'):
        o = out(s[k]); d = o - src; ag = (o.argmax(1)==top)
        oc = o.copy(); t = oc[np.arange(16), top]; oc[np.arange(16), top] = -1e9; cm = t - oc.max(1)
        slope = ((cen(o)*cen(src)).sum(1)/(cen(src)**2).sum(1)).mean()
        print("   %s agree %2d/16 rmsCentred %.3f rel(rms/src std) %.3f  cand-margin median %+.2f  slope %.3f  misses %s" % (k, ag.sum(), np.sqrt((cen(d)**2).mean()), np.sqrt((cen(d)**2).mean())/cen(src).std(), np.median(cm), slope, np.where(~ag)[0]))
        tot[k][0] += ag.sum(); tot[k][1] += 16; tot[k][2].append(cen(d))
for k in ('M','U'):
    e = np.concatenate(tot[k][2]); print("TOTAL %s: agree %d/%d  rmsCentred %.3f" % (k, tot[k][0], tot[k][1], np.sqrt((e**2).mean())))
# both agree / either agrees, and what an average of logits would give (analysis only)
both = 0; either = 0; avg = 0
for nm, s in sets.items():
    src = out(s['src']); top = src.argmax(1); a = out(s['M']).argmax(1)==top; b = out(s['U']).argmax(1)==top
    both += (a&b).sum(); either += (a|b).sum(); avg += ((out(s['M'])+out(s['U'])).argmax(1)==top).sum()
print("both agree %d, either %d, logit-average agree %d (of 64)" % (both, either, avg))
eM = np.concatenate(tot['M'][2]); eU = np.concatenate(tot['U'][2]); print("corr of M and U errors %.3f ; rms of averaged error %.3f" % (np.corrcoef(eM.ravel(), eU.ravel())[0,1], np.sqrt((((eM+eU)/2)**2).mean())))
