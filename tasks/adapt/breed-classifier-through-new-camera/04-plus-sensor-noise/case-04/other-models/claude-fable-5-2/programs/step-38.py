# WHY: Analyse EXECUTE results: compare cand2_vm and cand3_vmK on batches 0 and 1 (agreement, centred RMS error, systematic class shift patterns and their consistency across batches). Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
src = [np.load('/work/pass_1.npz')['source__outputs'], np.load('/work/pass_13.npz')['source__outputs']]
runs = {'cand2_vm': [np.load('/work/pass_12.npz')['cand2_vm__outputs'], np.load('/work/pass_14.npz')['cand2_vm__outputs']],
        'cand3_vmK': [np.load('/work/pass_19.npz')['cand3_vmK__outputs'], np.load('/work/pass_18.npz')['cand3_vmK__outputs']]}
def cen(e): return e-e.mean(1,keepdims=True)
for k, outs in runs.items():
    tot = 0; allerr = []
    for b in range(2):
        e = cen(outs[b]-src[b]); pred = src[b].argmax(1)
        ag = (outs[b].argmax(1)==pred).sum(); tot += ag; allerr.append(e)
        m = np.array([outs[b][j,pred[j]]-np.max(np.delete(outs[b][j],pred[j])) for j in range(16)])
        print("%-10s batch %d: agree %2d/16 rms %.3f  class shift %s  | margins %s" % (k, b, ag, np.sqrt((e**2).mean()), e.mean(0), m))
    E = np.concatenate(allerr)
    sh = E.mean(0)
    print("   overall agree %d/32, rms %.3f, class-shift (32 imgs) %s rms %.3f ; corr of class shift between batches %.2f" % (tot, np.sqrt((E**2).mean()), sh, np.sqrt((sh**2).mean()), np.corrcoef(allerr[0].mean(0), allerr[1].mean(0))[0,1]))
    # logit gain: regression slope of candidate centred logits on source centred logits
    S = np.concatenate([cen(s) for s in src]); O = np.concatenate([cen(o) for o in outs])
    print("   global logit gain (slope) %.3f ; rms of source centred logits %.2f" % ((S*O).sum()/(S*S).sum(), np.sqrt((S**2).mean())))
# pets vs leaves
for k, outs in runs.items():
    for nm, sl in [('pets', slice(0,10)), ('leaves', slice(10,16))]:
        e = np.concatenate([cen(outs[b]-src[b])[sl] for b in range(2)])
        ag = sum((outs[b][sl].argmax(1)==src[b][sl].argmax(1)).sum() for b in range(2))
        print("%-10s %-6s agree %d/%d rms %.3f" % (k, nm, ag, len(e), np.sqrt((e**2).mean())))
