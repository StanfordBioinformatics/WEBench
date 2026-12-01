# WHY: Analyse EXECUTE results: compare cand2_vm, cand3_vmK and cand6_vmKr on batches 0-1 (agreement, centred RMS, pets vs leaves, median per-image error, margins). Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
kinds = np.load('/work/synth.npz')['kinds'][:32]
src = np.concatenate([np.load('/work/pass_1.npz')['source__outputs'], np.load('/work/pass_13.npz')['source__outputs']])
runs = {'cand2_vm': np.concatenate([np.load('/work/pass_12.npz')['cand2_vm__outputs'], np.load('/work/pass_14.npz')['cand2_vm__outputs']]),
        'cand3_vmK': np.concatenate([np.load('/work/pass_19.npz')['cand3_vmK__outputs'], np.load('/work/pass_18.npz')['cand3_vmK__outputs']]),
        'cand6_vmKr': np.concatenate([np.load('/work/pass_21.npz')['cand6_vmKr__outputs'], np.load('/work/pass_20.npz')['cand6_vmKr__outputs']])}
pred = src.argmax(1)
ms = np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(32)])
def cen(e): return e-e.mean(1,keepdims=True)
print("source margins:", ms)
for k,o in runs.items():
    e = cen(o-src); r = np.sqrt((e**2).mean(1)); ag = o.argmax(1)==pred
    m = np.array([o[j,pred[j]]-np.max(np.delete(o[j],pred[j])) for j in range(32)])
    pet = kinds=='pet'
    print("%-11s agree %d/32 (b0 %d, b1 %d; pets %d/20, leaves %d/12)  rms %.3f (pets %.3f, leaves %.3f)  median per-image rms %.2f  class-shift rms %.3f  rms margin change %.2f" % (k, ag.sum(), ag[:16].sum(), ag[16:].sum(), ag[pet].sum(), ag[~pet].sum(), np.sqrt((e**2).mean()), np.sqrt((e[pet]**2).mean()), np.sqrt((e[~pet]**2).mean()), np.median(r), np.sqrt((e.mean(0)**2).mean()), np.sqrt(((m-ms)**2).mean())))
    print("    per-image rms:", r)
    print("    margins:", m)
    print("    class shift:", e.mean(0))
    # agreement restricted to images with source margin above thresholds
    for th in (0.5, 1.0):
        sel = ms>th; print("    source margin > %.1f: agree %d/%d" % (th, ag[sel].sum(), sel.sum()), end="")
    print()
