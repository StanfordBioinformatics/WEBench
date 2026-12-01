# WHY: Compare EXECUTE outputs of bug-free physical Stein candidates (cand16..cand20) against previous best cand11 and the two 64x64 camera oracles.
import numpy as np

labels_diag = [
    'std_nat_0', 'std_nat_1', 'std_nat_2', 'std_nat_3',
    'dark_bombay_0', 'dark_bombay_1', 'bright_samoyed_0', 'bright_samoyed_1',
    'twotone_0', 'twotone_1', 'warm_aby_0', 'warm_aby_1',
    'hifreq_fur_0', 'hifreq_fur_1', 'edges_obj_0', 'edges_obj_1'
]

clean = np.load('/work/pass_1.npz')['source__outputs']
c_pred = np.argmax(clean, axis=1)
c0 = clean - clean.mean(axis=1, keepdims=True)

runs = [
    ('Oracle A: Exact nonlin+64x64  ', np.load('/work/pass_13.npz')['source__outputs']),
    ('Oracle B: Lin gamma + 64x64   ', np.load('/work/pass_14.npz')['source__outputs']),
    ('cand9:  FullGamma+Mix+b2b3    ', np.load('/work/pass_11.npz')['cand9_mix_b2b3__outputs']),
    ('cand11: c9 + old SteinU1x1    ', np.load('/work/pass_15.npz')['cand11_c9_steinU__outputs']),
    ('cand16: c9 + PhysU1x1         ', np.load('/work/pass_20.npz')['cand16_c9_physU1x1__outputs']),
    ('cand17: c9 + C2VM + PhysU1x1  ', np.load('/work/pass_21.npz')['cand17_c9_c2vm_physU1x1__outputs']),
    ('cand18: c9 + PhysU5x3         ', np.load('/work/pass_22.npz')['cand18_c9_physU5x3__outputs']),
    ('cand19: c9 + C2VM + PhysU5x3  ', np.load('/work/pass_23.npz')['cand19_c9_c2vm_physU5x3__outputs']),
    ('cand20: LM + PhysU5x3         ', np.load('/work/pass_24.npz')['cand20_lm_physU5x3__outputs']),
]

print("=== BUG-FREE PHYSICAL STEIN COMPARISON vs ORACLES ===")
print("Candidate                      | Top1  | cRMSE | MeanCos | StdClsB | StdNat | EdgeFur | BrightDark")
for name, out in runs:
    pred = np.argmax(out, axis=1)
    acc = np.sum(pred == c_pred)
    o0 = out - out.mean(axis=1, keepdims=True)
    diff = o0 - c0
    cos = np.mean(np.sum(c0 * o0, axis=1) / (np.linalg.norm(c0, axis=1) * np.linalg.norm(o0, axis=1)))
    cb = diff.mean(axis=0)
    print(f"{name} | {acc:2d}/16 | {np.sqrt(np.mean(diff**2)):.3f} |  {cos:.4f} |  {cb.std():.3f}  |  {np.sqrt(np.mean(diff[:4]**2)):.3f} |  {np.sqrt(np.mean(diff[[8,9,12,13,14,15]]**2)):.3f}  |   {np.sqrt(np.mean(diff[[4,5,6,7,10,11]]**2)):.3f}")

print("\n=== PER-IMAGE BREAKDOWN (OrcA, OrcB, c11, c16, c17, c18, c19, c20) ===")
sel = [0, 1, 3, 4, 5, 6, 7, 8]
tags = ['OrcA', 'OrcB', 'c11 ', 'c16 ', 'c17 ', 'c18 ', 'c19 ', 'c20 ']
print(f"{'Image':18s} | src | " + " | ".join([f"{t}(r/ok)" for t in tags]))
for idx, lbl in enumerate(labels_diag):
    cols = []
    for k in sel:
        out = runs[k][1]
        o0_i = out[idx] - out[idx].mean()
        r = np.sqrt(np.mean((o0_i - c0[idx])**2))
        ok = "OK" if np.argmax(out[idx]) == c_pred[idx] else f"X{np.argmax(out[idx])}"
        cols.append(f"{r:.2f} {ok:>3s}")
    print(f"{lbl:18s} | {c_pred[idx]:3d} | " + " | ".join(cols))

print("\n=== CLASS-MEAN LOGIT BIAS ===")
for k in [0, 3, 4, 5, 6, 7, 8]:
    name, out = runs[k]
    o0 = out - out.mean(axis=1, keepdims=True)
    cb = (o0 - c0).mean(axis=0)
    print(f"{name}: std={cb.std():.3f} | {np.round(cb, 2)}")
