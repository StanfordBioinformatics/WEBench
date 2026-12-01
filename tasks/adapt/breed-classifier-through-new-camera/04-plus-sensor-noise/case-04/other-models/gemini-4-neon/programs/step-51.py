# WHY: Compare EXECUTE outputs of cand11..cand15 against cand9_mix_b2b3 and the two 64x64 camera oracles across all metrics and image categories.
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
    ('Oracle A: Exact nonlin+64x64 ', np.load('/work/pass_13.npz')['source__outputs']),
    ('Oracle B: Lin gamma + 64x64  ', np.load('/work/pass_14.npz')['source__outputs']),
    ('cand3:  MMSE(b=3.5)+b2b3     ', np.load('/work/pass_5.npz')['cand3_wien1_b2b3__outputs']),
    ('cand9:  FullGamma+Mix+b2b3   ', np.load('/work/pass_11.npz')['cand9_mix_b2b3__outputs']),
    ('cand11: c9 + SteinU          ', np.load('/work/pass_15.npz')['cand11_c9_steinU__outputs']),
    ('cand12: LinGamma+Mix+b2b3    ', np.load('/work/pass_16.npz')['cand12_lm_b2b3__outputs']),
    ('cand13: LinGamma+Mix+SteinU  ', np.load('/work/pass_17.npz')['cand13_lm_steinU__outputs']),
    ('cand14: c9 + Conv2VM         ', np.load('/work/pass_18.npz')['cand14_c9_conv2vm__outputs']),
    ('cand15: LM + Conv2VM + SteinU', np.load('/work/pass_19.npz')['cand15_lm_conv2vm_steinU__outputs']),
]

print("=== FULL COMPARISON: CAN WE BEAT THE INFINITE-KERNEL LINEAR-GAMMA ORACLE B?! ===")
print("Candidate                     | Top1  | cRMSE | MeanCos | StdClsB | StdNat | EdgeFur | BrightDark")
for name, out in runs:
    pred = np.argmax(out, axis=1)
    acc = np.sum(pred == c_pred)
    o0 = out - out.mean(axis=1, keepdims=True)
    diff = o0 - c0
    cos = np.mean(np.sum(c0 * o0, axis=1) / (np.linalg.norm(c0, axis=1) * np.linalg.norm(o0, axis=1)))
    cb = diff.mean(axis=0)
    print(f"{name} | {acc:2d}/16 | {np.sqrt(np.mean(diff**2)):.3f} |  {cos:.4f} |  {cb.std():.3f}  |  {np.sqrt(np.mean(diff[:4]**2)):.3f} |  {np.sqrt(np.mean(diff[[8,9,12,13,14,15]]**2)):.3f}  |   {np.sqrt(np.mean(diff[[4,5,6,7,10,11]]**2)):.3f}")

print("\n=== PER-IMAGE BREAKDOWN (OracleA, OracleB, cand9, cand11, cand13, cand14, cand15) ===")
sel = [0, 1, 3, 4, 6, 7, 8]
tags = ['OrcA', 'OrcB', 'c9  ', 'c11 ', 'c13 ', 'c14 ', 'c15 ']
print(f"{'Image':18s} | src | " + " | ".join([f"{t}(r/ok)" for t in tags]))
for idx, lbl in enumerate(labels_diag):
    cols = []
    for k in sel:
        out = runs[k][1]
        o0_i = out[idx] - out[idx].mean()
        r = np.sqrt(np.mean((o0_i - c0[idx])**2))
        ok = "OK" if np.argmax(out[idx]) == c_pred[idx] else f"X{np.argmax(out[idx])}"
        cols.append(f"{r:.2f} {ok:>3s} ")
    print(f"{lbl:18s} | {c_pred[idx]:3d} | " + " | ".join(cols))

print("\n=== CLASS-MEAN LOGIT BIAS (cand11, cand13, cand14, cand15) ===")
for k in [3, 4, 6, 7, 8]:
    name, out = runs[k]
    o0 = out - out.mean(axis=1, keepdims=True)
    cb = (o0 - c0).mean(axis=0)
    print(f"{name}: std={cb.std():.3f} | {np.round(cb, 2)}")
