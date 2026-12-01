# WHY: Quantify the exact error decomposition between oracle_nonlin (irreducible blur+noise), oracle_lin (nonlinear gamma cost), and cand9_mix_b2b3 (finite-kernel/deconvolution/network-layer cost).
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

items = [
    ('Oracle A: Exact nonlin gamma + 64x64 DCT Wiener', np.load('/work/pass_13.npz')['source__outputs']),
    ('Oracle B: Linear gamma + 64x64 DCT Wiener      ', np.load('/work/pass_14.npz')['source__outputs']),
    ('cand9_mix_b2b3 (our best so far)               ', np.load('/work/pass_11.npz')['cand9_mix_b2b3__outputs']),
    ('cand3_wien1_b2b3                               ', np.load('/work/pass_5.npz')['cand3_wien1_b2b3__outputs']),
]

print("=== EXACT PHYSICAL ERROR DECOMPOSITION ===")
print("Model                                           | Top1  | cRMSE | MeanCos | StdNat | EdgeFur | BrightDark")
for nm, out in items:
    o0 = out - out.mean(axis=1, keepdims=True)
    diff = o0 - c0
    acc = np.sum(np.argmax(out, axis=1) == c_pred)
    cos = np.mean(np.sum(c0 * o0, axis=1) / (np.linalg.norm(c0, axis=1) * np.linalg.norm(o0, axis=1)))
    print(f"{nm} | {acc:2d}/16 | {np.sqrt(np.mean(diff**2)):.3f} |  {cos:.4f} |  {np.sqrt(np.mean(diff[:4]**2)):.3f} |  {np.sqrt(np.mean(diff[[8,9,12,13,14,15]]**2)):.3f}  |   {np.sqrt(np.mean(diff[[4,5,6,7,10,11]]**2)):.3f}")

print("\n=== PER-IMAGE COMPARISON: Oracle_Nonlin vs Oracle_Lin vs cand9_mix ===")
oA, oB, c9 = items[0][1], items[1][1], items[2][1]
for i, lbl in enumerate(labels_diag):
    def fmt(out_i):
        r = np.sqrt(np.mean(((out_i - out_i.mean()) - c0[i])**2))
        ok = "OK" if np.argmax(out_i) == c_pred[i] else f"X{np.argmax(out_i)}"
        return f"{r:.2f} {ok:>3s}"
    print(f"  {lbl:18s} | src={c_pred[i]:2d} | OrcNonlin: {fmt(oA[i])} | OrcLin: {fmt(oB[i])} | cand9: {fmt(c9[i])}")
