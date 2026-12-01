# WHY: Compare our Gen-2 analytic candidates (Passes 14-18) against Gen-1 candidates on x_cam16.npy to measure logit RMSE, correlation, scale, and per-class bias.
import numpy as np

ref = np.load('/work/pass_1.npz')['source__outputs']
ref_cls = np.argmax(ref, axis=1)
ref_c = ref - ref.mean(axis=1, keepdims=True)

entries = [
    ("0. Unadapted source",  '/work/pass_2.npz',  'source__outputs'),
    ("1. ColorOnly c1",      '/work/pass_3.npz',  'cand_1_col__outputs'),
    ("2. Mehler c1 + b2",    '/work/pass_4.npz',  'cand_2_meh_c1__outputs'),
    ("3. HS+db1 + C32",      '/work/pass_5.npz',  'cand_3_hs_c32__outputs'),
    ("4. HS+db1 + 480",      '/work/pass_6.npz',  'cand_4_hs_480__outputs'),
    ("G2-1 HS_3D (no opt)",  '/work/pass_14.npz', 'cand_g2_1_hs3d__outputs'),
    ("G2-2 Joint(tight)",    '/work/pass_15.npz', 'cand_g2_2_jtight__outputs'),
    ("G2-3 Joint(med)",      '/work/pass_16.npz', 'cand_g2_3_jmed__outputs'),
    ("G2-4 Joint(free)",     '/work/pass_17.npz', 'cand_g2_4_jfree__outputs'),
    ("G2-5 Joint(med+bor)",  '/work/pass_18.npz', 'cand_g2_5_jmed_bor__outputs'),
]

print("Candidate              | Top1 | RMSE_raw | RMSE_ctr |  Corr  | Scale  | Max|cls_shift|")
print("-" * 88)
outs = {}
for name, fn, key in entries:
    out = np.load(fn)[key]
    outs[name] = out
    top1 = np.sum(np.argmax(out, axis=1) == ref_cls)
    oc = out - out.mean(axis=1, keepdims=True)
    rr = np.sqrt(np.mean((out - ref)**2))
    rc = np.sqrt(np.mean((oc - ref_c)**2))
    co = np.corrcoef(oc.ravel(), ref_c.ravel())[0, 1]
    sc = np.std(oc) / np.std(ref_c)
    ms = np.mean(oc - ref_c, axis=0)
    print(f"{name:22s} | {top1:2d}/16| {rr:8.4f} | {rc:8.4f} | {co:.4f} | {sc:.4f} | {np.max(np.abs(ms)):14.4f}")

breeds = ['Aby','Bas','Bom','Box','Bri','Kee','Per','Pug','StB','Sam','Sia','Sph']
print("\nPer-class mean centered shift:")
print("Candidate              | " + " ".join(f"{b:>5s}" for b in breeds))
for name in ["4. HS+db1 + 480", "G2-1 HS_3D (no opt)", "G2-2 Joint(tight)", "G2-3 Joint(med)", "G2-4 Joint(free)", "G2-5 Joint(med+bor)"]:
    oc = outs[name] - outs[name].mean(axis=1, keepdims=True)
    ms = np.mean(oc - ref_c, axis=0)
    print(f"{name:22s} | " + " ".join(f"{v:+5.2f}" for v in ms))
