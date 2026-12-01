# WHY: Analyze and compare the EXECUTE outputs of our 7 already-built analytic candidates against source (Passes 1-9) to verify our physics/math and diagnose any systematic logit shifts or remaining error sources.
import numpy as np

ref = np.load('/work/pass_1.npz')['source__outputs']  # (16, 12)
ref_cls = np.argmax(ref, axis=1)
ref_c = ref - ref.mean(axis=1, keepdims=True)

passes = [
    ("0. Unadapted source",  '/work/pass_2.npz', 'source__outputs'),
    ("1. ColorOnly c1",      '/work/pass_3.npz', 'cand_1_col__outputs'),
    ("2. Mehler c1 + b2",    '/work/pass_4.npz', 'cand_2_meh_c1__outputs'),
    ("3. HS+db1 + C32",      '/work/pass_5.npz', 'cand_3_hs_c32__outputs'),
    ("4. HS+db1 + 480",      '/work/pass_6.npz', 'cand_4_hs_480__outputs'),
    ("5. HS+db1 + 480 + b3", '/work/pass_7.npz', 'cand_5_hs_480_c3b__outputs'),
    ("6. Meh+db1 + 480 + b3",'/work/pass_8.npz', 'cand_6_meh_480_c3b__outputs'),
    ("7. HS0 + 480 + b3",    '/work/pass_9.npz', 'cand_7_hs0_480_c3b__outputs'),
]

print(f"Reference predicted classes: {ref_cls.tolist()}")
print("\nCandidate               | Top1 | Top2 | RMSE_raw | RMSE_ctr | Corr  | Scale(std_ratio) | Max|mean_shift_cls|")
print("-" * 105)
outs = {}
for name, fn, key in passes:
    out = np.load(fn)[key]
    outs[name] = out
    cls = np.argmax(out, axis=1)
    top1 = np.sum(cls == ref_cls)
    top2 = np.sum([ref_cls[i] in np.argsort(out[i])[-2:] for i in range(16)])
    out_c = out - out.mean(axis=1, keepdims=True)
    rmse_raw = np.sqrt(np.mean((out - ref)**2))
    rmse_ctr = np.sqrt(np.mean((out_c - ref_c)**2))
    corr = np.corrcoef(out_c.ravel(), ref_c.ravel())[0, 1]
    scale = np.std(out_c) / np.std(ref_c)
    mean_shift = np.mean(out_c - ref_c, axis=0)
    print(f"{name:23s} | {top1:2d}/16| {top2:2d}/16| {rmse_raw:8.4f} | {rmse_ctr:8.4f} | {corr:.4f}| {scale:16.4f} | {np.max(np.abs(mean_shift)):19.4f}")

print("\n=== PER-CLASS MEAN CENTERED LOGIT SHIFT (cand - ref) ===")
breeds = ['Aby','Bas','Bom','Box','Bri','Kee','Per','Pug','StB','Sam','Sia','Sph']
print("Candidate               | " + " ".join(f"{b:>5s}" for b in breeds))
for name in ["1. ColorOnly c1", "2. Mehler c1 + b2", "3. HS+db1 + C32", "4. HS+db1 + 480", "5. HS+db1 + 480 + b3", "6. Meh+db1 + 480 + b3", "7. HS0 + 480 + b3"]:
    out_c = outs[name] - outs[name].mean(axis=1, keepdims=True)
    ms = np.mean(out_c - ref_c, axis=0)
    print(f"{name:23s} | " + " ".join(f"{v:+5.2f}" for v in ms))

print("\n=== PER-IMAGE CENTERED RMSE & TOP-1 FOR TOP CANDIDATES ===")
print("img | ref_cls(margin) | 1.Col  | 2.Meh1 | 3.C32  | 4.480  | 5.480b3| 6.M480b| 7.H0480")
for i in range(16):
    s_ref = np.sort(ref[i])
    margin = s_ref[-1] - s_ref[-2]
    vals = []
    for name in ["1. ColorOnly c1", "2. Mehler c1 + b2", "3. HS+db1 + C32", "4. HS+db1 + 480", "5. HS+db1 + 480 + b3", "6. Meh+db1 + 480 + b3", "7. HS0 + 480 + b3"]:
        o = outs[name][i]
        oc = o - o.mean()
        r = np.sqrt(np.mean((oc - ref_c[i])**2))
        ok = " " if np.argmax(o) == ref_cls[i] else "*"
        vals.append(f"{r:.2f}{ok}")
    print(f" {i:2d} |  {ref_cls[i]:2d} ({margin:5.2f})     | " + "  | ".join(vals))
