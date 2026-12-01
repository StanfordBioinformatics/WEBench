# WHY: Analyze and compare the EXECUTE logit outputs of the 5 already-built analytic candidates against clean source logits across image categories.
import numpy as np

labels_diag = [
    'std_nat_0', 'std_nat_1', 'std_nat_2', 'std_nat_3',
    'dark_bombay_0', 'dark_bombay_1', 'bright_samoyed_0', 'bright_samoyed_1',
    'twotone_0', 'twotone_1', 'warm_aby_0', 'warm_aby_1',
    'hifreq_fur_0', 'hifreq_fur_1', 'edges_obj_0', 'edges_obj_1'
]

clean = np.load('/work/pass_1.npz')['source__outputs']
runs = [
    ('0. Unadapted source   ', np.load('/work/pass_2.npz')['source__outputs']),
    ('1. cand1_tan          ', np.load('/work/pass_3.npz')['cand1_tan__outputs']),
    ('2. cand2_wien1        ', np.load('/work/pass_4.npz')['cand2_wien1__outputs']),
    ('3. cand3_wien1_b2b3   ', np.load('/work/pass_5.npz')['cand3_wien1_b2b3__outputs']),
    ('4. cand4_act1_b2b3    ', np.load('/work/pass_6.npz')['cand4_act1_b2b3__outputs']),
    ('5. cand5_wien1_conv2  ', np.load('/work/pass_7.npz')['cand5_wien1_conv2__outputs']),
]

c_pred = np.argmax(clean, axis=1)
print("=== OVERALL COMPARISON ACROSS 16 DIAGNOSTIC IMAGES ===")
print("Candidate              | Top1 | RMSE  | RelErr | MeanCos | MaxAbsErr | MeanBias(hat-clean)")
for name, out in runs:
    pred = np.argmax(out, axis=1)
    acc = np.sum(pred == c_pred)
    err = out - clean
    rmse = np.sqrt(np.mean(err**2))
    rel = np.linalg.norm(err) / np.linalg.norm(clean)
    # Center logits per image for cosine (shift invariant!)
    c0 = clean - clean.mean(axis=1, keepdims=True)
    o0 = out - out.mean(axis=1, keepdims=True)
    cos = np.mean(np.sum(c0 * o0, axis=1) / (np.linalg.norm(c0, axis=1) * np.linalg.norm(o0, axis=1)))
    # Also centered RMSE (since softmax/argmax is shift-invariant!)
    c_rmse = np.sqrt(np.mean((o0 - c0)**2))
    print(f"{name} | {acc:2d}/16 | {rmse:.3f} |  {rel:.3f} |  {cos:.4f} |   {np.abs(err).max():.3f}   | cRMSE={c_rmse:.3f}, mean_diff={err.mean():+.3f}")

print("\n=== PER-IMAGE CENTERED RMSE & TOP-1 MATCH (cand1..cand5) ===")
hdr = f"{'Image':18s} | {'src':>3s} | " + " | ".join([f"c{i}(RMSE/ok)" for i in range(1, 6)])
print(hdr)
for i, lbl in enumerate(labels_diag):
    c0 = clean[i] - clean[i].mean()
    cols = []
    for _, out in runs[1:]:
        o0 = out[i] - out[i].mean()
        r = np.sqrt(np.mean((o0 - c0)**2))
        ok = "OK" if np.argmax(out[i]) == c_pred[i] else f"X{np.argmax(out[i])}"
        cols.append(f"{r:.2f} {ok:>3s}   ")
    print(f"{lbl:18s} | {c_pred[i]:3d} | " + " | ".join(cols))

print("\n=== CLASS-MEAN LOGIT BIAS (mean over 16 images of (hat - clean), centered) ===")
for name, out in runs[1:]:
    c0 = clean - clean.mean(axis=1, keepdims=True)
    o0 = out - out.mean(axis=1, keepdims=True)
    diff_mean = (o0 - c0).mean(axis=0)
    print(f"{name}: std_of_class_bias={diff_mean.std():.3f}, max={np.abs(diff_mean).max():.3f} | {np.round(diff_mean, 2)}")
