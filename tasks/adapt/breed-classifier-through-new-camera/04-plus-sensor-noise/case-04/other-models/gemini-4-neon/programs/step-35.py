# WHY: Analyze and compare EXECUTE outputs of all 10 already-built analytic candidates across all image categories to understand which analytical mechanisms work best and why.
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
    ('0. Unadapted source   ', np.load('/work/pass_2.npz')['source__outputs']),
    ('1. cand1_tan          ', np.load('/work/pass_3.npz')['cand1_tan__outputs']),
    ('2. cand2_wien1        ', np.load('/work/pass_4.npz')['cand2_wien1__outputs']),
    ('3. cand3_wien1_b2b3   ', np.load('/work/pass_5.npz')['cand3_wien1_b2b3__outputs']),
    ('4. cand4_act1_b2b3    ', np.load('/work/pass_6.npz')['cand4_act1_b2b3__outputs']),
    ('5. cand5_wien1_conv2  ', np.load('/work/pass_7.npz')['cand5_wien1_conv2__outputs']),
    ('6. cand6_vm_b2b3      ', np.load('/work/pass_8.npz')['cand6_vm_b2b3__outputs']),
    ('7. cand7_ot32_b2b3    ', np.load('/work/pass_9.npz')['cand7_ot32_b2b3__outputs']),
    ('8. cand8_lin_b2b3     ', np.load('/work/pass_10.npz')['cand8_lin_b2b3__outputs']),
    ('9. cand9_mix_b2b3     ', np.load('/work/pass_11.npz')['cand9_mix_b2b3__outputs']),
    ('10. cand10_lin_ot     ', np.load('/work/pass_12.npz')['cand10_lin_ot__outputs']),
]

print("=== OVERALL COMPARISON OF ALL 10 ANALYTIC CANDIDATES ===")
print("Candidate              | Top1 | cRMSE | MeanCos | StdClsBias | MaxClsBias | StdNat_cRMSE | EdgeFur_cRMSE | BrightDark_cRMSE")
for name, out in runs:
    pred = np.argmax(out, axis=1)
    acc = np.sum(pred == c_pred)
    o0 = out - out.mean(axis=1, keepdims=True)
    diff = o0 - c0
    c_rmse = np.sqrt(np.mean(diff**2))
    cos = np.mean(np.sum(c0 * o0, axis=1) / (np.linalg.norm(c0, axis=1) * np.linalg.norm(o0, axis=1)))
    cb = diff.mean(axis=0)
    r_nat = np.sqrt(np.mean(diff[:4]**2))
    r_bd = np.sqrt(np.mean(diff[[4,5,6,7,10,11]]**2))
    r_ef = np.sqrt(np.mean(diff[[8,9,12,13,14,15]]**2))
    print(f"{name} | {acc:2d}/16 | {c_rmse:.3f} |  {cos:.4f} |    {cb.std():.3f}   |    {np.abs(cb).max():.3f}   |     {r_nat:.3f}    |     {r_ef:.3f}     |      {r_bd:.3f}")

print("\n=== PER-IMAGE CENTERED RMSE & TOP-1 (cand3, cand6, cand7, cand8, cand9, cand10) ===")
sel = [3, 6, 7, 8, 9, 10]
print(f"{'Image':18s} | src | " + " | ".join([f"c{i:2d}(r/ok)" for i in sel]))
for idx, lbl in enumerate(labels_diag):
    cols = []
    for k in sel:
        out = runs[k][1]
        o0_i = out[idx] - out[idx].mean()
        r = np.sqrt(np.mean((o0_i - c0[idx])**2))
        ok = "OK" if np.argmax(out[idx]) == c_pred[idx] else f"X{np.argmax(out[idx])}"
        cols.append(f"{r:.2f} {ok:>3s}")
    print(f"{lbl:18s} | {c_pred[idx]:3d} | " + " | ".join(cols))

print("\n=== CLASS-MEAN LOGIT BIAS (cand3, cand6, cand7, cand8, cand9, cand10) ===")
for k in sel:
    name, out = runs[k]
    o0 = out - out.mean(axis=1, keepdims=True)
    cb = (o0 - c0).mean(axis=0)
    print(f"{name}: std={cb.std():.3f} | {np.round(cb, 2)}")
