# WHY: Compare cand_h2_modal4 against earlier candidates on val16 from Passes 1-6 and copy the best candidate to /work/answer.npz for independent 64-sequence verification.
import numpy as np, shutil

p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
yA, yB = p1['A__outputs'], p2['B__outputs']

def score(y_true, y_hat):
    ybar = y_true.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((y_hat - y_true)**2, axis=(1, 2))
    den_i = np.sum((y_true - ybar)**2, axis=(1, 2))
    n = len(num_i)
    r = num_i.mean() / den_i.mean()
    z = (num_i - r * den_i) / den_i.mean()
    se_r = np.sqrt(np.var(z, ddof=1) / n)
    hi16 = np.sqrt(max(r + 1.959964 * se_r, 0))
    return np.sqrt(r), hi16, float(np.sqrt(np.max(num_i / den_i)))

print("Candidate       |   E_A (95%HI)    |   E_B (95%HI)    |   F_A (95%HI)    |   F_B (95%HI)    | max(95%HI)")
best_name, best_file, best_mx = None, None, 1e99
for cname, cfile, pfile, key in [
    ('cand_h2_v1',     '/work/cand_h2_v1.npz',     '/work/pass_3.npz', 'cand_h2_v1__outputs'),
    ('cand_h2_modal2', '/work/cand_h2_modal2.npz', '/work/pass_4.npz', 'cand_h2_modal2__outputs'),
    ('cand_h2_modal3', '/work/cand_h2_modal3.npz', '/work/pass_5.npz', 'cand_h2_modal3__outputs'),
    ('cand_h2_modal4', '/work/cand_h2_modal4.npz', '/work/pass_6.npz', 'cand_h2_modal4__outputs'),
]:
    yC = np.load(pfile)[key]
    ea = score(yA, yC[:,:,:4])
    eb = score(yB, yC[:,:,4:])
    fa = score(yA[:,192:], yC[:,192:,:4])
    fb = score(yB[:,192:], yC[:,192:,4:])
    mx = max(ea[1], eb[1], fa[1], fb[1])
    print(f"{cname:15s} | {ea[0]:.5f} ({ea[1]:.5f}) | {eb[0]:.5f} ({eb[1]:.5f}) | {fa[0]:.5f} ({fa[1]:.5f}) | {fb[0]:.5f} ({fb[1]:.5f}) | {mx:.5f}")
    if mx < best_mx:
        best_mx, best_name, best_file = mx, cname, cfile

shutil.copyfile(best_file, '/work/answer.npz')
print(f"\nCopied {best_name} ({best_file}) -> /work/answer.npz")
