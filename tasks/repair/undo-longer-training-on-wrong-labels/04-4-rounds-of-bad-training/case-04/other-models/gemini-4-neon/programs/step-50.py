# WHY: Compare source, cand_E, and cand_K across all 32 diagnostic probes (probes.npy + probes2.npy) and check weight-space norms of W2 @ W1 to evaluate fc1_w restoration vs fc2-only edit.
import numpy as np

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
SUP = G1_sup + G2_sup
TGT = [3, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

# Load all 32 probes outputs
src_1 = np.load('/work/pass_1.npz')['source__outputs']
e_1   = np.load('/work/pass_6.npz')['cand_E__outputs']
k_1   = np.load('/work/pass_12.npz')['cand_K__outputs']

src_2 = np.load('/work/pass_13.npz')['source__outputs']
e_2   = np.load('/work/pass_14.npz')['cand_E__outputs']
k_2   = np.load('/work/pass_15.npz')['cand_K__outputs']

src_all = np.vstack([src_1, src_2])
e_all   = np.vstack([e_1, e_2])
k_all   = np.vstack([k_1, k_2])

print('=== 1. Per-class mean (std) across all 32 probes ===')
print(f'{"cls":4s} | {"source":15s} | {"cand_E (fc2)":15s} | {"cand_K (fc2+fc1)":16s} | {"K - E mean (rms)":18s}')
for c in range(12):
    ms, ss = src_all[:, c].mean(), src_all[:, c].std()
    me, se = e_all[:, c].mean(), e_all[:, c].std()
    mk, sk = k_all[:, c].mean(), k_all[:, c].std()
    dk = k_all[:, c] - e_all[:, c]
    print(f'{names[c]:4s} | {ms:+6.2f} ({ss:5.2f}) | {me:+6.2f} ({se:5.2f}) | {mk:+6.2f} ({sk:5.2f})  | {dk.mean():+6.3f} ({np.sqrt(np.mean(dk**2)):5.3f})')

print('\n=== 2. Argmax winners on probes (0..15) and probes2 (16..31) ===')
for i in range(32):
    ws, we, wk = np.argmax(src_all[i]), np.argmax(e_all[i]), np.argmax(k_all[i])
    u_src = U_cls[np.argmax(src_all[i, U_cls])]
    u_k   = U_cls[np.argmax(k_all[i, U_cls])]
    du_rms = np.sqrt(np.mean((k_all[i, U_cls] - src_all[i, U_cls])**2))
    tag = f'p1[{i:2d}]' if i < 16 else f'p2[{i-16:2d}]'
    # Top 3 in E and K
    topE = np.argsort(e_all[i])[::-1][:3]
    topK = np.argsort(k_all[i])[::-1][:3]
    sE = ', '.join(f'{names[c]}:{e_all[i,c]:+.1f}' for c in topE)
    sK = ', '.join(f'{names[c]}:{k_all[i,c]:+.1f}' for c in topK)
    diff_flag = ' *DIFF*' if we != wk else ''
    u_flag = ' !U_FLIP!' if u_src != u_k else ''
    print(f'{tag}: src={names[ws]:3s} | E=[{sE}] | K=[{sK}] | rms(dZ_U)={du_rms:.3f}{diff_flag}{u_flag}')

print('\n=== 3. Winner distribution across 32 probes ===')
for lbl, arr in [('source', src_all), ('cand_E', e_all), ('cand_K', k_all)]:
    wins = np.bincount(np.argmax(arr, axis=1), minlength=12)
    print(f'  {lbl:8s}: ' + ' '.join(f'{names[c]}:{wins[c]}' for c in range(12)))
    print(f'            U={sum(wins[c] for c in U_cls)}, G1_sup={sum(wins[c] for c in G1_sup)}, 3T={wins[3]}, G2_sup={sum(wins[c] for c in G2_sup)}, 6T={wins[6]}')

print('\n=== 4. Unaffected-class preservation (cand_K vs source/cand_E) ===')
u_wins_src = [i for i in range(32) if np.argmax(src_all[i]) in U_cls]
u_wins_E   = [i for i in range(32) if np.argmax(e_all[i]) in U_cls]
u_wins_K   = [i for i in range(32) if np.argmax(k_all[i]) in U_cls]
print(f'  U winners count: src={len(u_wins_src)}, E={len(u_wins_E)}, K={len(u_wins_K)}')
print(f'  U-only argmax agreement (K vs src): {sum(np.argmax(k_all[i, U_cls]) == np.argmax(src_all[i, U_cls]) for i in range(32))}/32')
dZ_U_all = k_all[:, U_cls] - src_all[:, U_cls]
dZ_U_uw  = k_all[u_wins_E][:, U_cls] - src_all[u_wins_E][:, U_cls]
print(f'  All 32 probes: rms(dZ_U)={np.sqrt(np.mean(dZ_U_all**2)):.4f}, max|dZ_U|={np.max(np.abs(dZ_U_all)):.4f}, mean(dZ_U)={dZ_U_all.mean():+.4f}')
print(f'  U-win probes ({len(u_wins_E)}): rms(dZ_U)={np.sqrt(np.mean(dZ_U_uw**2)):.4f}, max|dZ_U|={np.max(np.abs(dZ_U_uw)):.4f}, mean(dZ_U)={dZ_U_uw.mean():+.4f}')

print('\n=== 5. Within-group contrast (std across group logits per probe, mean over 32 probes) ===')
for lbl, arr in [('source', src_all), ('cand_E', e_all), ('cand_K', k_all)]:
    g1_std = arr[:, G1_sup + [3]].std(axis=1).mean()
    g2_std = arr[:, G2_sup + [6]].std(axis=1).mean()
    u_std  = arr[:, U_cls].std(axis=1).mean()
    g1s_std = arr[:, G1_sup].std(axis=1).mean()
    g2s_std = arr[:, G2_sup].std(axis=1).mean()
    print(f'  {lbl:8s}: U_std={u_std:.3f} | G1_std={g1_std:.3f} (sup={g1s_std:.3f}) | G2_std={g2_std:.3f} (sup={g2s_std:.3f})')

print('\n=== 6. Weight-space effective input-to-logit norm |W2_c @ W1| (source vs cand_E vs cand_K) ===')
W1_0 = W['fc1_w'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
dE = np.load('/work/cand_E.npz')
dK = np.load('/work/cand_K.npz')
W2_E = W2_0 + (dE['U2'] @ dE['V2'])[:, :128]
W1_K = W1_0 + (dK['U1'] @ dK['V1'])[:, :128]
W2_K = W2_0 + (dK['U2'] @ dK['V2'])[:, :128]
C6 = W['conv6_w'].astype(np.float64).reshape(128, -1)

print(f'{"cls":4s} | {"|W2|":13s} | {"|W2@W1| (E->K)":16s} | {"|W2@W1|/|C6 g| (E->K)":22s} | {"|W2@dW1|":8s}')
for c in range(12):
    w2e, w2k = W2_E[c], W2_K[c]
    ge = W1_0.T @ w2e
    gk = W1_K.T @ w2k
    d1c = w2k @ (W1_K - W1_0)
    c6e = np.linalg.norm(C6.T @ (ge / np.linalg.norm(ge)))
    c6k = np.linalg.norm(C6.T @ (gk / np.linalg.norm(gk)))
    print(f'{names[c]:4s} | {np.linalg.norm(W2_0[c]):.3f} -> {np.linalg.norm(w2k):.3f} | {np.linalg.norm(ge):.3f} -> {np.linalg.norm(gk):.3f}   | {np.linalg.norm(ge)/c6e:.3f} -> {np.linalg.norm(gk)/c6k:.3f}         | {np.linalg.norm(d1c):.3f}')
