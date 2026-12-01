# WHY: Quantitatively compare source, cand_E (fc2 only), cand_K (6D fc1), and cand_L (super-class-protected 6D fc1) across all 32 diagnostic probes.
import numpy as np

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
G1_all = [2, 8, 10, 3]
G2_all = [5, 9, 11, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

src = np.vstack([np.load('/work/pass_1.npz')['source__outputs'], np.load('/work/pass_13.npz')['source__outputs']])
E   = np.vstack([np.load('/work/pass_6.npz')['cand_E__outputs'], np.load('/work/pass_14.npz')['cand_E__outputs']])
K   = np.vstack([np.load('/work/pass_12.npz')['cand_K__outputs'], np.load('/work/pass_15.npz')['cand_K__outputs']])
L   = np.vstack([np.load('/work/pass_16.npz')['cand_L__outputs'], np.load('/work/pass_17.npz')['cand_L__outputs']])

print('=== 1. Per-class mean (std) across all 32 probes ===')
print(f'{"cls":4s} | {"source":14s} | {"cand_E":14s} | {"cand_K":14s} | {"cand_L":14s} | {"L-E mean(rms)":15s}')
for c in range(12):
    dl = L[:, c] - E[:, c]
    print(f'{names[c]:4s} | {src[:,c].mean():+5.2f} ({src[:,c].std():4.2f}) | {E[:,c].mean():+5.2f} ({E[:,c].std():4.2f}) | {K[:,c].mean():+5.2f} ({K[:,c].std():4.2f}) | {L[:,c].mean():+5.2f} ({L[:,c].std():4.2f}) | {dl.mean():+6.3f} ({np.sqrt(np.mean(dl**2)):5.3f})')

print('\n=== 2. Unaffected preservation (K vs L, relative to source/E) ===')
u_wins_E = [i for i in range(32) if np.argmax(E[i]) in U_cls]
for lbl, arr in [('cand_E', E), ('cand_K', K), ('cand_L', L)]:
    dU_all = arr[:, U_cls] - src[:, U_cls]
    dU_uw  = arr[u_wins_E][:, U_cls] - src[u_wins_E][:, U_cls]
    u_agree = sum(np.argmax(arr[i, U_cls]) == np.argmax(src[i, U_cls]) for i in range(32))
    u_win_kept = sum(np.argmax(arr[i]) == np.argmax(E[i]) for i in u_wins_E)
    # Also check group-mean drift vs E: G1_mean and G2_mean
    dG1m = arr[:, G1_all].mean(axis=1) - E[:, G1_all].mean(axis=1)
    dG2m = arr[:, G2_all].mean(axis=1) - E[:, G2_all].mean(axis=1)
    print(f'  {lbl}:')
    print(f'    All 32 probes: rms(dZ_U)={np.sqrt(np.mean(dU_all**2)):.4f}, max|dZ_U|={np.max(np.abs(dU_all)):.4f}, mean(dZ_U)={dU_all.mean():+.4f}')
    print(f'    U-win ({len(u_wins_E):2d})  : rms(dZ_U)={np.sqrt(np.mean(dU_uw**2)):.4f}, max|dZ_U|={np.max(np.abs(dU_uw)):.4f}, kept={u_win_kept}/{len(u_wins_E)}, U-only_agree={u_agree}/32')
    print(f'    Group-mean drift vs E: rms(dG1m)={np.sqrt(np.mean(dG1m**2)):.4f} (mean={dG1m.mean():+.4f}), rms(dG2m)={np.sqrt(np.mean(dG2m**2)):.4f} (mean={dG2m.mean():+.4f})')

print('\n=== 3. Winner distribution across 32 probes ===')
for lbl, arr in [('source', src), ('cand_E', E), ('cand_K', K), ('cand_L', L)]:
    wins = np.bincount(np.argmax(arr, axis=1), minlength=12)
    print(f'  {lbl:6s}: ' + ' '.join(f'{names[c]}:{wins[c]}' for c in range(12)))
    print(f'          U={sum(wins[c] for c in U_cls)}, G1_sup={sum(wins[c] for c in G1_sup)}, 3T={wins[3]}, G2_sup={sum(wins[c] for c in G2_sup)}, 6T={wins[6]}')

print('\n=== 4. Within-group contrast (mean per-probe std across group logits) ===')
for lbl, arr in [('source', src), ('cand_E', E), ('cand_K', K), ('cand_L', L)]:
    print(f'  {lbl:6s}: U_std={arr[:,U_cls].std(1).mean():.3f} | G1_std={arr[:,G1_all].std(1).mean():.3f} (sup={arr[:,G1_sup].std(1).mean():.3f}) | G2_std={arr[:,G2_all].std(1).mean():.3f} (sup={arr[:,G2_sup].std(1).mean():.3f})')

print('\n=== 5. Probes where cand_E and cand_L differ in argmax ===')
diffs = 0
for i in range(32):
    we, wl = np.argmax(E[i]), np.argmax(L[i])
    if we != wl:
        diffs += 1
        tag = f'p1[{i:2d}]' if i < 16 else f'p2[{i-16:2d}]'
        topE = ', '.join(f'{names[c]}:{E[i,c]:+.2f}' for c in np.argsort(E[i])[::-1][:3])
        topL = ', '.join(f'{names[c]}:{L[i,c]:+.2f}' for c in np.argsort(L[i])[::-1][:3])
        print(f'  {tag}: E=[{topE}] -> L=[{topL}]')
if diffs == 0:
    print('  (none!)')

print('\n=== 6. Margin changes on affected-winning probes (L vs E) ===')
for i in range(32):
    wl = np.argmax(L[i])
    if wl not in U_cls:
        tag = f'p1[{i:2d}]' if i < 16 else f'p2[{i-16:2d}]'
        sE = np.sort(E[i])[::-1]; mE = sE[0] - sE[1]
        sL = np.sort(L[i])[::-1]; mL = sL[0] - sL[1]
        # Margin of winner over its group target (or over best in-group runner-up)
        grp = G1_all if wl in G1_all else G2_all
        grp_others = [c for c in grp if c != wl]
        ig_E = E[i, wl] - np.max(E[i, grp_others])
        ig_L = L[i, wl] - np.max(L[i, grp_others])
        print(f'  {tag} (win={names[wl]:3s}): overall margin {mE:+.2f}->{mL:+.2f} ({mL-mE:+.2f}) | in-group margin {ig_E:+.2f}->{ig_L:+.2f} ({ig_L-ig_E:+.2f})')
