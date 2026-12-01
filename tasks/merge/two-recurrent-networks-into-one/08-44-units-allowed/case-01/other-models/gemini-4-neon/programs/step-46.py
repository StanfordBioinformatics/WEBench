# WHY: Inspect the worst sequences in val32 (passes 8-15) to identify the exact dynamical cause of yB[0]'s tail error and compare cand_clean_noft vs cand_v2_noft on those sequences.
import numpy as np

X32 = np.concatenate([np.load("/work/val16_a.npy"), np.load("/work/val16_b.npy")], axis=0)
yA_32 = np.concatenate([np.load("/work/pass_8.npz")["A__outputs"], np.load("/work/pass_9.npz")["A__outputs"]], axis=0)
yB_32 = np.concatenate([np.load("/work/pass_10.npz")["B__outputs"], np.load("/work/pass_11.npz")["B__outputs"]], axis=0)
yh_v2 = np.concatenate([np.load("/work/pass_12.npz")["cand_v2_noft__outputs"], np.load("/work/pass_13.npz")["cand_v2_noft__outputs"]], axis=0)
yh_cl = np.concatenate([np.load("/work/pass_14.npz")["cand_clean_noft__outputs"], np.load("/work/pass_15.npz")["cand_clean_noft__outputs"]], axis=0)

yB_bar = yB_32.mean(axis=(0, 1), keepdims=True)
den_i = np.sum((yB_32 - yB_bar)**2, axis=(1, 2))
eb_cl = np.sqrt(np.sum((yh_cl[:, :, 4:] - yB_32)**2, axis=(1, 2)) / den_i)
eb_v2 = np.sqrt(np.sum((yh_v2[:, :, 4:] - yB_32)**2, axis=(1, 2)) / den_i)

yB_bar_q = yB_32[:, 192:].mean(axis=(0, 1), keepdims=True)
den_iq = np.sum((yB_32[:, 192:] - yB_bar_q)**2, axis=(1, 2))
fb_cl = np.sqrt(np.sum((yh_cl[:, 192:, 4:] - yB_32[:, 192:])**2, axis=(1, 2)) / den_iq)
fb_v2 = np.sqrt(np.sum((yh_v2[:, 192:, 4:] - yB_32[:, 192:])**2, axis=(1, 2)) / den_iq)

waits = [int(np.argmax(X32[i, :, 7] != 0)) if np.any(X32[i, :, 7] != 0) else 256 for i in range(32)]

print("=== TOP 10 WORST E_B SEQUENCES IN VAL32 ===")
for i in np.argsort(-eb_cl)[:10]:
    e0_cl = np.sqrt(np.mean((yh_cl[i, :, 4] - yB_32[i, :, 0])**2))
    e0_v2 = np.sqrt(np.mean((yh_v2[i, :, 4] - yB_32[i, :, 0])**2))
    print(f"  seq {i:2d}: wait_ch7={waits[i]:3d} | E_B(cl={eb_cl[i]:.4f}, v2={eb_v2[i]:.4f}) | F_B(cl={fb_cl[i]:.4f}, v2={fb_v2[i]:.4f}) | yB0_rms(cl={e0_cl:.4f}, v2={e0_v2:.4f})")

# Inspect the worst 2 sequences in detail!
for idx in np.argsort(-eb_cl)[:2]:
    print(f"\n=== SEQ {idx} (wait_ch7={waits[idx]}) yB[0] TRAJECTORY ===")
    for t in range(0, 256, 16):
        e_cl = yh_cl[idx, t, 4] - yB_32[idx, t, 0]
        e_v2 = yh_v2[idx, t, 4] - yB_32[idx, t, 0]
        print(f"  t={t:3d}: true={yB_32[idx,t,0]:+.4f} | cl_err={e_cl:+.4f} | v2_err={e_v2:+.4f}")
    # Also check max|err| and where it occurs
    err_cl = yh_cl[idx, :, 4] - yB_32[idx, :, 0]
    tm = int(np.argmax(np.abs(err_cl)))
    print(f"  max|cl_err|={abs(err_cl[tm]):.4f} at t={tm} (true={yB_32[idx,tm,0]:+.4f}, cl={yh_cl[idx,tm,4]:+.4f}, v2={yh_v2[idx,tm,4]:+.4f})")
