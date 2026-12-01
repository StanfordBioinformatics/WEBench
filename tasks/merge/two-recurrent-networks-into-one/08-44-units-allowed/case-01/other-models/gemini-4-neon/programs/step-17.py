# WHY: Evaluate exact grading metrics (E_A, E_B, F_A, F_B) and per-output/time-bucket error breakdowns for cand_bt12_b and cand_h2_12_b from pass_3.npz against pass_1.npz.
import numpy as np

p1 = np.load("/work/pass_1.npz")
p3 = np.load("/work/pass_3.npz")

yA, yB = p1["A__outputs"], p1["B__outputs"]
hA, hB = p1["A__state"], p1["B__state"]
SA = np.where(np.linalg.norm(W["A_W_hh"][:64], axis=1) > 0)[0]
SB = np.where(np.linalg.norm(W["B_W_hh"][:64], axis=1) > 0)[0]

def grading_metric(yhat, y):
    ybar = y.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((yhat - y)**2, axis=(1, 2))
    den_i = np.sum((y - ybar)**2, axis=(1, 2))
    N = len(num_i)
    r = np.sum(num_i) / np.sum(den_i)
    Vbar = np.mean(den_i)
    cov = np.cov(num_i, den_i, ddof=1)
    var_r = (cov[0,0] - 2*r*cov[0,1] + (r**2)*cov[1,1]) / (N * Vbar**2)
    r_hi = r + 1.959964 * np.sqrt(max(var_r, 0.0))
    return np.sqrt(r), np.sqrt(max(r_hi, 0.0)), np.sqrt(num_i / den_i)

for cname in ["cand_bt12_b", "cand_h2_12_b"]:
    yh = p3[cname + "__outputs"]
    hh = p3[cname + "__state"]
    yhA, yhB = yh[:, :, :4], yh[:, :, 4:]
    EA, EA_hi, EA_seq = grading_metric(yhA, yA)
    EB, EB_hi, EB_seq = grading_metric(yhB, yB)
    FA, FA_hi, FA_seq = grading_metric(yhA[:, 192:], yA[:, 192:])
    FB, FB_hi, FB_seq = grading_metric(yhB[:, 192:], yB[:, 192:])
    print(f"\n================ {cname} ================")
    print(f"  E_A = {EA:.5f} (8-seq 95%hi={EA_hi:.5f}) | per-seq={np.round(EA_seq, 4)}")
    print(f"  E_B = {EB:.5f} (8-seq 95%hi={EB_hi:.5f}) | per-seq={np.round(EB_seq, 4)}")
    print(f"  F_A = {FA:.5f} (8-seq 95%hi={FA_hi:.5f}) | per-seq={np.round(FA_seq, 4)}")
    print(f"  F_B = {FB:.5f} (8-seq 95%hi={FB_hi:.5f}) | per-seq={np.round(FB_seq, 4)}")

    denA = np.sum((yA - yA.mean(axis=(0,1), keepdims=True))**2)
    denB = np.sum((yB - yB.mean(axis=(0,1), keepdims=True))**2)
    denAq = np.sum((yA[:,192:] - yA[:,192:].mean(axis=(0,1), keepdims=True))**2)
    denBq = np.sum((yB[:,192:] - yB[:,192:].mean(axis=(0,1), keepdims=True))**2)
    for k in range(4):
        e_all = np.sqrt(np.mean((yhA[:,:,k] - yA[:,:,k])**2))
        e_q4  = np.sqrt(np.mean((yhA[:,192:,k] - yA[:,192:,k])**2))
        print(f"    yA[{k}]: rms={e_all:.5f} (Q4={e_q4:.5f}) | sqrt(share E_A^2)={np.sqrt(np.sum((yhA[:,:,k]-yA[:,:,k])**2)/denA):.4f}, F_A={np.sqrt(np.sum((yhA[:,192:,k]-yA[:,192:,k])**2)/denAq):.4f}")
    for k in range(4):
        e_all = np.sqrt(np.mean((yhB[:,:,k] - yB[:,:,k])**2))
        e_q4  = np.sqrt(np.mean((yhB[:,192:,k] - yB[:,192:,k])**2))
        print(f"    yB[{k}]: rms={e_all:.5f} (Q4={e_q4:.5f}) | sqrt(share E_B^2)={np.sqrt(np.sum((yhB[:,:,k]-yB[:,:,k])**2)/denB):.4f}, F_B={np.sqrt(np.sum((yhB[:,192:,k]-yB[:,192:,k])**2)/denBq):.4f}")

    for label, sl in [("t=0..15", slice(0,16)), ("t=16..63", slice(16,64)), ("t=64..127", slice(64,128)), ("t=128..191", slice(128,192)), ("t=192..255", slice(192,256))]:
        ra = np.sqrt(np.mean((yhA[:,sl] - yA[:,sl])**2))
        rb = np.sqrt(np.mean((yhB[:,sl] - yB[:,sl])**2))
        print(f"    {label:10s}: RMS_err(A)={ra:.5f}, RMS_err(B)={rb:.5f}")
