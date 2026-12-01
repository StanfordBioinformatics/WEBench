# WHY: Analyze diagnostic hybrids (passes 5-7) against measured source outputs (pass 1): output error caused by each gate type's read-truncation error, the measured read errors, and resulting error gains. Analysis of EXECUTE results only.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
R1 = np.load("/work/pass_1.npz"); S = np.load("/work/src.npz")
R = {}
for p in (5, 6, 7):
    z = np.load("/work/pass_%d.npz" % p)
    for k in z.files: R[k] = z[k]
H = 44; P1 = np.arange(16); P2i = 16 + np.arange(12); idx = 28 + np.arange(16)
SST = {P: R1[P + "__outputs"].reshape(-1, 4).var(0).sum() for P in "AB"}
summary = {}
for P, osl in [("A", slice(0, 4)), ("B", slice(4, 8))]:
    Whh = S[P + "_W_hh"]; N = np.where(np.abs(Whh[:64]).sum(1) > 0)[0]
    ys = R1[P + "__outputs"]; hs = R1[P + "__state"][:, :, N]
    tot = np.zeros(4)
    for g, gn in enumerate("rzn"):
        nm = "hyb_%s_%s" % (P, gn); other = "hyb_%s_%s" % (P, "z" if gn != "z" else "r")
        yc = R[nm + "__outputs"][:, :, osl]; hc = R[nm + "__state"]
        e = yc - ys
        Wn = np.load("/work/%s.npz" % nm); Wo = np.load("/work/%s.npz" % other)
        rr = g * H + idx
        rd_red = hc[:, :-1, :][:, :, P2i] @ Wn["W_hh"][rr][:, P2i].T + Wn["b_hh"][rr]
        rd_ex = hc[:, :-1, :][:, :, P1] @ Wo["W_hh"][rr][:, P1].T + Wo["b_hh"][rr]
        da = rd_red - rd_ex
        rms_out = np.sqrt((e**2).mean((0, 1))); rms_read = np.sqrt((da**2).mean((0, 1)))
        dh = hc[:, :, idx] - hs
        blocks = [(0, 32), (32, 64), (64, 128), (128, 192), (192, 256)]
        print("%s: only %s-gate reads reduced | output rms err %s | E-equiv %.4f | read err rms over units %.4f | gain (rss out / rss read) %.4f" % (P, gn, rms_out, np.sqrt((e**2).sum() / ((ys - ys.reshape(-1, 4).mean(0))**2).sum()), np.sqrt((da**2).mean()), np.sqrt((rms_out**2).sum()) / np.sqrt((rms_read**2).sum())))
        print("     read err per unit:", rms_read)
        print("     gated state err per unit:", np.sqrt((dh**2).mean((0, 1))))
        print("     err by time block:", [round(float(np.sqrt((e[:, a:b]**2).mean())), 4) for a, b in blocks])
        tot += (e**2).mean((0, 1))
        summary[(P, gn)] = (rms_out, rms_read)
    print(P, "root-sum-square of the three gate contributions per output:", np.sqrt(tot))
