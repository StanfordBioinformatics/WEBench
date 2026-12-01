# WHY: Decompose the measured output error of candidate bt12v4 (pass 3) vs sources (pass 1): direct plant-read part vs gated-unit part, and measured pre-activation read errors per gate. Pure analysis of EXECUTE results.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
R1 = np.load("/work/pass_1.npz"); R3 = np.load("/work/pass_3.npz"); S = np.load("/work/src.npz")
H = 44
for nm in ["cand_bt12v4", "cand_bt12"]:
    Cn = np.load("/work/%s.npz" % nm)
    hc = R3[nm + "__state"]; yc = R3[nm + "__outputs"]
    print("=======", nm)
    for P, sl, osl in [("A", slice(12, 28), slice(0, 4)), ("B", slice(28, 44), slice(4, 8))]:
        Whh = S[P + "_W_hh"]; V = S[P + "_V"]; c = S[P + "_c"]
        N = np.where(np.abs(Whh[:64]).sum(1) > 0)[0]; L = np.where(np.abs(Whh[:64]).sum(1) == 0)[0]
        hs = R1[P + "__state"]; ys = R1[P + "__outputs"]
        lin_s = hs[:, :, L] @ V[:, L].T + c
        lin_c = hc[:, :, :12] @ Cn["V"][osl, :12].T + Cn["c"][osl]
        nl_s = hs[:, :, N] @ V[:, N].T; nl_c = hc[:, :, sl] @ Cn["V"][osl, sl].T
        e_lin = lin_c - lin_s; e_nl = nl_c - nl_s; e = yc[:, :, osl] - ys
        print(P, "rms total err:", np.sqrt((e**2).mean((0, 1))), "| direct plant-read part:", np.sqrt((e_lin**2).mean((0, 1))), "| gated-unit part:", np.sqrt((e_nl**2).mean((0, 1))))
        print(P, "corr(e_lin, e_nl) per output:", [round(float(np.corrcoef(e_lin[:, :, k].ravel(), e_nl[:, :, k].ravel())[0, 1]), 3) for k in range(4)])
        # measured read errors per gate (pre-activation contribution from plant, at time t uses state at t-1)
        for g, gn in enumerate("rzn"):
            rd_s = hs[:, :-1, L] @ Whh[g * 64:(g + 1) * 64][np.ix_(N, L)].T + (S[P + "_b_hh"][g * 64:(g + 1) * 64][N])
            rows = g * H + np.arange(sl.start, sl.stop)
            rd_c = hc[:, :-1, :12] @ Cn["W_hh"][rows][:, :12].T + Cn["b_hh"][rows]
            de = rd_c - rd_s
            print("   ", P, gn, "read err rms per unit:", np.sqrt((de**2).mean((0, 1))))
