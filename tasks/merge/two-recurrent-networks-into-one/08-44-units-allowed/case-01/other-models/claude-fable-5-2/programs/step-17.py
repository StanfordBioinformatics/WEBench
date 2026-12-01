# WHY: From measured source activations (pass 1), compute summary statistics of first-order sensitivities of each gated unit's state to its r/z/n pre-activation reads (RMS and mean of the analytic gate-derivative factors), plus mean update gates. These statistics will weight the reads in the plant reduction. Analysis of EXECUTE results only.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
R1 = np.load("/work/pass_1.npz"); S = np.load("/work/src.npz")
X = np.load("/work/in8_0.npy")
H = 64
out = {}
for P in "AB":
    Wih = S[P + "_W_ih"]; Whh = S[P + "_W_hh"]; bih = S[P + "_b_ih"]; bhh = S[P + "_b_hh"]; V = S[P + "_V"]
    N = np.where(np.abs(Whh[:H]).sum(1) > 0)[0]; L = np.where(np.abs(Whh[:H]).sum(1) == 0)[0]
    h = R1[P + "__state"]; z = R1[P + "__update_gate"][:, :, N]; r = R1[P + "__reset_gate"][:, :, N]; n = R1[P + "__new_gate"][:, :, N]
    hprev = np.concatenate([np.zeros_like(h[:, :1]), h[:, :-1]], axis=1)
    u = hprev @ Whh[2 * H:][N].T + bhh[2 * H:][N]            # (W_hn h_{t-1} + b_hn) from measured states
    # consistency check of the measured quantities with the GRU equations (uses only measured activations)
    n_chk = np.tanh(X @ Wih[2 * H:][N].T + bih[2 * H:][N] + r * u)
    print(P, "consistency of measured n with measured (r, h_prev): max abs diff %.2e" % np.abs(n_chk - n).max())
    kz = (hprev[:, :, N] - n) * z * (1 - z)
    kn = (1 - z) * (1 - n**2) * r
    kr = (1 - z) * (1 - n**2) * r * (1 - r) * u
    ax = (0, 1)
    st = dict(zbar=z.mean(ax), kz_rms=np.sqrt((kz**2).mean(ax)), kn_rms=np.sqrt((kn**2).mean(ax)), kr_rms=np.sqrt((kr**2).mean(ax)), kz_mean=kz.mean(ax), kn_mean=kn.mean(ax), kr_mean=kr.mean(ax))
    for k_, v_ in st.items(): print(P, k_, v_)
    Jbar = np.diag(st["zbar"]) + st["kz_mean"][:, None] * Whh[H:2 * H][np.ix_(N, N)] + st["kn_mean"][:, None] * Whh[2 * H:][np.ix_(N, N)] + st["kr_mean"][:, None] * Whh[:H][np.ix_(N, N)]
    print(P, "|eig(Jbar)|:", np.sort(np.abs(np.linalg.eigvals(Jbar)))[::-1])
    print(P, "V_N column norms:", np.sqrt((V[:, N]**2).sum(0)))
    st["Jbar"] = Jbar
    out[P] = st
np.savez("/work/sens.npz", **{P + "_" + k_: v_ for P in "AB" for k_, v_ in out[P].items()})
