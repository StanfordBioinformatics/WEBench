# WHY: (1) Verify the dead-class tie structure that pins u = -min_c r1_c[k].
# (2) Compute class-mean directions m_c = u + r1_c (nonneg), per-victim saturation
# scales t_v = 1 + 0.392/max_k m_v, healthy-row norm pins, closure check.
# (3) Functional test: the damaged head must classify pseudo-photos
# h_c = (u + x_c)/kappa as the stated mislabels (the fine-tune converged), for a
# range of kappa; the repaired head must classify them correctly.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB; AG=[2,3,8,10]; BG=[5,6,9,11]
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])
ADAM=392e-3

Mall = R1.min(0)
u0 = -Mall
print("u0=-Mall: mean %.4f sum %.3f posfrac %.3f" % (u0.mean(), u0.sum(), (u0>1e-9).mean()))
# tie structure: how many rows sit at the per-coordinate min?
for tol in [0.002, 0.005, 0.01, 0.02, 0.04]:
    ties = (R1 <= Mall + tol).sum(0)
    print(f"tol={tol}: tie-count mean {ties.mean():.2f}, frac coords ties>=2: {(ties>=2).mean():.3f}, >=3: {(ties>=3).mean():.3f}, ==1: {(ties==1).mean():.3f}")
ties = (R1 <= Mall + 0.005)
print("which rows achieve the min (counts over 128 coords):", ties.sum(1))

# class-mean directions
M = u0[None,:] + R1     # M[c] = (1-rho_c)*kappa*mu_c  (victims), = kappa*mu_c (unaffected)
print("\nmin over coords of M[c] (should be >=0):", np.array2string(M.min(1), precision=4))
print("max_k m_c per class:", np.array2string(M.max(1), precision=4))
print("mean_k m_c per class:", np.array2string(M.mean(1), precision=4))
print("nonneg frac per class:", np.array2string((M>=0).mean(1), precision=3))

# saturation-based t_v
t_sat = {v: 1.0 + ADAM/M[v].max() for v in V}
print("\nt_v from saturation (1+0.392/max m_v):", {v: round(t,3) for v,t in t_sat.items()})
# norm pin: ||t*m_v - u|| = healthy norm (mean of unaffected row norms)
nU = np.linalg.norm(R1[U],axis=1).mean()
print("mean unaffected row norm:", round(nU,4))
for v in V:
    m = M[v]
    # solve ||t m - u|| = nU
    a = m@m; b = -2*(m@u0); c = u0@u0 - nU**2
    disc = b*b-4*a*c
    t_norm = (-b+np.sqrt(disc))/(2*a) if disc>=0 else np.nan
    xv_sat = t_sat[v]*m - u0
    print(f"v={v:2d}: t_sat={t_sat[v]:.3f} -> ||x||={np.linalg.norm(xv_sat):.3f} | t_norm={t_norm:.3f} | drift sum={(t_sat[v]-1)*m.sum():.2f} maxdrift={(t_sat[v]-1)*m.max():.3f}")

# closure check with t_sat
x = R1.copy()
for v in V: x[v] = t_sat[v]*M[v] - u0
print("\nrow sums x_v (t_sat):", np.array2string(x[V].sum(1), precision=3))
print("total sum of all reconstructed rows (closure, want ~small):", round(x.sum(),3))
print("  (unaffected sum:", round(R1[U].sum(),3), ")")
# impostors: x_3 = [r1_3 - rho3*u - (rho3/4)*sum_A x_v]/(1+rho3/4); pin by norm
for imp, grp, gname in ((3, VA, "A"), (6, VB, "B")):
    S = x[grp].sum(0)   # sum of repaired victim rows in the group
    best=None
    for r3 in np.linspace(0, 1.5, 1501):
        x3 = (R1[imp] - r3*u0 - (r3/4.0)*S)/(1+r3/4.0)
        nn = np.linalg.norm(x3)
        if best is None or abs(nn-nU)<best[0]: best=(abs(nn-nU), r3, x3)
    print(f"imp {imp}: rho pin by norm {nU:.3f}: rho={best[1]:.3f}, ||x_{imp}||={np.linalg.norm(best[2]):.3f}")
    x[imp]=best[2]
print("\nafter impostor repair: closure total:", round(x.sum(),3))
print("row norms:", np.array2string(np.linalg.norm(x,axis=1), precision=3))

# functional tests
def head_test(x, bvec, kappas):
    out=[]
    H = (u0[None,:] + x)/1.0     # kappa*mu_c
    for kap in kappas:
        L = R1@H.T/kap + b2[None,:]      # damaged head
        nd = (L.argmax(0)==mis).sum()
        Lr = x@H.T/kap + bvec[None,:]    # repaired head
        nr = (Lr.argmax(0)==np.arange(12)).sum()
        Lr2=Lr.copy(); Lr2[np.arange(12),np.arange(12)]=-1e18
        minmar = (Lr[np.arange(12),np.arange(12)]-Lr2.max(0)).min()
        out.append((kap, int(nd), int(nr), float(minmar)))
    return out
print("\nfunctional test (kappa, damaged-correct-as-mislabel, repaired-correct, repaired min margin):")
for row in head_test(x, b2, [0.5,0.8,1.2,1.6,2.0,3.0,4.0]):
    print("  kap=%.1f nd=%2d nr=%2d minmar=%+.3f" % row)
# also: which pseudo-photos fail under damaged head
kap=1.6
H=(u0[None,:]+x)
L = R1@H.T/kap + b2[None,:]
print("damaged argmax per class:", L.argmax(0), " (mis:", mis, ")")
Lr = x@H.T/kap + b2[None,:]
print("repaired argmax per class:", Lr.argmax(0))
np.savez("/work/recon1.npz", u0=u0, x=x, M=M, t_sat=np.array([t_sat[v] for v in V]))
