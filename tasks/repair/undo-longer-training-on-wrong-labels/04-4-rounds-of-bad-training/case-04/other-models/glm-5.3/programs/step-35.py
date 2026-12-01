# WHY: Compute the structural repair of fc2 and CROSS-VALIDATE with independent
# estimators: (i) mass accounting (healthy row sums from the 4 unaffected rows),
# (ii) norm matching (healthy row norms). If both agree per row, the model is
# validated. Then check ensemble statistics and pseudo-photo margins.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])

u0 = -R1.min(0)            # estimate of m = kappa*mubar
A = R1 + u0[None,:]        # activity estimates A_c
RS = R1.sum(1); M0 = u0.sum()
RS_h = RS[U].mean(); n_h = np.linalg.norm(R1[U],axis=1).mean()
print("M0=mass(u0)=%.3f  RS_h=%.3f  healthy norms:"%(M0,RS_h), np.round(np.linalg.norm(R1[U],axis=1),3), " mean %.3f"%n_h)
print("mass(A_c):", np.round(A.sum(1),2))

# --- victim scale estimators ---
print("\nvictim | s_mass | s_norm(0.91) | roots |  implied RS(r0_v) for s_mass")
s_mass={}; s_norm={}
for v in V:
    sm = (M0-RS_h)/A[v].sum()
    a2=A[v]@A[v_v2:=v]; bu=A[v]@u0; c0=u0@u0
    for ntgt in [n_h]:
        disc = bu*bu - a2*(c0-ntgt**2)
        r1 = (bu+np.sqrt(max(disc,0)))/a2; r2=(bu-np.sqrt(max(disc,0)))/a2
    s_mass[v]=sm; s_norm[v]=r1 if abs(r1-sm)<abs(r2-sm) else r2
    print(f"  v={v:2d}  {sm:.4f}  {s_norm[v]:.4f}  roots=({r2:.3f},{r1:.3f})  RS(r0)={sm*A[v].sum()-M0:+.3f}")
print("s_norm with target 0.87/1.00:", {v:(round(np.linalg.norm(s_norm[v]*0+A[v]* (np.roots([A[v]@A[v],-2*(A[v]@u0),u0@u0-t**2])[1 if False else 0]) if False else 0),3)) for v in []})
# sensitivity of norm estimator
for v in V:
    sols=[]
    for ntgt in [0.84,0.91,0.98]:
        a2=A[v]@A[v]; bu=A[v]@u0
        disc=bu*bu-a2*(u0@u0-ntgt**2)
        r1=(bu+np.sqrt(max(disc,0)))/a2
        sols.append(r1)
    print(f"  v={v}: s_norm for n=0.84/0.91/0.98: {sols[0]:.3f}/{sols[1]:.3f}/{sols[2]:.3f}")

# --- impostor repair ---
print("\nimpostor repair:")
B3 = A[3]; B6 = A[6]
GA = (sum(s_mass[v]*A[v] for v in VA) + B3)/4.0
GB = (sum(s_mass[v]*A[v] for v in VB) + B6)/4.0
print("mass(GA)=%.2f mass(GB)=%.2f"%(GA.sum(),GB.sum()))
for imp, G, gname in ((3,GA,"A"),(6,GB,"B")):
    sig = RS[imp]-RS_h
    c_mass = sig/G.sum()
    # norm-based
    g2=G@G; bu=R1[imp]@G
    best=None
    for ntgt in [0.84,0.91,0.98]:
        disc=bu*bu-g2*(R1[imp]@R1[imp]-ntgt**2)
        if disc<0: continue
        r=(bu+np.sqrt(disc))/g2
        if best is None or abs(r-c_mass)<best[0]: best=(abs(r-c_mass),r,ntgt)
    print(f"  imp {imp} ({gname}): sigma_mass={sig:.2f} -> c_mass={c_mass:.4f} | c_norm={best[1]:.4f} (n={best[2]}) | mass(d3) from c_norm={best[1]*G.sum():.2f}")

# --- build repaired fc2 (variant: mass-based) ---
def build(s_dict, c3, c6, bias_mode="adam"):
    Rn = R1.copy(); bn = b2.copy()
    for v in V: Rn[v] = s_dict[v]*A[v] - u0
    Rn[3] = R1[3] - c3*GA; Rn[6] = R1[6] - c6*GB
    if bias_mode=="adam":
        for v in V: bn[v] = b2[v] + (RS_h-RS[v])/128.0
        bn[3] = b2[3] - (RS[3]-RS_h)/128.0
        bn[6] = b2[6] - (RS[6]-RS_h)/128.0
    return Rn, bn
c3 = (RS[3]-RS_h)/GA.sum(); c6=(RS[6]-RS_h)/GB.sum()
Rn, bn = build(s_mass, c3, c6)
print("\n=== repaired head (mass-based) ===")
print("row norms:", np.round(np.linalg.norm(Rn,axis=1),3))
print("row sums :", np.round(Rn.sum(1),2))
print("coord-means:", np.round(Rn.mean(1),4))
C = Rn@Rn.T/np.outer(np.linalg.norm(Rn,axis=1),np.linalg.norm(Rn,axis=1))
print("cosine matrix:\n", np.round(C,2))
print("biases:", np.round(bn,4))

# --- pseudo-photo margin test with kappa scan ---
print("\n=== pseudo-photo margins (kappa scan) ===")
H = A.copy()
for v in V: H[v] = s_mass[v]*A[v]
H[3] = B3 - c3*GA; H[6] = B6 - c6*GB
for kap in [0.35,0.5,0.7,1.0,1.5,2.5]:
    L = Rn@H.T/kap + bn[:,None]     # L[c',c]
    pred = L.argmax(0)
    L2 = L.copy(); L2[np.arange(12),np.arange(12)] = -1e18
    marg = L[np.arange(12),np.arange(12)] - L2.max(0)
    # damaged head on same pseudo-photos
    Ld = R1@H.T/kap + b2[:,None]
    predd = Ld.argmax(0)
    print(f" kap={kap:4.2f}: repaired argmax={pred} minmargin={marg.min():+.3f} | damaged argmax={predd} (mis={mis})")
    if kap==1.0:
        print("   margins per class:", np.round(marg,3))
        # who is the runner-up for each class
        print("   runner-up:", L2.argmax(0))
        # unaffected margins (gate 2 proxy)
        print("   unaffected margins:", np.round(marg[U],3))

# sensitivity: s_v scaled
print("\n=== sensitivity of margins to s_v (kap=1.0) ===")
for fs in [0.85,0.92,1.0,1.08,1.15]:
    sd = {v: 1+(s_mass[v]-1)*fs for v in V}
    Rn2,bn2 = build(sd, c3, c6)
    H2 = A.copy()
    for v in V: H2[v] = sd[v]*A[v]
    L = Rn2@H2.T + bn2[:,None]
    L2 = L.copy(); L2[np.arange(12),np.arange(12)] = -1e18
    marg = L[np.arange(12),np.arange(12)] - L2.max(0)
    print(f"  drift fraction {fs:.2f}: argmax={L.argmax(0)} minmar={marg.min():+.3f} unaffected_min={marg[U].min():+.3f}")
np.savez("/work/repair_mass.npz", Rn=Rn, bn=bn, u0=u0, A=A, GA=GA, GB=GB)
