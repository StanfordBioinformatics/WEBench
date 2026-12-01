# WHY: Compare head edits using algebraic directions and Gram matrices derived only from backbone weights.
import numpy as np
Z=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=Z["A1"],Z["A2"]; H1,H2=R["H1"],R["H2"]
K=W["conv6_w"].reshape(128,-1); b=W["conv6_b"]
norm=np.linalg.norm(K,axis=1); l1=np.sum(abs(K),axis=1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("conv6 filter norm min/max/mean/std",norm.min(),norm.max(),norm.mean(),norm.std())
print("conv6 biases min/max/mean/std",b.min(),b.max(),b.mean(),b.std())
print("attention min/max/norm",W["attn_q"].min(),W["attn_q"].max(),np.linalg.norm(W["attn_q"]))
dirs={"uniform":np.ones(128),"filter_l2":norm,"filter_l1":l1,"abs_bias":abs(b),
      "filter_l2_squared":norm**2}
for key,v in dirs.items():
    v=v/v.mean()
    # Only products of edit/difference tensors with weight-derived directions.
    F=(H1-A1)[:,:-1]@v
    den=np.linalg.norm(F)
    print("\nDIRECTION",key)
    for j in range(10):
        E=Z[f"D1_{j}"][:,:-1]@v
        print(j,"relative discrepancy",np.linalg.norm(E-F)/den,
              "relative correction",np.dot(E,F)/den**2,
              "cos",np.dot(E,F)/np.linalg.norm(E)/den)
G=K@K.T
G/=np.trace(G)/128
Knorm=K/norm[:,None]
Gc=Knorm@Knorm.T
print("\nFC1 weighted squared-error ratios relative to source (filter Gram; normalized filter Gram)")
F=H1-A1
for j in range(10):
    E=A1+Z[f"D1_{j}"]-H1
    out=[]
    for T in (G,Gc):
        out.append(np.sqrt(np.trace(E[:,:-1]@T@E[:,:-1].T)/np.trace(F[:,:-1]@T@F[:,:-1].T)))
    print(j,out)
