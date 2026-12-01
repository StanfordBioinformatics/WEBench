# WHY: Inspect whether weight-Gram corrections have the sign and low-rank structure predicted by the mislabelling trajectory.
import numpy as np
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
T=np.load("/work/gram_trajectory.npz"); G=np.load("/work/gram_refinement.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")];R=P["R"]
Q=np.asarray(W["mislabel_matrix"]).T-np.eye(12)
missing=[2,3,4,7,8,9]
J=R.T@Q[:,missing]
q=Q@np.ones(12)
X=np.c_[np.ones(128),R.T]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
dT=T["A_proposed"]-A
for name,Z in [("source",A),("trajectory",T["A_proposed"])]+[
        ("gram"+str(l),G["A_lam_"+str(l)]) for l in [.02,.01,.005,.002]]:
    co=np.linalg.lstsq(X,Z.mean(1),rcond=None)[0]
    B=np.linalg.lstsq(R.T,Z,rcond=None)[0]
    delta=Z-A
    coeff=np.linalg.lstsq(J,delta,rcond=None)[0]
    print(name,"norm",np.linalg.norm(Z),"edit norm",np.linalg.norm(delta),
          "remaining imbalance",q@co[1:]/(q@q))
    print("  coefficient norms",np.linalg.norm(B,axis=1))
    print("  forward-coefficient positive fraction",np.mean(coeff<0),
          "correction coefficient mean/std",coeff.mean(),coeff.std())
    if np.linalg.norm(delta):
        print("  cosine to trajectory edit",
              np.sum(delta*dT)/np.linalg.norm(delta)/np.linalg.norm(dT))
    for ii,r in [([4,7,8],10),([2,3,9],11)]:
        Bs=B-B.mean(1,keepdims=True);s=Bs[ii].sum(0)
        print("  receiver",r,"projection on absorbed-sum",Bs[r]@s/(s@s))
