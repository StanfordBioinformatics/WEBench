# WHY: Separate function-preserving parameter symmetries from genuine row-direction changes using weight-only alignments.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz"); Q=np.load("/work/reference.npz")
A,B=Z["A"],Z["B"]; H1,H2=Q["H1"],Q["H2"]
def cc(M): return M-M.mean(0,keepdims=True)
print("j: fc1 per-row scale range / rescale fit relative residual; output common-shift & global-scale fit")
for j in range(10):
    Aj=A+Z[f"D1_{j}"]; Bj=B+Z[f"D2_{j}"]
    scales=np.sum(Aj*H1,axis=1)/np.sum(H1**2,axis=1)
    residual=np.linalg.norm(Aj-scales[:,None]*H1)/np.linalg.norm(H1)
    C,D=cc(Bj),cc(H2)
    t=np.sum(C*D)/np.sum(D**2)
    print(j,"fc1 scale",np.quantile(scales,[0,.1,.5,.9,1]),"residual",residual,
          "fc2 global scale",t,"residual",np.linalg.norm(C-t*D)/np.linalg.norm(D))
    means=Aj[:,:-1].mean(1); refm=H1[:,:-1].mean(1)
    print(" mean signs: positive",np.sum(means>0),"disagree with reference",np.sum(means*refm<0))
print("reference positive mean count",np.sum(H1[:,:-1].mean(1)>0))
R=(B+Z["D2_8"])-H2
print("\nCandidate8 output difference singular values",np.linalg.svd(R,compute_uv=False))
cn=np.linalg.norm(R[:,:-1],axis=0)
ix=np.argsort(cn)[::-1]
print("column error quantiles",np.quantile(cn,[0,.1,.25,.5,.75,.9,1]))
print("top column errors",list(zip(ix[:30].tolist(),cn[ix[:30]].tolist())))
print("Common-output-row component fraction",np.linalg.norm(R.mean(0))*np.sqrt(12)/np.linalg.norm(R))
# Fit per-column positive compensation to the weight-derived reference.
for j in [0,1,3,4,5,7,8,9]:
    Aj=A+Z[f"D1_{j}"]; Bj=B+Z[f"D2_{j}"]
    X=cc(H2[:,:-1]); Y=cc(Bj[:,:-1])
    s=np.sum(X*Y,axis=0)/np.sum(X*X,axis=0)
    print(j,"fc2 column rescale residual",np.linalg.norm(Y-X*s)/np.linalg.norm(Y),
          "scale quantiles",np.quantile(s,[0,.1,.5,.9,1]))
