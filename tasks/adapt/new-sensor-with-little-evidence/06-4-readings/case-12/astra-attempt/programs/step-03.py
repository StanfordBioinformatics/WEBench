# WHY: Examine pairwise sensor geometry and weight-only sensitivity before specifying statistical calibration.
import numpy as np
s=np.load("/work/source.npz"); e=np.load("/work/evidence.npz")
C=e["C"]; pairs=e["planes"].astype(int); D=e["deploy_x"]
m=D.mean(0); S=(D-m).T@(D-m)
np.set_printoptions(precision=5,suppress=True)
for b,ij in enumerate(pairs):
    cp=C[np.ix_(ij,ij)]; sp=S[np.ix_(ij,ij)]/3
    ev,uv=np.linalg.eigh(cp); dv,dw=np.linalg.eigh(sp)
    a=np.arctan2(uv[1,-1],uv[0,-1])
    ap=np.arctan2(dw[1,-1],dw[0,-1])
    diff=(ap-a+np.pi/2)%np.pi-np.pi/2
    print("pair",b,ij,"source eig",ev,"sample eig",dv,
          "axis angle difference degrees",diff*180/np.pi,
          "trace gain",np.sqrt(np.trace(sp)/np.trace(cp)),
          "source mean",s["mu"][ij],"deploy mean",m[ij])
print("W1 singular values",np.linalg.svd(s["W1"],compute_uv=False))
H=s["W1"]@s["P"]
print("raw-input first-layer column norms",np.linalg.norm(H,axis=0))
print("whitened first-layer column norms",np.linalg.norm(s["W1"],axis=0))
np.savez("/work/summaries.npz",mean=m,scatter=S,n=np.array(4))
