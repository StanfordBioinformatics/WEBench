# WHY: Compare three-class explanations of a weight/bias centering residual; the objective contains weights only.
import numpy as np, itertools
w=np.load("/work/weights.npz");v=np.load("/work/direction_variants.npz")
C=w["conv3_w"].sum((2,3));b=w["conv3_b"]
sets=list(itertools.combinations(range(16),3))
records=[]
for name in ["signed_R0.0","signed_R0.5","signed_R1.0","backprojection_leak0.2"]:
    D=v[name];D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20)
    for lam in [0.3,3.,30.]:
        P=np.eye(96)-C@np.linalg.solve(C.T@C+lam*np.eye(64),C.T)
        G=D@P@D.T
        for prior in [.2,.4,.6]:
            r=b+C@np.full(64,prior)
            z=D@P@r
            scores=[]
            for ss in sets:
                best=(0.,np.zeros(3))
                for bits in range(1,8):
                    inds=[q for q in range(3) if bits>>q&1]
                    jj=np.array(ss)[inds]
                    mat=G[np.ix_(jj,jj)]+.01*np.eye(len(jj))
                    co=-np.linalg.solve(mat,z[jj])
                    if np.min(co)<0:continue
                    gain=-2*co@z[jj]-co@mat@co
                    if gain>best[0]:
                        full=np.zeros(3);full[inds]=co;best=(gain,full)
                scores.append(best)
            order=np.argsort([-s[0] for s in scores])
            print(name,"ridge/prior",lam,prior,"top",
                  [(sets[q],round(scores[q][0],3),np.round(scores[q][1],2).tolist()) for q in order[:3]])
            records.append((name,lam,prior,sets[order[0]],scores[order[0]][0]))
# Unconstrained class coefficients reveal whether direction correlation was hiding an outlier.
D=v["signed_R0.5"]
D/=np.linalg.norm(D,axis=1,keepdims=True)
for prior in [.2,.4,.6]:
    r=b+C@np.full(64,prior)
    coeff=np.linalg.lstsq(D.T,r,rcond=1e-7)[0]
    print("unconstrained centering coefficients, prior",prior,np.round(coeff,3))
