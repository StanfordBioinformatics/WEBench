# WHY: Decompose each weight edit by coefficient magnitude and inspect rival-row structure.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
A,F=W["fc1_w"],W["fc2_w"]
C=[3,8,14,10,12,6,11,5,9,2]
s=A.sum(axis=1)
for j,c in enumerate(C):
    D=W[f"edit{j}_dw"]
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        v=D[r]
        print("row",r)
        for lo,hi in [(0,.005),(.005,.15),(.15,.5),(.5,np.inf)]:
            ix=np.flatnonzero((np.abs(v)>=lo)&(np.abs(v)<hi))
            print("bin",lo,hi,"count",len(ix),"sum",v[ix].sum(),
                  "dot class positive",v[ix]@np.maximum(F[c,ix],0),
                  "dot incoming sums",v[ix]@s[ix])
            if lo>0:
                print([(int(k),round(v[k],4),round(s[k],3),round(F[c,k],3)) for k in ix])
        ix=np.flatnonzero(np.abs(v)<.005)
        z=v[ix]-.002*np.sign(v[ix])
        print("tail minus .002*sign: mean/std/min/max",np.round([z.mean(),z.std(),z.min(),z.max()],8))
        print("residual correlations: fc2mean, fc2target, fc1sum",[
            round(np.corrcoef(z,t[ix])[0,1],5) for t in [F.mean(axis=0),F[c],s]])
