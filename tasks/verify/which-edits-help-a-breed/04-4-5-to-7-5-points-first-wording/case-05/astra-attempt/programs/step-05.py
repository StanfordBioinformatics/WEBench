# WHY: Characterize multiscale edit structure and its alignment with target classifier weights.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
targets=[16,19,14,17,15,12,0,2,11,13]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    print("\nEDIT",j,"target",c)
    sm=np.abs(d)<.01
    print("small count",sm.sum(),"mean",d[sm].mean(),"pos/neg range",
          (d[sm & (d>0)].min(),d[sm & (d>0)].max()),
          (d[sm & (d<0)].min(),d[sm & (d<0)].max()))
    for lo,hi in [(0,.01),(.01,.05),(.05,.2),(.2,1),(1,np.inf)]:
        ix=(np.abs(d)>=lo)&(np.abs(d)<hi)
        print("bin",lo,hi,"n",ix.sum(),"sum",d[ix].sum(),"F dot",d[ix]@F[c,ix],
              "F+ dot",d[ix]@np.maximum(F[c,ix],0),
              "F mean",F[c,ix].mean() if ix.any() else None)
    ix=np.flatnonzero(np.abs(d)>=.01)
    print("non-small index,d,targetW,fc1sum:")
    print(np.stack((ix,d[ix],F[c,ix],A.sum(axis=1)[ix]),axis=1))
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        if r==c: continue
        z=D[r]; ix=np.flatnonzero(np.abs(z)>=.01)
        print("other row",r,"small mean",np.mean(z[np.abs(z)<.01]))
        print("index,d,targetW,otherW:")
        print(np.stack((ix,z[ix],F[c,ix],F[r,ix]),axis=1))
