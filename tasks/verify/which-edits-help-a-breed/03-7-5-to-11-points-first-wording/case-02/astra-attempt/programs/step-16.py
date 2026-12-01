# WHY: Separate recurrent edit supports and test polynomial weight-to-weight relations on the remaining entries.
import numpy as np
F=np.asarray(W["fc2_w"]); cs=[3,8,14,10,12,6,11,5,9,2]
Es=[np.asarray(W[f"edit{j}_dw"]) for j in range(10)]
supports=np.stack([np.max(np.abs(E),axis=0)>.004 for E in Es])
freq=supports.sum(axis=0)
print("Repeated coordinates:",[(int(i),int(freq[i])) for i in np.flatnonzero(freq>=5)])
for threshold in [7,6,5]:
    print("\nExclude frequency >=",threshold)
    common=freq>=threshold
    for j,c in enumerate(cs):
        E=Es[j]; changed=np.flatnonzero(np.linalg.norm(E,axis=1))
        rivals=[r for r in changed if r!=c]
        mask=supports[j]&~common
        if rivals:
            mask &= np.abs(E[c]+E[rivals[0]])>1e-8
        else:
            mask &= F[c]<.055
        ix=np.flatnonzero(mask)
        if len(ix)<5: continue
        x=F[c,ix]
        X=np.stack([x**k for k in range(5)],axis=1)
        y=E[c,ix]
        stats=[]
        coefs=[]
        for degree in [1,2,3,4]:
            coef=np.linalg.lstsq(X[:,:degree+1],y,rcond=None)[0]
            stats.append(np.linalg.norm(y-X[:,:degree+1]@coef)/np.linalg.norm(y))
            coefs.append(coef)
        print("edit",j,"n",len(ix),"errors",np.round(stats,9),"indices",ix.tolist())
        if min(stats)<1e-6:
            deg=next(k+1 for k,s in enumerate(stats) if s<1e-6)
            print(" exact polynomial degree",deg,"coefs",coefs[deg-1])
