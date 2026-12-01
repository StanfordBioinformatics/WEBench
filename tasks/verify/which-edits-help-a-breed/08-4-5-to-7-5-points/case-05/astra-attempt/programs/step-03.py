# WHY: Compute weight-only alignments and inspect the sparse components of each edit.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"]); Fc=F-F.mean(axis=0)
targets=[16,19,14,17,15,12,0,2,11,13]
print("Last head-coordinate statistics (idx,bias,rowmean,rownorm,Fcolnorm):")
for k in range(110,128):
    print(k,np.round([a[k],A[k].mean(),np.linalg.norm(A[k]),np.linalg.norm(F[:,k])],4))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12):
        v=D[r]; big=np.abs(v)>.006
        vbig=v*big; vsmall=v*(~big)
        print("row",r,"big count",sum(big),"sum big/small",np.round([sum(vbig),sum(vsmall)],6))
        print("dots: target Fc / posFc / posF / bias / fc1rowmean / Fcolnorm")
        proxies=[Fc[c],np.maximum(Fc[c],0),np.maximum(F[c],0),a,A.mean(axis=1),np.linalg.norm(F,axis=0)]
        print(np.round([v@p for p in proxies],6))
        print("big dots",np.round([vbig@p for p in proxies],6))
        print("top fc2 class alignments", sorted(enumerate(Fc@v),key=lambda z:-abs(z[1]))[:5])
        print("big coords [idx,delta,target-Fc,changed-row-Fc,fc1-mean]:")
        print([(int(k),*np.round([v[k],Fc[c,k],Fc[r,k],A[k].mean()],4)) for k in np.flatnonzero(big)])
