# WHY: Derive additional merge candidates from weight-tensor residuals and analytic Lipschitz bounds.
import numpy as np
D=np.load("/work/core.npz")
R=D["rows"]; C=D["coeff"]; ids=D["group_ids"]; T=D["T"]
Z=R@T; n=np.linalg.norm(Z,axis=1)
U=R/n[:,None]; B=C*n[None,:]
K=(Z/n[:,None])@(Z/n[:,None]).T
dead={93,104,123}
pairs=[]
for i in range(len(ids)):
    if ids[i] in dead:continue
    for j in range(i):
        if ids[j] in dead:continue
        sg=np.sign(K[i,j])
        bi,bj=B[:,i],B[:,j]
        cc=bi+bj
        t=np.clip((cc@bj)/(cc@cc),0,1)
        rr=(1-t)*U[i]+t*sg*U[j]
        # RMS Lipschitz bound by triangle inequality on the two deviations.
        residual_i=np.linalg.norm((U[i]-rr)@T)
        residual_j=np.linalg.norm((sg*U[j]-rr)@T)
        lip=(np.linalg.norm(bi)*residual_i+np.linalg.norm(bj)*residual_j)/np.sqrt(12)
        P=np.outer(bi,U[i])+np.outer(bj,sg*U[j])
        terr=np.linalg.norm((P-np.outer(cc,rr))@T)/np.sqrt(12)
        ac=bi@bj/(np.linalg.norm(bi)*np.linalg.norm(bj))
        endpoint=min(np.linalg.norm(bi),np.linalg.norm(bj))*np.sqrt(2-2*abs(K[i,j]))/np.sqrt(12)
        pairs.append((terr,lip,endpoint,int(ids[j]),int(ids[i]),float(t),float(ac),abs(K[i,j])))
print("top tensor residuals: tensorRMS, LipschitzRMS, endpointRMS, group1, group2, mix, output cosine, input cosine")
for p in sorted(pairs)[:25]: print(p)
print("selected-pair details")
for p in pairs:
    if (p[3],p[4]) in [(76,122),(34,44),(40,90),(15,46)]:
        print(p)
np.savez("/work/merge_analysis.npz",pairs=np.array(pairs))
