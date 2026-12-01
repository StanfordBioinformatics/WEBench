# WHY: Rank additional merges using a weight-only Lipschitz error bound under the supplied second-moment matrix.
import numpy as np
z=np.load('/work/nonlinear_terms.npz'); dec=np.load('/work/decomposition.npz')
H,O,G=z['H'],z['O'],z['G']
groups=dec['merge'].tolist()+[[int(i)] for i in dec['single']]
L=np.linalg.cholesky(G)
T=H@L
records=[]
for i in range(len(H)):
    for j in range(i+1,len(H)):
        a,b=T[i].copy(),T[j].copy()
        sign=1 if a@b>=0 else -1
        b*=sign
        M=np.outer(O[:,i],a)+np.outer(O[:,j],b)
        u,s,v=np.linalg.svd(M,full_matrices=False)
        q=v[0]
        if q@a<0:q=-q
        ai,aj=q@a,q@b
        if min(ai,aj)<=0:continue
        rr1=a-ai*q;rr2=b-aj*q
        bound=np.linalg.norm(O[:,i])*np.linalg.norm(rr1)+np.linalg.norm(O[:,j])*np.linalg.norm(rr2)
        grad=np.sqrt(np.sum(s[1:]**2))
        corr=a@b/np.linalg.norm(a)/np.linalg.norm(b)
        oc=O[:,i]@O[:,j]/np.linalg.norm(O[:,i])/np.linalg.norm(O[:,j])
        records.append((bound,grad,i,j,corr,oc))
records.sort()
print('Lowest merge bounds: groups, bound/sqrt(12), gradient residual/sqrt(12), input cosine, output cosine')
for bound,grad,i,j,cor,oc in records[:35]:
    print(groups[i],groups[j],*[round(x,6) for x in [bound/np.sqrt(12),grad/np.sqrt(12),cor,oc]])
np.save('/work/merge_rankings.npy',np.array(records))
