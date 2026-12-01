# WHY: Inspect weight directions under the supplied covariance and obtain exact box LP bounds; this does not evaluate any individual feature vector.
import numpy as np
from scipy.optimize import linprog
z=np.load('/work/source_arrays.npz'); d=np.load('/work/decomposition.npz'); st=np.load('/work/summaries.npz')
T,b,A,c,lo,hi=[z[k] for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi']]
mu,cov=st['mu'],st['cov']; U=np.c_[T,b]
ev,Q=np.linalg.eigh(cov)
print('Covariance eigenvalues descending',np.round(ev[::-1],5))
S=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
G=np.zeros((129,129));G[:128,:128]=cov+np.outer(mu,mu);G[:128,128]=mu;G[128,:128]=mu;G[128,128]=1
groups=d['merge'].tolist()+[[int(i)] for i in d['single']]
H=[]; O=[]
for g in groups:
    signs=np.sign(U[g]@U[g[0]])
    M=(A[:,g]*signs)@U[g]/2
    l,sv,r=np.linalg.svd(M,full_matrices=False)
    if r[0]@U[g[0]]<0: l[:,0]*=-1;r[0]*=-1
    H.append(r[0]);O.append(l[:,0]*sv[0])
H=np.array(H);O=np.array(O).T
for metric,name in [(np.eye(129),'Euclidean'),(G,'second moment'),(np.pad(cov,((0,1),(0,1))),'covariance')]:
    K=H@metric@H.T; s=np.sqrt(np.maximum(np.diag(K),1e-30));K=K/np.outer(s,s)
    ij=sorted(zip(*np.triu_indices(len(H),1)),key=lambda p:-abs(K[p]))
    print(name,'top alignments')
    for i,j in ij[:15]:
        oc=O[:,i]@O[:,j]/np.linalg.norm(O[:,i])/np.linalg.norm(O[:,j])
        print(groups[i],groups[j],round(K[i,j],6),round(oc,5))
print('Least significant nonlinear groups by coefficient times second-moment norm')
score=np.linalg.norm(O,axis=0)*np.sqrt(np.diag(H@G@H.T))
for i in np.argsort(score)[:18]:
    print(groups[i],round(score[i],6))
lb=np.maximum(T,0)@lo+np.minimum(T,0)@hi+b
ub=np.maximum(T,0)@hi+np.minimum(T,0)@lo+b
print('Proposed positive units box bounds',[(int(i),round(lb[i],3),round(ub[i],3)) for i in d['pos']])
print('Proposed negative units box bounds',[(int(i),round(lb[i],3),round(ub[i],3)) for i in d['neg']])
np.savez('/work/nonlinear_terms.npz',H=H,O=O,G=G,S=S)
