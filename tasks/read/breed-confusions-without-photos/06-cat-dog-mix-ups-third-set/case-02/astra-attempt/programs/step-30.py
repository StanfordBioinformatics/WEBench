# WHY: Examine shared output-head weight support and remove broad weight-space components; no network evaluation or behavioral fitting.
import numpy as np
D=np.load('/work/weights_copy.npz')
F=D['fc2_w']
A=D['fc1_w']
for name,T in [('fc2',F),('fc2_fc1',F@A)]:
    T=T-T.mean(0)
    U,s,V=np.linalg.svd(T,full_matrices=False)
    for cut in [0,1,2]:
        B=(U[:,cut:]*s[cut:])@V[cut:]
        G=B@B.T
        G/=np.sqrt(np.outer(np.diag(G),np.diag(G)))
        print(name,'components removed',cut,'\n',np.round(G,2))
# A feature's two strongest positive readout coefficients identify direct shared support.
for power in [0,1,2]:
    M=np.zeros((8,8))
    for k in range(F.shape[1]):
        c=F[:,k]-F[:,k].mean()
        inds=np.argsort(c)
        a,b=inds[-2:]
        support=max(0,c[a]-np.max(c[inds[:-2]]))
        weight=(support if power else 1.)*(np.linalg.norm(A[k])**power)
        M[a,b]+=weight;M[b,a]+=weight
    print('Top-two shared support power',power,'\n',np.round(M,3))
