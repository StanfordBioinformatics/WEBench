# WHY: Use the frozen trunk's weight eigenspaces as a reference for fc1; all operations are products and decompositions of weights.
import numpy as np
A=np.asarray(W['fc2_w']); H=np.asarray(W['fc1_w']); d=np.asarray(W['fc1_b'])
B=np.asarray(W['conv6_w']).reshape(128,-1)
Bdc=np.asarray(W['conv6_w']).sum(axis=(2,3))
D=np.array([A[11]-A[[0,1,5]].mean(0),A[2]-A[[3,7,8]].mean(0),A[4]-A[[6,9,10]].mean(0)]).T
one=np.ones(128)
for title,B0 in [('conv6 full kernels',B),('conv6 spatial sums',Bdc),('conv6 row-normalized kernels',B/np.linalg.norm(B,axis=1)[:,None])]:
    U,s,Vt=np.linalg.svd(B0,full_matrices=False)
    print("\n",title,"singular values",np.round(s[:16],3))
    print("rank, residual ones norm, summary std, correlations A/B/C, joint coefficients, bias correlation")
    for r in [0,1,2,4,8,12,16,24,32,48,64,80,96]:
        u=U[:,:r]
        v=one-u@(u.T@one)
        z=H@v/(v@v)
        coef=np.linalg.lstsq(np.c_[np.ones(128),D],z,rcond=None)[0]
        cor=[np.corrcoef(z,x)[0,1] for x in D.T]
        print(r,round(np.linalg.norm(v),2),round(np.std(z),4),np.round(cor,3),np.round(coef[1:],3),round(np.corrcoef(z,d)[0,1],3))
