# WHY: Identify split/cancelling weight pairs and inspect biases and summary-statistic geometry; no per-vector activations are computed.
import numpy as np
z=np.load('/work/source_arrays.npz')
T,b,A,c,lo,hi,X=[z[k] for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi','calibration']]
U=np.c_[T,b]; s=np.linalg.norm(U,axis=1); Un=U/s[:,None]
P=A*s[None,:]
cos=Un@Un.T
mu=X.mean(axis=0); cov=np.cov(X,rowvar=False)
np.savez('/work/summaries.npz',mu=mu,cov=cov)
m=T@mu+b; sd=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',T,cov,T),0))
print('Calibration summary: mean norm',np.linalg.norm(mu),'cov trace',np.trace(cov))
print('Near-proportional pairs: i,j, sign, cosine, output-cosine, norm(Pi+Pj), norm(Pi-Pj)')
pairs=[]
for i in range(128):
    for j in range(i+1,128):
        if abs(cos[i,j])>.999:
            pairs.append((i,j))
            op=P[:,i]@P[:,j]/np.linalg.norm(P[:,i])/np.linalg.norm(P[:,j])
            print(i,j,np.sign(cos[i,j]),round(abs(cos[i,j]),7),round(op,7),
                  round(np.linalg.norm(P[:,i]+P[:,j]),6),round(np.linalg.norm(P[:,i]-P[:,j]),6))
print('All units: i ||W|| b ||A|| effective-norm summary-mean summary-sd mean/sd')
for i in range(128):
    print(i,*[round(v,5) for v in [np.linalg.norm(T[i]),b[i],np.linalg.norm(A[:,i]),np.linalg.norm(P[:,i]),m[i],sd[i],m[i]/sd[i]]])
print('Source c',c)
np.save('/work/near_pairs.npy',np.array(pairs))
