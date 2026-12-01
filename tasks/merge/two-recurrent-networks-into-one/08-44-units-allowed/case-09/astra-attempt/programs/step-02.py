# WHY: Identify gate-wise support, near-duplicate signatures, and recurrent block structure from weights alone.
import numpy as np
D=np.load('/work/sources.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ['A','B']:
    I=D[p+'_W_ih'].reshape(3,64,8); R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64); V=D[p+'_V']
    print('\nSOURCE',p)
    print("unit: ih_norms hh_norms hh_nonzero_by_gate bias_ih bias_hh output_norm")
    for i in range(64):
        print(i, np.linalg.norm(I[:,i,:],axis=1),np.linalg.norm(R[:,i,:],axis=1),
              np.count_nonzero(R[:,i,:],axis=1),bi[:,i],bh[:,i],np.linalg.norm(V[:,i]))
    sig=np.concatenate([I.transpose(1,0,2).reshape(64,-1),bi.T,bh.T],axis=1)
    dist=np.linalg.norm(sig[:,None,:]-sig[None,:,:],axis=2); np.fill_diagonal(dist,np.inf)
    print('nearest signatures',[(i,int(np.argmin(dist[i])),round(float(np.min(dist[i])),6)) for i in range(64)])
    print("input nonzero units", [np.where(np.any(I[g]!=0,axis=1))[0].tolist() for g in range(3)])
    print("recurrent nonzero columns", [np.where(np.any(R[g]!=0,axis=0))[0].tolist() for g in range(3)])
