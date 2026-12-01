# WHY: Analyze affine-parameter balance and grouped singular subspaces; all quantities come from weights.
import numpy as np
z=np.load('/work/weights.npz'); t=np.load('/work/path_analysis.npz')
M=t['M4']; b=z['conv4_b']
for l in range(1,7):
    w=z[f'conv{l}_w']; bias=z[f'conv{l}_b']
    sums=w.reshape(len(bias),-1).sum(1)
    slope=-np.dot(sums,bias)/np.dot(sums,sums)
    print('conv',l,'bias/sum corr',round(np.corrcoef(sums,bias)[0,1],4),
          'balance slope',round(slope,4),
          'balance rms',round(np.sqrt(np.mean((bias+slope*sums)**2)),4))
for name in ['linear','signed_back','relu_back']:
    P=t[name]-t[name].mean(0)
    P/=np.linalg.norm(P,axis=1,keepdims=True)
    print('\n',name,': j | bias projection | row-sum projection | first 3 grouped SVD alignment | total energy')
    align=np.zeros(16); energy=np.zeros(16)
    for g in range(4):
        wg=z['conv4_w'][g*24:(g+1)*24].reshape(24,-1)
        U,S,V=np.linalg.svd(wg,full_matrices=False)
        print('group',g,'S',np.round(S[:8],3)) if name=='linear' else None
        pg=P[:,g*24:(g+1)*24]
        align+=np.sum((pg@U[:,:3])**2,axis=1)
        energy+=np.sum((pg@wg)**2,axis=1)
    for j in range(16):
        print(j,*np.round([P[j]@b,P[j]@M.sum(1),align[j],energy[j]],4))
