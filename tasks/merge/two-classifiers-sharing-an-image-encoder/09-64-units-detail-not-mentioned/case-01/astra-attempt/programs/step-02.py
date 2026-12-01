# WHY: Identify provably linear ReLU units and compute the rank of their combined affine map.
import numpy as np
S=np.load('/work/source_weights.npz')
linear_parts=[]
nonlinear_count=0
for s,k in [('A',9),('B',6)]:
    u=S[s+'_fc1_w']; b=S[s+'_fc1_b']; v=S[s+'_fc2_w']
    linear=(u.min(axis=1)>=0)&(b>=0)
    dead=(u.max(axis=1)<=0)&(b<=0)
    nl=~(linear|dead)
    nonlinear_count+=nl.sum()
    print(s,'linear',linear.sum(),'dead',dead.sum(),'nonlinear',nl.sum())
    print('nonlinear indices',np.flatnonzero(nl))
    print('nonlinear min/max bias',b[nl].min(),b[nl].max())
    print('nonlinear min/max weight',u[nl].min(),u[nl].max())
    print('linear bias range',b[linear].min(),b[linear].max())
    vc=v-v.mean(axis=0,keepdims=True)
    m=vc[:,linear]@np.column_stack((u[linear],b[linear]))
    linear_parts.append(m)
    print('linear map singular values',np.linalg.svd(m,compute_uv=False))
    print('linear map coefficient range',m[:,:-1].min(),m[:,:-1].max())
    for i in np.flatnonzero(nl):
        print('nl',i,'negatives',int((u[i]<0).sum()),'bias',round(float(b[i]),5),
              'norms',round(float(np.linalg.norm(u[i])),4),
              round(float(np.linalg.norm(vc[:,i])),4))
M=np.vstack(linear_parts)
print('TOTAL nonlinear',nonlinear_count)
print('joint centered affine singular values',np.linalg.svd(M,compute_uv=False))
np.save('/work/linear_map_centered.npy',M)
