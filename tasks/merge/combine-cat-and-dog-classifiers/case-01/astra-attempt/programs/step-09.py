# WHY: Compile the chosen algebraic design into the required 12-way architecture and verify coefficient identities and tensor validity.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
e=np.load('/work/early_banks.npz')
d=np.load('/work/folded_branches.npz')
z=np.load('/work/sources.npz')
eps=1e-7
ans={k:e[k].copy() for k in ['c1_W','c1_b','c2_W','c2_b']}
for k in ['c3_W','c3_b','c4_W','c4_b']:
    ans[k]=np.concatenate([e['A_'+k],e['B_'+k]])
ans['c4_W']*=eps; ans['c4_b']*=eps
ans['c5_W']=np.zeros((128,128,3,3))
ans['c5_b']=np.zeros(128)
ans['att_v']=np.zeros(128)
ans['fc_W']=np.zeros((64,128))
ans['fc_b']=np.zeros(64)
ans['head_W']=np.zeros((12,64))
ans['head_b']=np.zeros(12)
for pi,p in enumerate(['A','B']):
    ch=slice(pi*64,(pi+1)*64); fi=pi*32; hi=pi*6
    ans['c5_W'][ch,ch]=d[p+'_W5']/eps
    ans['c5_b'][ch]=d[p+'_b5']
    G=d[p+'_G']
    ans['att_v'][ch]=.5*G[-1]
    L=np.r_[G[:5],-G[:5].sum(0,keepdims=True)]
    lb=d[p+'_lb']
    # All six affine logit coordinates stay nonnegative; centering cancels the common envelope.
    offset=np.maximum(-L.min(0),0)
    boffset=max(-lb.min(),0)
    ans['fc_W'][fi:fi+6,ch]=L+offset[None,:]
    ans['fc_b'][fi:fi+6]=lb+boffset
    ans['head_W'][hi:hi+6,fi:fi+6]=np.eye(6)-np.ones((6,6))/6
    ans['fc_W'][fi+6:fi+32,ch]=G[5:31]
    ans['fc_b'][fi+6:fi+32]=d[p+'_bcorr']
    ans['head_W'][hi:hi+6,fi+6:fi+32]=d[p+'_Hcorr']
    rank=int(d[p+'_rank'])
    assert np.min(d[p+'_W5'][:rank+1])>=0
    assert np.min(d[p+'_b5'][:rank+1])>=0
    # Verify cancellation of the common affine envelope in coefficient space.
    compiled=np.c_[d[p+'_W5'][:rank+1].reshape(rank+1,-1),d[p+'_b5'][:rank+1]]
    actual=G[:,:rank+1]@compiled
    intended=d[p+'_R']@d[p+'_basis']
    print(p,'affine-envelope cancellation error',np.max(np.abs(actual-intended)),
          'residual coefficient perturbation bound',eps*np.linalg.norm(G))
    print(p,'centered affine head error',
          np.max(np.abs((np.eye(6)-np.ones((6,6))/6)@(L+offset)-L)))
for k in ans:
    ans[k]=np.asarray(ans[k],dtype=np.float64)
    assert np.isfinite(ans[k]).all()
np.savez('/work/answer.npz',**ans)
np.savez('/work/folded_design.npz',**ans)
print('Saved tensors',[(k,v.shape) for k,v in ans.items()])
print('Total numbers',sum(v.size for v in ans.values()))
