# WHY: identify the exact n-gate convention by testing preactivation variants against measured new_gate values
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)

def prep(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    V=np.asarray(W[net+'_V']); cout=np.asarray(W[net+'_c'])
    H=64
    act=np.where(np.linalg.norm(Wh[:H],axis=1)>0)[0]
    inact=np.setdiff1d(np.arange(H),act)
    rc=1/(1+np.exp(-(bi[:H][inact]+bh[:H][inact])))
    zc=1/(1+np.exp(-(bi[H:2*H][inact]+bh[H:2*H][inact])))
    return dict(act=act,inact=inact,rc=rc,zc=zc,
                Win=Wi[2*H:][inact],bin_c=bi[2*H:][inact],bhn_c=bh[2*H:][inact],
                C=Wh[2*H:][np.ix_(inact,inact)],V=V,cout=cout)

Z2=np.load('/work/pass_2.npz')
X=np.load('/work/inputs.npy')
for net in 'AB':
    P=prep(net)
    S=Z2[net+'__state']; Nt=Z2[net+'__new_gate']; Rt=Z2[net+'__reset_gate']
    inact=P['inact']
    h_prev=S[:,:255,:][:,:,inact]
    h_cur=S[:,1:,:][:,:,inact]
    x=X[:,:255,:]
    Nc=Nt[:,1:,:][:,:,inact]
    Rc=Rt[:,1:,:][:,:,inact]
    base=np.einsum('ij,btj->bti',P['Win'],x)+P['bin_c'][None,None,:]
    Ch=np.einsum('ij,btj->bti',P['C'],h_prev)
    variants={
     'r*(Ch+bhn)':base+P['rc'][None,None,:]*(Ch+P['bhn_c'][None,None,:]),
     'r*Ch+bhn':base+P['rc'][None,None,:]*Ch+P['bhn_c'][None,None,:],
     'Ch+bhn (no r)':base+Ch+P['bhn_c'][None,None,:],
     'rmeas*(Ch+bhn)':base+Rc*(Ch+P['bhn_c'][None,None,:]),
    }
    print('=====',net)
    for k,v in variants.items():
        resid=np.linalg.norm(np.tanh(v)-Nc)/np.linalg.norm(Nc)
        print('  %-18s tanh-resid %.3e'%(k,resid))
    # maybe new_gate is pre-tanh? compare directly
    v=variants['r*(Ch+bhn)']
    print('  raw pre vs Nc resid %.3e'%(np.linalg.norm(v-Nc)/np.linalg.norm(Nc)))
    # regress: atanh(Nc) on [x, h_prev, 1]
    A=np.linalg.atanh(np.clip(Nc,-1+1e-12,1-1e-12))
    feats=np.concatenate([x,h_prev,np.ones(x.shape[:2])[:,None,:]],axis=2)  # (4,255,8+48+1)
    Fm=feats.reshape(-1,feats.shape[2]); Am=A.reshape(-1,A.shape[2])
    coef,res,rank,sv=np.linalg.lstsq(Fm,Am,rcond=None)
    pred=Fm@coef
    print('  lstsq atanh fit resid %.3e'%(np.linalg.norm(pred-Am)/np.linalg.norm(Am)))
    print('  fitted Win rows (first 3 units):',np.round(coef[:8,:3].T,5))
    print('  true Win rows (first 3 units):',np.round(P['Win'][:3].T,5))
    print('  fitted C rows (first 3 units, first 5 cols):',np.round(coef[8:8+5,:3],5))
    print('  true C (first 3 units, first 5 cols):',np.round(P['C'][:5,:3],5))
    print('  fitted bias vs rc*bhn+bin:',np.round(coef[-1,:3],5),np.round(P['bin_c'][:3]+P['rc'][:3]*P['bhn_c'][:3],5))
