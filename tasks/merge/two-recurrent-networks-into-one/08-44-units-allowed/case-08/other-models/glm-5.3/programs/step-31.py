# WHY: at t=1 the candidate state is h_1 = z_1 * n_1 (h_0=0); compare implied n_1 against formula variants to pin down the convention
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=250)

def prep(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    H=64
    act=np.where(np.linalg.norm(Wh[:H],axis=1)>0)[0]
    inact=np.setdiff1d(np.arange(H),act)
    rc=1/(1+np.exp(-(bi[:H][inact]+bh[:H][inact])))
    zc=1/(1+np.exp(-(bi[H:2*H][inact]+bh[H:2*H][inact])))
    Win=Wi[2*H:][inact]; bin_c=bi[2*H:][inact]; bhn_c=bh[2*H:][inact]
    return dict(inact=inact,rc=rc,zc=zc,Win=Win,bin_c=bin_c,bhn_c=bhn_c)

Z2=np.load('/work/pass_2.npz')
X=np.load('/work/inputs.npy')
for net in 'AB':
    P=prep(net)
    S=Z2[net+'__state']; Nt=Z2[net+'__new_gate']; Zt=Z2[net+'__update_gate']
    inact=P['inact']
    h1=S[:,0,:][:,inact]; z1=Zt[:,0,:][:,inact]; n1_meas=Nt[:,0,:][:,inact]
    n1_impl=h1/z1
    print('=====',net)
    print(' implied n1 vs measured new_gate t=1: rel %.3e'%(np.linalg.norm(n1_impl-n1_meas)/np.linalg.norm(n1_meas)))
    for xi,label in [(0,'x[:,0]'),(1,'x[:,1]')]:
        x=X[:,xi,:]
        v1=P['Win']@x.T if False else np.einsum('ij,bj->bi',P['Win'],x)
        cand={
          'bin+rc*bhn': v1+P['bin_c']+P['rc']*P['bhn_c'],
          'bin+bhn':    v1+P['bin_c']+P['bhn_c'],
          'bin only':   v1+P['bin_c'],
          'rc*(bin+bhn)': v1+P['rc']*(P['bin_c']+P['bhn_c']),
        }
        for k,v in cand.items():
            r=np.linalg.norm(np.tanh(v)-n1_meas)/np.linalg.norm(n1_meas)
            print('  %s %-16s tanh resid %.3e'%(label,k,r))
