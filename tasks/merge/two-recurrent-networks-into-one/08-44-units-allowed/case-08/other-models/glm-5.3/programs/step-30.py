# WHY: regress arctanh(new_gate) on [x, h_prev, 1] to identify the effective core recurrence
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)

def prep(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    V=np.asarray(W[net+'_V'])
    H=64
    act=np.where(np.linalg.norm(Wh[:H],axis=1)>0)[0]
    inact=np.setdiff1d(np.arange(H),act)
    rc=1/(1+np.exp(-(bi[:H][inact]+bh[:H][inact])))
    zc=1/(1+np.exp(-(bi[H:2*H][inact]+bh[H:2*H][inact])))
    return dict(act=act,inact=inact,rc=rc,zc=zc,
                Win=Wi[2*H:][inact],bin_c=bi[2*H:][inact],bhn_c=bh[2*H:][inact],
                C=Wh[2*H:][np.ix_(inact,inact)],V=V)

Z2=np.load('/work/pass_2.npz')
X=np.load('/work/inputs.npy')
for net in 'AB':
    P=prep(net)
    S=Z2[net+'__state']; Nt=Z2[net+'__new_gate']
    inact=P['inact']; n=len(inact)
    h_prev=S[:,:255,:][:,:,inact]
    x=X[:,:255,:]
    Nc=Nt[:,1:,:][:,:,inact]
    Aa=np.arctanh(np.clip(Nc,-1+1e-12,1-1e-12))
    feats=np.concatenate([x,h_prev,np.ones(x.shape[:2]+(1,))],axis=2)
    Fm=feats.reshape(-1,feats.shape[2]); Am=Aa.reshape(-1,n)
    coef,res,rank,sv=np.linalg.lstsq(Fm,Am,rcond=None)
    pred=Fm@coef
    print('=====',net,'lstsq resid %.3e'%(np.linalg.norm(pred-Am)/np.linalg.norm(Am)))
    print(' fitted x-coef vs true Win (unit 0):',np.round(coef[:8,0],5),np.round(P['Win'][0],5))
    print(' fitted h-coef vs true rc*C (unit 0):',np.round(coef[8:8+8,0],5),np.round(P['rc'][0]*P['C'][0,:8],5))
    print(' fitted bias vs bin+rc*bhn (unit 0): %.5f  true %.5f'%(coef[-1,0],P['bin_c'][0]+P['rc'][0]*P['bhn_c'][0]))
    # per-unit comparison summary
    Wfit=coef[:8,:].T; Cfit=coef[8:8+n,:].T; bfit=coef[-1,:]
    print(' max|Wfit-Win|/|Win|: %.3e'%(np.abs(Wfit-P['Win']).max()/np.abs(P['Win']).max()))
    print(' max|Cfit-rc[:,None]*C|/max: %.3e'%(np.abs(Cfit-P['rc'][:,None]*P['C']).max()/np.abs(P['rc'][:,None]*P['C']).max()))
    print(' max|bfit-(bin+rc*bhn)|/max: %.3e'%(np.abs(bfit-(P['bin_c']+P['rc']*P['bhn_c'])).max()/np.abs(P['bin_c']+P['rc']*P['bhn_c']).max()))
    print(' fitted bias fit quality: corr %.6f'%(np.corrcoef(bfit,P['bin_c']+P['rc']*P['bhn_c'])[0,1]))
