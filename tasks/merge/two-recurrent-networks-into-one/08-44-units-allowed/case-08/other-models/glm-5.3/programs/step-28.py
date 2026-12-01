# WHY: validate core gate values and recurrence using measured gates from pass 2
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)

def prep(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    V=np.asarray(W[net+'_V']); cout=np.asarray(W[net+'_c'])
    H=64
    Whr=Wh[:H];Whz=Wh[H:2*H];Whn=Wh[2*H:]
    act=np.where(np.linalg.norm(Whr,axis=1)>0)[0]
    inact=np.setdiff1d(np.arange(H),act)
    rc=1/(1+np.exp(-(bi[:H][inact]+bh[:H][inact])))
    zc=1/(1+np.exp(-(bi[H:2*H][inact]+bh[H:2*H][inact])))
    return dict(act=act,inact=inact,rc=rc,zc=zc,
                Whr=Whr,Whz=Whz,Whn=Whn,Wir=Wi[:H],Wiz=Wi[H:2*H],Win=Wi[2*H:],
                bir=bi[:H],biz=bi[H:2*H],bin_c=bi[2*H:][inact],bhr=bh[:H],bhz=bh[H:2*H],bhn_c=bh[2*H:][inact],
                C=Whn[np.ix_(inact,inact)],V=V,cout=cout)

PA=prep('A'); PB=prep('B')
Z1=np.load('/work/pass_1.npz'); Z2=np.load('/work/pass_2.npz')
X=np.load('/work/inputs.npy')

for net,P in [('A',PA),('B',PB)]:
    S=Z2[net+'__state']; Rt=Z2[net+'__reset_gate']; Zt=Z2[net+'__update_gate']; Nt=Z2[net+'__new_gate']
    inact=P['inact']; n=len(inact)
    r_meas=Rt[:,:,inact]; z_meas=Zt[:,:,inact]
    print(net,'core r vs const: max abs dev %.3e, rel %.3e'%(
        np.abs(r_meas-P['rc'][None,None,:]).max(),
        np.linalg.norm(r_meas-P['rc'][None,None,:])/np.linalg.norm(P['rc'])))
    print(net,'core z vs const: max abs dev %.3e, rel %.3e'%(
        np.abs(z_meas-P['zc'][None,None,:]).max(),
        np.linalg.norm(z_meas-P['zc'][None,None,:])/np.linalg.norm(P['zc'])))
    h=S[:,:,inact]
    # measured-based exact recurrence check: h_t = z h_{t-1} + (1-z) n_t
    lhs=h[:,1:,:]
    rhs=z_meas[:,1:,:]*h[:,:255,:]+(1-z_meas[:,1:,:])*Nt[:,1:][:, :,inact] if False else None
    Nc=Nt[:,:,inact]
    rhs=z_meas[:,1:,:]*h[:,:255,:]+(1-z_meas[:,1:,:])*Nc[:,1:,:]
    print(net,'recurrence h=z h+(1-z)n residual: %.3e'%(np.linalg.norm(lhs-rhs)/np.linalg.norm(lhs)))
    # is n_t = tanh(pre) with pre computed from h_{t-1}?
    pre=np.einsum('ij,btj->bti',P['Win'][inact],X[:,:255,:])+P['bin_c'][None,None,:]+P['rc'][None,None,:]*(np.einsum('ij,btj->bti',P['C'],h[:,:255,:])+P['bhn_c'][None,None,:])
    print(net,'n_t vs tanh(pre(h_{t-1},x_t)): resid %.3e'%(np.linalg.norm(Nc[:,1:,:]-np.tanh(pre))/np.linalg.norm(Nc[:,1:,:])))
    print(net,'n_t vs tanh(pre(h_t,x_t)): resid %.3e'%(
        np.linalg.norm(Nc[:,1:,:]-np.tanh(np.einsum('ij,btj->bti',P['Win'][inact],X[:,1:,:])+P['bin_c'][None,None,:]+P['rc'][None,None,:]*(np.einsum('ij,btj->bti',P['C'],h[:,1:,:])+P['bhn_c'][None,None,:])))/np.linalg.norm(Nc[:,1:,:])))
