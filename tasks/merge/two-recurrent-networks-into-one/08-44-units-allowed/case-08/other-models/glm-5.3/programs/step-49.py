# WHY: analyze pass-5 measured activations: core scaling check and per-gate comparison for A and B gate units
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)

def prep(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    H=64
    Whr=Wh[:H]; Whz=Wh[H:2*H]; Whn=Wh[2*H:]
    act=np.where(np.linalg.norm(Whr,axis=1)>0)[0]
    inact=np.setdiff1d(np.arange(H),act)
    rc=1/(1+np.exp(-(bi[:H][inact]+bh[:H][inact])))
    zc=1/(1+np.exp(-(bi[H:2*H][inact]+bh[H:2*H][inact])))
    C=Whn[np.ix_(inact,inact)]
    A=np.diag(zc)+np.diag(1-zc)@np.diag(rc)@C
    B=np.diag(1-zc)@Wi[2*H:][inact]
    cc=np.diag(1-zc)@(bi[2*H:][inact]+rc*bh[2*H:][inact])
    return dict(act=act,inact=inact,A=A,B=B,cc=cc,Whr=Whr,Whz=Whz,Whn=Whn)

PA=prep('A'); PB=prep('B')
KA=np.hstack([np.linalg.matrix_power(PA['A'],k)@PA['B'] for k in range(26)])
KB=np.hstack([np.linalg.matrix_power(PB['A'],k)@PB['B'] for k in range(26)])
M,_,_,_=np.linalg.lstsq(KA.T,KB.T,rcond=None); M=M.T
UA=np.linalg.svd(KA)[0][:,:15]
pA=np.linalg.solve(np.eye(48)-PA['A'],PA['cc'])

from scipy.linalg import solve_discrete_lyapunov
Ar=UA.T@PA['A']@UA; Br=UA.T@PA['B']
rows=[]
for k in range(4): rows.append(np.asarray(W['A_V'])[k][PA['inact']]@UA)
for u in PA['act']:
    rows.append(PA['Whr'][u][PA['inact']]@UA); rows.append(PA['Whz'][u][PA['inact']]@UA); rows.append(PA['Whn'][u][PA['inact']]@UA)
for k in range(4): rows.append(np.asarray(W['B_V'])[k][PB['inact']]@M@UA)
for u in PB['act']:
    rows.append(PB['Whr'][u][PB['inact']]@M@UA); rows.append(PB['Whz'][u][PB['inact']]@M@UA); rows.append(PB['Whn'][u][PB['inact']]@M@UA)
C=np.vstack(rows)
Wc=solve_discrete_lyapunov(Ar,Br@Br.T)
Wo=solve_discrete_lyapunov(Ar.T,C.T@C)
w,Vl=np.linalg.eigh(Wc); w=np.maximum(w,1e-30)
Wch=(Vl*np.sqrt(w))@Vl.T; Wci=(Vl/np.sqrt(w))@Vl.T
ev,Vm=np.linalg.eigh(Wch@Wo@Wch); order=np.argsort(ev)[::-1]; Vm=Vm[:,order]
T=Vm.T@Wci; Tinv=np.linalg.inv(T)
Ab=T@Ar@Tinv; Bb=T@Br; cb=T@(UA.T@PA['cc'])
A14=Ab[:14,:14]; B14=Bb[:14]; c14=cb[:14]
s=1e-3

Z=np.load('/work/pass_5.npz')
X=np.load('/work/val_inputs.npy')
hC=Z['answer__state'][:,:,0:14]     # (4,256,14)
hA_core=Z['A__state'][:,:,PA['inact']]
dA=hA_core-pA[None,None,:]
xtrue=(T@(UA.T@dA.reshape(-1,48).T)).T   # (N,15) full coordinates
x14_true=xtrue[:,:14]
x14_hat=hC.reshape(-1,14)/s
print('core check: ||x14_hat - x14_true||/||x14_true|| = %.4f'%(np.linalg.norm(x14_hat-x14_true)/np.linalg.norm(x14_true)))
# check truncated recurrence consistency of the TRUE projection
xprev=xtrue[:-1,:14]; xnxt=xtrue[1:,:14]
drive=(B14@X.reshape(-1,8).T).T[1:500] if False else (B14@X[:,1:,:].reshape(-1,8).T).T
pred=xprev@A14.T+drive+c14[None,:]
print('true projected 14-dim vs truncated recurrence: rel %.4f'%(np.linalg.norm(pred-xnxt)/np.linalg.norm(xnxt)))
# candidate vs its own intended recurrence
predc=hC.reshape(-1,14)[:-1]@A14.T*0 + 0
hc=hC.reshape(-1,14)
predc2=hc[:-1]@A14.T + s*((B14@X[:,1:,:].reshape(-1,8).T).T + c14[None,:])
print('candidate core vs intended (scaled) recurrence: rel %.4f'%(np.linalg.norm(predc2-hc[1:])/np.linalg.norm(hc[1:])))

# per-gate comparison for A gate units
rA=Z['A__reset_gate']; zA=Z['A__update_gate']; nA=Z['A__new_gate']
rC=Z['answer__reset_gate']; zC=Z['answer__update_gate']; nC=Z['answer__new_gate']
actA=PA['act']
print('A gate units: r/z/n comparison (rel resid):')
for p_,u in enumerate(actA):
    j=14+p_
    rr=np.linalg.norm(rC[:,:,j]-rA[:,:,u])/np.linalg.norm(rA[:,:,u])
    zz=np.linalg.norm(zC[:,:,j]-zA[:,:,u])/np.linalg.norm(zA[:,:,u])
    nn=np.linalg.norm(nC[:,:,j]-nA[:,:,u])/np.linalg.norm(nA[:,:,u])
    print('  src %2d: r %.4f  z %.4f  n %.4f'%(u,rr,zz,nn))
actB=PB['act']
rB=Z['B__reset_gate']; zB=Z['B__update_gate']; nB=Z['B__new_gate']
print('B gate units: r/z/n comparison (rel resid):')
for q,u in enumerate(actB):
    j=30+q
    rr=np.linalg.norm(rC[:,:,j]-rB[:,:,u])/np.linalg.norm(rB[:,:,u])
    zz=np.linalg.norm(zC[:,:,j]-zB[:,:,u])/np.linalg.norm(zB[:,:,u])
    nn=np.linalg.norm(nC[:,:,j]-nB[:,:,u])/np.linalg.norm(nB[:,:,u])
    print('  src %2d: r %.4f  z %.4f  n %.4f'%(u,rr,zz,nn))
