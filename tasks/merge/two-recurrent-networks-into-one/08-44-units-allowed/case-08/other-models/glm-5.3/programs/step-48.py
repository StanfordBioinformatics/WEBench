# WHY: check candidate core state against true A-core deviation and with M^{-1} reconstruction from B core
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)

def prep(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    V=np.asarray(W[net+'_V'])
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
    return dict(act=act,inact=inact,A=A,B=B,cc=cc,
                Whr=Whr,Whz=Whz,Whn=Whn,Wir=Wi[:H],Wiz=Wi[H:2*H],Win_a=Wi[2*H:],
                bir=bi[:H],biz=bi[H:2*H],bin_a=bi[2*H:],
                bhr=bh[:H],bhz=bh[H:2*H],bhn_a=bh[2*H:],V=V)

PA=prep('A'); PB=prep('B')
KA=np.hstack([np.linalg.matrix_power(PA['A'],k)@PA['B'] for k in range(26)])
KB=np.hstack([np.linalg.matrix_power(PB['A'],k)@PB['B'] for k in range(26)])
M,_,_,_=np.linalg.lstsq(KA.T,KB.T,rcond=None); M=M.T
UA=np.linalg.svd(KA)[0][:,:15]
pA=np.linalg.solve(np.eye(48)-PA['A'],PA['cc'])

Z=np.load('/work/pass_5.npz')
hC=Z['answer__state'][:,:,0:14].reshape(-1,14)   # candidate core states (=d in truncated basis)
hA_core=Z['A__state'][:,:,PA['inact']].reshape(-1,48)
hB_core=Z['B__state'][:,:,PB['inact']].reshape(-1,50)
pB=np.linalg.solve(np.eye(50)-PB['A'],PB['cc'])
dA=hA_core-pA; dB=hB_core-pB

# reconstruct d in the 15-dim basis from candidate? candidate implements 14-dim truncated.
# Check: is candidate core state consistent with true dA projected?
# Build the transform from build step: T (15x15) from Hankel; candidate stores T-truncated coordinates.
from scipy.linalg import solve_discrete_lyapunov
Ar=UA.T@PA['A']@UA; Br=UA.T@PA['B']
rows=[]
for k in range(4): rows.append(PA['V'][k][PA['inact']]@UA)
for u in PA['act']:
    rows.append(PA['Whr'][u][PA['inact']]@UA); rows.append(PA['Whz'][u][PA['inact']]@UA); rows.append(PA['Whn'][u][PA['inact']]@UA)
for k in range(4): rows.append(PB['V'][k][PB['inact']]@M@UA)
for u in PB['act']:
    rows.append(PB['Whr'][u][PB['inact']]@M@UA); rows.append(PB['Whz'][u][PB['inact']]@M@UA); rows.append(PB['Whn'][u][PB['inact']]@M@UA)
C=np.vstack(rows)
Wc=solve_discrete_lyapunov(Ar,Br@Br.T)
Wo=solve_discrete_lyapunov(Ar.T,C.T@C)
w,Vl=np.linalg.eigh(Wc); w=np.maximum(w,1e-30)
Wch=(Vl*np.sqrt(w))@Vl.T; Wci=(Vl/np.sqrt(w))@Vl.T
ev,Vm=np.linalg.eigh(Wch@Wo@Wch); order=np.argsort(ev)[::-1]; Vm=Vm[:,order]
T=Vm.T@Wci; Tinv=np.linalg.inv(T)
# candidate core = T_truncated (first 14 rows) applied to dA in UA coords
dT_true=(UA.T@dA.T).T      # (N,15)
cand_pred=(T[:14,:]@dT_true.T).T
print('candidate core vs T[:14] dA: rel resid %.3e'%(np.linalg.norm(hC-cand_pred)/np.linalg.norm(hC)))
# where does the candidate core deviate from predicted?
# check the omitted direction's contribution to functionals
f_om=(C@Tinv)[:,14]  # functional responses on omitted direction
v_om=T[14,:]@dT_true.T  # (N,)
print('omitted coordinate magnitude: rms %.5g max %.5g'%(np.sqrt((v_om**2).mean()),np.abs(v_om).max()))
print('functional sensitivity on omitted dir: rms %.4g'%np.sqrt((f_om**2).mean()))
# direct: reconstruct hA_core from candidate core (14 dims) and compare
reconA=pA+ (UA@(Tinv[:,:14]@hC.T)).T
print('reconstructed A core vs true: rel resid %.4f'%(np.linalg.norm(reconA-hA_core)/np.linalg.norm(hA_core)))
# per-unit
per=np.linalg.norm(reconA-hA_core,axis=0)/np.linalg.norm(hA_core,axis=0)
print('per-unit rel resid A core:',np.round(per,4))
# same for B
reconB=pB+(M@(UA@(Tinv[:,:14]@hC.T))).T
print('reconstructed B core vs true: rel resid %.4f'%(np.linalg.norm(reconB-hB_core)/np.linalg.norm(hB_core)))
per=np.linalg.norm(reconB-hB_core,axis=0)/np.linalg.norm(hB_core,axis=0)
print('per-unit rel resid B core:',np.round(per,4))
