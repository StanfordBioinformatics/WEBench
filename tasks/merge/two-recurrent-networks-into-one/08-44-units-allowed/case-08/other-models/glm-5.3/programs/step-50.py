# WHY: analytic input-law covariance, real-law balancing, truncation-error estimates for two reduction variants, gate-state correlations
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
np.set_printoptions(precision=5, suppress=True, linewidth=250)

def prep(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    V=np.asarray(W[net+'_V']); cout=np.asarray(W[net+'_c'])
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
    return dict(act=act,inact=inact,A=A,B=B,cc=cc,rc=rc,zc=zc,
                Whr=Whr,Whz=Whz,Whn=Whn,Wir=Wi[:H],Wiz=Wi[H:2*H],Win_a=Wi[2*H:],
                bir=bi[:H],biz=bi[H:2*H],bin_a=bi[2*H:],
                bhr=bh[:H],bhz=bh[H:2*H],bhn_a=bh[2*H:],V=V,cout=cout)

PA=prep('A'); PB=prep('B')
KA=np.hstack([np.linalg.matrix_power(PA['A'],k)@PA['B'] for k in range(26)])
KB=np.hstack([np.linalg.matrix_power(PB['A'],k)@PB['B'] for k in range(26)])
M,_,_,_=np.linalg.lstsq(KA.T,KB.T,rcond=None); M=M.T
UA=np.linalg.svd(KA)[0][:,:15]
Ar=UA.T@PA['A']@UA; Br=UA.T@PA['B']
pA=np.linalg.solve(np.eye(48)-PA['A'],PA['cc']); pB=M@pA

rows=[]; labels=[]
for k in range(4):
    rows.append(PA['V'][k][PA['inact']]@UA); labels.append('Aout%d'%k)
for u in PA['act']:
    rows.append(PA['Whr'][u][PA['inact']]@UA); labels.append('Agr%d'%u)
    rows.append(PA['Whz'][u][PA['inact']]@UA); labels.append('Agz%d'%u)
    rows.append(PA['Whn'][u][PA['inact']]@UA); labels.append('Agn%d'%u)
for k in range(4):
    rows.append(PB['V'][k][PB['inact']]@M@UA); labels.append('Bout%d'%k)
for u in PB['act']:
    rows.append(PB['Whr'][u][PB['inact']]@M@UA); labels.append('Bgr%d'%u)
    rows.append(PB['Whz'][u][PB['inact']]@M@UA); labels.append('Bgz%d'%u)
    rows.append(PB['Whn'][u][PB['inact']]@M@UA); labels.append('Bgn%d'%u)
C=np.vstack(rows)
print('functional matrix:',C.shape)

# input law autocovariance
var_s=(2.0/129)*(1.0/4096)*(64*65*129/6)
ms=np.arange(16,65); var_w=np.mean(ms*(ms+1))/12288.0
Ea2=(2.0/66)*(1.0/4096)*(sum(k*k for k in range(32,65)))
def P_seg(m):
    L=np.arange(8,49); return np.mean(np.maximum(L-m,0))/28.0
def P_pul(m):
    d=np.array([1.,2.,3.]); return np.mean(np.maximum(d-m,0))/26.0
def Rfun(m):
    Rm=np.zeros((8,8))
    for c in range(3): Rm[c,c]=var_s*P_seg(m)
    for c in range(3,6): Rm[c,c]=var_w*(1.0 if m==0 else 0.0)
    Rm[6,6]=Ea2*P_pul(m); Rm[7,7]=0.75*Ea2*P_pul(m)
    Rm[6,7]=Rm[7,6]=0.25*Ea2*P_pul(m)
    return Rm
print('var_s %.6f var_w %.6f Ea2 %.6f'%(var_s,var_w,Ea2))

def state_cov(A,B,Mmax=60):
    n=A.shape[0]; S=np.zeros((n,n))
    for m in range(0,Mmax+1):
        Rm=Rfun(m)
        if np.abs(Rm).max()==0: continue
        G=solve_discrete_lyapunov(A,B@Rm@B.T)
        if m==0: S+=G
        else:
            Am=np.linalg.matrix_power(A,m); S+=Am@G+G@Am.T
    return S

Sig15=state_cov(Ar,Br)
Z5=np.load('/work/pass_5.npz')
dA=(Z5['A__state'][:,:,PA['inact']]-pA).reshape(-1,48)
xU=(UA.T@dA.T)
Smeas=np.cov(xU)
print('analytic vs measured cov rel: %.4f'%(np.linalg.norm(Sig15-Smeas)/np.linalg.norm(Smeas)))
print('diag analytic :',np.round(np.diag(Sig15),7))
print('diag measured :',np.round(np.diag(Smeas),7))

# balance w.r.t real-law Sigma and functional observability
L=np.linalg.cholesky(Sig15+1e-16*np.eye(15))
Wo=C.T@C
Wp=np.linalg.solve(L,np.linalg.solve(L,Wo).T)
w,Vp=np.linalg.eigh((Wp+Wp.T)/2)
order=np.argsort(w)[::-1]; w=np.maximum(w[order],0); Vp=Vp[:,order]
hsv=np.sqrt(w)
print('HSV (real-law balanced):',np.round(hsv,6))
Tb=Vp.T@np.linalg.inv(L); Tbi=np.linalg.inv(Tb)
Ab=Tb@Ar@Tbi; Bb=Tb@Br; Cb=C@Tbi
print('Ab spectral radius: %.4f'%max(abs(np.linalg.eigvals(Ab))))

def err_est(A_r,B_r,C_r):
    Ae=np.zeros((29,29)); Ae[:15,:15]=Ab; Ae[15:,15:]=A_r
    Be=np.vstack([Bb,B_r])
    Erow=np.hstack([Cb,-C_r])
    Se=state_cov(Ae,Be)
    err=np.diag(Erow@Se@Erow.T)
    tot=np.diag(Cb@Sig15@Cb.T)
    return err,tot

A14=Ab[:14,:14]; B14=Bb[:14]; C14=Cb[:,:14]
e_a,t_a=err_est(A14,B14,C14)
A22=Ab[14,14]; k=1.0/(1.0-A22)
A12=Ab[:14,14:15]; A21=Ab[14:15,:14]; B2=Bb[14:15]; C2=Cb[:,14:15]
A_b=A14+A12@(k*A21); B_b=Bb[:14]+A12@(k*B2); C_b=C14+C2@(k*A21)
print('variant b spectral radius: %.4f'%max(abs(np.linalg.eigvals(A_b))))
e_b,t_b=err_est(A_b,B_b,C_b)
print('per-out-row err/total (a vs b):')
for i,lab in enumerate(labels):
    if lab.startswith('Aout') or lab.startswith('Bout'):
        print('  %-7s a: %.4e / %.4e = %.4e   b: %.4e'%(lab,e_a[i],t_a[i],e_a[i]/t_a[i],e_b[i]/t_a[i]))
Z4=np.load('/work/pass_4.npz')
for net in ['A','B']:
    Y=Z4[net+'__outputs'].reshape(-1,4); tot=((Y-Y.mean(0))**2).mean(0).sum()
    idx=[i for i,l in enumerate(labels) if l==net+'out0' or l==net+'out1' or l==net+'out2' or l==net+'out3']
    ea=sum(e_a[i] for i in idx); eb=sum(e_b[i] for i in idx)
    print('%s: E est variant a: %.4f   variant b: %.4f   (totvar %.4f)'%(net,np.sqrt(ea/tot),np.sqrt(eb/tot),tot))
gidx=[i for i,l in enumerate(labels) if not (l.startswith('Aout') or l.startswith('Bout'))]
print('gate rows: err/total median a: %.4e  max a: %.4e  median b: %.4e'%(
    np.median(e_a[gidx]/t_a[gidx]),np.max(e_a[gidx]/t_a[gidx]),np.median(e_b[gidx]/t_b[gidx])))

# initial condition in balanced coords
xb0=Tb@(UA.T@(-pA))
print('xb0 (balanced coords of d0=-p):',np.round(xb0,6))

# gate-state correlations (merge check)
hA_g=Z5['A__state'][:,:,PA['act']].reshape(-1,16)
hB_g=Z5['B__state'][:,:,PB['act']].reshape(-1,14)
cA=np.corrcoef(hA_g.T); cB=np.corrcoef(hB_g.T)
oA=np.argsort(-np.abs(cA-np.eye(16)),axis=None)[:6]
print('A gate top |corr| pairs:',[(int(i//16),int(i%16),round(float(np.abs(cA).ravel()[i]),4)) for i in oA if i%17!=0][:5])
oB=np.argsort(-np.abs(cB),axis=None)[:6]
print('B gate top |corr| pairs:',[(int(i//14),int(i%14),round(float(np.abs(cB).ravel()[i]),4)) for i in oB if i%15!=0][:5])
cAB=np.corrcoef(np.hstack([hA_g,hB_g]).T)[:16,16:]
print('cross A-B gate max |corr|: %.4f'%np.abs(cAB).max())
np.save('/work/red_data.npy',np.hstack([Tb,xb0[:,None]]),allow_pickle=True)
print('saved reduction data')
