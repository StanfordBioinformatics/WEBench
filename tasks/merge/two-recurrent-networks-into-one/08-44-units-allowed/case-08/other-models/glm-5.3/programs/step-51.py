# WHY: correct per-row truncation error indicators for variants a and b in real-law balanced coordinates
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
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
    C=Whn[np.ix_(inact,inact)]
    A=np.diag(zc)+np.diag(1-zc)@np.diag(rc)@C
    B=np.diag(1-zc)@Wi[2*H:][inact]
    cc=np.diag(1-zc)@(bi[2*H:][inact]+rc*bh[2*H:][inact])
    return dict(act=act,inact=inact,A=A,B=B,cc=cc,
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

# analytic input-law covariance
var_s=0.3385416666666667
ms=np.arange(16,65); var_w=np.mean(ms*(ms+1))/12288.0
Ea2=(2.0/66)*(1.0/4096)*(sum(k*k for k in range(32,65)))
def P_seg(m):
    L=np.arange(8,49); return np.mean(np.maximum(L-m,0))/28.0
def P_pul(m):
    d=np.array([1.,2.,3.]); return np.mean(np.maximum(d-m,0))/25.0
def Rfun(m):
    Rm=np.zeros((8,8))
    for c in range(3): Rm[c,c]=var_s*P_seg(m)
    for c in range(3,6): Rm[c,c]=var_w*(1.0 if m==0 else 0.0)
    Rm[6,6]=Ea2*P_pul(m); Rm[7,7]=0.75*Ea2*P_pul(m)
    Rm[6,7]=Rm[7,6]=0.25*Ea2*P_pul(m)
    return Rm
def state_cov(A,B,Mmax=80):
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
print('trace Sig15: %.6g'%np.trace(Sig15))

L=np.linalg.cholesky(Sig15+1e-14*np.eye(15))
Wo=C.T@C
Wp=np.linalg.solve(L,np.linalg.solve(L,Wo).T)
w,Vp=np.linalg.eigh((Wp+Wp.T)/2)
order=np.argsort(w)[::-1]; w=np.maximum(w[order],0); Vp=Vp[:,order]
print('hsv:',np.round(np.sqrt(w),2))
Tb=Vp.T@np.linalg.inv(L); Tbi=np.linalg.inv(Tb)
Ab=Tb@Ar@Tbi; Bb=Tb@Br; Cb=C@Tbi
xb0=Tb@(UA.T@(-pA))
print('Ab diagonal:',np.round(np.diag(Ab),4))
print('xb0:',np.round(xb0,4))
print('||Cb rows|| (output rows):')
out_idx=[i for i,l in enumerate(labels) if l.endswith('out0') or l.endswith('out1') or l.endswith('out2') or l.endswith('out3')]
for i in out_idx:
    print('  %-7s ||row||=%.4g  Cb[i,14]^2=%.4g  rel err (variant a)=%.4g'%(
        labels[i],np.linalg.norm(Cb[i])**2,Cb[i,14]**2,Cb[i,14]**2/np.linalg.norm(Cb[i])**2))
# variant b: quasi-static elimination
A22=Ab[14,14]; k=1.0/(1.0-A22)
A12=Ab[:14,14:15]; A21=Ab[14:15,:14]; B2=Bb[14:15]; C2=Cb[:,14:15]
A_b=Ab[:14,:14]+A12@(k*A21); B_b=Bb[:14]+A12@(k*B2); C_b=Cb[:,:14]+C2@(k*A21)
# variant b error: delta y = C_b e1 + C2*(x2 - k A21 x1) ; e1(t+1)=A_b e1 - A12 k (x2(t+1)-x2(t))
# estimate steady-state with measured x from pass 5
Z5=np.load('/work/pass_5.npz')
dA=(Z5['A__state'][:,:,PA['inact']]-pA).reshape(-1,48)
xb=(Tb@(UA.T@dA.T)).T   # (N,15)
xb=xb.reshape(4,255,15) if False else xb.reshape(4,256,15) if False else None
# careful: dA was reshaped from (4,256,48)
dA3=Z5['A__state'][:,:,PA['inact']]-pA[None,None,:]
xb3=np.einsum('ij,btj->bti',Tb@UA.T,dA3)   # (4,256,15)
X=np.load('/work/val_inputs.npy')
yA=Z5['A__outputs']; yB=Z5['B__state']
yBout=None
Z4=np.load('/work/pass_4.npz')
YA=Z4['A__outputs']; YB=Z4['B__outputs']
varA=((YA-YA.reshape(-1,4).mean(0))**2).sum()/YA.size*4  # per-sample total over 4 chans? keep simple below
totA=((YA.reshape(-1,4)-YA.reshape(-1,4).mean(0))**2).mean(0).sum()
totB=((YB.reshape(-1,4)-YB.reshape(-1,4).mean(0))**2).mean(0).sum()
print('totA %.4f totB %.4f'%(totA,totB))

def err_series(variant):
    # returns per-output error series (4,255,8) approx
    n=4; T=256
    err=np.zeros((n,T-1,98))
    if variant=='a':
        e1=np.zeros((n,14))
        for t in range(T-1):
            x2=xb3[:,t+1,14:15]
            x1=xb3[:,t+1,:14]
            # output error uses e1 (state error) and x2
            err[:,t,:]=Cb[:,:14]@e1.T + C2.T*0  # placeholder replaced below
            err[:,t,:]=np.einsum('ij,bj->bi',Cb[:,:14],e1)+np.einsum('ij,bj->bi',Cb[:,14:],xb3[:,t+1,14:])
            e1=e1@Ab[:14,:14].T+np.einsum('ij,bj->bi',A12,np.zeros((n,1)))*0
            e1=e1@Ab[:14,:14].T+ (xb3[:,t,14:15]@A12.T)
    else:
        e1=np.zeros((n,14))
        for t in range(T-1):
            # delta y = C_b e1 + C2 (x2 - k A21 x1)
            x1=xb3[:,t,:14]; x2=xb3[:,t,14:15]
            d2=x2-np.einsum('ij,bj->bi',k*A21,x1)
            err[:,t,:]=np.einsum('ij,bj->bi',C_b,e1)+np.einsum('ij,bj->bi',C2,d2)
            # e1 update: e1 <- A_b e1 - A12 k (x2(t+1)-x2(t))
            dx2=xb3[:,t+1,14:15]-x2
            e1=np.einsum('ij,bj->bi',A_b,e1)-np.einsum('ij,bj->bi',A12*k,dx2)
    return err
for variant in ['a','b']:
    err=err_series(variant)   # (4,255,98)
    eA=(err[:,:,out_idx[:4]]**2).mean(axis=(0,1)).sum()
    eB=(err[:,:,out_idx[4:]]**2).mean(axis=(0,1)).sum()
    print('variant %s: predicted E_A=%.4f  E_B=%.4f'%(variant,np.sqrt(eA/totA),np.sqrt(eB/totB)))
    gidx=[i for i in range(98) if i not in out_idx]
    g=(err[:,:,gidx]**2).mean(axis=(0,1))
    print('   gate rows err mean %.4g max %.4g'%(g.mean(),g.max()))
np.save('/work/bal_data.npy',np.vstack([Tb,xb0[None,:]]))
print('saved')
