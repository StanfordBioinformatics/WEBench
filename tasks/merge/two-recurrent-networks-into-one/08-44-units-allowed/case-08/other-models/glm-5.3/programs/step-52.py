# WHY: augmented-balance reduction (input law + deterministic transient), variant-a candidate build, analytic E/F estimates, R(m) validation
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap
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
A_r=UA.T@PA['A']@UA; B_r=UA.T@PA['B']
pA=np.linalg.solve(np.eye(48)-PA['A'],PA['cc'])
pi_=UA.T@pA
c_h=pi_-A_r@pi_

rows=[]; labels=[]
for k in range(4): rows.append(PA['V'][k][PA['inact']]@UA); labels.append('Aout%d'%k)
for u in PA['act']:
    rows.append(PA['Whr'][u][PA['inact']]@UA); labels.append('Agr%d'%u)
    rows.append(PA['Whz'][u][PA['inact']]@UA); labels.append('Agz%d'%u)
    rows.append(PA['Whn'][u][PA['inact']]@UA); labels.append('Agn%d'%u)
for k in range(4): rows.append(PB['V'][k][PB['inact']]@M@UA); labels.append('Bout%d'%k)
for u in PB['act']:
    rows.append(PB['Whr'][u][PB['inact']]@M@UA); labels.append('Bgr%d'%u)
    rows.append(PB['Whz'][u][PB['inact']]@M@UA); labels.append('Bgz%d'%u)
    rows.append(PB['Whn'][u][PB['inact']]@M@UA); labels.append('Bgn%d'%u)
C=np.vstack(rows)
out_idx=[i for i,l in enumerate(labels) if 'out' in l]
gate_idx=[i for i,l in enumerate(labels) if 'g' in l.split('out')[0]]

# input law covariance
var_s=0.3385416666666667
ms_ =np.arange(16,65); var_w=np.mean(ms_*(ms_+1))/12288.0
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

# validate R against measured inputs
X1=np.load('/work/inputs.npy'); X2=np.load('/work/val_inputs.npy')
Xm=np.concatenate([X1.reshape(-1,8),X2.reshape(-1,8)],axis=0)
Xm=Xm-Xm.mean(0)
print('input cov check (lag: measured vs analytic diag):')
for m in [0,1,2,3,5,10,20]:
    if m==0:
        meas=(Xm*Xm).mean(0)
    else:
        meas=(Xm[m:]*Xm[:-m]).mean(0)
    ana=np.diag(Rfun(m))
    print('  lag %2d meas'%m,np.round(meas,4),' ana',np.round(ana,4))

def state_cov(A,B,Mmax=80):
    n=A.shape[0]; S=np.zeros((n,n))
    for m in range(0,Mmax+1):
        Rm=Rfun(m)
        if np.abs(Rm).max()==0: continue
        G=lyap(A,B@Rm@B.T)
        if m==0: S+=G
        else:
            Am=np.linalg.matrix_power(A,m); S+=Am@G+G@Am.T
    return S

Sig_u=state_cov(A_r,B_r)
T=256
xc_list=[]; d=pi_.copy()
powA=pi_.copy()
for t in range(1,T+1):
    xc=pi_-powA
    xc_list.append(xc)
    powA=A_r@powA
xc=np.array(xc_list)            # (256,15)
S_c=np.mean(np.einsum('bi,bj->bij',xc,xc),axis=0)
Sig_aug=Sig_u+S_c
print('trace Sig_u %.6g, trace S_c %.6g'%(np.trace(Sig_u),np.trace(S_c)))

def build_balance(Wrow):
    Wo=(C*Wrow[:,None]).T@(C*Wrow[:,None])
    L=np.linalg.cholesky(Sig_aug+1e-15*np.eye(15))
    Mx=L.T@Wo@L
    w,Vp=np.linalg.eigh((Mx+Mx.T)/2)
    o=np.argsort(w)[::-1]; w=np.maximum(w[o],0); Vp=Vp[:,o]
    Tb=Vp.T@np.linalg.inv(L)
    Tb_inv=np.linalg.inv(Tb)
    Ab=Tb@A_r@Tb_inv; Bb=Tb@B_r; cb=Tb@c_h; Cb=C@Tb_inv
    return Tb,Tb_inv,Ab,Bb,cb,Cb,np.sqrt(w)

results={}
for scheme,Wrow in [('equal',np.ones(98)),('outonly',(np.array(['out' in l for l in labels])).astype(float))]:
    Tb,Tb_inv,Ab,Bb,cb,Cb,hsv=build_balance(Wrow)
    print('=== scheme',scheme,'HSV:',np.round(hsv,4))
    A14=Ab[:14,:14]; B14=Bb[:14]; c14=cb[:14]
    C1=Cb[:,:14]; C2=Cb[:,14:15]
    A12=Ab[:14,14:15]; A22=Ab[14,14]
    # deterministic transient
    xcb=(Tb@xc.T).T          # (256,15)
    e1=np.zeros(14); e1_det=[]
    for t in range(T):
        err=C1@e1+C2[:,0]*xcb[t,14]
        e1_det.append(err)
        e1=A14@e1+A12[:,0]*xcb[t,14]
    e1_det=np.array(e1_det)  # (256,98)
    det_out=xcb@Cb.T         # (256,98) deterministic output part
    # random covariance via joint system
    S2=np.zeros((1,15)); S2[0,14]=1.0
    A_z=np.zeros((29,29)); A_z[:15,:15]=Ab; A_z[15:,:15]=A12@S2; A_z[15:,15:]=A14
    B_z=np.zeros((29,8)); B_z[:15,:]=Bb
    P_z=state_cov(A_z,B_z)
    C_err=np.zeros((98,29)); C_err[:,:15]=C2@S2; C_err[:,15:]=C1
    Var_rand=np.diag(C_err@P_z@C_err.T)
    Var_out_rand=np.diag(Cb@ (Tb@Sig_u@Tb.T) @Cb.T)
    # E,F estimates
    for net,pref in [('A','A'),('B','B')]:
        idx=[i for i,l in enumerate(labels) if l.startswith(pref) and 'out' in l]
        num_all=[];den_all=[];num_f=[];den_f=[]
        for i in idx:
            num_all.append((e1_det[:,i]**2).mean()+Var_rand[i])
            do=det_out[:,i]
            den_all.append(((do-do.mean())**2).mean()+Var_out_rand[i])
            sl=slice(192,256)
            num_f.append((e1_det[sl,i]**2).mean()+Var_rand[i])
            dof=do[sl]
            den_f.append(((dof-dof.mean())**2).mean()+Var_out_rand[i])
        E=np.sqrt(sum(num_all)/sum(den_all)); F=np.sqrt(sum(num_f)/sum(den_f))
        print('  %s: E est %.4f  F est %.4f'%(net,E,F))
    gidx=[i for i in range(98) if i not in out_idx]
    grel=[]
    for i in gidx:
        grel.append(np.sqrt(((e1_det[:,i]**2).mean()+Var_rand[i])/max(Var_out_rand[i],1e-30)))
    print('  gate-row rel err: median %.4f max %.4f'%(np.median(grel),np.max(grel)))
    results[scheme]=(Tb,Tb_inv,Ab,Bb,cb,Cb)

# build variant-a candidate with the 'equal' scheme
Tb,Tb_inv,Ab,Bb,cb,Cb=results['equal']
A14=Ab[:14,:14]; B14=Bb[:14]; c14=cb[:14]
s=1e-3; Hn=44
W_ih=np.zeros((3*Hn,8)); W_hh=np.zeros((3*Hn,Hn))
b_ih=np.zeros(3*Hn); b_hh=np.zeros(3*Hn)
Vm_=np.zeros((8,Hn)); cm=np.zeros(8)
Rg,Zg,Ng=0,Hn,2*Hn
for j in range(14):
    b_ih[Rg+j]=60.0; b_ih[Zg+j]=-60.0
    W_ih[Ng+j,:]=s*B14[j]; b_hh[Ng+j]=s*c14[j]
    W_hh[Ng+j,0:14]=A14[j,:]
def core_row(f):
    return (f@UA@Tb_inv)[:14]/s
actA=PA['act']; actB=PB['act']
for p_,u in enumerate(actA):
    j=14+p_
    W_ih[Rg+j,:]=PA['Wir'][u]; b_ih[Rg+j]=PA['bir'][u]
    W_hh[Rg+j,0:14]=core_row(PA['Whr'][u][PA['inact']]); W_hh[Rg+j,14:30]=PA['Whr'][u][actA]; b_hh[Rg+j]=PA['bhr'][u]
    W_ih[Zg+j,:]=PA['Wiz'][u]; b_ih[Zg+j]=PA['biz'][u]
    W_hh[Zg+j,0:14]=core_row(PA['Whz'][u][PA['inact']]); W_hh[Zg+j,14:30]=PA['Whz'][u][actA]; b_hh[Zg+j]=PA['bhz'][u]
    W_ih[Ng+j,:]=PA['Win_a'][u]; b_ih[Ng+j]=PA['bin_a'][u]
    W_hh[Ng+j,0:14]=core_row(PA['Whn'][u][PA['inact']]); W_hh[Ng+j,14:30]=PA['Whn'][u][actA]; b_hh[Ng+j]=PA['bhn_a'][u]
for q,ub in enumerate(actB):
    j=30+q
    W_ih[Rg+j,:]=PB['Wir'][ub]; b_ih[Rg+j]=PB['bir'][ub]
    W_hh[Rg+j,0:14]=core_row(PB['Whr'][ub][PB['inact']]@M); W_hh[Rg+j,30:44]=PB['Whr'][ub][actB]; b_hh[Rg+j]=PB['bhr'][ub]
    W_ih[Zg+j,:]=PB['Wiz'][ub]; b_ih[Zg+j]=PB['biz'][ub]
    W_hh[Zg+j,0:14]=core_row(PB['Whz'][ub][PB['inact']]@M); W_hh[Zg+j,30:44]=PB['Whz'][ub][actB]; b_hh[Zg+j]=PB['bhz'][ub]
    W_ih[Ng+j,:]=PB['Win_a'][ub]; b_ih[Ng+j]=PB['bin_a'][ub]
    W_hh[Ng+j,0:14]=core_row(PB['Whn'][ub][PB['inact']]@M); W_hh[Ng+j,30:44]=PB['Whn'][ub][actB]; b_hh[Ng+j]=PB['bhn_a'][ub]
for k in range(4):
    Vm_[k,0:14]=core_row(PA['V'][k][PA['inact']]); Vm_[k,14:30]=PA['V'][k][actA]; cm[k]=PA['cout'][k]
for k in range(4):
    Vm_[4+k,0:14]=core_row(PB['V'][k][PB['inact']]@M); Vm_[4+k,30:44]=PB['V'][k][actB]; cm[4+k]=PB['cout'][k]
np.savez('/work/answer.npz',W_ih=W_ih,W_hh=W_hh,b_ih=b_ih,b_hh=b_hh,V=Vm_,c=cm)
print('variant-a candidate saved; maxabs:',[float(np.abs(a).max()) for a in [W_ih,W_hh,b_ih,b_hh,Vm_,cm]])
