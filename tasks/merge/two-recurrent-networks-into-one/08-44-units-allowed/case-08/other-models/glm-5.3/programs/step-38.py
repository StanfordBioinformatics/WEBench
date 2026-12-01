# WHY: compute cross-source gate-unit feature distances, Hankel singular values of the reduced core, dropped-dimension error estimates, and functional-dependence tests
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)
from scipy.linalg import solve_discrete_lyapunov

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
    return dict(act=act,inact=inact,rc=rc,zc=zc,A=A,B=B,cc=cc,C=C,
                Win=Wi[2*H:][inact],bin_c=bi[2*H:][inact],bhn_c=bh[2*H:][inact],
                Whr=Whr,Whz=Whz,Whn=Whn,Wir=Wi[:H],Wiz=Wi[H:2*H],Win_a=Wi[2*H:],
                bir=bi[:H],biz=bi[H:2*H],bin_a=bi[2*H:],
                bhr=bh[:H],bhz=bh[H:2*H],bhn_a=bh[2*H:],V=V,cout=cout)

PA=prep('A'); PB=prep('B')
Z2=np.load('/work/pass_2.npz')
X=np.load('/work/inputs.npy')

KA=np.hstack([np.linalg.matrix_power(PA['A'],k)@PA['B'] for k in range(26)])
KB=np.hstack([np.linalg.matrix_power(PB['A'],k)@PB['B'] for k in range(26)])
M,_,_,_=np.linalg.lstsq(KA.T,KB.T,rcond=None); M=M.T
UA=np.linalg.svd(KA)[0][:,:15]
pA=np.linalg.solve(np.eye(48)-PA['A'],PA['cc'])
pB=np.linalg.solve(np.eye(50)-PB['A'],PB['cc'])

# 1) gate-unit feature vectors (transported to common core coordinates)
def featvec(net,P,u):
    rows={'r':P['Whr'][u][P['inact']],'z':P['Whz'][u][P['inact']],'n':P['Whn'][u][P['inact']]}
    out={}
    if net=='A':
        for g in 'rzn':
            out['core_'+g]=rows[g]@UA; out['const_'+g]=np.array([rows[g]@pA])
    else:
        for g in 'rzn':
            out['core_'+g]=(rows[g]@M)@UA; out['const_'+g]=np.array([rows[g]@pB])
    out['Wir']=P['Wir'][u]; out['Wiz']=P['Wiz'][u]; out['Win']=P['Win_a'][u]
    for k in ['bir','biz','bin_a','bhr','bhz','bhn_a']:
        out[k]=np.array([P[k][u]])
    return np.concatenate([out[q] for q in ['Wir','Wiz','Win','core_r','core_z','core_n','const_r','const_z','const_n','bir','biz','bin_a','bhr','bhz','bhn_a']])

FA=np.array([featvec('A',PA,u) for u in PA['act']])
FB=np.array([featvec('B',PB,u) for u in PB['act']])
scal=np.maximum(np.abs(FA).max(0),np.abs(FB).max(0)); scal[scal==0]=1
FAn=FA/scal; FBn=FB/scal
Dab=np.linalg.norm(FAn[:,None,:]-FBn[None,:,:],axis=2)
print('cross-source gate-unit distance matrix:')
print(np.round(Dab,3))
for net,F,P in [('A',FAn,PA),('B',FBn,PB)]:
    D=np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2)
    np.fill_diagonal(D,np.inf)
    print(net,'within-source min pairwise distance: %.4f'%D.min())

# 2) Hankel singular values of reduced core w.r.t. needed functionals
rows=[]; labels=[]
rows.append(PA['V'][:,PA['inact']]); labels+=['Aout']*4
for u in PA['act']:
    rows.append(PA['Whr'][u][PA['inact']][None,:]); labels+=['Agate_r']
    rows.append(PA['Whz'][u][PA['inact']][None,:]); labels+=['Agate_z']
    rows.append(PA['Whn'][u][PA['inact']][None,:]); labels+=['Agate_n']
rows.append(PB['V'][:,PB['inact']]@M); labels+=['Bout']*4
for u in PB['act']:
    rows.append((PB['Whr'][u][PB['inact']]@M)[None,:]); labels+=['Bgate_r']
    rows.append((PB['Whz'][u][PB['inact']]@M)[None,:]); labels+=['Bgate_z']
    rows.append((PB['Whn'][u][PB['inact']]@M)[None,:]); labels+=['Bgate_n']
Cfunc=np.vstack(rows)          # 98 x 48
Ar=UA.T@PA['A']@UA; Br=UA.T@PA['B']; Cr=Cfunc@UA   # 15-d
Wc=solve_discrete_lyapunov(Ar,Br@Br.T)
Wo=solve_discrete_lyapunov(Ar.T,Cr.T@Cr)
hsv=np.sqrt(np.abs(np.linalg.eigvals(Wc@Wo)))
print('Hankel singular values:',np.round(np.sort(hsv)[::-1],6))

# 3) functional-dependence tests on measured states
hA_core=Z2['A__state'][:,:,PA['inact']].reshape(-1,48)
hA_gate=Z2['A__state'][:,:,PA['act']].reshape(-1,16)
hB_core=Z2['B__state'][:,:,PB['inact']].reshape(-1,50)
hB_gate=Z2['B__state'][:,:,PB['act']].reshape(-1,14)
Xf=X.reshape(-1,8)
ones=np.ones((Xf.shape[0],1))
# test: B gate states from [A gate states, A core, x, 1]
Fm=np.hstack([hA_gate,hA_core,Xf,ones])
coef,_,_,_=np.linalg.lstsq(Fm,hB_gate,rcond=None)
res=np.linalg.norm(Fm@coef-hB_gate)/np.linalg.norm(hB_gate)
print('B gate states from A gate+core+x: rel resid %.3e'%res)
Fm2=np.hstack([hB_gate,hA_core,Xf,ones])
coef2,_,_,_=np.linalg.lstsq(Fm2,hA_gate,rcond=None)
res2=np.linalg.norm(Fm2@coef2-hA_gate)/np.linalg.norm(hA_gate)
print('A gate states from B gate+A core+x: rel resid %.3e'%res2)

# 4) direct error from dropping the weakest core direction (measured states)
d=hA_core-pA
Udq,sd,_=np.linalg.svd(d,full_matrices=False)
print('measured core deviation sv[:16]:',np.round(sd[:16],6))
V15=Udq[:,:15]
# check alignment with controllable basis
print('align V15 vs UA: %.3e'%(np.linalg.norm(UA-V15@ (V15.T@UA))/np.linalg.norm(UA)))
for keep in [14,13]:
    Vk=Udq[:,:keep]
    hrec=pA+Vk@(Vk.T@d)
    ferr=Cfunc@hA_core-Cfunc@hrec
    tot=np.linalg.norm(Cfunc@hA_core)
    print('drop to %d dims: functional rel err %.3e ; state rel err %.3e'%(
        keep,np.linalg.norm(ferr)/tot,np.linalg.norm(hrec-hA_core)/np.linalg.norm(hA_core)))
