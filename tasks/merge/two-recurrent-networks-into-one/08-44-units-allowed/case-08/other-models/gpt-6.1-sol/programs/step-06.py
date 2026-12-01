# WHY: Construct three specified weight-only reductions and embed each with the unchanged 30 nonlinear units in a 44-unit GRU.
import numpy as np
from scipy.linalg import eigh, solve_discrete_lyapunov
D=np.load('/work/sources.npz'); K=np.load('/work/blocks.npz')
L=np.load('/work/linear_system.npz')
a,b=L['a'],L['b']
n=a.shape[0]
co=[]; vo=[]
off=0
for p in ['A','B']:
    core=K[p+'_core']; lin=K[p+'_lin']
    wh=D[p+'_W_hh'].reshape(3,64,64)
    cc=np.zeros((3*len(core),n))
    cc[:,off:off+len(lin)]=wh[:,core][:,:,lin].reshape(-1,len(lin))
    vv=np.zeros((4,n)); vv[:,off:off+len(lin)]=D[p+'_V'][:,lin]
    co.append(cc);vo.append(vv);off+=len(lin)
Craw=np.concatenate([co[0],vo[0],co[1],vo[1]])
Cscaled=np.concatenate([
    co[0]*np.repeat([0.25,0.5,1.0],len(K['A_core']))[:,None],vo[0],
    co[1]*np.repeat([0.25,0.5,1.0],len(K['B_core']))[:,None],vo[1]])
# Input-law covariance: stationary renewal controls, independent bounded noise,
# and the stationary covariance of 1--3-step pulses.
values=np.arange(-64,65)/64
vctrl=np.mean(values**2)
amps=np.arange(16,65)
vnoise=np.mean([np.mean((np.arange(-aa,aa+1)/64)**2) for aa in amps])
ap=np.arange(32,65)/64
vp=np.mean(ap**2); occupancy=2/25
R0=np.diag([vctrl]*3+[vnoise]*3+[occupancy*vp,0.75*occupancy*vp,1.0])
R0[6,7]=R0[7,6]=0.25*occupancy*vp
Qdrive=b@R0@b.T
apow=np.eye(n)
for lag in range(1,48):
    apow=apow@a
    R=np.zeros((9,9))
    rho=np.mean(np.maximum(np.arange(8,49)-lag,0))/28
    R[np.arange(3),np.arange(3)]=vctrl*rho
    if lag<=2:
        pr=np.mean(np.maximum(np.arange(1,4)-lag,0))/25
        R[6,6]=vp*pr; R[7,7]=0.75*vp*pr
        R[6,7]=R[7,6]=0.25*vp*pr
    cross=apow@b@R@b.T
    Qdrive+=cross+cross.T
Plaw=solve_discrete_lyapunov(a,Qdrive)
print("input-law variances:",np.diag(R0))
Pwhite=L['P']
Pxb=solve_discrete_lyapunov(a,b[:,:8]@b[:,:8].T)
print('b-only reachability eigenvalues',eigh((Pxb+Pxb.T)/2,eigvals_only=True)[-16:][::-1])
def balance(P,C):
    Q=solve_discrete_lyapunov(a.T,C.T@C)
    pe,pu=eigh((P+P.T)/2)
    ii=pe>pe.max()*1e-12
    R=pu[:,ii]*np.sqrt(pe[ii])
    ee,uu=eigh(R.T@Q@R)
    order=np.argsort(ee)[::-1]
    hsv=np.sqrt(np.maximum(ee[order],1e-30)); uu=uu[:,order]
    T=(R@uu)/np.sqrt(hsv)[None,:]
    S=np.sqrt(hsv)[:,None]*(uu.T@np.linalg.pinv(R))
    return T[:,:14],S[:14],hsv
def build(name,T,S):
    ar=S@a@T; br=S@b
    H=44; scale=1e-5
    wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
    bi=np.zeros((3,H)); bh=np.zeros((3,H))
    V=np.zeros((8,H)); c=np.concatenate([D['A_c'],D['B_c']])
    offset=0; loffset=0
    for j,p in enumerate(['A','B']):
        core=K[p+'_core']; lin=K[p+'_lin']; m=len(core)
        iw=D[p+'_W_ih'].reshape(3,64,8)
        hw=D[p+'_W_hh'].reshape(3,64,64)
        wi[:,offset:offset+m]=iw[:,core]
        bi[:,offset:offset+m]=D[p+'_b_ih'].reshape(3,64)[:,core]
        bh[:,offset:offset+m]=D[p+'_b_hh'].reshape(3,64)[:,core]
        wh[:,offset:offset+m,offset:offset+m]=hw[:,core][:,:,core]
        wh[:,offset:offset+m,30:]=hw[:,core][:,:,lin]@T[loffset:loffset+len(lin)]/scale
        V[j*4:j*4+4,offset:offset+m]=D[p+'_V'][:,core]
        V[j*4:j*4+4,30:]=D[p+'_V'][:,lin]@T[loffset:loffset+len(lin)]/scale
        offset+=m;loffset+=len(lin)
    wi[2,30:]=2*scale*br[:,:8]
    bi[2,30:]=2*scale*br[:,8]
    wh[2,30:,30:]=4*(ar-0.5*np.eye(14))
    np.savez('/work/'+name+'.npz',W_ih=wi.reshape(132,8),W_hh=wh.reshape(132,44),
             b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
    print(name,'max weight',max(np.max(np.abs(t)) for t in [wi,wh,bi,bh,V,c]),
          'linear spectral radius',max(abs(np.linalg.eigvals(ar))),
          'biorthogonality',np.linalg.norm(S@T-np.eye(14)))
    return ar,br
save={}
for name,P,C in [('bt_raw',Pwhite,Craw),('bt_scaled',Pwhite,Cscaled),('bt_law',Plaw,Cscaled)]:
    T,S,hsv=balance(P,C)
    print(name,'Hankel singular values',hsv)
    ar,br=build(name,T,S)
    save[name+'_T']=T;save[name+'_S']=S
    save[name+'_ar']=ar;save[name+'_br']=br;save[name+'_hsv']=hsv
np.savez('/work/reductions.npz',**save)
