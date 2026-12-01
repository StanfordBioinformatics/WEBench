# WHY: Implement and verify gradients for a coupled weight-tensor objective.
# All tensors being compared are kernels, channel maps, and affine weight coefficients.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
code=r'''
import numpy as np
from scipy.optimize import minimize
import json,time
ST=np.load('/work/joint_weight_state.npz')
NET=np.load('/work/joint_initial.npz')
EPS=1.e-12
LM=.5; LN=1.; LB=.5; LQ=.3; LK=.10; LA=.05
LAY={}
SHAPES={};SLICES={};parts=[];bounds=[]

def add(name,a,box=(None,None)):
    a=np.asarray(a,dtype=float)
    start=sum(p.size for p in parts)
    SLICES[name]=slice(start,start+a.size)
    SHAPES[name]=a.shape
    parts.append(a.ravel().copy())
    bounds.extend([box]*a.size)

def mat_chol(a):
    return np.linalg.cholesky((a+a.T)*.5+np.eye(len(a))*max(np.trace(a)/len(a),1.e-12)*1.e-9)

for l in range(1,7):
    C=ST[f'C{l}']; R=ST[f'R{l}']; H=ST[f'H{l}']
    Lc=mat_chol(C); Lr=mat_chol(R)
    ms=ST[f'ms{l}'];mt=ST[f'mt{l}']; nt=ST[f'nt{l}'];A0=ST[f'A{l}']
    nr,nc=A0.shape
    amult=mt[:,None]/ms[None,:]
    B0=A0/amult
    if l<6: add(f'B{l}',B0,(0.,max(3.,float(B0.max())*1.1)))
    Tsp=ST[f'T{l}']@Lr
    if l==1:
        raw=NET['stem_w'].reshape(16,3,9)
        X0=np.einsum('ois,ij->ojs',raw@Lr,Lc,optimize=True).reshape(16,-1)
        add('X1',X0)
        lcorr=Lc
    else:
        P=NET[f'pw{l-1}_w'][:,:,0,0]
        D=NET[f'dw{l-1}_w'].reshape(len(P.T),9)
        scale=np.sqrt(np.diag(C))
        lcorr=Lc/scale[:,None]
        J=P*scale[None,:]
        V=D@Lr
        X0=np.einsum('ois,ij->ojs',J[:,:,None]*V[None,:,:],lcorr,optimize=True).reshape(nc,-1)
        add(f'J{l}',J);add(f'V{l}',V)
    add(f'p{l}',ST[f'p{l}'])
    prev=np.eye(3) if l==1 else ST[f'A{l-1}']
    F0=np.einsum('ois,ij->ojs',Tsp,prev@Lc,optimize=True).reshape(nr,-1)
    h=np.diag(H).copy()
    normden=float(np.sum(h*nt*nt))+EPS
    den=float(np.sum(F0*(H@F0)))+EPS
    qden=float(np.sum(h*np.sum(F0*F0,axis=1)))+EPS
    meanden=float(np.sum(h*mt*mt))+EPS
    Hs=A0.T@H@A0
    regden=float(np.sum(X0*(Hs@X0)))+EPS
    LAY[l]=dict(C=C,R=R,H=H,h=h,Lc=Lc,Lr=Lr,lcorr=lcorr,Tsp=Tsp,
                amult=amult,A0=A0,B0=B0,nr=nr,nc=nc,ms=ms,mt=mt,nt=nt,
                X0=X0,F0=F0,den=den,qden=qden,normden=normden,meanden=meanden,
                Hs=Hs,regden=regden,pt=ST[f'bt{l}'],p0=ST[f'p{l}'],
                ft=ST[f'ft{l}'])
THETA0=np.concatenate(parts)

def unpack(t):
    return {k:t[s].reshape(SHAPES[k]) for k,s in SLICES.items()}

def outer_product_terms(F,X,A,h):
    nf=np.sqrt(np.sum(F*F,axis=1)+EPS)
    nx=np.sqrt(np.sum(X*X,axis=1)+EPS)
    FX=F@X.T; XX=X@X.T
    Kx=XX*XX/np.outer(nx,nx)
    cross=FX*FX/np.outer(nf,nx)
    M=A.T@(h[:,None]*A)
    N=A.T*h[None,:]
    val=np.sum(h*nf*nf)-2*np.sum(h[:,None]*A*cross)+np.sum(M*Kx)
    ga=2*h[:,None]*(A@Kx-cross)
    sx=((M*XX)/nx[None,:])@X-((N*FX.T)/nf[None,:])@F
    gx=4*sx/nx[:,None]-2*(np.sum(sx*X,axis=1)/nx**3)[:,None]*X
    sf=h[:,None]*(nf[:,None]*F-((A*FX)/nx[None,:])@X)
    gf=4*sf/nf[:,None]-2*(np.sum(sf*F,axis=1)/nf**3)[:,None]*F
    return float(val),gf,gx,ga

COUNTER=0
LAST={}
def coefficient_objective(theta,details=False):
    global COUNTER,LAST
    v=unpack(theta)
    A={0:np.eye(3),6:np.eye(128)}
    for l in range(1,6): A[l]=v[f'B{l}']*LAY[l]['amult']
    dA={l:np.zeros_like(A[l]) for l in range(1,6)}
    grad={k:np.zeros_like(a) for k,a in v.items()}
    cost=0.;records=[]
    for l in range(1,7):
        d=LAY[l];nr=d['nr'];nc=d['nc'];H=d['H'];h=d['h']
        F=np.einsum('ois,ij->ojs',d['Tsp'],A[l-1]@d['Lc'],optimize=True).reshape(nr,-1)
        if l==1: X=v['X1']
        else:
            J=v[f'J{l}'];V=v[f'V{l}']
            X=np.einsum('ois,ij->ojs',J[:,:,None]*V[None,:,:],d['lcorr'],
                        optimize=True).reshape(nc,-1)
        residual=F-A[l]@X
        wh=H@residual
        linear=float(np.sum(residual*wh)/d['den'])
        gF=2*wh/d['den']
        gX=-A[l].T@gF
        ga=-gF@X.T
        val=linear

        # Norm coherence compares norms of filter coefficient rows.
        nx=np.sqrt(np.sum(X*X,axis=1)+EPS)
        rn=A[l]@nx-d['nt']
        nv=float(np.sum(h*rn*rn)/d['normden'])
        val+=LN*nv
        gn=2*LN*h*rn/d['normden']
        ga+=gn[:,None]*nx[None,:]
        gX+=(A[l].T@gn/nx)[:,None]*X

        # Match affine centering coefficients obtained from source weights.
        rm=A[l]@d['ms']-d['mt']
        mv=float(np.sum(h*rm*rm)/d['meanden'])
        val+=LM*mv
        ga+=(2*LM*h*rm/d['meanden'])[:,None]*d['ms'][None,:]

        p=v[f'p{l}'];rp=A[l]@p-d['pt']
        bv=float(rp@(H@rp)/d['normden'])
        val+=LB*bv
        gp=2*LB*(H@rp)/d['normden']
        ga+=gp[:,None]*p[None,:]
        grad[f'p{l}']+=A[l].T@gp

        qv,qf,qx,qa=outer_product_terms(F,X,A[l],h)
        qv/=d['qden']
        val+=LQ*qv
        gF+=LQ*qf/d['qden']
        gX+=LQ*qx/d['qden']
        ga+=LQ*qa/d['qden']

        # Trust-region regularizers on the existing tensor construction.
        dx=X-d['X0']
        rv=float(np.sum(dx*(d['Hs']@dx))/d['regden'])
        val+=LK*rv
        gX+=2*LK*(d['Hs']@dx)/d['regden']
        dp=p-d['p0']
        val+=.02*float(dp@(d['Hs']@dp))/d['normden']
        grad[f'p{l}']+=.04*(d['Hs']@dp)/d['normden']
        if l<6:
            db=v[f'B{l}']-d['B0']
            val+=LA*np.sum(db*db)/nr
            grad[f'B{l}']+=2*LA*db/nr
            dA[l]+=ga

        # Differentiate tensor multiplication by the preceding channel map.
        if l>1:
            gf3=gF.reshape(nr,d['Lc'].shape[0],9)
            z=np.einsum('ois,ojs->ij',d['Tsp'],gf3,optimize=True)
            dA[l-1]+=z@d['Lc'].T
        if l==1:
            grad['X1']+=gX
        else:
            gx3=gX.reshape(nc,d['Lc'].shape[0],9)
            unmix=np.einsum('ojs,ij->ois',gx3,d['lcorr'],optimize=True)
            grad[f'J{l}']+=np.sum(unmix*V[None,:,:],axis=2)
            grad[f'V{l}']+=np.sum(unmix*J[:,:,None],axis=0)
        cost+=val
        records.append(dict(layer=l,linear=linear,norm=nv,mean=mv,bias=bv,
                            quadratic=qv,drift=rv))
    for l in range(1,6): grad[f'B{l}']+=dA[l]*LAY[l]['amult']
    g=np.empty_like(theta)
    for k,s in SLICES.items():g[s]=grad[k].ravel()
    COUNTER+=1
    LAST={'cost':float(cost),'layers':records,'evaluations':COUNTER}
    if details:return float(cost),g,records
    return float(cost),g

def write_network(theta,path):
    v=unpack(theta)
    out={k:NET[k].copy() for k in NET.files}
    d=LAY[1]
    x=v['X1'].reshape(16,3,9)
    raw=np.einsum('ojs,ji->ois',x,np.linalg.inv(d['Lc']),optimize=True)
    raw=raw@np.linalg.inv(d['Lr'])
    out['stem_w']=raw.reshape(16,3,3,3)
    out['stem_b']=v['p1'].copy()
    for l in range(2,7):
        d=LAY[l];k=l-1
        P=v[f'J{l}']/np.sqrt(np.diag(d['C']))[None,:]
        D=v[f'V{l}']@np.linalg.inv(d['Lr'])
        raw=P[:,:,None]*D[None,:,:]
        pre=v[f'p{l}']
        bias=pre-np.einsum('ois,s,i->o',raw,d['ft'],ST[f'ms{l-1}'],optimize=True)
        out[f'pw{k}_w']=P[:,:,None,None]
        out[f'pw{k}_b']=bias
        out[f'dw{k}_w']=D.reshape(len(D),1,3,3)
        out[f'dw{k}_b']=np.zeros(len(D))
    assert sum(a.size for a in out.values())==33436
    assert all(np.isfinite(a).all() for a in out.values())
    np.savez(path,**{k:np.asarray(a,dtype=np.float64) for k,a in out.items()})
'''
open('/work/joint_refine.py','w').write(code)
ns={}
exec(compile(code,'/work/joint_refine.py','exec'),ns)
x=ns['THETA0']; fun=ns['coefficient_objective']
val,grad,rec=fun(x,True)
print('Initial coupled coefficient objective',val,'variables',len(x))
print('Initial per-layer terms',rec)
# Finite differences of the coefficient objective, not a neural-network evaluation.
for key in ['B1','X1','B2','J2','V2','p2','B4','J5','V6']:
    sl=ns['SLICES'][key]
    local=grad[sl]
    idx=sl.start+int(np.argmax(np.abs(local)))
    h=1.e-5*max(1.,abs(x[idx]))
    xp=x.copy();xm=x.copy();xp[idx]+=h;xm[idx]-=h
    numerical=(fun(xp)[0]-fun(xm)[0])/(2*h)
    print(key,'analytic',float(grad[idx]),'finite difference',float(numerical),
          'relative error',float(abs(grad[idx]-numerical)/(1+abs(numerical))))
ns['write_network'](x,'/work/joint_roundtrip.npz')
a=np.load('/work/joint_initial.npz');b=np.load('/work/joint_roundtrip.npz')
print('Coefficient serialization roundtrip max error',
      max(float(np.max(np.abs(a[k]-b[k]))) for k in a.files))
