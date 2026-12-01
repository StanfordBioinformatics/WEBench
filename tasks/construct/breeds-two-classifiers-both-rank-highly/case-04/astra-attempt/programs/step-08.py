# WHY: Align T1 parameter tensors to the fixed compressed basis and compare composed classifier coefficient directions.
import sys, numpy as np
from scipy.optimize import lsq_linear
from scipy.linalg import cholesky
sys.path.insert(0,"/work")
from build_front import spatial_metric, sparse_decode
w=np.load("/work/source_weights.npz")
front=np.load("/work/front.npz");aux=np.load("/work/front_aux.npz")
centers=dict(np.load("/work/weight_centers.npz"))

def grouped_full(A):
    B=np.zeros((96,96,3,3))
    for g in range(4):B[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
    return B
B4=grouped_full(w["t1_conv4_w"])
for name,A,b in [
    ("t1_conv3_center",B4,w["t1_conv4_b"]),
    ("t1_conv4_center",w["t1_conv5_w"],w["t1_conv5_b"]),
    ("t1_conv5_center",w["t1_conv6_w"],w["t1_conv6_b"])]:
    S=A.sum((2,3));sr=S.sum(1)
    scalar=max(.05,-sr@b/(sr@sr))
    lam=.15*np.linalg.norm(S)**2/S.shape[1]
    m=lsq_linear(np.vstack([S,np.sqrt(lam)*np.eye(S.shape[1])]),
                 np.r_[-b,np.full(S.shape[1],np.sqrt(lam)*scalar)],
                 bounds=(scalar*.25,scalar*2)).x
    centers[name]=m
    print(name,"center quantiles",np.quantile(m,[0,.5,1]))
np.savez("/work/all_centers.npz",**centers)

def project(A,dilation=1,pool=False,first=False):
    n,c,kh,kw=A.shape
    ph=(kh//2)*dilation;pw=(kw//2)*dilation
    hh=(kh-1)*dilation+1+int(pool);ww=(kw-1)*dilation+1+int(pool)
    T=np.zeros((n,c,hh,ww))
    if pool:
        for dy,dx in [(0,0),(0,1),(1,0),(1,1)]:
            T[:,:,dy:dy+hh-1:dilation,dx:dx+ww-1:dilation]+=A/4
    else:T[:,:,::dilation,::dilation]=A
    src=np.array([(i-ph,j-pw) for i in range(hh) for j in range(ww)])
    dst=np.array([(i,j) for i in [-1,0,1] for j in [-1,0,1]])
    P=spatial_metric(src,dst,first)@np.linalg.inv(spatial_metric(dst,dst,first)+1e-6*np.eye(9))
    return np.einsum("oip,pq->oiq",T.reshape(n,c,-1),P).reshape(n,c,3,3)

Dp=np.eye(3);ms=np.zeros(3);mn=np.zeros(3)
taux={}
for l in range(1,4):
    A=w[f"t1_conv{l}_w"];b=w[f"t1_conv{l}_b"]
    mo=centers[f"t1_conv{l}_center"]
    b=b+A.sum((2,3))@(ms-Dp@mn)
    A=np.einsum("oihw,ij->ojhw",A,Dp)
    A=project(A,dilation=2 if l==3 else 1,pool=l==3,first=l==1)
    if l==3:b=b+.5*mo
    dest=front[f"c{l}_w"];db=front[f"c{l}_b"]
    pos=np.array([(i,j) for i in [-1,0,1] for j in [-1,0,1]])
    Cs=spatial_metric(pos,pos,l==1)+1e-5*np.eye(9)
    Cc=(.95*np.ones((3,3))+.05*np.eye(3)) if l==1 else np.diag(mn**2)
    L=np.kron(cholesky(Cc+1e-8*np.eye(len(mn)),lower=True),cholesky(Cs,lower=True))
    # Lower weight for the affine coefficient: activation thresholds differ between architectures.
    F=np.column_stack((A.reshape(len(A),-1)@L,.25*(b+A.sum((2,3))@mn)))
    G=np.column_stack((dest.reshape(len(dest),-1)@L,.25*(db+dest.sum((2,3))@mn)))
    D=sparse_decode(F,G)
    rel=np.linalg.norm(F-D@G,axis=1)/np.maximum(np.linalg.norm(F,axis=1),1e-12)
    print("T1 alignment layer",l,"coefficient-error quantiles",np.quantile(rel,[0,.5,1]))
    taux[f"D{l}"]=D
    Dp=D;ms=mo;mn=aux[f"m{l}"]
np.savez("/work/t1_alignment.npz",**taux)

# Pull classifier coefficient tensors backward through a convolution; this composes weights, not activations.
def pullback(H,K):
    O,C,h,ww=H.shape
    c=K.shape[1];kh,kw=K.shape[2:];ph=kh//2;pw=kw//2
    R=np.zeros((O,c,h,ww))
    for a in range(kh):
        for b in range(kw):
            dy=a-ph;dx=b-pw
            oy0=max(0,-dy);oy1=min(h,h-dy)
            ox0=max(0,-dx);ox1=min(ww,ww-dx)
            R[:,:,oy0+dy:oy1+dy,ox0+dx:ox1+dx]+=np.einsum(
                "ochw,ci->oihw",H[:,:,oy0:oy1,ox0:ox1],K[:,:,a,b],optimize=True)
    return R
np.save("/work/placeholder.npy",np.array([0.])) # Non-input bookkeeping only.
H1=np.broadcast_to((w["t1_fc2_w"]@(.5*w["t1_fc1_w"]))[:,:,None,None]/64,(10,128,8,8)).copy()
H1=pullback(.5*H1,w["t1_conv6_w"])
H1=pullback(.5*H1,w["t1_conv5_w"])
B4[np.arange(96),np.arange(96),1,1]+=1
H1=pullback(.85*H1,B4)
H1=np.einsum("oihw,ij->ojhw",H1,taux["D3"])
F=w["t2_fc_w"][:,:96]+3*w["t2_fc_w"][:,96:]
B=w["t2_b4_w"].copy();B[np.arange(96),np.arange(96),1,1]+=1
H2=np.broadcast_to(F[:,:,None,None]/64,(10,96,8,8)).copy()
H2=pullback(.85*H2,B)
H2=np.einsum("oihw,ij->ojhw",H2,aux["D3"])
H1-=H1.mean(0);H2-=H2.mean(0)
s1=w["share_t1"].astype(int);s2=w["share_t2"].astype(int)
a=H1[s1].reshape(8,-1);b=H2[s2].reshape(8,-1)
cos=a@b.T/(np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))+1e-20)
print("shared cross-source coefficient cosine matrix",np.round(cos,3))
np.savez("/work/composed_heads.npz",t1=H1,t2=H2)
# Save the coefficient-composition routine for the final builder.
from pathlib import Path
Path("/work/head_utils.py").write_text('import numpy as np\n'+
'''def pullback(H,K):
    O,C,h,ww=H.shape
    c=K.shape[1];kh,kw=K.shape[2:];ph=kh//2;pw=kw//2
    R=np.zeros((O,c,h,ww))
    for a in range(kh):
        for b in range(kw):
            dy=a-ph;dx=b-pw
            oy0=max(0,-dy);oy1=min(h,h-dy)
            ox0=max(0,-dx);ox1=min(ww,ww-dx)
            R[:,:,oy0+dy:oy1+dy,ox0+dx:ox1+dx]+=np.einsum(
                "ochw,ci->oihw",H[:,:,oy0:oy1,ox0:ox1],K[:,:,a,b],optimize=True)
    return R
''')
