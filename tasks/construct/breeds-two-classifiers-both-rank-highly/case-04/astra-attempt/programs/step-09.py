# WHY: Compare regularized weight-matrix alignments, scored only by coefficient reconstruction and class-direction geometry.
import numpy as np, sys
from scipy.linalg import cholesky
sys.path.insert(0,"/work")
from build_front import spatial_metric
from head_utils import pullback
w=np.load("/work/source_weights.npz");front=np.load("/work/front.npz")
aux=np.load("/work/front_aux.npz");cent=np.load("/work/all_centers.npz")
heads=np.load("/work/composed_heads.npz")
def project(A,dilation=1,pool=False,first=False):
    n,c,kh,kw=A.shape;ph=kh//2*dilation;pw=kw//2*dilation
    hh=(kh-1)*dilation+1+int(pool);ww=(kw-1)*dilation+1+int(pool)
    T=np.zeros((n,c,hh,ww))
    for dy,dx in ([(0,0),(0,1),(1,0),(1,1)] if pool else [(0,0)]):
        T[:,:,dy:dy+(kh-1)*dilation+1:dilation,dx:dx+(kw-1)*dilation+1:dilation]+=A/(4 if pool else 1)
    src=np.array([(i-ph,j-pw) for i in range(hh) for j in range(ww)])
    dst=np.array([(i,j) for i in [-1,0,1] for j in [-1,0,1]])
    P=spatial_metric(src,dst,first)@np.linalg.inv(spatial_metric(dst,dst,first)+1e-6*np.eye(9))
    return np.einsum("oip,pq->oiq",T.reshape(n,c,-1),P).reshape(n,c,3,3)
B4=np.zeros((96,96,3,3))
for g in range(4):B4[g*24:(g+1)*24,g*24:(g+1)*24]=w["t1_conv4_w"][g*24:(g+1)*24]
B4[np.arange(96),np.arange(96),1,1]+=1
base=np.broadcast_to((w["t1_fc2_w"]@(.5*w["t1_fc1_w"]))[:,:,None,None]/64,(10,128,8,8)).copy()
base=pullback(.5*base,w["t1_conv6_w"])
base=pullback(.5*base,w["t1_conv5_w"])
base=pullback(.85*base,B4)
s1=w["share_t1"].astype(int);s2=w["share_t2"].astype(int)
saved={}
for ridge in [.03,.15,.6]:
    Dp=np.eye(3);ms=np.zeros(3);mn=np.zeros(3)
    errs=[]
    for l in range(1,4):
        A=w[f"t1_conv{l}_w"];b=w[f"t1_conv{l}_b"]
        mo=cent[f"t1_conv{l}_center"]
        b=b+A.sum((2,3))@(ms-Dp@mn)
        A=np.einsum("oihw,ij->ojhw",A,Dp)
        A=project(A,2 if l==3 else 1,l==3,l==1)
        if l==3:b=b+.5*mo
        N=front[f"c{l}_w"];nb=front[f"c{l}_b"]
        pos=np.array([(i,j) for i in [-1,0,1] for j in [-1,0,1]])
        Cc=(.95*np.ones((3,3))+.05*np.eye(3)) if l==1 else np.diag(mn**2)
        L=np.kron(cholesky(Cc+1e-8*np.eye(len(mn)),lower=True),
                  cholesky(spatial_metric(pos,pos,l==1)+1e-5*np.eye(9),lower=True))
        F=np.column_stack((A.reshape(len(A),-1)@L,.25*(b+A.sum((2,3))@mn)))
        G=np.column_stack((N.reshape(len(N),-1)@L,.25*(nb+N.sum((2,3))@mn)))
        gram=G@G.T
        D=np.linalg.solve(gram+ridge*np.diag(np.diag(gram)+1e-8),(F@G.T).T).T
        errs.append(float(np.linalg.norm(F-D@G)/np.linalg.norm(F)))
        Dp=D;ms=mo;mn=aux[f"m{l}"]
    H=np.einsum("oihw,ij->ojhw",base,Dp);H-=H.mean(0)
    a=H[s1].reshape(8,-1);b=heads["t2"][s2].reshape(8,-1)
    cos=a@b.T/(np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))+1e-20)
    print("ridge",ridge,"coefficient errors",np.round(errs,3),
          "matched cosines",np.round(cos.diagonal(),3),
          "correct coefficient-neighbor count",int(np.sum(cos.argmax(1)==np.arange(8))))
    saved[str(ridge)]=H
np.savez("/work/t1_ridge_heads.npz",**saved)
