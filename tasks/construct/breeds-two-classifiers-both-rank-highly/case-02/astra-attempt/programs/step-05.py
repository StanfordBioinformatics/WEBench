# WHY: Build and measure weight-tensor compression only, preserving algebraic offsets and kernel norms.
import numpy as np
from scipy.optimize import nnls
from pathlib import Path

code = r'''
import numpy as np
from scipy.optimize import nnls
from scipy.optimize import linear_sum_assignment

def center_rows(w):
    return w-w.mean(axis=0,keepdims=True)

def project_first(w):
    L=np.diag([1.,2.,2.,2.,1.])-np.diag(np.ones(4),1)-np.diag(np.ones(4),-1)
    E=np.eye(5)[:,1:4]
    Q=np.linalg.matrix_power(np.linalg.inv(np.eye(5)+.5*L),2)
    T=E.T@Q@E
    P=np.linalg.solve(T,E.T@Q)
    a=np.linalg.solve(T,np.ones(3))
    P+=np.outer(a/a.sum(),np.ones(5)-P.sum(0))
    return np.einsum("ai,ocij,bj->ocab",P,w,P)

def representatives(F, k, importance):
    R=F.copy()
    ids=[]
    for _ in range(k):
        score=np.sum(R*R,axis=1)*importance**2
        score[ids]=-1
        j=int(np.argmax(score)); ids.append(j)
        v=R[j].copy()
        v/=max(np.linalg.norm(v),1e-14)
        # Two orthogonalization sweeps reduce numerical residuals.
        R-=np.outer(R@v,v)
        R-=np.outer(R@v,v)
    return np.array(ids,dtype=int)

def positive_reconstruction(F,V):
    A=np.vstack([nnls(V.T,x,maxiter=20*len(V))[0] for x in F])
    return A

def compress_rows(w,b,mu,muin,k,importance):
    F=(w*muin[None,:,None,None]).reshape(len(w),-1)
    # Include the centered affine intercept as an additional weight coordinate.
    bc=b+w.sum((2,3))@muin
    F=np.c_[F,.35*bc]
    ids=representatives(F,k,importance)
    A=positive_reconstruction(F,F[ids])
    A[ids]=np.eye(k)
    err=np.linalg.norm((F-A@F[ids])*importance[:,None])/np.linalg.norm(F*importance[:,None])
    return w[ids].copy(),b[ids].copy(),mu[ids].copy(),A,ids,err

def contract_input(w,b,A,mu,mu_small):
    out=np.einsum("oihw,ij->ojhw",w,A)
    norm0=np.linalg.norm((w*mu[None,:,None,None]).reshape(len(w),-1),axis=1)
    norm1=np.linalg.norm((out*mu_small[None,:,None,None]).reshape(len(w),-1),axis=1)
    gain=np.clip(norm0/np.maximum(norm1,1e-12),.8,1.5)
    out*=gain[:,None,None,None]
    bout=b+w.sum((2,3))@mu-out.sum((2,3))@mu_small
    return out,bout,gain

def head_alignment(z,H):
    a=center_rows(z["t1_fc2_w"])
    a*=np.linalg.norm(H)/np.linalg.norm(a)
    b=H.copy()
    s1=z["share_t1"].astype(int); s2=z["share_t2"].astype(int)
    x1=np.array(sorted(set(range(10))-set(s1)))
    x2=np.array(sorted(set(range(10))-set(s2)))
    def gram(v):
        vv=v/np.linalg.norm(v,axis=1,keepdims=True)
        return vv@vv.T
    g1=gram(a); g2=gram(b)
    cost=np.sum((g1[x1][:,s1,None]-g2[x2][:,s2].T[None,:,:])**2,axis=1)
    # cost indexes source1-exclusive rows, source2-exclusive columns.
    r,c=linear_sum_assignment(cost)
    order=np.empty(10,dtype=int); order[s1]=s2; order[x1[r]]=x2[c]
    U,S,Vt=np.linalg.svd(a.T@b[order],full_matrices=False)
    keep=S>S[0]*1e-10
    aligned=a@U[:,keep]@Vt[keep]
    D=aligned@np.linalg.pinv(b,rcond=1e-10)
    scale=np.linalg.norm(H)/np.linalg.norm(center_rows(z["t1_fc2_w"]))
    b1=center_rows(z["t1_fc2_b"][:,None])[:,0]*scale
    b2=center_rows(z["t2_fc_b"][:,None])[:,0]
    return D,b1-D@b2,order

def cluster_prototypes(M,H,k,seed):
    # Incoming and outgoing weight directions jointly define neuron proximity.
    norms=np.linalg.norm(M,axis=1)
    X=M/np.maximum(norms[:,None],1e-12)
    hn=np.linalg.norm(H,axis=0)
    Y=(H/np.maximum(hn[None,:],1e-12)).T
    feat=np.c_[X,.45*Y]
    imp=(hn*norms)**2
    rng=np.random.default_rng(seed)
    centers=[int(np.argmax(imp))]
    dist=np.sum((feat-feat[centers[0]])**2,axis=1)
    for _ in range(1,k):
        weights=imp*dist
        weights[centers]=0
        j=int(rng.choice(len(M),p=weights/weights.sum()))
        centers.append(j)
        dist=np.minimum(dist,np.sum((feat-feat[j])**2,axis=1))
    Cfeat=feat[centers].copy()
    labels=np.zeros(len(M),int)
    for _ in range(60):
        dist=np.sum((feat[:,None,:]-Cfeat[None,:,:])**2,axis=2)
        new=dist.argmin(1)
        for j in range(k):
            ix=np.where(new==j)[0]
            if len(ix)==0:
                q=int(np.argmax(imp*dist.min(1)))
                new[q]=j
                ix=np.array([q])
            Cfeat[j]=np.average(feat[ix],axis=0,weights=imp[ix])
        if np.array_equal(new,labels):
            break
        labels=new
    C=np.zeros((k,len(M)))
    for j in range(k):
        ix=np.where(labels==j)[0]
        # A convex combination of normalized incoming directions.
        weights=imp[ix]
        C[j,ix]=weights/weights.sum()/np.maximum(norms[ix],1e-12)
    P=C@M
    pn=np.linalg.norm(P,axis=1)
    C/=pn[:,None]; P/=pn[:,None]
    A=positive_reconstruction(M,P)
    return C,P,A,labels
'''
Path("/work/weight_design.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from weight_design import *

z=np.load("/work/source_weights.npz")
uv=np.load("/work/affine_vectors.npz")
mus=[uv["t2_1"],uv["t2_2"],uv["t2_3"]]
fc=center_rows(z["t2_fc_w"])
H=fc[:,:96]+2.5*fc[:,96:]
sal4=np.linalg.norm(H,axis=0)
r4=z["t2_b4_w"].copy()
r4[np.arange(96),np.arange(96),1,1]+=1
sal3=np.sqrt(np.einsum("oihw,o->i",r4*r4,sal4**2))
sal2=np.sqrt(np.einsum("oihw,o->i",z["t2_b3_w"]**2,sal3**2))
sal1=np.sqrt(np.einsum("oihw,o->i",z["t2_b2_w"]**2,sal2**2))

saved={}
w=project_first(z["t2_b1_w"]); b=z["t2_b1_b"].copy()
muin=np.ones(3)
for j,(k,sal,mu) in enumerate(zip([16,32,48],[sal1,sal2,sal3],mus),1):
    if j>1:
        w,b,gain=contract_input(z[f"t2_b{j}_w"],z[f"t2_b{j}_b"],A,muold,muin)
        print("layer",j,"norm-preserving gains",np.quantile(gain,[0,.25,.5,.75,1]))
    cw,cb,muc,A,ids,err=compress_rows(w,b,mu,muin,k,sal)
    saved[f"c{j}_w"]=cw
    saved[f"c{j}_b"]=cb+.70*muc
    saved[f"A{j}"]=A; saved[f"ids{j}"]=ids; saved[f"mu{j}"]=muc
    print("layer",j,"selected",ids,"relative weighted tensor error",err)
    muold=mu; muin=muc

# Spatial collapse uses the exact mean fraction of valid kernel placements on an 8x8 grid.
coverage=np.outer([7/8,1,7/8],[7/8,1,7/8])
B=np.einsum("oihw,hw->oi",z["t2_b4_w"],coverage)+np.eye(96)
V=B@A
gain=np.clip(np.linalg.norm(B*mus[2],axis=1)/
             np.maximum(np.linalg.norm(V*muin,axis=1),1e-12),.8,1.5)
V*=gain[:,None]
bb=z["t2_b4_b"]+B@mus[2]-V@muin
M=np.c_[V*muin,bb]
saved.update(V4=V,beta4=bb,M4=M,H=H,fc_centered=fc,B4=B)
D,db,order=head_alignment(z,H)
saved.update(D=D,db=db,class_order=order)
print("exclusive/shared geometry mapping T1->T2",order)
print("alignment row norms",np.linalg.norm(D,axis=1))
print("residual norm gains",np.quantile(gain,[0,.25,.5,.75,1]))
np.savez("/work/compressed_prefix.npz",**saved)

for seed in range(8):
    C,P,A4,labels=cluster_prototypes(M,H,16,seed)
    R=M-A4@P
    e=np.linalg.norm(R*sal4[:,None])/np.linalg.norm(M*sal4[:,None])
    ep=np.linalg.norm(H@R)/np.linalg.norm(H@M)
    print("prototype seed",seed,"incoming-weight error",e,"linear-head-path error",ep,
          "cluster sizes",np.bincount(labels,minlength=16))
    np.savez(f"/work/prototypes_{seed}.npz",C=C,P=P,A=A4,labels=labels,
             objective=e*e+.5*ep*ep, incoming_error=e, path_error=ep)
