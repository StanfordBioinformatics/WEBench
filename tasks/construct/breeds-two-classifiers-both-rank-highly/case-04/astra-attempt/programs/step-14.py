# WHY: Assemble the complete CNN from weight-derived coefficient templates and a fixed co-ranking surrogate.
from pathlib import Path
code=r'''
import numpy as np
from scipy.linalg import cholesky
from build_front import spatial_metric, sparse_decode
from head_utils import pullback

def project(A,dilation=1,pool=False,first=False):
    n,c,kh,kw=A.shape;ph=kh//2*dilation;pw=kw//2*dilation
    hh=(kh-1)*dilation+1+int(pool);ww=(kw-1)*dilation+1+int(pool)
    T=np.zeros((n,c,hh,ww))
    shifts=[(0,0),(0,1),(1,0),(1,1)] if pool else [(0,0)]
    for dy,dx in shifts:
        T[:,:,dy:dy+(kh-1)*dilation+1:dilation,dx:dx+(kw-1)*dilation+1:dilation]+=A/len(shifts)
    src=np.array([(i-ph,j-pw) for i in range(hh) for j in range(ww)])
    dst=np.array([(i,j) for i in [-1,0,1] for j in [-1,0,1]])
    P=spatial_metric(src,dst,first)@np.linalg.inv(spatial_metric(dst,dst,first)+1e-6*np.eye(9))
    return np.einsum("oip,pq->oiq",T.reshape(n,c,-1),P).reshape(n,c,3,3)

def main():
    w=np.load("/work/source_weights.npz")
    p=dict(np.load("/work/front.npz"));aux=np.load("/work/front_aux.npz")
    cent=np.load("/work/all_centers.npz")
    s1=w["share_t1"].astype(int);s2=w["share_t2"].astype(int)
    # Parameter alignment of T1 to the already fixed three-block front end.
    Dp=np.eye(3);ms=aux["input_center"].copy();mn=ms.copy()
    tdecode={}
    for l in range(1,4):
        A=w[f"t1_conv{l}_w"];b=w[f"t1_conv{l}_b"]
        mo=cent[f"t1_conv{l}_center"]
        b=b+A.sum((2,3))@(ms-Dp@mn)
        A=np.einsum("oihw,ij->ojhw",A,Dp);old=A.sum((2,3))
        A=project(A,2 if l==3 else 1,l==3,l==1)
        b=b+(old-A.sum((2,3)))@mn
        if l==3:b=b+.7*mo
        N=p[f"c{l}_w"];nb=p[f"c{l}_b"]
        pos=np.array([(i,j) for i in [-1,0,1] for j in [-1,0,1]])
        Cc=(.95*np.ones((3,3))+.05*np.eye(3)) if l==1 else np.diag(mn**2)
        L=np.kron(cholesky(Cc+1e-8*np.eye(len(mn)),lower=True),
                  cholesky(spatial_metric(pos,pos,l==1)+1e-5*np.eye(9),lower=True))
        F=np.column_stack((A.reshape(len(A),-1)@L,.25*(b+A.sum((2,3))@mn)))
        G=np.column_stack((N.reshape(len(N),-1)@L,.25*(nb+N.sum((2,3))@mn)))
        D=sparse_decode(F,G)
        print("final T1 tensor alignment",l,float(np.linalg.norm(F-D@G)/np.linalg.norm(F)))
        tdecode[f"D{l}"]=D
        Dp=D;ms=mo;mn=aux[f"m{l}"]
    m=aux["m3"];morig=cent["t2_b3_center"]

    # Uniform-attention, fixed-slope affine composition of T1's late weights.
    H1=np.broadcast_to((w["t1_fc2_w"]@(.5*w["t1_fc1_w"]))[:,:,None,None]/64,
                       (10,128,8,8)).copy()
    H1=pullback(.5*H1,w["t1_conv6_w"])
    H1=pullback(.5*H1,w["t1_conv5_w"])
    B1=np.zeros((96,96,3,3))
    for g in range(4):
        B1[g*24:(g+1)*24,g*24:(g+1)*24]=w["t1_conv4_w"][g*24:(g+1)*24]
    B1[np.arange(96),np.arange(96),1,1]+=1
    H1=pullback(.85*H1,B1)
    H1=np.einsum("oihw,ij->ojhw",H1,Dp);H1-=H1.mean(0)

    # Three pooling regions: whole map, central 6x6, and the complementary border.
    regions=np.zeros((3,8,8));regions[0]=1/64
    regions[1,1:7,1:7]=1/36
    regions[2]=1/28;regions[2,1:7,1:7]=0
    mixture=np.array([.5,.28125,.21875])
    assert np.allclose(np.einsum("r,rhw->hw",mixture,regions),1/64)
    B2=w["t2_b4_w"].copy();B2[np.arange(96),np.arange(96),1,1]+=1
    F=w["t2_fc_w"][:,:96]+3*w["t2_fc_w"][:,96:];F-=F.mean(0)
    bfc=w["t2_fc_b"]-w["t2_fc_b"].mean()
    H2=[];beta2=[]
    for region in regions:
        upstream=F[:,:,None,None]*region[None,None]
        raw=pullback(.85*upstream,B2)
        H2.append(np.einsum("oihw,ij->ojhw",raw,aux["D3"]))
        center=bfc+F@(.85*w["t2_b4_b"]+.275*morig)+np.einsum("oihw,i->o",raw,morig)
        # Fixed shrinkage of uncertain affine centering, retaining the original output bias.
        beta2.append(bfc+.5*(center-bfc))
    H2=np.array(H2);beta2=np.array(beta2)
    H2-=H2.mean(1,keepdims=True);beta2-=beta2.mean(1,keepdims=True)
    norm2=np.linalg.norm(H2[0]*m[None,:,None,None])
    gain=norm2/max(np.linalg.norm(H1*m[None,:,None,None]),1e-12)
    H1*=gain
    raw_beta1=gain*(w["t1_fc2_b"]-w["t1_fc2_b"].mean())

    # Shared labels anchor the two independently ordered heads.
    A=w["t1_fc2_w"]-w["t1_fc2_w"].mean(0)
    gram=A[s1]@A[s1].T
    exclusive=np.setdiff1d(np.arange(10),s1)
    R=A[exclusive]@A[s1].T@np.linalg.inv(gram+.02*np.trace(gram)/8*np.eye(8))
    proxy=np.zeros_like(H1);proxy_beta=np.zeros(10)
    proxy[s1]=H2[0,s2];proxy_beta[s1]=beta2[0,s2]
    proxy[exclusive]=np.einsum("ek,kihw->eihw",R,H2[0,s2])
    proxy_beta[exclusive]=R@beta2[0,s2]
    H1=.5*H1+.5*proxy;beta1=.5*raw_beta1+.5*proxy_beta
    H1-=H1.mean(0);beta1-=beta1.mean()
    scale=norm2/max(np.linalg.norm(H1*m[None,:,None,None]),1e-12)
    H1*=scale;beta1*=scale

    # Hidden readout units: 30 regional T2 scores, 10 T1 proxy scores, 8 disagreement hinges.
    T=np.zeros((48,48,8,8));beta=np.zeros(48)
    f2=np.zeros((8,48));alpha=.18
    for j in range(10):
        for r in range(3):
            i=3*j+r
            T[i]=H2[r,j];beta[i]=beta2[r,j]
            f2[:,i]=-.5*alpha*mixture[r]
            for k in range(8):
                if s2[k]==j:f2[k,i]+=mixture[r]
        T[30+j]=H1[j];beta[30+j]=beta1[j]
        f2[:,30+j]=-.5*alpha
    for k in range(8):
        T[40+k]=H2[0,s2[k]]-H1[s1[k]]
        beta[40+k]=beta2[0,s2[k]]-beta1[s1[k]]
        f2[k,40+k]=-1

    # A 16-dimensional channel subspace: one positive common direction plus 15 principal directions.
    M=np.moveaxis(T,1,-1).reshape(48*64,48)*m[None,:]
    usage=np.repeat(np.maximum(np.linalg.norm(f2,axis=0),.02),64)
    Mw=M*usage[:,None]
    common=np.ones(48)/np.sqrt(48)
    residual=Mw-(Mw@common)[:,None]*common[None]
    _,sing,V=np.linalg.svd(residual,full_matrices=False)
    V=V[:15]
    # Remove numerical common-direction leakage, then orthonormalize.
    V-=np.outer(V@common,common)
    V=np.linalg.qr(V.T)[0].T
    C=np.vstack((common,V))
    shift=np.maximum(0,np.max(-V/common[None,:],axis=1))+1e-10
    cone=C.copy();cone[1:]+=shift[:,None]*common[None]
    assert cone.min()>-1e-12
    p["c4_w"]=(np.maximum(cone,0)/m[None,:])[:,:,None,None]
    p["c4_b"]=np.zeros(16)
    coordinates=np.einsum("oihw,i,ki->okhw",T,m,C)
    dense=coordinates.copy()
    dense[:,0]-=np.einsum("k,okhw->ohw",shift,coordinates[:,1:])
    reconstructed=np.einsum("okhw,ki,i->oihw",coordinates,C,1/m)
    p["f1_w"]=dense.reshape(48,1024)
    p["f1_b"]=beta-np.einsum("oihw,i->o",reconstructed,m)
    p["f2_w"]=f2;p["f2_b"]=np.zeros(8)
    num=np.linalg.norm((np.moveaxis(reconstructed-T,1,-1).reshape(48*64,48)*m)*usage[:,None])
    print("readout channel-projection relative coefficient error",num/np.linalg.norm(Mw))
    print("c4 nonnegative minimum/maximum",p["c4_w"].min(),p["c4_w"].max())
    print("f1 coefficient/bias maxima",np.max(np.abs(p["f1_w"])),np.max(np.abs(p["f1_b"])))
    a=H1[s1].reshape(8,-1);b=H2[0,s2].reshape(8,-1)
    print("blended shared-head coefficient cosines",
          np.sum(a*b,1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)))
    keys=["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b","c4_w","c4_b",
          "f1_w","f1_b","f2_w","f2_b"]
    p={k:np.asarray(p[k],dtype=np.float64) for k in keys}
    assert all(np.isfinite(x).all() for x in p.values())
    print("number of parameters",sum(x.size for x in p.values()))
    np.savez("/work/answer.npz",**p)
    np.savez("/work/final_head_coefficients.npz",templates=T,reconstructed=reconstructed,
             centers=beta,t1=H1,t2=H2,decoder=tdecode["D3"],mixture=mixture)
if __name__=="__main__":
    main()
'''
Path("/work/build_answer.py").write_text(code)
import sys
sys.path.insert(0,"/work")
exec(compile(code,"/work/build_answer.py","exec"),{"__name__":"__main__"})
