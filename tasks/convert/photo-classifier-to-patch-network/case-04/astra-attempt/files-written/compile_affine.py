
import numpy as np
from scipy.special import ndtr

def norm_moment(b, sd):
    sd=np.maximum(sd,1e-12)
    z=b/sd
    return sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)+b*ndtr(z)

def sqrt_psd(C):
    d,U=np.linalg.eigh((C+C.T)/2)
    return (U*np.sqrt(np.maximum(d,1e-10)))@U.T

def merge_weights(a,b,V,C,metric,target,label,K):
    preserved_linear=K+.5*(V@a)
    # Positive-homogeneous normalization of augmented incoming weight vectors.
    L=sqrt_psd(C)
    h=np.column_stack([a@L,b])
    n=np.maximum(np.linalg.norm(h,axis=1),1e-14)
    a=a/n[:,None];b=b/n;V=V*n[None,:]
    h=h/n[:,None]
    total_bound=0.
    initial_scale=np.linalg.norm(metric@V,axis=0).sum()
    origins=[{i} for i in range(len(b))]
    costs=[]
    flips=0
    while len(b)>target:
        outnorm=np.maximum(np.linalg.norm(metric@V,axis=0),1e-14)
        cosine=np.clip(h@h.T,-1,1)
        denom=outnorm[:,None]+outnorm[None,:]
        cost=2*outnorm[:,None]*outnorm[None,:]/denom*np.sqrt(np.maximum(2-2*np.abs(cosine),0))
        cost[np.tril_indices(len(b))]=np.inf
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        if cosine[i,j]<0:
            K=K+np.outer(V[:,j],a[j])
            a[j]*=-1;b[j]*=-1;h[j]*=-1
            flips+=1
        wi,wj=outnorm[i],outnorm[j]
        ai=(wi*a[i]+wj*a[j])/(wi+wj)
        bi=(wi*b[i]+wj*b[j])/(wi+wj)
        hi=np.r_[ai@L,bi]
        ni=max(np.linalg.norm(hi),1e-14)
        vi=(V[:,i]+V[:,j])*ni
        total_bound+=cost[i,j];costs.append(float(cost[i,j]))
        origins[i]|=origins[j]
        a[i]=ai/ni;b[i]=bi/ni;h[i]=hi/ni;V[:,i]=vi
        keep=np.arange(len(b))!=j
        a=a[keep];b=b[keep];h=h[keep];V=V[:,keep]
        origins.pop(j)
    print(label,"units",len(b),"relative accumulated merge bound",round(total_bound/initial_scale,6),
          "largest cluster",max(map(len,origins)),
          "cost range",np.round([min(costs),max(costs)],6))
    K=preserved_linear-.5*(V@a)
    print(label,"exact sign flips",flips,
          "absolute-part relative bound",round(.5*total_bound/initial_scale,6))
    return a,b,V,K

def build():
    W=np.load("/work/source_weights.npz")
    S=np.load("/work/weight_scales.npz")
    H=np.load("/work/folding_geometry.npz")
    D=np.load("/work/local_design.npz")
    a=D["a"].copy();b=D["b"].copy()
    B2=D["B2"]; B3=D["B3"]; C=D["C"]; Lc=D["Lc"]
    d2=D["d2"]; d3=D["d3"].copy()
    # Max-pooling's common-shift derivative cannot exceed one.
    shrink=np.minimum(1.,.95/np.maximum(d3,1e-12))
    a[64:]*=shrink[:,None];b[64:]*=shrink;d3*=shrink
    A={i:S[f"A{i}"] for i in range(2,7)}
    T=A[6]@(.5*A[5])@(.78*(np.eye(96)+A[4]))
    L3=d3[:,None]*B3
    V=np.hstack([T@(d3[:,None]*A[3]),T])
    K=-T@L3
    metric=np.vstack([D["J"],.1*np.eye(128)])
    _,sv,Vh=np.linalg.svd(metric@K@Lc,full_matrices=False)
    energy=np.cumsum(sv*sv)/sum(sv*sv)
    rank=min(12,max(8,int(np.searchsorted(energy,.9995)+1)))
    projection=Vh[:rank]
    linear_in=projection@np.linalg.inv(Lc)
    linear_out=K@Lc@projection.T
    nkeep=128-2*rank
    print("local rank",rank,"energy",float(energy[rank-1]))
    a,b,V,K=merge_weights(a,b,V,C,metric,nkeep,"local",K)
    _,sv,Vh=np.linalg.svd(metric@K@Lc,full_matrices=False)
    projection=Vh[:rank]
    linear_in=projection@np.linalg.inv(Lc)
    linear_out=K@Lc@projection.T
    print("signed local retained linear energy",float(np.sum(sv[:rank]**2)/np.sum(sv**2)),
          "discarded weighted Frobenius norm",float(np.linalg.norm(sv[rank:])))
    M0=np.vstack([a,linear_in,-linear_in])
    b0=np.r_[b,np.zeros(2*rank)]
    Q=np.hstack([V,linear_out,-linear_out])
    muM=norm_moment(b0,np.sqrt(np.maximum(np.diag(M0@C@M0.T),0)))
    M=M0
    m=b0-M@D["mut"]

    # Two-stage residual expansion of pooled conv6 and the source head.
    F=W["fc1_w"]
    Cout=W["fc2_w"]-W["fc2_w"].mean(axis=0)
    bout=W["fc2_b"]-W["fc2_b"].mean()
    df=H["df"]; mug6=H["mug6"]; mf=H["mf"]
    V6=(Cout*df)@F
    ag=np.vstack([.5*np.eye(128),.5*F])
    bg=np.r_[mug6,mf]
    Vg=np.hstack([V6,Cout])
    Kg=-.5*V6
    Cg=.6*H["K6"]
    oldmean=norm_moment(bg,np.sqrt(np.maximum(np.diag(ag@Cg@ag.T),0)))
    oldshift=Vg@oldmean
    Ug,sg,Vhg=np.linalg.svd(Kg,full_matrices=False)
    rg=int(np.sum(sg>1e-10*sg[0]))
    lin_g_in=Vhg[:rg]
    lin_g_out=Ug[:,:rg]*sg[:rg]
    ng=128-2*rg
    ag,bg,Vg,Kg=merge_weights(ag,bg,Vg,Cg,np.eye(8),ng,"global",Kg)
    Ug,sg,Vhg=np.linalg.svd(Kg,full_matrices=False)
    lin_g_in=Vhg[:rg]
    lin_g_out=Ug[:,:rg]*sg[:rg]
    print("global linear residual",float(np.linalg.norm(sg[rg:])))
    newmean=norm_moment(bg,np.sqrt(np.maximum(np.diag(ag@Cg@ag.T),0)))
    global_in=np.vstack([ag,lin_g_in,-lin_g_in])
    global_b=np.r_[bg,np.zeros(2*rg)]
    O=np.hstack([Vg,lin_g_out,-lin_g_out])
    G=global_in@Q
    gb=global_b-G@muM
    ob=bout-V6@mug6+oldshift-Vg@newmean

    ans=dict(E=H["E"],P=np.tile(W["conv1_b"],(64,4)),
             M=M,m=m,G=G,gb=gb,O=O,ob=ob)
    shapes=dict(E=(128,192),P=(64,128),M=(128,128),m=(128,),
                G=(128,128),gb=(128,),O=(8,128),ob=(8,))
    for k in ans:
        ans[k]=np.array(ans[k],dtype=np.float64)
        assert ans[k].shape==shapes[k] and np.isfinite(ans[k]).all()
        print(k,ans[k].shape,"norm",round(np.linalg.norm(ans[k]),5),
              "maxabs",round(np.abs(ans[k]).max(),5))
    np.savez("/work/answer_affine.npz",**ans)
    np.savez("/work/compiler_details_affine.npz",Q=Q,muM=muM,local_linear_in=linear_in,
             local_linear_out=linear_out,global_input=global_in,global_bias=global_b)
    print("parameter count",sum(x.size for x in ans.values()))
if __name__=="__main__":
    build()
