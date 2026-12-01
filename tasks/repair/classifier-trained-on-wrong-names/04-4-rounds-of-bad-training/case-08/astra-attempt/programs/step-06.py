# WHY: Construct weight-only analytic repairs and compare their geometry, not their network behavior.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"].copy(); a=W["fc1_b"].copy(); B=W["fc2_w"].copy(); b=W["fc2_b"].copy()
Q=np.load("/work/head_geometry.npz")["Q"]
r=Q[2:5].sum(0)/np.sqrt(3)
other=np.concatenate([Q[:2],(Q[2:3]-Q[3:4])/np.sqrt(2),(Q[2:3]+Q[3:4]-2*Q[4:5])/np.sqrt(6),Q[5:]])
C=other@B
z=B.mean(0); s=A.mean(1); c=r@B
X=np.column_stack([np.ones(128),z])
coef=np.linalg.lstsq(X,c,rcond=None)[0]
cbase=c-X@coef
def orthcols(X):
    u,sv,v=np.linalg.svd(X,full_matrices=False)
    return u[:,sv>sv[0]*1e-10]
def residual(v,T):
    return v-T@(T.T@v)
def write_edit(path,Anew,anew,Bnew,bnew):
    DA=np.column_stack([Anew-A,anew-a]); DB=np.column_stack([Bnew-B,bnew-b])
    out={}
    for i,M in [(1,DA),(2,DB)]:
        u,sv,vt=np.linalg.svd(M,full_matrices=False)
        out[f"U{i}"]=(u[:,:12]*np.sqrt(sv[:12])).astype(np.float64)
        out[f"V{i}"]=(vt[:12].T*np.sqrt(sv[:12])).astype(np.float64)
    np.savez(path,**out)
for name,condition in [("joint",X),("conditional_joint",np.column_stack([X,C.T]))]:
    T=orthcols(condition)
    cr=residual(cbase,T); sr=residual(s,T)
    cross=cr@sr
    rho=cross/np.linalg.norm(cr)/np.linalg.norm(sr)
    beta=1/(1+np.sqrt(1-rho*rho))
    dc=-beta*cross/(sr@sr)*sr
    ds=-beta*cross/(cr@cr)*cr
    cnew=cbase+dc
    Anew=A+ds[:,None]
    anew=a+ds
    Bnew=B+np.outer(r,cnew-c)
    bnew=b-r*(np.array([1,b.mean()])@coef)
    write_edit("/work/"+name+".npz",Anew,anew,Bnew,bnew)
    print("\n",name,"coef",coef,"rho",rho,"beta",beta)
    print("residual c,s norms",np.linalg.norm(cr),np.linalg.norm(sr))
    print("dc norm",np.linalg.norm(dc),"fc1 edit norm",np.linalg.norm(ds)*np.sqrt(129))
    print("new c norm/mean",np.linalg.norm(cnew),cnew.mean(),"new s std",np.std(s+ds))
    print("other class delta Amean",(C@ds))
    print("new target/source B contrasts norms",np.linalg.norm(Q[2:5]@Bnew,axis=1))
    print("new source/source B contrasts norms",np.linalg.norm(Q[5:]@Bnew,axis=1))
    print("new class basis B A rowmeans",(Q@Bnew@Anew).mean(1))
    print("new class basis B A norms",np.linalg.norm(Q@Bnew@Anew,axis=1))
    print("Anew top singular",np.linalg.svd(Anew,compute_uv=False)[:10])
    print("Bnew row means",Bnew.mean(1))
    print("Bnew norms",np.linalg.norm(Bnew-B),"Anew edit max",np.max(abs(ds)))
    print("new residual cross",residual(cnew,T)@residual(s+ds,T))
# Store construction parameters for reproducibility.
np.savez("/work/joint_design_stats.npz",r=r,other=other,offset_coefficients=coef)
