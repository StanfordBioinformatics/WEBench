# WHY: Compare channel reconstructions in polynomial weight-Gram metrics, weighted by source coefficient tensors.
from pathlib import Path
addition=r'''
def adjoint_stride2(A,w,hin,win):
    r,co,H,W=A.shape
    out=np.zeros((r,w.shape[1],hin,win))
    kh,kw=w.shape[2:]
    for iy in range(kh):
        dy=iy-kh//2
        lo=max(0,int(np.ceil(-dy/2)))
        hi=min(H,int(np.ceil((hin-dy)/2)))
        if hi<=lo: continue
        yo=slice(lo,hi); yi=slice(2*lo+dy,2*hi+dy,2)
        for ix in range(kw):
            dx=ix-kw//2
            lx=max(0,int(np.ceil(-dx/2)))
            hx=min(W,int(np.ceil((win-dx)/2)))
            if hx<=lx: continue
            xo=slice(lx,hx); xi=slice(2*lx+dx,2*hx+dx,2)
            out[:,:,yi,xi]+=np.einsum("rohw,oi->rihw",A[:,:,yo,xo],w[:,:,iy,ix],optimize=True)
    return out

def coefficient_metric_separable(A,H,ell):
    R=psdroot(H)
    F=np.einsum("ab,bihw->aihw",R,A,optimize=True)
    sy=np.arange(A.shape[2])
    sx=np.arange(A.shape[3])
    Ry=psdroot(np.exp(-np.abs(sy[:,None]-sy[None,:])/ell))
    Rx=psdroot(np.exp(-np.abs(sx[:,None]-sx[None,:])/ell))
    F=np.einsum("aihw,hj,wk->aijk",F,Ry,Rx,optimize=True)
    F=F.transpose(1,0,2,3).reshape(A.shape[1],-1)
    return F@F.T

def source_front_metrics(g):
    vd=g["V"]*g["DH"]
    H=vd.T@vd+np.diag(np.sum(g["V"]**2,axis=0)*g["DH"]*(1-g["DH"]))
    A=adjoint(pool_coeff(Z["fc1_w"]*g["D6"]),Z["conv6_w"])
    A=adjoint(A*.5,Z["conv5_w"])
    A*=g["D4"][None,:,None,None]
    A3=adjoint(A,g["R4"])
    Q3=coefficient_metric_separable(A3,H,1.5)
    unpool=np.repeat(np.repeat(A3,2,axis=2),2,axis=3)*.8/4
    wd=np.zeros((96,64,5,5)); wd[:,:,::2,::2]=Z["conv3_w"]
    A2=adjoint(unpool,wd)
    Q2=coefficient_metric_separable(A2,H,1.5)
    A1=adjoint_stride2(A2*.5,Z["conv2_w"],32,32)
    Q1=coefficient_metric_separable(A1,H,1.5)
    result={}
    for l,Q in [(1,Q1),(2,Q2),(3,Q3)]:
        local=np.diag(g[f"I{l}"]**2)
        Q=.5*Q/np.trace(Q)+.5*local/np.trace(local)
        result[f"Q{l}"]=Q
    return result

def global_front(g,Q):
    ids=[]; Ps=[]
    for l,count in [(1,16),(2,32),(3,48)]:
        ii,P,R=weighted_subset(g[f"C{l}"],Q[f"Q{l}"],count)
        ids.append(ii); Ps.append(P)
    i1,i2,i3=ids; P1,P2,P3=Ps
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    w1=project(Z["conv1_w"],ell=2)
    Gp=gram(w1,rgb,ell=2)
    w1*=np.clip(np.sqrt(np.diag(g["G1"])/np.maximum(np.diag(Gp),1e-12)),.65,2)[:,None,None,None]
    b1=Z["conv1_b"]-(2/3)*dc(w1,64).sum(1)
    w2=project(np.einsum("oihw,ij->ojhw",Z["conv2_w"],P1,optimize=True))
    Gp=gram(w2,g["C1"][np.ix_(i1,i1)])
    w2*=np.clip(np.sqrt(np.diag(g["G2"])/np.maximum(np.diag(Gp),1e-12)),.65,2)[:,None,None,None]
    mu2=dc(Z["conv2_w"],32)@g["m1"]+Z["conv2_b"]
    b2=mu2-dc(w2,32)@g["m1"][i1]
    wp,pp=poolkernel(Z["conv3_w"])
    w3=project(np.einsum("oihw,ij->ojhw",wp,P2,optimize=True),pos=pp)
    Gp=gram(w3,g["C2"][np.ix_(i2,i2)])
    w3*=np.clip(np.sqrt(np.diag(g["G3"])/np.maximum(np.diag(Gp),1e-12)),.65,2)[:,None,None,None]
    Gp=gram(w3,g["C2"][np.ix_(i2,i2)])
    mu3=g["m3"]-np.diag(Gp)/(2*np.pi*np.maximum(g["m3"],1e-6))
    b3=mu3-dc(w3,16)@g["m2"][i2]
    n=dict(c1_w=w1[i1],c1_b=b1[i1],c2_w=w2[i2],c2_b=b2[i2],c3_w=w3[i3],c3_b=b3[i3])
    e=dict(i1=i1,i2=i2,i3=i3,P1=P1,P2=P2,P3=P3,
           C3s=g["C3"][np.ix_(i3,i3)],m3s=g["m3"][i3])
    return n,e

def front_weight_losses(g,Q,e):
    losses=[]
    for l in range(1,4):
        C=g[f"C{l}"]; P=e[f"P{l}"]; ids=e[f"i{l}"]
        R=C-P@C[ids]-C[:,ids]@P.T+P@C[np.ix_(ids,ids)]@P.T
        losses.append(float(np.sum(Q[f"Q{l}"]*R)/np.sum(Q[f"Q{l}"]*C)))
    return np.array(losses)
'''
with Path("/work/build_designs.py").open("a") as f: f.write(addition)
exec(Path("/work/build_designs.py").read_text())
g=dict(np.load("/work/geometry.npz"))
Q=source_front_metrics(g)
np.savez("/work/front_coefficient_metrics.npz",**Q)
old=dict(np.load("/work/front_gram.npz"))
n,e=global_front(g,Q)
oldloss=front_weight_losses(g,Q,old)
newloss=front_weight_losses(g,Q,e)
print("Old front relative weight-Gram losses",oldloss,"sum",oldloss.sum())
print("New front relative weight-Gram losses",newloss,"sum",newloss.sum())
print("New selected channels",[e[f"i{i}"].tolist() for i in [1,2,3]])
np.savez("/work/front_global.npz",**n,**e)
answer,details=optimized_residual_factor(g,n,e)
save_candidate("global_residual_factor",answer)
for key in ["nonlinear_c4_count","retained_metric_fraction","head_even_residual_fraction","affine_encoding_error"]:
    print(key,details[key])
# Selection is entirely by the declared weight-tensor objective, before EXECUTE.
if newloss.sum()<oldloss.sum():
    save_candidate("answer",answer)
    details["front_relative_weight_losses"]=newloss
    np.savez("/work/final_design_details.npz",**details)
    Path("/work/submission_choice.txt").write_text(
        "Chosen before any EXECUTE: global_residual_factor. "
        "Front selection and tail allocation used only weight-Gram/coefficient objectives. "
        "No subsequent behavioral selection or fitting is permitted.\n")
    print("Weight-only selection: global_residual_factor")
else:
    print("Weight-only selection remains optimized_residual_factor")
