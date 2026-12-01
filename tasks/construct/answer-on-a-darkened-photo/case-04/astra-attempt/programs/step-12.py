# WHY: Project convolution WEIGHT tensors through joint polynomial weight-Gram matrices; no input or network evaluation is used.
from pathlib import Path
addition=r'''
def cross_gram(wa,wb,C,pa=None,pb=None,ell=1.5):
    if pa is None: pa=positions(*wa.shape[2:])
    if pb is None: pb=positions(*wb.shape[2:])
    return np.einsum("oik,ij,kl,pjl->op",
                     wa.reshape(wa.shape[0],wa.shape[1],-1),C,spatial(pa,pb,ell),
                     wb.reshape(wb.shape[0],wb.shape[1],-1),optimize=True)

def joint_rect(Gs,Gt,Gx,ss,st):
    ns=np.sqrt(np.maximum(np.diag(Gs),1e-12))
    nt=np.sqrt(np.maximum(np.diag(Gt),1e-12))
    r=np.clip(Gx/(ns[:,None]*nt[None,:]),-1,1)
    X=(.75*r+.25*r*r)*ss[:,None]*st[None,:]
    return covmetric(Gs,ss),covmetric(Gt,st),X

def target_subset(S,T,X,Q,k):
    Rt=T.copy(); Rx=X.copy(); chosen=[]
    for _ in range(k):
        d=np.maximum(np.diag(Rt),1e-12)
        gain=np.einsum("ij,ik,kj->j",Rx,Q,Rx,optimize=True)/d
        gain[chosen]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j)
        x=Rx[:,j].copy(); t=Rt[:,j].copy()
        Rx-=np.outer(x,t)/d[j]
        Rt-=np.outer(t,t)/d[j]
        Rt=(Rt+Rt.T)*.5
    ids=np.array(chosen)
    Tss=T[np.ix_(ids,ids)]
    P=X[:,ids]@np.linalg.pinv(Tss+.02*np.diag(np.maximum(np.diag(Tss),1e-12)),rcond=1e-10)
    return ids,P

def first_bank_metric(wtarget,mtarget,g):
    ws=Z["conv1_w"]; wt=wtarget
    os=positions(5,3)*2; ot=positions(3,3)*2
    allpos=np.vstack([(os[:,None,:]+positions(3,5)[None,:,:]).reshape(-1,2),
                      (ot[:,None,:]+positions(3,3)[None,:,:]).reshape(-1,2)])
    lower=allpos.min(0).astype(int); upper=allpos.max(0).astype(int)
    H,Wd=(upper-lower+1).astype(int)
    ns=len(ws)*len(os); nt=len(wt)*len(ot)
    E=np.zeros((ns+nt,3,H,Wd))
    start=0
    for bank,offsets in [(ws,os),(wt,ot)]:
        kh,kw=bank.shape[2:]
        for c in range(len(bank)):
            for j,(dy,dx) in enumerate(offsets.astype(int)):
                y=dy-kh//2-lower[0]; x=dx-kw//2-lower[1]
                E[start+c*len(offsets)+j,:,y:y+kh,x:x+kw]=bank[c]
        start+=len(bank)*len(offsets)
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    M=np.kron(rgb,spatial(positions(H,Wd),ell=2))
    E=E.reshape(ns+nt,-1)
    G=E@M@E.T
    scales=1.46*np.r_[np.repeat(g["m1"],len(os)),np.repeat(mtarget,len(ot))]
    C=covmetric(G,scales)
    return C[:ns,:ns],C[ns:,ns:],C[:ns,ns:]

def joint_front(g,Q):
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    w1=project(Z["conv1_w"],ell=2)
    Gs1=gram(Z["conv1_w"],rgb,ell=2)
    Gt1=gram(w1,rgb,ell=2)
    w1*=np.clip(np.sqrt(np.diag(Gs1)/np.maximum(np.diag(Gt1),1e-12)),.65,2)[:,None,None,None]
    Gt1=gram(w1,rgb,ell=2)
    Gx1=cross_gram(Z["conv1_w"],w1,rgb,ell=2)
    S1,T1,X1=joint_rect(Gs1,Gt1,Gx1,1.46*g["m1"],1.46*g["m1"])
    i1,P1=target_subset(S1,T1,X1,Q["Q1"],16)
    b1=Z["conv1_b"]-(2/3)*dc(w1,64).sum(1)
    n=dict(c1_w=w1[i1],c1_b=b1[i1])

    Css,Ctt,Cst=first_bank_metric(w1[i1],g["m1"][i1],g)
    Ws=Z["conv2_w"].reshape(64,-1)
    Gs2=Ws@Css@Ws.T
    Wt=Ws@Cst@np.linalg.pinv(Ctt+.02*np.diag(np.maximum(np.diag(Ctt),1e-12)),rcond=1e-10)
    Gt2=Wt@Ctt@Wt.T
    Wt*=np.clip(np.sqrt(np.diag(Gs2)/np.maximum(np.diag(Gt2),1e-12)),.65,2)[:,None]
    Gt2=Wt@Ctt@Wt.T; Gx2=Ws@Cst@Wt.T
    S2,T2,X2=joint_rect(Gs2,Gt2,Gx2,1.46*g["m2"],1.46*g["m2"])
    i2,P2=target_subset(S2,T2,X2,Q["Q2"],32)
    w2=Wt.reshape(64,16,3,3)
    mu2=dc(Z["conv2_w"],32)@g["m1"]+Z["conv2_b"]
    b2=mu2-dc(w2,32)@g["m1"][i1]
    n.update(c2_w=w2[i2],c2_b=b2[i2])
    T2s=T2[np.ix_(i2,i2)]; X2s=X2[:,i2]

    wp,pp=poolkernel(Z["conv3_w"])
    # Preserve the actual pooling footprint's half-cell displacement.
    pp=pp+.5
    wc=np.einsum("oihw,ij->ojhw",wp,P2,optimize=True)
    w3=project(wc,pos=pp,ell=1.5)
    Gs3=gram(wp,S2,ell=1.5,pos=pp)
    Gt3=gram(w3,T2s,ell=1.5)
    w3*=np.clip(np.sqrt(np.diag(Gs3)/np.maximum(np.diag(Gt3),1e-12)),.65,2)[:,None,None,None]
    Gt3=gram(w3,T2s,ell=1.5)
    Gx3=cross_gram(wp,w3,X2s,pa=pp,ell=1.5)
    S3,T3,X3=joint_rect(Gs3,Gt3,Gx3,g["m3"],g["m3"])
    i3,P3=target_subset(S3,T3,X3,Q["Q3"],48)
    mu3=g["m3"]-np.diag(Gt3)/(2*np.pi*np.maximum(g["m3"],1e-6))
    b3=mu3-dc(w3,16)@g["m2"][i2]
    n.update(c3_w=w3[i3],c3_b=b3[i3])
    e=dict(i1=i1,i2=i2,i3=i3,P1=P1,P2=P2,P3=P3,
           C3s=T3[np.ix_(i3,i3)],m3s=g["m3"][i3])
    return n,e

def actual_joint_front_losses(n,e,g,Q):
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    gs=gram(Z["conv1_w"],rgb,ell=2)
    gt=gram(n["c1_w"],rgb,ell=2)
    gx=cross_gram(Z["conv1_w"],n["c1_w"],rgb,ell=2)
    S1,T1,X1=joint_rect(gs,gt,gx,1.46*g["m1"],1.46*g["m1"][e["i1"]])
    Css,Ctt,Cst=first_bank_metric(n["c1_w"],g["m1"][e["i1"]],g)
    ws=Z["conv2_w"].reshape(64,-1); wt=n["c2_w"].reshape(32,-1)
    S2,T2,X2=joint_rect(ws@Css@ws.T,wt@Ctt@wt.T,ws@Cst@wt.T,
                       1.46*g["m2"],1.46*g["m2"][e["i2"]])
    wp,pp=poolkernel(Z["conv3_w"]); pp+=.5
    gs=gram(wp,S2,pos=pp)
    gt=gram(n["c3_w"],T2)
    gx=cross_gram(wp,n["c3_w"],X2,pa=pp)
    S3,T3,X3=joint_rect(gs,gt,gx,g["m3"],g["m3"][e["i3"]])
    losses=[]
    for l,(S,T,X) in enumerate([(S1,T1,X1),(S2,T2,X2),(S3,T3,X3)],1):
        P=e[f"P{l}"]
        R=S-P@X.T-X@P.T+P@T@P.T
        losses.append(float(np.sum(Q[f"Q{l}"]*R)/np.sum(Q[f"Q{l}"]*S)))
    return np.array(losses)
'''
with Path("/work/build_designs.py").open("a") as f: f.write(addition)
exec(Path("/work/build_designs.py").read_text())
g=dict(np.load("/work/geometry.npz")); Q=dict(np.load("/work/front_coefficient_metrics.npz"))
old=dict(np.load("/work/front_global.npz"))
keys=["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]
no={k:old[k] for k in keys}; eo={k:old[k] for k in old if k not in keys}
n,e=joint_front(g,Q)
oldloss=actual_joint_front_losses(no,eo,g,Q)
newloss=actual_joint_front_losses(n,e,g,Q)
print("Global front joint weight-Gram losses",oldloss,"sum",oldloss.sum())
print("Joint-projected front weight-Gram losses",newloss,"sum",newloss.sum())
print("New selected channels",[e[f"i{i}"].tolist() for i in [1,2,3]])
np.savez("/work/front_joint.npz",**n,**e)
answer,details=optimized_residual_factor(g,n,e)
save_candidate("joint_residual_factor",answer)
for key in ["nonlinear_c4_count","retained_metric_fraction","head_even_residual_fraction","affine_encoding_error"]:
    print(key,details[key])
if newloss.sum()<oldloss.sum():
    save_candidate("answer",answer)
    details["front_joint_weight_losses"]=newloss
    np.savez("/work/final_design_details.npz",**details)
    Path("/work/submission_choice.txt").write_text(
        "Chosen before any EXECUTE: joint_residual_factor. "
        "Selection used only joint weight-Gram and coefficient reconstruction objectives. "
        "No subsequent behavioral selection or fitting is permitted.\n")
    print("Weight-only selection: joint_residual_factor")
else:
    print("Weight-only selection remains global_residual_factor")
