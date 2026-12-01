# WHY: Construct the submission by weight-path products, coefficient clustering, and low-rank matrix factorizations.
import numpy as np
from scipy.special import ndtr
d=np.load("/work/source_weights.npz");f=np.load("/work/algebraic_factors.npz")
s=np.load("/work/scale_factors.npz");q=np.load("/work/gram_factors.npz")
old=np.load("/work/compression_paths.npz");pf=np.load("/work/position_factors.npz")
phi=lambda x:np.exp(-.5*x*x)/np.sqrt(2*np.pi)
keep=pf["keep"];nf=len(keep);nh=112;nc=16
T=old["T"][:,keep]
Ct=s["Ct"][np.ix_(keep,keep)]
_,sv,Vt=np.linalg.svd(T/s["s2"][:,None],full_matrices=False)
Z=Vt[:32];Cz=Z@Ct@Z.T
ev,U=np.linalg.eigh(Cz)
root=(U*np.sqrt(np.maximum(ev,1e-10)))@U.T
invroot=(U/np.sqrt(np.maximum(ev,1e-10)))@U.T
A={2:T@Z.T,3:f["A3"],4:np.eye(96)+f["A4"],5:f["A5"],6:q["A6eff"]}
gate={i:q[f"gate{i}"] for i in range(2,7)}
paths={2:A[2]}
for i in range(3,7): paths[i]=A[i]@(gate[i-1][:,None]*paths[i-1])
B={6:np.eye(128)}
for i in range(5,1,-1): B[i]=B[i+1]@(gate[i+1][:,None]*A[i+1])
total=gate[6][:,None]*paths[6]
head=d["fc1_w"];H=old["class_metric"]
ratios={2:f["beta2"]/s["s2"],3:s["b3"]/s["s3"],4:s["b4"]/s["s4"],
        5:f["beta5"]/s["s5"],6:q["b6eq"]/q["s6"]}
incoming=[];outgoing=[];weights=[];position=[];layers=[]
for i in range(2,7):
    path=paths[i]
    sd=np.sqrt(np.maximum(np.diag(path@Cz@path.T),1e-12))
    true_sd=q["s6"] if i==6 else s[f"s{i}"]
    ratio=sd/true_sd
    alpha=np.minimum(ratio,1/np.maximum(ratio,1e-12))
    t=ratios[i]
    vec=path@root/sd[:,None]
    aug=np.column_stack([vec,t])
    length=np.linalg.norm(aug,axis=1)
    aug/=length[:,None]
    sign=np.sign(aug[np.arange(len(aug)),np.argmax(np.abs(aug),axis=1)])
    sign[sign==0]=1
    aug*=sign[:,None]
    cols=B[i]*(sd*alpha*length)[None,:]
    mean=phi(t)+t*ndtr(t)
    var=(1+t*t)*ndtr(t)+t*phi(t)-mean*mean
    residual_var=np.maximum(var-ndtr(t)**2,1e-10)
    imp=(np.sum((H@cols)**2,axis=0)+.05*np.sum((head@cols)**2,axis=0))*residual_var/(length*length)
    incoming.append(aug);outgoing.append(cols);weights.append(imp)
    position.append(pf[f"pos{i}"]*sign[:,None]/length[:,None])
    layers.extend([i]*len(t))
X=np.vstack(incoming);Y=np.concatenate(outgoing,axis=1)
weight=np.concatenate(weights);Pos=np.vstack(position);layers=np.array(layers)
# Protect all 64 conv2 directions; merge later directions around these and 48 free centers.
centers=np.zeros((nh,33));centers[:64]=X[:64]
best=np.max(np.abs(X@centers[:64].T),axis=1)
for j in range(64,nh):
    score=weight*np.maximum(0,1-best*best)
    score[:64]=-1
    idx=int(np.argmax(score))
    centers[j]=X[idx]
    best=np.maximum(best,np.abs(X@centers[j]))
for iteration in range(60):
    dots=X@centers.T
    assign=np.argmax(np.abs(dots),axis=1)
    assign[:64]=np.arange(64)
    chosen=dots[np.arange(len(X)),assign]
    signs=np.where(chosen>=0,1.,-1.)
    new=centers.copy()
    for j in range(64,nh):
        ids=np.where(assign==j)[0]
        if len(ids):
            v=np.sum(X[ids]*(weight[ids]*signs[ids])[:,None],axis=0)
            new[j]=v/max(np.linalg.norm(v),1e-12)
    change=np.max(np.abs(new-centers))
    centers=new
    if change<1e-9: break
dots=X@centers.T
assign=np.argmax(np.abs(dots),axis=1);assign[:64]=np.arange(64)
chosen=dots[np.arange(len(X)),assign]
signs=np.where(chosen>=0,1.,-1.)
projection=np.abs(chosen)
Bc=np.zeros((128,nh));Praw=np.zeros((nh,64))
for j in range(nh):
    ids=np.where(assign==j)[0]
    if len(ids):
        Bc[:,j]=Y[:,ids]@projection[ids]
        if j<64:
            Praw[j]=Pos[j]
        else:
            ww=weight[ids]*projection[ids]**2
            Praw[j]=np.sum((weight[ids]*projection[ids]*signs[ids])[:,None]*Pos[ids],axis=0)/max(ww.sum(),1e-15)
pw=np.sqrt(np.sum((H@Bc)**2,axis=0)+.05*np.sum((head@Bc)**2,axis=0))
pw=np.maximum(pw,1e-8)
Pu,Ps,Pv=np.linalg.svd(pw[:,None]*Praw,full_matrices=False)
pos_left=Pu[:,:4]*Ps[:4][None,:]/pw[:,None]
pos_right=Pv[:4].T
pos_offset=.1-pos_right.min(0)
position_approx=pos_left@pos_right.T
V=centers[:,:32]@invroot
bias=centers[:,32]
sd=np.linalg.norm(centers[:,:32],axis=1)
standard=(bias[:,None]+position_approx)/sd[:,None]
Dbar=ndtr(standard).mean(1)
hinge_mean=(sd[:,None]*phi(standard)+(bias[:,None]+position_approx)*ndtr(standard)).mean(1)
base=head@(total-Bc@(Dbar[:,None]*V))
Bu,Bs,Bv=np.linalg.svd(base@root,full_matrices=False)
Q=Bv[:nc]@invroot
carry_matrix=Q@Z
mu_t=np.tile(old["mu_sample"],4)[keep]
zcenter=Z@mu_t
E=np.zeros((128,192));E[:nf]=s["E"][keep]
P=np.zeros((64,128))
P[:,:nf]=np.tile(d["conv1_b"],4)[keep][None,:]
P[:,nf:]=pos_right+pos_offset[None,:]
M=np.zeros((128,128));m=np.zeros(128)
M[:nh,:nf]=V@Z
M[:nh,nf:]=pos_left
m[:nh]=bias-V@zcenter-pos_left@pos_offset
M[nh:,:nf]=carry_matrix
tupper=np.maximum(0,2*np.abs(E[:nf]).sum(1)+P[0,:nf])
lower=np.minimum(carry_matrix,0)@tupper-carry_matrix@mu_t
carry_offset=np.maximum(1.,1-lower)
m[nh:]=carry_offset-carry_matrix@mu_t
G=np.zeros((128,128))
G[:,:nh]=head@Bc
G[:,nh:]=Bu[:,:nc]*Bs[:nc][None,:]
gb=head@q["mu6att"]+d["fc1_b"]-G[:,:nh]@hinge_mean-G[:,nh:]@carry_offset
O=d["fc2_w"].copy();ob=d["fc2_b"].copy()
answer={k:np.asarray(v,dtype=np.float64) for k,v in
        dict(E=E,P=P,M=M,m=m,G=G,gb=gb,O=O,ob=ob).items()}
np.savez("/work/answer.npz",**answer)
np.savez("/work/construction_metadata.npz",centers=centers,assign=assign,projection=projection,
         keep=keep,Z=Z,Bc=Bc,base_singular=Bs,position_singular=Ps,importance=weight,
         layers=layers,carry_offset=carry_offset,hinge_mean=hinge_mean)
print("clustering iterations",iteration+1)
print("weighted incoming-coefficient residual",float(np.sum(weight*(1-projection**2))/weight.sum()))
print("position coefficient energy retained",float(np.sum(Ps[:4]**2)/np.sum(Ps**2)))
print("affine coefficient energy retained",float(np.sum(Bs[:nc]**2)/np.sum(Bs**2)))
print("affine singular values",np.round(Bs,4))
print("carrier-offset range",carry_offset.min(),carry_offset.max())
for k,a in answer.items():
    print(k,a.shape,str(a.dtype),"maxabs",float(np.max(np.abs(a))),"finite",bool(np.isfinite(a).all()))
print("parameter count",sum(a.size for a in answer.values()))
# Conservative all-input absolute bounds, not a point evaluation.
tu=np.maximum(0,100*np.abs(E).sum(1)+P.max(0))
uu=np.maximum(0,np.abs(M)@tu+np.abs(m))
zu=np.maximum(0,np.abs(G)@uu+np.abs(gb))
bound=np.abs(O)@zu+np.abs(ob)
print("absolute-logit interval upper bound on |x|<=100",float(bound.max()))
