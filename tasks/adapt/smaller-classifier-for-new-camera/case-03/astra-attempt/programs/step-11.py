# WHY: Preserve nonlinear weight directions from two late stages using a shared dictionary plus an exact rank-seven linear correction.
import sys, shutil
sys.path.insert(0,"/work")
import numpy as np
from weight_design import *
S=np.load("/work/source_weights.npz"); B=np.load("/work/bias_factorization.npz")
P=np.load("/work/prefix.npz"); M=np.load("/work/compression_metadata.npz")
L=np.load("/work/late_metadata.npz")
K4=dense_conv4(S["conv4_w"])
K4[np.arange(96),np.arange(96),1,1]+=1
K5=np.zeros((128,96,3,9))
K6=np.zeros((128,96,9,9))
for ix in range(7):
    dx=ix-3
    for ky in range(3):
        ey=ky-1
        for kx in range(3):
            ex=kx-1; sx=dx+ex
            px=(8-(max(0,dx,sx)-min(0,dx,sx)))/(8-abs(sx))
            K5[:,:,ky,sx+4]+=.75*px*(S["conv5_w"][:,:,0,ix]@K4[:,:,ky,kx])
for iy in range(7):
    dy=iy-3
    for ix in range(7):
        dx=ix-3
        product=S["conv6_w"][:,:,iy,0]@S["conv5_w"][:,:,0,ix]
        for ky in range(3):
            ey=ky-1; sy=dy+ey
            py=(8-(max(0,dy,sy)-min(0,dy,sy)))/(8-abs(sy))
            for kx in range(3):
                ex=kx-1; sx=dx+ex
                px=(8-(max(0,dx,sx)-min(0,dx,sx)))/(8-abs(sx))
                K6[:,:,sy+4,sx+4]+=.375*py*px*(product@K4[:,:,ky,kx])
def gap_project(K):
    kh,kw=K.shape[-2:]
    old=(1-np.abs(np.arange(kh)-kh//2)/8)[:,None]*(1-np.abs(np.arange(kw)-kw//2)/8)[None,:]
    new=(1-np.abs(np.arange(-1,2))/8)
    new=new[:,None]*new[None,:]
    K=np.einsum("oihw,ij->ojhw",K,M["D3"],optimize=True)
    return project_kernel(K*old[None,None],1.6,ridge=.035)/new[None,None]
K5=gap_project(K5); K6=gap_project(K6)
G5=kernel_gram(K5,M["Q3c"],1.35)
G6=kernel_gram(K6,M["Q3c"],1.35)
gamma5=np.maximum(.1,np.sqrt(2*np.pi)*(B["mu5"]-.5*B["beta5"]))
sc5=np.clip(gamma5/np.sqrt(np.maximum(np.diag(G5),1e-12)),.25,4.)
sc6=L["scale"]
K5*=sc5[:,None,None,None]; K6*=sc6[:,None,None,None]
mu3=B["mu3"][M["s3"]]
mu5=B["mu5"]; mu6=L["mu6"]
beta=np.r_[B["beta5"],B["beta6"]]
centers=np.r_[mu5,mu6]
all_w=np.concatenate([K5,K6],axis=0)
all_b=beta-dc(all_w,8)@mu3
head=L["head"]
A5=.5*(head@dc(S["conv6_w"],8))
A=np.concatenate([A5,head],axis=1)
G=kernel_gram(all_w,M["Q3c"],1.35)+.25*np.outer(beta,beta)
sel,D,err=select_dictionary(G,50,np.sum(A*A,axis=0),max_terms=6)
cw=all_w[sel]; cb=all_b[sel]
fc_nonlin=A@D

# The selected nonlinear residuals have half-slope linear parts.
# Subtract them from the original collapsed coefficient map; carry the remainder exactly.
base=.5*np.einsum("co,oihw->cihw",head,K6,optimize=True)
R=base-.5*np.einsum("co,oihw->cihw",fc_nonlin,cw,optimize=True)
U,sv,Vh=np.linalg.svd(R.reshape(8,-1),full_matrices=False)
V=Vh[:7].reshape(7,64,3,3)
vb=-dc(V,8)@mu3
pair_fc=U[:,:7]*sv[:7]
answer={k:np.asarray(P[k],dtype=np.float64) for k in P.files}
answer["c4_w"]=np.concatenate([cw,V,-V],axis=0)
answer["c4_b"]=np.r_[cb,vb,-vb]
answer["fc_w"]=np.concatenate([fc_nonlin,pair_fc,-pair_fc],axis=1)
class_bias=S["fc2_b"]-S["fc2_b"].mean()
answer["fc_b"]=class_bias-fc_nonlin@centers[sel]
answer={k:np.ascontiguousarray(v,dtype=np.float64) for k,v in answer.items()}
shutil.copyfile("/work/answer.npz","/work/single_late_stage.npz")
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design_metadata.npz",selected=sel,decoder=D,centers=centers,
         stage5_scale=sc5,stage6_scale=sc6,residual_singular_values=sv)
print("Selected late directions: conv5",int(np.sum(sel<128)),"conv6",int(np.sum(sel>=128)))
print("Joint dictionary coefficient residual:",err)
print("Conv5 coefficient restoration factors:",np.quantile(sc5,[0,.25,.5,.75,1]))
print("Rank-seven residual relative error:",np.linalg.norm(R.reshape(8,-1)-(U[:,:7]*sv[:7])@Vh[:7])/np.linalg.norm(R))
print("Parameters:",sum(a.size for a in answer.values()),"all finite:",all(np.isfinite(a).all() for a in answer.values()))
print("Final weight/bias maximum magnitudes:",{k:float(np.max(np.abs(v))) for k,v in answer.items()})
