# WHY: Complete the network by composing late weight tensors, preserving their spatial-average coefficients, and encoding a linear residual with ReLU pairs.
import sys
sys.path.insert(0,"/work")
import numpy as np
from weight_design import *
S=np.load("/work/source_weights.npz"); B=np.load("/work/bias_factorization.npz")
P=np.load("/work/prefix.npz"); M=np.load("/work/compression_metadata.npz")
K4=dense_conv4(S["conv4_w"])
K4[np.arange(96),np.arange(96),1,1]+=1
G4=kernel_gram(K4,M["Q3"],1.15)
Q4=coefficient_cov(G4,B["mu4"],std_factor=1.,residual=True)
G5=kernel_gram(S["conv5_w"],Q4,1.3)
Q5=coefficient_cov(G5,B["mu5"])
G6=kernel_gram(S["conv6_w"],Q5,1.3)
gamma6=np.sqrt(np.maximum(np.diag(G6),1e-10))
beta6=B["beta6"]
mu6=np.maximum(.03,gamma6/np.sqrt(2*np.pi)+.5*beta6)
Q6=coefficient_cov(G6,mu6)
# A fixed first-order attention correction affects the head's parameter gates.
attnshift=.5*(Q6@S["attn_q"])
attnshift=np.clip(attnshift,-.5*mu6,.5*mu6)
F1=S["fc1_w"]
param_center=F1@(mu6+attnshift)+S["fc1_b"]
param_width=np.sqrt((F1*F1)@(mu6*mu6)+1e-12)
gate=.5*(1+param_center/np.sqrt(param_center**2+param_width**2))
F2=S["fc2_w"]-S["fc2_w"].mean(0)
head=F2@(gate[:,None]*F1)
class_bias=S["fc2_b"]-S["fc2_b"].mean()

# Fixed slopes: 3/4 for the residual rectifier and 1/2 for conv5's rectifier.
# Compose kernel coefficients, correcting for the fraction of valid paths on an 8x8 map.
late=np.zeros((128,96,9,9))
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
                late[:,:,sy+4,sx+4]+=.375*py*px*(product@K4[:,:,ky,kx])

late_c=np.einsum("oihw,ij->ojhw",late,M["D3"],optimize=True)
# Project spatial-average-weighted kernels so the wide block's boundary loss is retained.
vold=1-np.abs(np.arange(-4,5))/8
vnew=1-np.abs(np.arange(-1,2))/8
gapold=vold[:,None]*vold[None,:]
gapnew=vnew[:,None]*vnew[None,:]
late_c=project_kernel(late_c*gapold[None,None,:,:],1.6,ridge=.035)
late_c/=gapnew[None,None,:,:]
Gproj=kernel_gram(late_c,M["Q3c"],1.35)
sc6=np.clip(gamma6/np.sqrt(np.maximum(np.diag(Gproj),1e-12)),.25,4.)
late_c*=sc6[:,None,None,None]
Gproj*=sc6[:,None]*sc6[None,:]
# Use the achieved coefficient scale, including any explicit scale cap.
achieved=np.sqrt(np.maximum(np.diag(Gproj),1e-12))
mu6=np.maximum(.03,achieved/np.sqrt(2*np.pi)+.5*beta6)
mu3=B["mu3"][M["s3"]]
late_b=beta6-dc(late_c,8)@mu3
sel,D6,err6=select_dictionary(Gproj,50,np.sum(head*head,axis=0),max_terms=6)
keep_w=late_c[sel]; keep_b=late_b[sel]
fc_nonlin=head@D6

# Correct the remaining class-relevant linear coefficient tensor.
R=np.einsum("co,oihw->cihw",head,late_c,optimize=True)
R-=np.einsum("co,oihw->cihw",fc_nonlin,keep_w,optimize=True)
U,sv,Vh=np.linalg.svd(R.reshape(8,-1),full_matrices=False)
rank=7
V=Vh[:rank].reshape(rank,64,3,3)
vb=-dc(V,8)@mu3
pair_fc=.5*U[:,:rank]*sv[:rank]
c4_w=np.concatenate([keep_w,V,-V],axis=0)
c4_b=np.r_[keep_b,vb,-vb]
fc_w=np.concatenate([fc_nonlin,pair_fc,-pair_fc],axis=1)
fc_b=class_bias-fc_nonlin@mu6[sel]

answer={k:np.asarray(P[k],dtype=np.float64) for k in P.files}
answer.update(c4_w=c4_w,c4_b=c4_b,fc_w=fc_w,fc_b=fc_b)
answer={k:np.ascontiguousarray(a,dtype=np.float64) for k,a in answer.items()}
np.savez("/work/answer.npz",**answer)
np.savez("/work/late_metadata.npz",sel=sel,D6=D6,mu6=mu6,gamma6=gamma6,
         scale=sc6,head=head,attnshift=attnshift,residual_singular_values=sv)
print("Late coefficient scale quantiles:",np.quantile(gamma6,[0,.25,.5,.75,1]))
print("Late norm-restoration factors:",np.quantile(sc6,[0,.25,.5,.75,1]))
print("Late dictionary weighted tensor residual:",err6)
print("Class-residual singular values:",sv)
print("Rank-seven residual relative error:",np.linalg.norm(R.reshape(8,-1)-(U[:,:7]*sv[:7])@Vh[:7])/np.linalg.norm(R))
print("Saved",sum(a.size for a in answer.values()),"float64 parameters.")
for k,a in answer.items():
    print(k,a.shape,"finite",bool(np.isfinite(a).all()),"maxabs",float(np.max(np.abs(a))))
