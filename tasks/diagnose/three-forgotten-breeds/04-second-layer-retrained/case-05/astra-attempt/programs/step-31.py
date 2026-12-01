# WHY: Compute analytic weight-kernel statistics and a least-squares relation between frozen weights and biases.
# No input image is evaluated; Gaussian moment formulas are distribution-level descriptors only.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import nnls
z=np.load("/work/weights.npz");az=np.load("/work/alignment.npz")
A={l:az[f"A{l}"] for l in range(1,7)}
# Frozen conv3 weights and bias define a regularized, nonnegative bias-cancellation direction.
u2=nnls(np.vstack([A[3],.3*np.eye(64)]),
        np.r_[-z["conv3_b"],np.full(64,.3*.35)])[0]
print("Conv3 bias-cancellation direction range:",u2.min(),u2.mean(),u2.max())
print("Selected coordinates:",[(k,round(float(u2[k]),3)) for k in [16,18,21,33,46,51,60]])
C=z["fc2_w"]-z["fc2_w"].mean(0)
dirs={}
for mode in ["linear","guided","contrast"]:
    d=C@z["fc1_w"]
    for l in [6,5,4,3]:
        if mode!="linear":
            d=np.maximum(d,0)
            if mode=="contrast":d-=d.mean(0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        d=d@((np.eye(96)+.5*A[4]) if l==4 else A[l])
    dirs[mode]=d/np.linalg.norm(d,axis=1,keepdims=True)
# Assemble the conv1 patch coefficient matrix, without multiplying it by an input.
T=np.zeros((32,5,3,3,11,9))
for y in range(5):
    for x in range(3):
        T[:,y,x,:,2*y:2*y+3,2*x:2*x+5]=z["conv1_w"]
T=T.reshape(480,297)
yy,xx=np.mgrid[:11,:9]
coord=np.column_stack([yy.ravel(),xx.ravel()])
dist=np.sqrt(((coord[:,None]-coord[None,:])**2).sum(2))
wf=z["conv2_w"].reshape(64,480)
b1=np.repeat(z["conv1_b"],15)
records=[]
for length in [0.,.7,1.5,3.,6.]:
    for colorcorr in [.0,.85]:
        spatial=np.eye(99) if length==0 else .03*np.eye(99)+.97*np.exp(-dist/length)
        color=np.eye(3)*(1-colorcorr)+colorcorr*np.ones((3,3))
        cov=T@np.kron(color,spatial)@T.T
        sd=np.sqrt(np.maximum(np.diag(cov),1e-15))
        rho=np.clip(cov/sd[:,None]/sd[None,:],-1,1)
        # Centered arc-cosine weight kernel (exact zero-bias Gaussian ReLU covariance).
        kernel=sd[:,None]*sd[None,:]/(2*np.pi)*(
            np.sqrt(np.maximum(1-rho*rho,0))+(np.pi-np.arccos(rho))*rho-1)
        t=b1/sd
        mean1=sd*np.exp(-.5*t*t)/np.sqrt(2*np.pi)+b1*ndtr(t)
        linear_mean=z["conv2_b"]+wf@mean1
        linear_sd=np.sqrt(np.maximum(np.einsum("ij,ij->i",wf@kernel,wf),1e-12))
        t2=linear_mean/linear_sd
        descriptor=linear_sd*np.exp(-.5*t2*t2)/np.sqrt(2*np.pi)+linear_mean*ndtr(t2)
        gap=u2-descriptor
        print("\nlength",length,"color correlation",colorcorr,"largest gaps",np.argsort(gap)[-8:][::-1],
              "ch16/60 descriptors",np.round(descriptor[[16,60]],3))
        for mode,d in dirs.items():
            s=d@gap;s=(s-s.mean())/s.std()
            print(mode,np.argsort(s)[::-1][:6],np.round(s,2))
        records.append(descriptor)
np.savez("/work/kernel_descriptors.npz",frozen_direction=u2,descriptors=np.array(records))
