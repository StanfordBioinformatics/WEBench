# WHY: Construct the fixed weight-only adaptation and algebraic test inputs.
# Tests lie in the reconstruction's recoverable subspace; no network is run here.
import numpy as np
S=np.load("/work/source_arrays.npz")
Z=np.load("/work/reconstruction.npz")
V=S["conv1_w"].reshape(96,12)
Sigma=Z["full"]
A=Z["A"]
active=Z["active"]
B=A[active]
mu=np.linalg.lstsq(V,S["bn1_mean"],rcond=None)[0]
print("Full mean equation residual RMS:",np.sqrt(np.mean((V@mu-S["bn1_mean"])**2)))
print("Inferred standardized RGB/site means:\n",mu.reshape(3,2,2))
T=np.linalg.solve(B@Sigma@B.T,B@Sigma).T
R=np.zeros((12,12))
R[:,active]=T
d=2*(A@np.ones(12)-np.ones(12))
t=mu-R@(A@mu+d)
Vnew=V@R
answer={k:np.array(S[k],dtype=np.float64) for k in S.files if k!="cam_resp"}
answer["conv1_w"]=Vnew.reshape(96,3,2,2)
answer["bn1_mean"]=S["bn1_mean"]-V@t
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design.npz",Sigma=Sigma,mu=mu,R=R,t=t,A=A,T=T)
print("Camera consistency residual:",np.max(np.abs(B@T-np.eye(5))))
print("conv1 maximum magnitude:",np.max(np.abs(Vnew)))
print("bn1_mean range:",answer["bn1_mean"].min(),answer["bn1_mean"].max())
print("Saved arrays:",len(answer))
# Generate four analytic image pairs on the exactly recoverable affine subspace.
# Only image construction and the specified camera equation are evaluated.
L=np.linalg.qr(Sigma@B.T)[0]
yy,xx=np.mgrid[0:32,0:32]
original=[]
camera=[]
for n in range(4):
    coeff=np.stack([
        np.sin((j+1)*np.pi*(xx+.5)/32 + .37*n)
        *np.cos((1+(j+n)%3)*np.pi*(yy+.5)/32 + .23*j)
        for j in range(5)])
    delta=np.einsum("ij,jhw->ihw",L,coeff)
    delta*=1.2/np.max(np.abs(delta))
    cells=mu[:,None,None]+delta
    x=cells.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
    yc=np.einsum("ij,jhw->ihw",A,cells)+d[:,None,None]
    xy=yc.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
    original.append(x)
    camera.append(xy)
inputs=np.array(original+camera,dtype=np.float32)
np.save("/work/algebraic_probes.npy",inputs)
print("Probe shape and magnitude:",inputs.shape,np.max(np.abs(inputs)))
