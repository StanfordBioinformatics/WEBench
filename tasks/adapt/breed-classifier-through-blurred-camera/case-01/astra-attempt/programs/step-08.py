# WHY: Refine conv2 by regularized least squares between composed convolution kernels, not network behavior.
import numpy as np
z=np.load("/work/source_weights.npz")
c=np.load("/work/analytic_two_layer.npz")
p=np.load("/work/normalization_prior.npz")
pc=np.load("/work/path_coefficients.npz")
alpha=float(p["alpha"]); cov=p["cov"]
# Effective unblurred support of conv2(stride-2 grid) composed with conv1: 11 x 9.
hy,hx=11,9
cy,cx=np.meshgrid(np.arange(-5,6),np.arange(-4,5),indexing="ij")
pos=np.column_stack([cy.ravel(),cx.ravel()])
dif=pos[:,None,:]-pos[None,:,:]
def composed_dictionary(k):
    D=np.zeros((3,hy,hx,32,5,3))
    for j in range(32):
        for a in range(5):
            for b in range(3):
                D[:,2*a:2*a+3,2*b:2*b+5,j,a,b]=k[j]
    return D.reshape(3*hy*hx,480)
D=composed_dictionary(z["conv1_w"])
Dp=composed_dictionary(c["conv1_w"])
N=128
f=np.fft.fftfreq(N)*2*np.pi
r2=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
S=(r2+(2*np.pi/64)**2)**(-alpha/2); S/=S.sum()
bf=np.cos(f[:,None]*np.arange(-5,6)[None,:])@z["cam_blur"]
BF=bf[:,None]*bf[None,:]
def covmat(spec):
    r=np.fft.ifft2(spec).real*N*N
    q=r[dif[:,:,0]%N,dif[:,:,1]%N]
    return np.kron(cov,q)
G=Dp.T@covmat(S*BF**2)@Dp
H=Dp.T@covmat(S*BF)@D
Q=D.T@covmat(S)@D
def blockdiag(x):
    out=np.zeros((480,480))
    for j in range(32): out[15*j:15*(j+1),15*j:15*(j+1)]=x[j]
    return out
Gi=blockdiag(pc["G"]); Hi=blockdiag(pc["H"]); Qi=blockdiag(pc["Q"])
print("check path-block agreement",np.max(np.abs(np.diag(G)-np.diag(Gi))),
      np.max(np.abs(np.diag(H)-np.diag(Hi))),
      np.max(np.abs(np.diag(Q)-np.diag(Qi))))
R=.5*(.5*Qi+.5*np.diag(np.diag(Qi)))
coherent_weight=.5
A=coherent_weight*G+Gi+R
B=coherent_weight*H+Hi+R
L=z["conv2_w"].reshape(64,480).T
Lp=np.linalg.solve(A,B@L)
C=np.kron(np.eye(32),np.ones((1,15)))
U=np.linalg.solve(A,C.T)
Lp+=U@np.linalg.solve(C@U,C@(L-Lp))
def energies(K):
    full=np.einsum("ao,ab,bo->",K,G,K)-2*np.einsum("ao,ab,bo->",K,H,L)+np.einsum("ao,ab,bo->",L,Q,L)
    paths=np.einsum("ao,ab,bo->",K,Gi,K)-2*np.einsum("ao,ab,bo->",K,Hi,L)+np.einsum("ao,ab,bo->",L,Qi,L)
    reg=np.einsum("ao,ab,bo->",K-L,R,K-L)
    return full,paths,reg,coherent_weight*full+paths+reg
for name,K in [("unchanged conv2",L),("individual-path correction",c["conv2_w"].reshape(64,480).T),("joint correction",Lp)]:
    print(name,"coefficient objective terms",np.round(energies(K),5),
          "relative weight change",np.linalg.norm(K-L)/np.linalg.norm(L))
ans={key:c[key].copy() for key in c.files}
ans["conv2_w"]=Lp.T.reshape(z["conv2_w"].shape)
np.savez("/work/analytic_joint.npz",**ans)
np.savez("/work/joint_kernel_metric.npz",G=G,H=H,Q=Q,Gi=Gi,Hi=Hi,Qi=Qi,R=R)
print("DC-sum change max",np.max(np.abs(C@(Lp-L))))
print("conv2 max magnitude",np.abs(Lp).max())
