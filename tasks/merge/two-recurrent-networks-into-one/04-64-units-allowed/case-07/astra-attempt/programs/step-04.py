# WHY: Construct a merged GRU analytically from a joint weight-only reachable
# subspace, retaining the nonlinear units and approximating the small-signal banks.
import numpy as np
from scipy.linalg import block_diag, svd, eigvals
D=np.load("/work/sources.npz"); L=np.load("/work/linear_analysis.npz")
M=block_diag(L["A_M"],L["B_M"])
U=np.vstack([L["A_U"],L["B_U"]]); b=np.r_[L["A_b"],L["B_b"]]
K=np.c_[U,b]; blocks=[]
for k in range(128):
    blocks.append(K)
    K=M@K
Q,s,_=svd(np.concatenate(blocks,axis=1),full_matrices=False)
np.set_printoptions(precision=5,suppress=False,linewidth=150)
print("joint reachability singular values",s)
Q=Q[:,:16]
F=Q.T@M@Q; G=Q.T@U; a=Q.T@b
print("invariance residual",np.linalg.norm(M@Q-Q@F))
print("input residual",np.linalg.norm(U-Q@G),"bias residual",np.linalg.norm(b-Q@a))
print("reduced spectral radius",max(abs(eigvals(F))))
eps=0.01
I=np.zeros((3,64,8)); R=np.zeros((3,64,64))
bi=np.zeros((3,64)); bh=np.zeros((3,64)); V=np.zeros((8,64))
I[2,:16]=2*eps*G
R[2,:16,:16]=4*F-2*np.eye(16)
bi[2,:16]=2*eps*a
offset=16; lo=0
for p,kout in [("A",0),("B",4)]:
    lin=L[p+"_lin"]; non=L[p+"_non"]; n=len(non)
    E=Q[lo:lo+len(lin)]/eps
    srcI=D[p+"_W_ih"].reshape(3,64,8); srcR=D[p+"_W_hh"].reshape(3,64,64)
    I[:,offset:offset+n]=srcI[:,non]
    bi[:,offset:offset+n]=D[p+"_b_ih"].reshape(3,64)[:,non]
    bh[:,offset:offset+n]=D[p+"_b_hh"].reshape(3,64)[:,non]
    R[:,offset:offset+n,:16]=srcR[:,non][:,:,lin]@E
    R[:,offset:offset+n,offset:offset+n]=srcR[:,non][:,:,non]
    V[kout:kout+4,:16]=D[p+"_V"][:,lin]@E
    V[kout:kout+4,offset:offset+n]=D[p+"_V"][:,non]
    offset+=n; lo+=len(lin)
net=dict(W_ih=I.reshape(192,8),W_hh=R.reshape(192,64),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.r_[D["A_c"],D["B_c"]])
np.savez("/work/shared_linear.npz",**net)
np.savez("/work/answer.npz",**net)
np.savez("/work/shared_reduction.npz",Q=Q,F=F,G=G,a=a,eps=eps,singular_values=s)
print("used units",offset,"maximum parameter",max(np.max(abs(v)) for v in net.values()))
# Bounds on the linear approximation over all inputs in [-1,1], without
# evaluating any network or any chosen input sequence.
for p in ["A","B"]:
    Mp=L[p+"_M"]; Up=L[p+"_U"]; bp=L[p+"_b"]
    lin=L[p+"_lin"]; rp=L[p+"_r"]; zp=L[p+"_z"]
    Rn=D[p+"_W_hh"].reshape(3,64,64)[2][np.ix_(lin,lin)]
    In=D[p+"_W_ih"].reshape(3,64,8)[2,lin]
    d=D[p+"_b_ih"].reshape(3,64)[2,lin]+rp*D[p+"_b_hh"].reshape(3,64)[2,lin]
    input_bound=np.sum(abs(In),axis=1)
    affine=d.copy(); max_affine=abs(affine)
    P=np.eye(len(lin))
    for k in range(255):
        input_bound+=np.sum(abs(rp[:,None]*Rn@P@Up),axis=1)
        affine+=rp*(Rn@P@bp)
        max_affine=np.maximum(max_affine,abs(affine))
        P=P@Mp
    print(p,"linear candidate-argument domain bound max",np.max(input_bound+max_affine),
          "quantiles",np.quantile(input_bound+max_affine,[0,.5,.9,1]))
