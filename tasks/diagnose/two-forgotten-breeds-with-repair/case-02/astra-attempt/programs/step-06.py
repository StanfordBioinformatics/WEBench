# WHY: Derive normalization-constraint coefficients from intact conv4, then measure conv5's deviation along class weight directions.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def folded_matrix(layer,dim,dilation=1):
    K=w[f"conv{layer}_w"]; kh,kw=K.shape[2:]
    ph=1-np.abs(np.arange(kh)-kh//2)*dilation/dim
    pw=1-np.abs(np.arange(kw)-kw//2)*dilation/dim
    return np.einsum("oihw,h,w->oi",K,ph,pw)
for layer,dim,dil in [(2,32,1),(3,16,2)]:
    M=folded_matrix(layer,dim,dil); b=w[f"conv{layer}_b"]
    sol=lsq_linear(np.c_[M,-np.ones(len(b))],-b,
                   bounds=(np.r_[np.zeros(M.shape[1]),-np.inf],np.inf)).x
    print("intact",layer,"coef quantiles",np.quantile(sol[:-1],[0,.1,.5,.9,1]),
          "offset",sol[-1],"resnorm",np.linalg.norm(b+M@sol[:-1]-sol[-1]))
M4small=folded_matrix(4,8); M4=np.zeros((96,96))
for g in range(4):M4[g*24:(g+1)*24,g*24:(g+1)*24]=M4small[g*24:(g+1)*24]
B=folded_matrix(5,8); C=folded_matrix(6,8)
F=w["fc2_w"]-w["fc2_w"].mean(0)
U=F@w["fc1_w"]@C; Un=U/np.linalg.norm(U,axis=1,keepdims=True)
for ridge in [.001,.01,.1,1.]:
    # Ridge is solely a prior on coefficients in an equation between supplied weights and biases.
    X=np.r_[M4,np.sqrt(ridge)*np.eye(96)]
    y=np.r_[-w["conv4_b"],np.sqrt(ridge)*np.ones(96)]
    c=lsq_linear(X,y,bounds=(0,np.inf),tol=1e-10).x
    print("\nconv4 ridge",ridge,"coef",np.quantile(c,[0,.1,.5,.9,1]),"resnorm",np.linalg.norm(M4@c+w["conv4_b"]))
    for offset in [0.,.2,.4]:
        r=w["conv5_b"]+B@(c+offset)
        print("offset",offset,"rnorm",np.linalg.norm(r),"class projection",Un@r)
    np.save("/work/conv4_coeff_"+str(ridge)+".npy",c)
print("\ncommon coefficients")
for scale in [.3,.5,1.,1.5]:
    r=w["conv5_b"]+B@np.full(96,scale)
    print(scale,"rnorm",np.linalg.norm(r),"class",Un@r)
