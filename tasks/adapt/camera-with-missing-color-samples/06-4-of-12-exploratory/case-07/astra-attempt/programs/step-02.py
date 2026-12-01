# WHY: Recover patch moments from supplied weights and stored BN statistics only.
# No images, network outputs, or computed activations are used.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=150)
K = W["conv1_w"].reshape(96,12)
m = W["bn1_mean"]
v = W["bn1_var"]
mu = np.linalg.lstsq(K, m, rcond=None)[0]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.stack([K[:,i]*K[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
coef = np.linalg.lstsq(D,v,rcond=None)[0]
S = np.zeros((12,12))
for x,(i,j) in zip(coef,pairs):
    S[i,j]=S[j,i]=x
print("Mean estimate by RGB and site:\n",mu.reshape(3,4))
print("Mean relative residual:",np.linalg.norm(K@mu-m)/np.linalg.norm(m))
print("Full covariance design condition:",np.linalg.cond(D))
print("Full covariance relative residual:",np.linalg.norm(D@coef-v)/np.linalg.norm(v))
print("Full covariance eigenvalues:",np.linalg.eigvalsh(S))
print("Full covariance:\n",S)
M = np.zeros((4,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        M[s,np.arange(3)*4+s]=W["cam_resp"][a,b,0,:]
R=W["cam_resp"][:,:,0,:].reshape(4,3)
print("Constant-cell camera singular values:",np.linalg.svd(R,compute_uv=False))

# Stationary, reflection-symmetric covariance basis:
# each displacement category has a symmetric 3x3 colour covariance.
coords = [(a,b) for a in range(2) for b in range(2)]
B=[]
labels=[]
for dist in ("same","horizontal","vertical","diagonal"):
    for c in range(3):
        for d in range(c,3):
            E=np.zeros((12,12))
            for s,(a,b) in enumerate(coords):
                for t,(aa,bb) in enumerate(coords):
                    typ=("same" if s==t else
                         "horizontal" if a==aa else
                         "vertical" if b==bb else "diagonal")
                    if typ==dist:
                        E[4*c+s,4*d+t]=1
                        E[4*d+s,4*c+t]=1
            B.append(E)
            labels.append((dist,c,d))
B=np.array(B)
Ds=np.einsum("oi,kij,oj->ok",K,B,K)
theta=np.linalg.lstsq(Ds,v,rcond=None)[0]
Ss=np.einsum("k,kij->ij",theta,B)
print("Stationary fit relative residual:",np.linalg.norm(Ds@theta-v)/np.linalg.norm(v))
print("Stationary covariance eigenvalues:",np.linalg.eigvalsh(Ss))
for name in ("same","horizontal","vertical","diagonal"):
    C=np.zeros((3,3))
    for val,(dist,c,d) in zip(theta,labels):
        if dist==name: C[c,d]=C[d,c]=val
    print(name,"\n",C)
np.savez("/work/moment_analysis.npz",K=K,mu=mu,S=S,Ss=Ss,M=M,B=B,Ds=Ds,theta=theta)
