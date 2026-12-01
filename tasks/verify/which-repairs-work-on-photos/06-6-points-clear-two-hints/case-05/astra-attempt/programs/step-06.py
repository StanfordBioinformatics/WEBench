# WHY: Compare algebraic head-weight products and update alignment; no inputs, ReLU evaluations, or activations are computed.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D1=[W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]
D2=[W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
def product(X,Y):
    R=Y[:,:128]@X
    R[:,128]+=Y[:,128]
    return R-R.mean(axis=0,keepdims=True)
P0=product(A,B)
Ps=np.array([product(A+D1[j],B+D2[j]) for j in range(10)])
E=(Ps-P0).reshape(10,-1)
G=E@E.T
print("Algebraic product-update cosines:")
print(G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]))
print("Product-update norms:",np.linalg.norm(E,axis=1))
print("Distances to candidate 8 product:",np.linalg.norm(Ps-Ps[8],axis=(1,2)))
print("Source distance to candidate 8 product:",np.linalg.norm(P0-Ps[8]))
print("\nInput-side singular directions for family representatives:")
V={}
for j in [0,7,4]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    V[j]=v[:2]
for a,b in [(0,7),(0,4),(7,4)]:
    print(a,b,"right-component inner products",V[a]@V[b].T)
print("\nUpdate mean component versus remaining component:")
for j in range(10):
    step=D1[j][:,:128].mean(1)
    source_mu=A[:,:128].mean(1)
    changed=np.linalg.norm(D1[4],axis=1)>1e-8
    print(j,"mean-step norm on changed / otherwise unchanged rows:",
          np.linalg.norm(step[changed]),np.linalg.norm(step[~changed]),
          "result mean norm on changed rows:",np.linalg.norm((source_mu+step)[changed]))
