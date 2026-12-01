# WHY: Identify exact algebraic relationships among candidate edits and source weights, without evaluating networks.
import numpy as np
H=np.load("/work/heads.npz")
np.set_printoptions(precision=6,suppress=True,linewidth=180)
D={l:[H[f"D{l}_{j}"] for j in range(10)] for l in (1,2)}
def compare(X,Y):
    s=np.vdot(X,Y)/np.vdot(Y,Y)
    R=X-s*Y
    return s,np.linalg.norm(R),np.linalg.svd(R,compute_uv=False)[:6]
for l in (1,2):
    print("layer",l)
    for j,k in [(9,0),(5,0),(7,0),(2,6),(1,8)]:
        print(j,k,"full",compare(D[l][j],D[l][k]))
        if l==2:
            s,r,sv=compare(D[l][j][:,:-1],D[l][k][:,:-1])
            R=D[l][j]-s*D[l][k]
            print("nonbias scale/resid",s,r,sv)
            print("remaining bias",R[:,-1])
    # Compare each edit with row/column centering of its source layer.
    A=H[f"A{l}"]
    transforms={"rowmean":-np.outer(A[:,:-1].mean(axis=1),np.r_[np.ones(128),0]),
                "colmean":-np.tile(A.mean(axis=0),(A.shape[0],1))}
    for name,T in transforms.items():
        print(name,[(j,round(compare(D[l][j],T)[0],6),round(compare(D[l][j],T)[1],6)) for j in range(10)])
print("D1 rank1 pair singular vector cosines with D1_6 leading components")
U,s,V=np.linalg.svd(D[1][6],full_matrices=False)
for j in (0,3,4,7,9):
    Uj,sj,Vj=np.linalg.svd(D[1][j],full_matrices=False)
    print(j,"left",U[:,:12].T@Uj[:,0],"right",V[:12]@Vj[0])
print("source fc2 row means",H["A2"][:,:-1].mean(axis=1))
for j in range(10):
    print(j,"fc2 row means",(H["A2"]+D[2][j])[:,:-1].mean(axis=1))
