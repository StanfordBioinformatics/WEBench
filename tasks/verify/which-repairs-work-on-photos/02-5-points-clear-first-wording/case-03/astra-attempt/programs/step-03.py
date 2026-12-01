# WHY: Identify algebraic mechanisms behind candidate edits using SVD and weight-to-weight least squares only.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
ua,sa,va=np.linalg.svd(A,full_matrices=False)
ub,sb,vb=np.linalg.svd(B,full_matrices=False)
print("A leading singular values",sa[:20])
print("B singular values",sb)
dirs={}
for j in [1,2,3,4,7,8,9,0,6]:
    D=H[f"A{j}"]-A
    u,s,v=np.linalg.svd(D,full_matrices=False)
    dirs[f"u{j}"]=u[:,0]; dirs[f"v{j}"]=v[0]
    av=A@v[0]
    print("\nA edit",j,"leading singular",s[0],"bias edit norm",np.linalg.norm(D[:,-1]))
    print("right vector summary: min max mean std bias",v[0].min(),v[0].max(),v[0].mean(),v[0].std(),v[0,-1])
    print("left summary: min max mean std",u[:,0].min(),u[:,0].max(),u[:,0].mean(),u[:,0].std())
    print("left cosine A*v",u[:,0]@av/np.linalg.norm(av),
          "leading source right alignment", (va[:8]@v[0]),
          "source left alignment", ua[:,:8].T@u[:,0])
    print("right final 20",v[0,-20:])
print("\nLeading edit direction cosines")
for prefix in ["u","v"]:
    js=[1,2,3,4,7,8,9,0,6]
    print(prefix,js)
    print(np.array([[dirs[f"{prefix}{i}"]@dirs[f"{prefix}{j}"] for j in js] for i in js]))
for j in range(10):
    Bj=H[f"B{j}"]
    L=Bj@np.linalg.pinv(B)
    residual=Bj-L@B
    print("\nB",j,"rowspace residual",np.linalg.norm(residual),
          "bias residual",np.linalg.norm(residual[:,-1]),
          "weight residual",np.linalg.norm(residual[:,:-1]))
    if np.linalg.norm(residual)<0.6:
        print("Mixing matrix",L)
np.savez("/work/dirs.npz",**dirs)
