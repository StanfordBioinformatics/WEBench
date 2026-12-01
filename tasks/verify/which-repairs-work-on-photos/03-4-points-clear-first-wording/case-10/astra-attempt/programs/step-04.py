# WHY: Decompose output-weight changes into row mixing, row centering, and group-scaled edit components; no inputs or network outputs are used.
import numpy as np
z=np.load("/work/heads.npz")
A,B,As,Bs,D1s,D2s=[z[k] for k in ["A","B","As","Bs","D1s","D2s"]]
np.set_printoptions(precision=6,suppress=True,linewidth=190)
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
T=np.eye(12)
for p,q in [(1,8),(4,9),(5,7)]:
    T[p,p]=T[q,q]=1-.35625; T[p,q]=T[q,p]=.35625
B0base=np.linalg.solve(T,Bs[0])
print("unmixed 0 vs4 row norms:",np.linalg.norm(B0base-Bs[4],axis=1))
for j in [0,4,5,7]:
    BB=B0base if j==0 else Bs[j]
    print("candidate",j,"vs7 group deltas:")
    for g in groups:
        X=BB[g]-B[g]; Y=D2s[7,g]
        t=np.vdot(X,Y)/np.vdot(Y,Y)
        print(g,"scale",t,"residual",np.linalg.norm(X-t*Y))
print("unmixed0 vs4 group deltas:")
for g in groups:
    X=B0base[g]-B[g]; Y=D2s[4,g]
    t=np.vdot(X,Y)/np.vdot(Y,Y)
    print(g,"scale",t,"residual",np.linalg.norm(X-t*Y))
print("5 vs7 group deltas excluding biases:")
for g in groups:
    X=D2s[5,g,:-1]; Y=D2s[7,g,:-1]
    t=np.vdot(X,Y)/np.vdot(Y,Y)
    print(g,"scale",t,"residual",np.linalg.norm(X-t*Y),"bias residual",D2s[5,g,-1]-t*D2s[7,g,-1])

print("\nCandidate1 output edit residual after projecting out uniform hidden direction and bias:")
Q=np.eye(129); Q[:128,:128]-=np.ones((128,128))/128; Q[-1,-1]=0
E=D2s[1]@Q
print("sv",np.linalg.svd(E,compute_uv=False))
print("row norms",np.linalg.norm(E,axis=1))
# Test whether residual is a row transform of the source output weights.
BC=B@Q
M=(Bs[1]@Q)@np.linalg.pinv(BC)
print("source row map residual:",np.linalg.norm(Bs[1]@Q-M@BC))
print("map:\n",M)
print("source/new candidate1 biases:",B[:,-1],Bs[1,:,-1])
np.savez("/work/decomposed.npz",B0base=B0base,T=T)
