# WHY: Construct a hierarchical, regularized coarsening entirely from source weight contrasts.
import numpy as np
D=np.load("/work/head_weights.npz")
A,b,F,c=[D[k] for k in ["A","b","F","c"]]
groups=[[2,4],[0,1,3,5],[9,10,11,12,13,15,17,19],[6,7,8,14,16,18]]
Y=np.zeros((4,20),dtype=np.float64)
for k,g in enumerate(groups): Y[k,g]=1.
J=np.eye(20)-np.ones((20,20))/20.
T0=Y@J
L=np.array([[.5,.5,-.5,-.5],[1.,-1.,0.,0.],[0.,0.,1.,-1.]])
K=.5*np.array([[1.,1.,0.],[1.,-1.,0.],[-1.,0.,1.],[-1.,0.,-1.]])
Q0=L@T0

def residual_operator(partition):
    rows=[]
    for group in partition:
        avg=np.zeros(20)
        avg[group]=1./len(group)
        for i in group:
            row=-avg.copy()
            row[i]+=1.
            rows.append(row)
    return np.array(rows,dtype=np.float64)

partitions=[
    [list(range(6)),list(range(6,20))],
    [groups[0],groups[1]],
    [groups[2],groups[3]]
]
names=["species","cat coat","dog coat"]
Q=[]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for k,partition in enumerate(partitions):
    E=residual_operator(partition)
    R=E@A
    lam=float(np.linalg.svd(R,compute_uv=False)[0]**2)
    # This is the ridge projection I - R.T (R R.T + lambda I)^(-1) R,
    # represented as a mixing of existing affine source rows.
    q=Q0[k]-(Q0[k]@A@R.T)@np.linalg.solve(R@R.T+lam*np.eye(len(R)),E)
    original=Q0[k]@A
    projected=q@A
    gain=np.linalg.norm(original)/np.linalg.norm(projected)
    q*=gain
    Q.append(q)
    edited=q@A
    print(names[k],"lambda",lam,"norm-restoring gain",gain,
          "cosine with original",original@edited/np.linalg.norm(original)/np.linalg.norm(edited),
          "bias",float(q@b))
    print("  original/edited coefficient sum:",original.sum(),edited.sum())
    print("  within-breed overlap ratio:",
          np.linalg.norm(edited@R.T)/np.linalg.norm(original@R.T))
Q=np.array(Q)
T=K@Q
new_w=np.asarray(T@A,dtype=np.float64)
new_b=np.asarray(T@b,dtype=np.float64)
assert new_w.shape==(4,128) and new_b.shape==(4,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w))<=1e6 and np.max(np.abs(new_b))<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)
np.savez("/work/construction.npz",source_mixing=T,hierarchical_mixing=Q,
         baseline_mixing=T0)
print("Saved /work/answer.npz")
print("Output row norms:",np.linalg.norm(new_w,axis=1))
print("Output biases:",new_b)
print("Maximum absolute entry:",max(np.max(np.abs(new_w)),np.max(np.abs(new_b))))
print("Row-sum centering residual:",np.max(np.abs(new_w.sum(axis=0))))
print("Affine-mixing row-sum residual:",np.max(np.abs(T.sum(axis=1))))
