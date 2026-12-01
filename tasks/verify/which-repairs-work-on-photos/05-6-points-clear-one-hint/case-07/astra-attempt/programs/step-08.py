# WHY: Verify a shared restoration scale using output-weight decay, then compare candidates with the weight-derived reference.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=[np.column_stack((W[f"fc{i}_w"],W[f"fc{i}_b"])) for i in (1,2)]
D=[[W[f"cand{j}_U{i}"]@W[f"cand{j}_V{i}"].T for i in (1,2)] for j in range(10)]
c=np.float32(1-1e-3*5e-4)
orig=A[1][:,2].astype(np.float32).copy()
for _ in range(392): orig=(orig/c).astype(np.float32)
delta=orig.astype(np.float64)-A[1][:,2]
for j in range(10):
    e=D[j][1][:,2]
    t=e@delta/(delta@delta)
    print(j,"fc2 dead-column scale",t,"residual",np.linalg.norm(e-t*delta),"column norm",np.linalg.norm(e))
t=1.9125
H=[A[l]+D[4][l]/t for l in range(2)]
print("reference fc1 mean norm",np.sqrt(128)*np.linalg.norm(H[0][:,:128].mean(1)))
print("reference fc2 means",H[1][:,:128].mean(1))
print("reference fc2 biases",H[1][:,128])
for j in range(10):
    print("CAND",j)
    for l in range(2):
        R=A[l]+D[j][l]
        E=R-H[l]
        if l==1:
            E=E-E.mean(0,keepdims=True)  # Discard class-common logit shifts.
        m=E[:,:128].mean(1)
        print("layer",l+1,"error total/constant/centered/bias",
              np.linalg.norm(E),np.sqrt(128)*np.linalg.norm(m),
              np.linalg.norm(E[:,:128]-m[:,None]),np.linalg.norm(E[:,128]))
    # Matrix products compare linear weight paths, not activations or outputs for inputs.
    P=(A[1]+D[j][1])[:,:128]@(A[0]+D[j][0])
    Q=H[1][:,:128]@H[0]
    P-=P.mean(0); Q-=Q.mean(0)
    print("linear weight-path error",np.linalg.norm(P-Q),"reference norm",np.linalg.norm(Q))
np.savez("/work/weight_reference.npz",H1=H[0],H2=H[1])
