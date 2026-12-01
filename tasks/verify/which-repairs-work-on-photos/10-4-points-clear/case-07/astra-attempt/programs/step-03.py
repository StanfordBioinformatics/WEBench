# WHY: Compare edit geometry and singular spectra to identify shared mechanisms and added damage.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,
    W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
print("source fc2 biases",B[:,-1])
print("source fc2 row means",B[:,:-1].mean(1))
print("source fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
for layer in range(2):
    print("\nLAYER", layer+1)
    print("pairwise distances\n",np.array([[np.linalg.norm(d[layer]-e[layer]) for e in D] for d in D]))
    print("cosines\n",np.array([[np.vdot(d[layer],e[layer])/(np.linalg.norm(d[layer])*np.linalg.norm(e[layer])) for e in D] for d in D]))
for j,(d,e) in enumerate(D):
    u,s,v=np.linalg.svd(d,full_matrices=False)
    print("\ncand",j,"D1 SV",s[:13], "D1 bias norm",np.linalg.norm(d[:,-1]),
          "V1 last",v[:min(3,np.sum(s>1e-6)),-1])
    print("D2 SV",np.linalg.svd(e,compute_uv=False))
    print("D2 row norms",np.linalg.norm(e,axis=1))
    print("D2 row means",e[:,:-1].mean(1))
    print("D2 bias",e[:,-1])
