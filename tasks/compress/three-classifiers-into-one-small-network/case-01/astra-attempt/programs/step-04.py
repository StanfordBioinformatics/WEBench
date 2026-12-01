# WHY: Select a fixed kernel-coefficient metric by balancing supplied filter energies against parameter-derived scales.
import numpy as np
D = np.load("/work/source_weights.npz")
U = np.load("/work/bias_directions.npz")
w = np.concatenate([D[f"m{j}_conv1_w"] for j in range(3)])
u = np.concatenate([U[f"m{j}_offset1"] for j in range(3)])
coords = np.array([(y,x) for y in range(3) for x in range(5)])
dist = np.sqrt(((coords[:,None]-coords[None,:])**2).sum(2))
a = w.reshape(96,3,15)
records = []
for ell in [.5,1,2,3,4,6,8,12,16,24,32,48,64,96]:
    for rho in [0,.3,.5,.7,.8,.9,.95,.98,.99]:
        cs = np.exp(-dist/ell)
        cc = (1-rho)*np.eye(3)+rho*np.ones((3,3))
        energy = np.einsum("nic,ij,cd,njd->n",a,cc,cs,a,optimize=True)
        ratios = np.sqrt(np.maximum(energy,1e-20))/u
        score = float(np.var(np.log(ratios)))
        records.append((score,ell,rho,float(np.exp(np.mean(np.log(ratios))))))
records.sort()
for r in records[:12]:
    print("log-energy imbalance, spatial length, color coupling, scale:",np.round(r,5))
score,ell,rho,scale = records[0]
cs = np.exp(-dist/ell)
cc = (1-rho)*np.eye(3)+rho*np.ones((3,3))
L = np.linalg.cholesky(np.kron(cc,cs))
v = w.reshape(96,-1) @ L
v /= np.linalg.norm(v,axis=1)[:,None]
g = v @ v.T
np.fill_diagonal(g,-1)
print("Nearest-filter cosine in selected metric:",np.round(np.quantile(g.max(1),[0,.25,.5,.75,1]),3))
np.savez("/work/coefficient_metric.npz",ell=np.float64(ell),rho=np.float64(rho),scale=np.float64(scale))
