# WHY: Compare quadratic norms of BN-folded first-layer filters under analytic kernel metrics.
import sys,numpy as np
sys.path.insert(0,"/work")
from weight_compression import spatial_metric, pool_norm_shift
D=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True)
for rgbcorr in [.8,.9,.95]:
    CC=(1-rgbcorr)*np.eye(3)+rgbcorr*np.ones((3,3))
    for rho in [.8,.85,.9,.95,.975,.99,.995]:
        energies=[]
        medians=[]
        for key in ["t1_conv1_w","t2_b1_w"]:
            w=D[key]; kh,kw=w.shape[2:]
            pos=np.array([(i,j) for i in range(kh) for j in range(kw)])
            S=spatial_metric(pos,rho)
            e=np.einsum('nip,ij,pq,njq->n',w.reshape(len(w),3,-1),CC,S,w.reshape(len(w),3,-1),optimize=True)
            energies.append(e)
            medians.append(np.median(np.sqrt(e)))
        energies=np.concatenate(energies)
        print("rgb",rgbcorr,"rho",rho,"log-energy dispersion",np.std(np.log(energies)),
              "median kernel norms",medians)
for rho in [.85,.95,.975]:
    boost=pool_norm_shift(D["t2_b1_w"],.9*np.ones((3,3))+.1*np.eye(3),rho)
    print("first-layer norm shifts at",rho,boost)
