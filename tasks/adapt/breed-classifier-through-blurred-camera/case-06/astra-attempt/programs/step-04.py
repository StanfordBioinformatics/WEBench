# WHY: Compare camera-composed filter norms and alignments under analytic spatial/color metrics.
# This uses only weight tensors and operator Gram matrices, not network outputs or activations.
import numpy as np
z = np.load("/work/source_weights.npz")
m = np.load("/work/operator_metrics.npz")
Q = np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float)
Q /= np.linalg.norm(Q,axis=1)[:,None]
k = np.einsum("rc,ochw->orhw",Q,z["conv1_w"]).reshape(32,3,15)
color_eigs = [2.8, .1, .1]
for boundary in (True, False):
    prefix = "G" if boundary else "I"
    v = np.empty_like(k)
    e0 = np.zeros(32); e1=np.zeros(32); cross=np.zeros(32)
    for c,alpha in enumerate(("2.0","2.5","2.5")):
        xx,xy,yy = [m[prefix+t+"_"+alpha] for t in ("xx","xy","yy")]
        v[:,c] = np.linalg.solve(yy,xy.T@k[:,c].T).T
        e0 += color_eigs[c]*np.einsum("bi,ij,bj->b",k[:,c],xx,k[:,c])
        e1 += color_eigs[c]*np.einsum("bi,ij,bj->b",v[:,c],yy,v[:,c])
        cross += color_eigs[c]*np.einsum("bi,ij,bj->b",k[:,c],xy,v[:,c])
    print("\n", "Boundary-aware" if boundary else "Interior-only")
    print("filter, source squared norm, alignment, norm-restoring gain, coefficient norm ratio")
    for i in range(32):
        print(i, *np.round([e0[i],cross[i]/np.sqrt(e0[i]*e1[i]),
                          np.sqrt(e0[i]/e1[i]),np.linalg.norm(v[i])/np.linalg.norm(k[i])],4))
    print("Mean absolute DC change per color:", np.mean(abs(v.sum(-1)-k.sum(-1)),axis=0))
print("conv2 input-channel norms:", np.round(np.linalg.norm(z["conv2_w"].transpose(1,0,2,3).reshape(32,-1),axis=1),3))
