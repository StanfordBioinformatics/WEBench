# WHY: Examine weight-energy balance under several analytic priors.
# This diagnostic uses folded convolution weights only; it does not infer or evaluate sample activations.
import numpy as np
z=np.load("/work/source_weights.npz")
m=np.load("/work/operator_metrics.npz")
Q=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
K=np.einsum("rc,ochw->orhw",Q,z["conv1_w"]).reshape(32,3,15)
for alpha in ("2.0","2.5","3.0"):
    for rho in (.80,.90,.95):
        e=np.zeros(32)
        for c in range(3):
            scale=(1+2*rho) if c==0 else (1-rho)
            G=m["Ixx_"+alpha]
            e+=scale*np.einsum("bi,ij,bj->b",K[:,c],G,K[:,c])
        print("alpha",alpha,"rho",rho,
              "log-energy spread",round(np.std(np.log(e)),4),
              "energy range",np.round([e.min(),np.median(e),e.max()],3),
              "filters 0/1/25",np.round(e[[0,1,25]],3))
