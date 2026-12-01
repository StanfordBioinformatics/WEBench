# WHY: Derive spatial-pooling weights by contracting weight tensors with the already specified covariance model.
import numpy as np
from scipy.special import ndtr
d=np.load("/work/folded.npz")
A=d["A"].reshape(128,128,7)
g5=np.abs(np.asarray(W["bn5_gamma"],dtype=np.float64))
t5=np.asarray(W["bn5_beta"],dtype=np.float64)/g5
ph=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
p5=ndtr(t5)
m5=g5*(ph+t5*p5)
v5=g5*g5*((1+t5*t5)*p5+t5*ph)-m5*m5
L=np.asarray(W["conv5_w"],dtype=np.float64).reshape(128,96,7)
scale4=np.sqrt(np.asarray(W["bn3_gamma"],dtype=np.float64)**2+np.asarray(W["bn4_gamma"],dtype=np.float64)**2)
L=(L*scale4[None,:,None]).reshape(128,-1)
L/=np.linalg.norm(L,axis=1)[:,None]
G=L@L.T
coefs=[p5,ph/np.sqrt(2),-t5*ph/np.sqrt(6),(t5*t5-1)*ph/np.sqrt(24)]
C5=sum(np.outer(g5*c,g5*c)*G**m for m,c in enumerate(coefs,1))
C5+=np.diag(v5-np.diag(C5))
rho,eta,alpha=np.load("/work/upstream_metric.npz")["parameters"]
C5=alpha*((1-eta)*np.diag(v5)+eta*C5)
# K[c, p, channel, input_row] is an aligned convolution WEIGHT tensor.
K=np.zeros((128,8,128,8),dtype=np.float64)
for row in range(8):
    for t in range(7):
        ir=row+t-3
        if 0<=ir<8:
            K[:,row,:,ir]=A[:,:,t]
spatial=rho**np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
cov=np.einsum("ipct,cd,ts,iqds->ipq",K,C5,spatial,K,optimize=True)
diag=np.diagonal(cov,axis1=1,axis2=2)
corr=cov/np.sqrt(diag[:,:,None]*diag[:,None,:])
importance=np.sum(np.load("/work/tensor_source.npz")["S"]**2,axis=0)
mean_corr=np.einsum("i,ipq->pq",importance/importance.sum(),corr)
attenuation=np.array([np.mean(mean_corr**order)*np.mean(spatial**order) for order in range(1,5)])
order_weights=attenuation/attenuation[0]
print("mean vertical correlation by displacement",
      [np.mean(np.diag(mean_corr,k)) for k in range(8)])
print("pooling attenuation",attenuation)
print("relative tensor weights",order_weights)
np.save("/work/pooling_tensor_weights.npy",order_weights)
# Add those fixed algebraically-derived multipliers to the existing weight-only objective.
from pathlib import Path
code=Path("/work/tensor_compress.py").read_text()
code=code.replace("target1=Os[0]@U","target1=Os[0]@U\norder_weights=np.load('/work/pooling_tensor_weights.npy')")
code=code.replace("losses.append(loss)","scale=order_weights[mi]\n        losses.append(scale*loss)")
code=code.replace("gv=2*(V@kb-O@ks)","gv=2*scale*(V@kb-O@ks)")
code=code.replace("gB+=2*m*","gB+=2*scale*m*")
Path("/work/tensor_compress_pooled.py").write_text(code)
