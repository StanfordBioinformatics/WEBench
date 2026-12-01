# WHY: Compare analytic Adam-like contrast directions against first-layer weight statistics only.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
a=A[:,:128]; b=B[:,:128]; y=a.mean(1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
src=np.array([5,9,11,2,7,10]); dst=np.array([4,4,4,8,8,8])
D=(b[dst]-b[src]).T
F=np.column_stack((D[:,:3].mean(1),D[:,3:].mean(1)))
N=np.zeros((12,4));N[[0,1,3,6],range(4)]=1;N-=N.mean(0)
T=np.column_stack((np.ones(128),b.T@N))
P=lambda X:X-T@np.linalg.lstsq(T,X,rcond=None)[0]
yp=P(y)
print("Amean residual after unaffected-space removal: std",np.std(yp))
descriptions={}
descriptions["linear"]=F
rms=np.sqrt(np.mean(D*D,axis=1))
descriptions["rms_normalized"]=F/np.maximum(rms,0.02)[:,None]
descriptions["soft_rms_normalized"]=F/np.sqrt(rms*rms+0.05**2)[:,None]
descriptions["sqrt_rms_normalized"]=F/np.sqrt(np.maximum(rms,0.02))[:,None]
descriptions["tanh"]=np.tanh(F/0.10)
for name,L in descriptions.items():
 Lp=P(L)
 c=np.linalg.lstsq(Lp,y,rcond=None)[0]
 delta=Lp@c
 print(name,"coefs",c,"std removed",np.std(delta),
       "remaining std",np.std(yp-delta),"shift quantiles",np.percentile(delta,[0,5,25,50,75,95,100]),
       "bias coefs",np.linalg.lstsq(Lp,A[:,-1],rcond=None)[0])
 print("left-direction norms",np.linalg.norm(Lp,axis=0))
# Inspect the output common-coordinate direction after removal of learned weight modes.
u,s,v=np.linalg.svd(a,full_matrices=False)
for r in [8,12]:
 d=np.ones(128)-u[:,:r]@(u[:,:r].T@np.ones(128))
 print("output offset direction, rank",r,"quantiles",np.percentile(d,[0,5,25,50,75,95,100]))
print("contrast RMS quantiles",np.percentile(rms,[0,5,25,50,75,95,100]))
