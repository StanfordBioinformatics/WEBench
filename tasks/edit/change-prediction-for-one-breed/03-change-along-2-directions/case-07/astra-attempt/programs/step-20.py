# WHY: Construct one analytic rank-two prototype-gated edit from summary means and fixed output-weight geometry.
import numpy as np
Q=np.load("/work/head.npz")
M=np.load("/work/measured.npz")
S=np.load("/work/summaries.npz")
A=Q["fc1_w"]; b=Q["fc1_b"]; C=Q["fc2_w"]
P=S["photo_mean"]; breeds=M["B"]; pred=M["L"].argmax(1)

# Task-cohort summaries: success is graded on target photographs with source output 2.
target_mean=P[(breeds==8)&(pred==2)].mean(0)
close_means=[]
for breed in [9,10,11]:
    mask=(breeds==breed)&(pred==2)
    if not mask.any():
        mask=(breeds==breed)
    close_means.append(P[mask].mean(0))
close_mean=np.mean(close_means,axis=0)

# Fixed label-independent channel normalization, followed by a cosine-bisector contrast.
second=S["global_second"]
scale=np.sqrt(second+0.25*second.mean())
t=target_mean/scale
c=close_mean/scale
t=t/np.linalg.norm(t)
c=c/np.linalg.norm(c)
direction=(t-c)/scale
direction=direction/(direction@target_mean)
gate=np.r_[direction,0.0]  # Angular bisector, with no fitted intercept.

# Weight-only output geometry: equal cat increments, destination above source.
j,k=32,76
ratio=-(C[0,j]-C[1,j])/(C[0,k]-C[1,k])
q=C[:,j]+ratio*C[:,k]
assert ratio>0 and q[3]>q[2] and q[3]>q[0]
gain=32.0
alpha=gain/(q[3]-q[2])
beta=ratio*alpha
U=np.zeros((128,2),dtype=np.float64)
U[j,0]=1.0
U[k,1]=1.0
V=np.stack([alpha*gate-np.r_[A[j],b[j]],
            beta*gate-np.r_[A[k],b[k]]]).astype(np.float64)
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design.npz",target_mean=target_mean,close_mean=close_mean,
         scale=scale,gate=gate,rows=np.array([j,k]),q=q,alpha=alpha,beta=beta)

print("Rows:",j,k,"positive mixture ratio:",ratio)
print("Outgoing mixture:",q)
print("Cat-logit increment difference:",q[0]-q[1])
print("Destination-vs-cat / destination-vs-source ratio:",
      (q[3]-q[0])/(q[3]-q[2]))
print("Summary contrast at target and close means:",
      direction@target_mean,direction@close_mean)
print("RMS-scaled prototype cosine:",t@c)
print("U/V shapes:",U.shape,V.shape)
print("Maximum absolute entries:",abs(U).max(),abs(V).max())
print("Rank upper bound: 2")
