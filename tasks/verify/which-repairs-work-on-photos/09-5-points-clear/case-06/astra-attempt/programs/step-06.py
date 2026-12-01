# WHY: Detect exact interpolation and row-mixing relationships from the supplied weights.
import numpy as np
np.set_printoptions(precision=10,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
b0=B+D2[0]; e=D2[7]-D2[0]
for i,k in [(0,10),(4,9)]:
    v=b0[k,:-1]-b0[i,:-1]
    alpha=e[i,:-1]@v/(v@v)
    print('row pair',i,k,'mixing strength',alpha,'residual',np.linalg.norm(e[i,:-1]-alpha*v),
          'extra biases',e[[i,k],-1]-alpha*np.array([b0[k,-1]-b0[i,-1],b0[i,-1]-b0[k,-1]]))
def quant_err(x):
    err=x-x.astype(np.float32).astype(np.float64)
    return np.linalg.norm(err),np.max(np.abs(err)),np.mean(err==0)
for j in range(10):
    print('candidate',j,'factor f32 errors',quant_err(W[f'cand{j}_U1']),quant_err(W[f'cand{j}_V1']))
print('\nOutput target float32 consistency at selected scales')
for j in [0,1,2,3,4,6,8]:
    vals=[]
    for s in [.25,.4,.5,.6,.65,.7,.75,.8,.85,.9,.95,.99,1.,1.05,1.1,1.125,1.2,1.25,1.5,2.,2.4]:
        err=quant_err(B+D2[j]/s)[0]
        vals.append((err,s))
    print(j,sorted(vals)[:6])
print('reference detailed',quant_err(B+D2[2]/.85))
