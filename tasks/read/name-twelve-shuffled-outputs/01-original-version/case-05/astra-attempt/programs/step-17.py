# WHY: Reconstruct initialization weights from the independently verified seed and compare them with shuffled head rows.
import numpy as np
from scipy.optimize import linear_sum_assignment
seed=214408111
rr=np.random.RandomState(seed).randint(0,2**32,328000,dtype=np.uint32)
uniform=(rr&0xffffff).astype(float)/2**24*2-1
base=325952
init=uniform[base:base+1536].reshape(12,128)/np.sqrt(128)
actual=np.asarray(W["fc2_w"])
def rowcorr(a,b):
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    return (a@b.T)/np.linalg.norm(a,axis=1)[:,None]/np.linalg.norm(b,axis=1)[None,:]
S=rowcorr(actual,init)
u,j=linear_sum_assignment(-S)
print("head-initialization correlation matrix:\n",np.round(S,3))
print("unit -> initialization row:",j.tolist())
print("assigned correlations:",np.round(S[u,j],3))
print("rowwise best:",np.argmax(S,axis=1).tolist())
print("initial biases:",np.round(uniform[base+1536:base+1548]/np.sqrt(128),5))
print("reordered trained biases:",np.round(np.asarray(W["fc2_b"])[np.argsort(j)],5))
# Independent check of the whole fc1 weight matrix.
fc1init=uniform[309440:325824].reshape(128,128)/np.sqrt(128)
print("fc1 full correlation:",np.corrcoef(fc1init.ravel(),np.asarray(W["fc1_w"]).ravel())[0,1])
np.savez("/work/init_recovery.npz",seed=np.array(seed),S=S,init_fc2=init,
         init_fc2_b=uniform[base+1536:base+1548]/np.sqrt(128),
         original_row=j,init_fc1=fc1init)
