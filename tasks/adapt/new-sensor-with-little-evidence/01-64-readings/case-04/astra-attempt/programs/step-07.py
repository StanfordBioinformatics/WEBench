# WHY: Finalize the analytic normalization change and verify tensor integrity
# and stability across independent posterior-chain groups, without network execution.
import numpy as np
import sys
sys.path.insert(0,"/work")
import sensor_model as sm

source = dict(np.load("/work/source.npz"))
candidate = dict(np.load("/work/bayes_linear.npz"))
draws = np.load("/work/sensor_posterior.npy")

def correction(q):
    q = q.reshape(-1,24)
    A = sm.forward(q)
    means = np.einsum("bij,j->bi",A,sm.mu)+q[:,12:]
    mean = means.mean(axis=0)
    centered = means-mean
    cov = (A@sm.C@A.transpose(0,2,1)).mean(axis=0)
    cov += centered.T@centered/len(q)
    B = np.linalg.solve(cov,A.mean(axis=0)@sm.C).T
    return mean,B

m0,B0 = correction(draws[:,:16])
m1,B1 = correction(draws[:,16:])
print("posterior-group maximum mean difference:",np.max(np.abs(m0-m1)))
print("posterior-group relative correction difference:",
      np.linalg.norm(B0-B1)/np.linalg.norm((B0+B1)/2))

shapes = {"mu":(12,),"P":(12,12),"W1":(32,12),"b1":(32,),
          "W2":(64,32),"b2":(64,),"W3":(8,64),"b3":(8,)}
answer = {}
for k,shape in shapes.items():
    a = np.array(candidate[k],dtype=np.float64,copy=True)
    assert a.shape == shape
    assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6
    answer[k] = a
for k in ["W1","b1","W2","b2","W3","b3"]:
    assert np.array_equal(answer[k],source[k])
np.savez("/work/answer.npz",**answer)
print("saved /work/answer.npz")
print("maximum absolute submitted entry:",
      max(np.max(np.abs(a)) for a in answer.values()))
print("all six classifier-layer tensors unchanged")
