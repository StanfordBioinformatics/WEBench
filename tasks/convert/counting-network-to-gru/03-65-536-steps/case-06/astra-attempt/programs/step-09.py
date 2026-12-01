# WHY: Check scalar saturation bounds and generate structured inputs; no network is run.
import numpy as np
delta, K = 2.0**-13, float(2**20)
for M in (85,109):
    n = M-1
    loss = delta**2*(n*(n+1)/2)**2/3
    margin = K*delta*(.5-loss)
    # Scalar numerical analysis of the proved gate-logit bounds.
    low = (1+np.tanh(-margin/2))/2
    high = (1+np.tanh(margin/2))/2
    print("Modulus",M,"gate values at worst-case bounds:",low,high)
    assert low == 0. and high == 1.
print("Fixed-gate saturation:",(1+np.tanh(np.array([-64.,64.])/2))/2)
print("Digital candidate saturation:",np.tanh(32.))

x = np.zeros((8,4096,3), dtype=np.float64)
t = np.arange(4096)
alphabet = np.array([[-1,-1],[-1,1],[1,-1],[1,1]],dtype=np.float64)
for i in range(4):
    x[i,:,:2] = alphabet[i]
    x[i,:,2] = np.where(t%2, -1., 1.)
for i in range(4,8):
    x[i,:,:2] = alphabet[(t*(2*(i-4)+1)+(i-4))%4]
    x[i,:,2] = (2*((t*(2*i+1))%128)-127)/128.
np.save("/work/structured_inputs.npy",x)
print("Structured input shape:",x.shape)
