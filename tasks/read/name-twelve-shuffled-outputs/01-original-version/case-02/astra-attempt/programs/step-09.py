# WHY: Validate the recovered random initialization and recover head-row order through weight-to-weight alignment.
import numpy as np
from scipy.signal import correlate
from scipy.optimize import linear_sum_assignment
seed=243977835
rs=np.random.RandomState(seed)
raw=rs.randint(0,2**32,size=400000,dtype=np.uint32)
v=(raw&np.uint32(0xffffff)).astype(np.float64)/8388608.-1.
offset=0
for layer in range(1,7):
    a=W[f"conv{layer}_w"]
    t=a.reshape(a.shape[0],-1)
    t=(t/np.linalg.norm(t,axis=1,keepdims=True)).ravel()
    lo=max(0,offset-1024); hi=offset+2048
    c=correlate(v[lo:hi+len(t)],t,mode="valid",method="fft")
    k=int(np.argmax(c))+lo
    init=v[k:k+len(t)]
    corr=float(init@t/(np.linalg.norm(init)*np.linalg.norm(t)))
    print("conv",layer,"offset",k,"correlation",corr)
    offset=k+len(t)
a=W["fc1_w"]
t=a.ravel()
lo=300000;hi=340000
c=correlate(v[lo:hi+len(t)],t,mode="valid",method="fft")
fc1_offset=int(np.argmax(c))+lo
print("fc1 offset",fc1_offset,"correlation",np.corrcoef(t,v[fc1_offset:fc1_offset+len(t)])[0,1])
fc2_offset=fc1_offset+a.size+W["fc1_b"].size
init=v[fc2_offset:fc2_offset+1536].reshape(12,128)/np.sqrt(128)
init_b=v[fc2_offset+1536:fc2_offset+1548]/np.sqrt(128)
a=W["fc2_w"]
S=a@init.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(init,axis=1))
rows,cols=linear_sum_assignment(-S)
print("fc2 offset",fc2_offset)
print("initialization correlations\n",np.round(S,3))
print("assignment",cols)
print("matched row correlations",S[rows,cols])
print("observed biases",W["fc2_b"])
print("matched initial biases",init_b[cols])
print("fc1 bias correlation",np.corrcoef(W["fc1_b"],v[fc1_offset+16384:fc1_offset+16512])[0,1])
np.savez("/work/recovered_initialization.npz",seed=np.array(seed),fc1_offset=np.array(fc1_offset),fc2_offset=np.array(fc2_offset),fc2_w=init,fc2_b=init_b,S=S,assignment=cols)
