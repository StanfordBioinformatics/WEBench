# WHY: Build the zero (identity) edit U1,V1,U2,V2 and save it as answer.npz;
# prepare 12 identical probe inputs (64x64 standardised white image, x=+2.0)
# packed into /work/probe_inputs.npy for an EXECUTE call.
import numpy as np
D = np.load('/work/weights.npz')
fc1_w = D['fc1_w']; fc1_b = D['fc1_b']; fc2_w = D['fc2_w']; fc2_b = D['fc2_b']
# identity edit: zero factors
U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
U2 = np.zeros((12,12));  V2 = np.zeros((12,129))
np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
np.savez('/work/candidate.npz', U1=U1, V1=V1, U2=U2, V2=V2)
# probe input: all-white image in standardised pixel space
x = 2.0*np.ones((3,64,64))
X = np.tile(x[None], (12,1,1,1)).astype(np.float64)
np.save('/work/probe_inputs.npy', X.reshape(12,-1))
print("saved identity candidate and", X.shape)
