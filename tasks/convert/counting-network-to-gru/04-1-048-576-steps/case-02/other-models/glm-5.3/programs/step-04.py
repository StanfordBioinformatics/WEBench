# WHY: Organize the source weights into readable triples, and generate probe input sequences (public law) to later run through the source via EXECUTE.
import numpy as np
z = np.load('/work/_public.npz')
W,U,b,V,c = z['W'],z['U'],z['b'],z['V'],z['c']
print("=== V triples (out, unit, coef) ===")
for o in range(4):
    print("out %d: c=%g"%(o,c[o]), [(j,V[o,j]) for j in np.nonzero(V[o])[0]])
print("=== per-unit summary ===")
for i in range(52):
    print("unit %2d b=%-12g U=%s" % (i, b[i], np.array2string(U[i],precision=6)))
    print("        reads:", [(j, W[i,j]) for j in np.nonzero(W[i])[0]])
    col = [(j, W[j,i]) for j in np.nonzero(W[:,i])[0]]
    print("        read by:", col, " V:", [(o,V[o,i]) for o in range(4) if V[o,i]!=0])

# probe inputs: 8 random-law sequences of 512 steps
rng = np.random.default_rng(12345)
k, T = 8, 512
x = np.zeros((k,T,3))
x[:,:,0] = rng.choice([-1.0,1.0], size=(k,T))
x[:,:,1] = rng.choice([-1.0,1.0], size=(k,T))
kk = rng.integers(0,128, size=(k,T))
x[:,:,2] = (2*kk-127)/128.0
np.save('/work/inputs_rand8x512.npy', x)
print("saved inputs", x.shape)
