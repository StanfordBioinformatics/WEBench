# WHY: Check candidate unit semantics derived from the weights against the
# EXECUTE probe states: counters, wrap pulses, delay line, registers, FSM bits.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,n = S.shape
def chk(name, pred_fn):
    ok = True; bad = []
    for i in range(k):
        for t in range(T):
            p = pred_fn(i,t)
            v = S[i,t,:] if False else None
            if p is None: continue
            if not np.allclose(p, S[i,t,:], atol=1e-9):
                ok = False; bad.append((i,t)); break
        if not ok: break
    print(f"{name}: {'OK' if ok else 'FAIL '+str(bad[:3])}")

# counters: u41 = 8*min(A_t,85), u32 = 8*[A_t==85]
chk("u41,u32", lambda i,t: None)  # placeholder
# delay line: h26 = 8 relu(-x2_t)? check with U=-8*x2 -> h26 = relu(-8 x2_t)
print("u26 == relu(-8*x2_t)?", np.abs(S[:,:,26] - np.maximum(-8*X[:,:,2],0)).max())
print("u34 == relu(4*x2_t)?", np.abs(S[:,:,34] - np.maximum(4*X[:,:,2],0)).max())
print("u31 == relu(0.5*h26_{t-1})?", np.abs(S[:,1:,31] - np.maximum(0.5*S[:,:-1,26],0)).max(), S[:,0,31].max())
print("u2 == relu(h31_{t-1})?", np.abs(S[:,1:,2] - S[:,:-1,31]).max())
# counter A: from u41/8
A = S[:,:,41]/8.0
print("u32 == 8*[A_{t-1}==85]? i.e. relu(A_{t-1}-85)*8 clipped?",
      np.abs(S[:,1:,32] - 8*np.maximum(A[:,:-1]-85,0)).max())
# registers
print("u39 == relu(2*h31_{t-1} + h32_{t-1} - 8)?", np.abs(S[:,1:,39] - np.maximum(2*S[:,:-1,31] + S[:,:-1,32] - 8,0)).max())
print("u36 == relu(h36_{t-1} + 0.5*h39_{t-1} - 0.5*h32_{t-1})?", np.abs(S[:,1:,36] - np.maximum(S[:,:-1,36] + 0.5*S[:,:-1,39] - 0.5*S[:,:-1,32],0)).max())
print("u25 == relu(4*h6_{t-1} + h32_{t-1} - 8)?", np.abs(S[:,1:,25] - np.maximum(4*S[:,:-1,6] + S[:,:-1,32] - 8,0)).max())
print("u0 == relu(h0_{t-1} + h25_{t-1}/16 - h32_{t-1}/16)?", np.abs(S[:,1:,0] - np.maximum(S[:,:-1,0] + S[:,:-1,25]/16 - S[:,:-1,32]/16,0)).max())
