# WHY: Solve the sensor covariance equations under the stated angle/gain bounds,
# using only source and deployment summary statistics.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import block_diag

s = np.load("/work/statistics.npz")
C, S, mu, m = [s[k] for k in ["C","S","mu","m"]]
planes = s["planes"].astype(int)
n = int(s["n"])
order = planes.ravel()
Cp = C[np.ix_(order,order)]
Sp = S[np.ix_(order,order)]
J = np.linalg.inv(Cp)
limit = 4*np.pi/9

def mat(p):
    theta, ell = p[:6], p[6:]
    return block_diag(*[
        np.exp(l)*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        for t,l in zip(theta,ell)
    ])

p0 = np.zeros(12)
for b in range(6):
    ii = slice(2*b,2*b+2)
    ec, vc = np.linalg.eigh(Cp[ii,ii])
    es, vs = np.linalg.eigh(Sp[ii,ii])
    t = np.arctan2(vs[1,-1],vs[0,-1])-np.arctan2(vc[1,-1],vc[0,-1])
    t = (t+np.pi/2)%np.pi-np.pi/2
    p0[b] = np.clip(t, -limit,limit)
    p0[6+b] = np.clip(0.5*np.log(np.mean(es/ec)), -.4,.4)
    print("pair", b, "source eig", ec, "deployment eig", es,
          "initial angle(deg)", np.degrees(t), "log gain", p0[6+b])

def objective(p):
    D = np.linalg.inv(mat(p))
    return (n-1)/2*(4*p[6:].sum()+np.sum(J*(D@Sp@D.T)))

bounds = [(-limit,limit)]*6+[(-.4,.4)]*6
fit = minimize(objective, p0, method="L-BFGS-B", bounds=bounds,
               options={"ftol":1e-13,"gtol":1e-8,"maxiter":1000})
p = fit.x
A = np.zeros((12,12))
A[np.ix_(order,order)] = mat(p)
beta = m-A@mu
print("covariance optimization:", fit.success, fit.message)
print("angles (degrees):", np.degrees(p[:6]))
print("gains:", np.exp(p[6:]))
print("implied offsets:", beta)
print("offset-bound excess:", np.maximum(np.abs(beta)-1.5,0))

# Local curvature of the sensor-statistics objective, not a network objective.
h = 1e-4
H = np.zeros((12,12))
for i in range(12):
    ei = np.eye(12)[i]*h
    for j in range(i+1):
        ej = np.eye(12)[j]*h
        H[i,j] = H[j,i] = (
            objective(p+ei+ej)-objective(p+ei-ej)
            -objective(p-ei+ej)+objective(p-ei-ej))/(4*h*h)
V = np.linalg.inv(H)
print("unconstrained local angle SD(deg):", np.degrees(np.sqrt(np.diag(V)[:6])))
print("unconstrained local log-gain SD:", np.sqrt(np.diag(V)[6:]))
print("mean sampling SD:", np.sqrt(np.diag(A@C@A.T)/n))
np.savez("/work/covariance_fit.npz", p=p, A=A, beta=beta, V=V, p0=p0, objective=fit.fun)

# Save a direct moment-correction candidate as a baseline design.
net = dict(np.load("/work/source.npz"))
net["mu"] = m.copy()
net["P"] = net["P"] @ np.linalg.inv(A)
np.savez("/work/moment_candidate.npz", **net)
