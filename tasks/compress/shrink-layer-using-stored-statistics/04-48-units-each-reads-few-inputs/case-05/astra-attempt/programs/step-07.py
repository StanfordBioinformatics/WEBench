# WHY: Construct the population-optimal rank-12 affine approximation in the normalized output metric.
import numpy as np
D=np.load('/work/source_weights.npz')
S=np.load('/work/moment_setup.npz')
R=np.load('/work/recovered_moments.npz')
C=(R['C']+R['C'].T)/2
scale=D['g2']/np.sqrt(D['v2'])
M=scale[:,None]*D['W2']
G=M@C@M.T
G=(G+G.T)/2
e,Q=np.linalg.eigh(G)
order=np.argsort(e)[::-1]
e=e[order]; Q=Q[:,order]
r=int(D['rank'][0])
P=Q[:,:r]
U=P/scale[:,None]
V=P.T@M
b=D['m2']-U@(V@S['mh'])
np.savez('/work/answer.npz',U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64),b=np.asarray(b,dtype=np.float64))
residual=M-scale[:,None]*(U@V)
numerator=float(np.trace(residual@C@residual.T))
denominator=float(np.sum(D['g2']**2))
print("Analytic output variance:",np.trace(G))
print("Supplied output variance:",denominator)
print("Top 20 output covariance eigenvalues:",e[:20])
print("Analytic population relative squared error:",numerator/denominator)
print("Gate:",float(D['gate'][0]))
print("Population mean preservation residual:",np.max(np.abs(U@(V@S['mh'])+b-D['m2'])))
print("First-layer variance reconstruction residual:",
      np.max(np.abs(np.einsum('ni,ij,nj->n',S['A'],R['Sigma'],S['A'])-1)))
print("Tensor maximum magnitudes:", {k:float(np.max(np.abs(a))) for k,a in [('U',U),('V',V),('b',b)]})
print("Numerical product rank:",np.linalg.matrix_rank(U@V))
print("Hidden covariance minimum eigenvalue:",np.linalg.eigvalsh(C)[0])
np.savez('/work/compression_analysis.npz',eigenvalues=e,population_error=numerator/denominator,
         population_output_covariance=G)
