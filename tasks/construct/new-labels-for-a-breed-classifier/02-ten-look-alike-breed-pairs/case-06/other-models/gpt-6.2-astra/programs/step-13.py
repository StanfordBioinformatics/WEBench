# WHY: Measure the signed asymmetry of each pair contrast using its even-direction tensor contracted with its normal.
exec(open('/work/geom.py').read())
exec(open('/work/even.py').read())
np.set_printoptions(precision=2,suppress=True)
_,bt,g=make(R)
l=g['l'];w=g['width'];N=g['N'];v=g['v'];z=g['z']
Qv=(D*(g['s']*g['f'])*g['ang'])@N
qvv=np.sum(Qv*v,axis=1)
fac=l/w
odd= (2*phi(z)*fac)[:,None]*(Qv-.5*((1-z*z)*fac**2*qvv)[:,None]*v)
print('Qvv / length',qvv/l)
print('norm of asymmetry target relative to contrast length',np.linalg.norm(odd,axis=1)/l)
print('component along contrast normal',np.sum(odd*v,1)/l)
