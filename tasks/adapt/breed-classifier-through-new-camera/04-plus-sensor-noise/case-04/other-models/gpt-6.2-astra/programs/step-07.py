# WHY: Quantify the blur/noise and gamma nonlinear terms in the inferred image metric, without running either network.
exec(open('/work/metric.py').read());exec(open('/work/spec.py').read())
H1=np.cos(np.outer(om,np.arange(-5,6)))@blur
H=H1[None,:]*H1[:,None]
cb=np.einsum('yxij,yx->ij',spec,H**2)/(K*K)
cu=M@cb@M.T
nu=16*(W['cam_noise'][0]**2+W['cam_noise'][1]**2*(.5+M@mu/4))
np.set_printoptions(precision=4,suppress=True)
print('blurred RGB covariance',cb,'pregamma covariance',cu,'pregamma noise power',nu,sep='\n')
cm=M@mu; der=gamma*(1+cm/2)**(gamma-1)
d2=der*(gamma-1)/(2+cm)
print('gamma tangent slopes',der,'mean q correction to 2nd order',.5*d2*(np.diag(cu)+nu))
print('source adjacent covariance',np.fft.ifft2(spec,axes=(0,1))[1,0].real)
for i in [0,2,4,8,12,16,24,32,42,48]:
    print(i, 'Sx eig',np.linalg.eigvalsh(spec[i,0]),'observed eig signal/noise (without gamma)',np.linalg.eigvalsh((M@spec[i,0]@M.T)*(H[i,0]**2)/(np.sqrt(nu[:,None]*nu[None,:]))))
