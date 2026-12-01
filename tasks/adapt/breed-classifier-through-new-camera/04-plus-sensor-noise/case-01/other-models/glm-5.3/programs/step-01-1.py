# WHY: Inspect the instance's camera parameters and source weight statistics to plan the analytic adaptation (how severe are blur, colour mix, gamma, noise).
import numpy as np
print('W type:', type(W))
names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
         'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b',
         'cam_mix','cam_gain','cam_gamma','cam_blur','cam_noise']
def A(n):
    if isinstance(W, dict):
        v = W[n]
    else:
        v = getattr(W, n)
    return np.asarray(v)
for n in names:
    try:
        v = A(n)
        print(n, v.shape, v.dtype, 'absmax %.4g std %.4g' % (np.abs(v).max(), v.std()))
    except Exception as e:
        print(n, 'ERR', repr(e))
np.set_printoptions(precision=8, suppress=False, linewidth=250)
for n in ['cam_mix','cam_gain','cam_gamma','cam_blur','cam_noise']:
    print(n, '=', repr(A(n)))
M = A('cam_mix').astype(np.float64); g = float(A('cam_gain')[0]); gam = A('cam_gamma').astype(np.float64)
bl = A('cam_blur').astype(np.float64); nz = A('cam_noise').astype(np.float64)
print('gain =', g)
print('M =\n', M)
print('row sums', M.sum(1), 'cond %.4g' % np.linalg.cond(M))
print('Minv =\n', np.linalg.inv(M))
print('gamma:', gam, ' 1/gamma:', 1/gam)
r = np.arange(-5,6)
print('blur taps:', bl, 'sum', bl.sum(), 'std %.4f' % np.sqrt((bl*r**2).sum()))
print('noise consts:', nz, ' mid-grey total sd %.4f' % np.sqrt(nz[0]**2+0.5*nz[1]**2))
# forward slopes: y'(w) = 2*(1+2w)^gamma - 2 for w=v-0.5 in [-0.5,0.5]
w = np.linspace(-0.5,0.5,4001)
yp = 2*(2*(0.5+w))[:,None]**gam[None,:] - 2
beta_fit = (yp*(4*w)[:,None]).mean(0)/ (16*w**2).mean()
print('beta tangent (=gamma):', gam)
print('beta uniform-L2 fit :', beta_fit)
lin = (4*w)[:,None]*beta_fit[None,:]
print('rms nonlinearity model error (uniform weight), y-units per channel:', np.sqrt(((yp-lin)**2).mean(0)))
lin_t = (4*w)[:,None]*gam[None,:]
print('rms nonlinearity model error tangent:', np.sqrt(((yp-lin_t)**2).mean(0)))
# blur frequency response depth
f = np.fft.fftfreq(64)*2*np.pi
h = (bl[None,:]*np.exp(-1j*np.outer(f,np.arange(-5,6)))).sum(1)
print('blur response at Nyquist(omega=pi):', (bl*np.cos(np.pi*np.arange(-5,6))).sum())
