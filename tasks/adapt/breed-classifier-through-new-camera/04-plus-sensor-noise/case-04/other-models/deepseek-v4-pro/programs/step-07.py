# WHY: Generate a set of 16 synthetic images with 1/f-like spectrum and color variation to test source network's robustness to the camera.
import numpy as np

def generate_image(seed):
    np.random.seed(seed)
    img = np.random.randn(3, 64, 64)
    freqs_y = np.fft.fftfreq(64, d=1).reshape(64,1)
    freqs_x = np.fft.fftfreq(64, d=1).reshape(1,64)
    freq_mag = np.sqrt(freqs_y**2 + freqs_x**2)
    freq_mag[0,0] = 1.0
    filt = 1.0 / (freq_mag + 0.1)
    for c in range(3):
        fft = np.fft.fft2(img[c])
        fft_filtered = fft * np.fft.ifftshift(filt)
        img[c] = np.fft.ifft2(fft_filtered).real
    img -= img.min()
    img /= img.max()
    tint = np.random.rand(3,1,1) * 0.5 + 0.5
    img = img * tint
    img = np.clip(img, 0, 1)
    return img.astype(np.float64)

images = [generate_image(i) for i in range(16)]
p_batch = np.array(images)
np.save('/work/synth_p.npy', p_batch)
print("Saved synth_p.npy with shape", p_batch.shape)
