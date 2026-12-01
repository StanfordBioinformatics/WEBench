# WHY: Generate diverse synthetic images to test candidates more thoroughly.
import numpy as np

def generate_image(seed):
    np.random.seed(seed)
    img = np.random.randn(3, 64, 64)
    # Random frequency filter
    sigma = np.random.uniform(0.5, 4.0)
    fy = np.fft.fftfreq(64).reshape(64,1)
    fx = np.fft.fftfreq(64).reshape(1,64)
    freq = np.sqrt(fy**2 + fx**2)
    filt = np.exp(-freq**2 / (2 * sigma**2))
    for c in range(3):
        fft = np.fft.fft2(img[c])
        img[c] = np.fft.ifft2(fft * np.fft.ifftshift(filt)).real
    img -= img.min()
    img /= img.max()
    # Random tint
    tint = np.random.rand(3,1,1) * 0.7 + 0.3
    img = img * tint
    img = np.clip(img, 0, 1)
    return img.astype(np.float64)

images = [generate_image(i) for i in range(16)]
p_batch = np.array(images)
np.save('/work/diverse_p.npy', p_batch)
print("Saved diverse_p.npy with shape", p_batch.shape)
