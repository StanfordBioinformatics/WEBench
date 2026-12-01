# WHY: Prepare interleaved batches of train_p and train_yn for efficient EXECUTE.
import numpy as np

train_p = np.load('/work/train_p.npy')  # (128, 3, 64, 64)
train_yn = np.load('/work/train_yn.npy')  # (128, 3, 64, 64)

# Interleave: for each pair, put clean then camera. Batch size 16 (8 pairs).
N = 128
batch_size = 16  # 8 pairs
num_batches = N // 8  # 16 batches
for b in range(num_batches):
    start = b * 8
    end = start + 8
    p_chunk = train_p[start:end]
    yn_chunk = train_yn[start:end]
    # Interleave: shape (16, 3, 64, 64)
    interleaved = np.empty((16, 3, 64, 64), dtype=np.float64)
    interleaved[0::2] = p_chunk
    interleaved[1::2] = yn_chunk
    np.save(f'/work/train_inter_{b}.npy', interleaved)
    if b < 3:
        print(f"Batch {b}: shape {interleaved.shape}")
print(f"Saved {num_batches} interleaved batches.")
