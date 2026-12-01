# WHY: Create diagnostic inputs varying white markings, spots, size to differentiate breeds within groups.
import numpy as np

def draw_animal(body_color, point_color=None, white_paws=False, white_chin=False, white_chest=False,
                spotted=False, body_size=(18,14), head_size=10, ear_size=5, body_center=(38,32), head_center=(20,32),
                ear_offset_y=8, ear_offset_x=8, tail=False, snout=False, noise=0.0):
    img = np.zeros((3, 64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    bg = np.array([0.0, 0.0, 0.0])
    img[:] = bg[:, None, None]
    
    # Body
    cy, cx = body_center
    body = ((yy-cy)**2 / body_size[0]**2 + (xx-cx)**2 / body_size[1]**2) < 1
    for ch in range(3):
        img[ch, body] = body_color[ch]
    # Head
    hy, hx = head_center
    head = ((yy-hy)**2 + (xx-hx)**2) < head_size**2
    if point_color is not None:
        head_color = point_color
    else:
        head_color = body_color
    for ch in range(3):
        img[ch, head] = head_color[ch]
    # Ears
    ear_left = ((yy - (hy - ear_offset_y))**2 + (xx - (hx - ear_offset_x))**2) < ear_size**2
    ear_right = ((yy - (hy - ear_offset_y))**2 + (xx - (hx + ear_offset_x))**2) < ear_size**2
    ear_color = point_color if point_color is not None else body_color
    for ch in range(3):
        img[ch, ear_left] = ear_color[ch]
        img[ch, ear_right] = ear_color[ch]
    if white_paws:
        # two rectangles at bottom
        paw_rects = [(52,62,22,30), (52,62,34,42)]
        for y0,y1,x0,x1 in paw_rects:
            paw = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
            for ch in range(3):
                img[ch, paw] = 2.0  # white
    if white_chin:
        chin = ((yy - (hy + 6))**2 + (xx - hx)**2) < 3**2
        for ch in range(3):
            img[ch, chin] = 2.0
    if white_chest:
        chest = (yy >= 35) & (yy < 52) & (xx >= 22) & (xx < 42)
        for ch in range(3):
            img[ch, chest] = 2.0
    if spotted:
        np.random.seed(0)
        for _ in range(60):
            r = np.random.randint(25, 52)
            c = np.random.randint(10, 54)
            spot = ((yy-r)**2 + (xx-c)**2) < 2.5**2
            for ch in range(3):
                img[ch, spot] = np.array([-2.0, -2.0, -2.0])[ch]  # black spots
    if tail:
        # tail on the right side
        tail_mask = ((yy - 48)**2 / 12**2 + (xx - 50)**2 / 5**2) < 1
        tail_color = point_color if point_color is not None else body_color
        for ch in range(3):
            img[ch, tail_mask] = tail_color[ch]
    if snout:
        # dog-like snout
        snout_mask = ((yy - (hy + 4))**2 / 3**2 + (xx - hx)**2 / 5**2) < 1
        for ch in range(3):
            img[ch, snout_mask] = head_color[ch] * 0.8
    if noise > 0:
        img += np.random.randn(3,64,64).astype(np.float32) * noise
    return img

# Colors
cream = np.array([1.0, 0.6, 0.1])
brown = np.array([-0.4, -1.0, -1.4])
dark_brown = np.array([-1.0, -1.5, -2.0])
blue_gray = np.array([-0.4, -0.2, 0.1])
silver = np.array([0.6, 0.6, 0.7])
liver = np.array([-0.1, -0.8, -1.4])
golden = np.array([0.6, -0.2, -1.4])
orange = np.array([1.0, -0.5, -1.5])
red_tan = np.array([0.8, -0.4, -1.2])
red = np.array([1.0, -1.0, -1.5])
wheat = np.array([0.9, 0.3, -0.4])

# Create 16 images
images = []
# 0: colorpoint cat no white (Siamese-like)
img = draw_animal(cream, dark_brown, white_paws=False, white_chin=False)
images.append(img)
# 1: colorpoint cat with white paws (Birman-like)
img = draw_animal(cream, brown, white_paws=True, white_chin=False)
images.append(img)
# 2: colorpoint cat with white paws and chin (Ragdoll-like)
img = draw_animal(cream, brown, white_paws=True, white_chin=True)
images.append(img)
# 3: solid blue-gray cat (British Shorthair / Russian Blue)
img = draw_animal(blue_gray, None, white_paws=False, white_chin=False)
images.append(img)
# 4: silver cat with spots (Egyptian Mau)
img = draw_animal(silver, None, white_paws=False, white_chin=False, spotted=True)
images.append(img)
# 5: liver dog with white chest (GSP-like)
img = draw_animal(liver, None, white_paws=False, white_chin=False, white_chest=True, snout=True, body_size=(20,16), head_size=10, ear_size=6, body_center=(36,32), head_center=(18,32))
images.append(img)
# 6: golden dog with black mask (Leonberger-like)
# For mask, we need to draw black on face. We'll modify after.
img = draw_animal(golden, None, white_paws=False, white_chin=False, white_chest=False, snout=True, body_size=(22,16), head_size=11, ear_size=7, body_center=(36,32), head_center=(18,32))
# add black mask manually
yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
mask = ((yy-16)**2 + (xx-32)**2) < 6**2
for ch in range(3):
    img[ch, mask] = np.array([-2.0, -2.0, -2.0])[ch]
images.append(img)
# 7: red dog with white chest (Staffie-like)
img = draw_animal(red, None, white_paws=False, white_chin=False, white_chest=True, snout=True, body_size=(18,16), head_size=10, ear_size=5, body_center=(36,32), head_center=(18,32))
images.append(img)
# 8: small orange dog (Pomeranian-like)
img = draw_animal(orange, None, white_paws=False, white_chin=False, white_chest=False, snout=False, body_size=(12,10), head_size=7, ear_size=4, body_center=(40,32), head_center=(24,32))
images.append(img)
# 9: red dog with white chest and face (Shiba Inu-like)
img = draw_animal(red_tan, None, white_paws=False, white_chin=False, white_chest=True, snout=True, body_size=(16,14), head_size=9, ear_size=5, body_center=(38,32), head_center=(20,32))
# white blaze on face
blaze = ((yy-16)**2 + (xx-32)**2) < 4**2
for ch in range(3):
    img[ch, blaze] = 2.0
images.append(img)
# 10: wheat-colored dog (Wheaten-like)
img = draw_animal(wheat, None, white_paws=False, white_chin=False, white_chest=False, snout=True, body_size=(16,14), head_size=9, ear_size=5, body_center=(38,32), head_center=(20,32), noise=0.2)
images.append(img)
# 11: solid blue-gray cat with rounder body (British Shorthair)
img = draw_animal(blue_gray, None, white_paws=False, white_chin=False, body_size=(18,16), head_size=10, ear_size=5, body_center=(38,32), head_center=(20,32))
images.append(img)
# 12: sleek blue-gray cat (Russian Blue)
img = draw_animal(blue_gray, None, white_paws=False, white_chin=False, body_size=(20,12), head_size=9, ear_size=6, body_center=(38,32), head_center=(20,32))
images.append(img)
# 13: colorpoint cat with white paws and tail (Birman tail?)
img = draw_animal(cream, brown, white_paws=True, white_chin=False, tail=True)
images.append(img)
# 14: colorpoint cat no white, darker body (Siamese)
img = draw_animal(cream*0.8, dark_brown, white_paws=False, white_chin=False)
images.append(img)
# 15: dog liver with white chest and blaze (GSP with blaze)
img = draw_animal(liver, None, white_paws=False, white_chin=False, white_chest=True, snout=True, body_size=(20,16), head_size=10, ear_size=6, body_center=(36,32), head_center=(18,32))
blaze = ((yy-14)**2 + (xx-32)**2) < 3**2
for ch in range(3):
    img[ch, blaze] = 2.0
images.append(img)

inputs = np.stack(images, axis=0).reshape(16, -1)
print("Inputs shape:", inputs.shape)
np.save('/work/diag_inputs.npy', inputs)
print("Saved diagnostic inputs")
