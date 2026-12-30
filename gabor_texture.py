# Gabor Filter Bank Texture Segmentation
import os
import cv2
import numpy as np
from skimage import data
from skimage.filters import gabor_kernel

NAMES = ["Brick", "Grass", "Gravel"]
COLORS = np.array([[108, 78, 245], [87, 193, 203], [239, 115, 113]], np.uint8)


# 1) Clean-up: zero mean, unit variance
def normalize(img):
    img = img.astype(np.float32)
    return (img - img.mean()) / img.std()


# 2) Filtering in the frequency domain: FFT -> multiply -> inverse FFT
def filter_fft(img, kernel):
    ph, pw = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="reflect")
    size = (padded.shape[0] + kernel.shape[0], padded.shape[1] + kernel.shape[1])
    result = np.fft.ifft2(np.fft.fft2(padded, size) * np.fft.fft2(kernel, size))
    h, w = img.shape
    return np.abs(result[2 * ph:2 * ph + h, 2 * pw:2 * pw + w])


# 3) Analyse: 4 frequencies x 6 orientations = 24 features per pixel
def gabor_features(img, orientations=6, sigma=12):
    img = normalize(img)
    features = []
    for f in [0.05, 0.1, 0.2, 0.3]:
        for i in range(orientations):
            kernel = gabor_kernel(f, theta=i * np.pi / orientations, bandwidth=1)
            response = np.log(filter_fft(img, kernel) + 1e-6)
            features.append(cv2.GaussianBlur(response, (0, 0), sigma))
    return np.dstack(features)


# Simple method to compare with: brightness and local contrast only
def intensity_features(img, sigma=12):
    img = normalize(img)
    mean = cv2.GaussianBlur(img, (0, 0), sigma)
    var = cv2.GaussianBlur(img * img, (0, 0), sigma) - mean * mean
    return np.dstack([mean, np.sqrt(np.maximum(var, 0))])


# 4) Result: every pixel takes the nearest class centre
def segment(test_img, train_imgs, extract):
    centres = np.array([extract(t).mean(axis=(0, 1)) for t in train_imgs])
    features = extract(test_img)
    distance = ((features[:, :, None, :] - centres) ** 2).sum(axis=-1)
    return distance.argmin(axis=-1)


# 5) Evaluate
def evaluate(pred, truth):
    accuracy = (pred == truth).mean()
    iou = [((pred == c) & (truth == c)).sum() / ((pred == c) | (truth == c)).sum()
           for c in range(3)]
    dice = [2 * v / (1 + v) for v in iou]
    return accuracy, iou, np.mean(iou), np.mean(dice)


def save(name, img):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join("results", name), img)


def main():
    os.makedirs("results", exist_ok=True)
    brick, grass, gravel = data.brick(), data.grass(), data.gravel()

    # Training: left half of each texture
    train = [brick[:, :256], grass[:, :256], gravel[:, :256]]

    # Test image (384x384) made from the unseen right halves
    top = np.hstack([brick[:192, 256:448], grass[:192, 256:448]])
    bottom = np.hstack([gravel[:192, 256:448], gravel[256:448, 256:448]])
    test = np.vstack([top, bottom])

    truth = np.full((384, 384), 2)   # 2 = gravel
    truth[:192, :192] = 0            # 0 = brick
    truth[:192, 192:] = 1            # 1 = grass

    ours = segment(test, train, gabor_features)
    base = segment(test, train, intensity_features)

    for title, pred in [("Intensity baseline", base), ("Gabor bank", ours)]:
        acc, iou, miou, dice = evaluate(pred, truth)
        print(f"\n{title}: accuracy={acc:.1%}  mean IoU={miou:.2f}  mean Dice={dice:.2f}")
        for name, value in zip(NAMES, iou):
            print(f"   IoU {name}: {value:.2f}")

    print("\nEffect of smoothing (sigma):")
    for s in [2, 12]:
        pred = segment(test, train, lambda im: gabor_features(im, sigma=s))
        save(f"sigma_{s}.png", COLORS[pred])
        print(f"   sigma={s}: {(pred == truth).mean():.1%}")

    print("\nEffect of orientations:")
    for n in [1, 2, 4, 6, 8]:
        pred = segment(test, train, lambda im: gabor_features(im, orientations=n))
        print(f"   {n}: {(pred == truth).mean():.1%}")

    errors = cv2.cvtColor(test, cv2.COLOR_GRAY2RGB)
    errors[ours != truth] = (214, 40, 57)

    save("1_input.png", test)
    save("2_result.png", COLORS[ours])
    save("3_ground_truth.png", COLORS[truth])
    save("4_errors.png", errors)

    # Input | Our result | Ground truth
    side = np.hstack([cv2.cvtColor(test, cv2.COLOR_GRAY2RGB), COLORS[ours], COLORS[truth]])
    save("side_by_side.png", side)
    cv2.imshow("Input | Result | Ground truth", cv2.cvtColor(side, cv2.COLOR_RGB2BGR))
    print("\nImages saved in the 'results' folder. Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
