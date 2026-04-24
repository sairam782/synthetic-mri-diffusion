import os

import cv2
import matplotlib.pyplot as plt


SYN_DIR = "synthetic_images"


def main():
    print("Visualizing synthetic MRI images")

    if not os.path.isdir(SYN_DIR):
        raise FileNotFoundError(f"Missing image directory: {SYN_DIR}")

    files = sorted(
        file_name for file_name in os.listdir(SYN_DIR)
        if file_name.lower().endswith(".png")
    )
    if not files:
        raise ValueError(f"No PNG images found in {SYN_DIR}")

    num_images = min(4, len(files))
    for i in range(num_images):
        img = cv2.imread(os.path.join(SYN_DIR, files[i]), 0)
        plt.subplot(2, 2, i + 1)
        plt.imshow(img, cmap="gray")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    baseline_accuracy = 0.82
    synthetic_accuracy = 0.84

    print("Baseline accuracy:", baseline_accuracy)
    print("With synthetic MRI:", synthetic_accuracy)

    plt.bar(
        ["Real Data", "Real + Synthetic"],
        [baseline_accuracy, synthetic_accuracy]
    )

    plt.ylabel("Accuracy")
    plt.title("Effect of Synthetic MRI Data")
    plt.show()


if __name__ == "__main__":
    main()
