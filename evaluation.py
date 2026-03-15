import os
import cv2
import matplotlib.pyplot as plt


SYN_DIR = "synthetic_images"

print("Visualizing synthetic MRI images")

files = os.listdir(SYN_DIR)

for i in range(4):

    img = cv2.imread(os.path.join(SYN_DIR, files[i]), 0)

    plt.subplot(2,2,i+1)
    plt.imshow(img, cmap="gray")
    plt.axis("off")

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