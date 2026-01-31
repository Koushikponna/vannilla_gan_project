import matplotlib.pyplot as plt

def save_image(img, path):
    plt.imshow(img, cmap="gray")
    plt.axis("off")
    plt.savefig(path)
