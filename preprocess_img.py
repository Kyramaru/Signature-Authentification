import cv2

def charger_img(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def redim_img(image, size=(128, 128)):
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def norm_img(image):
    return image / 255.0


def preprocess_image(path, size=(128, 128)):
    image = charger_img(path)
    image = redim_img(image, size)
    image = norm_img(image)
    return image


