from pathlib import Path
import cv2
import numpy as np

OUTPUT_PATH = "output/dots_found.png"


def resolve_image_path() -> str:
    """Use sample1.png if present, otherwise fall back to sample1.jpg."""
    for candidate in ("images/sample1.png", "images/sample1.jpg"):
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(
        "Could not find images/sample1.png or images/sample1.jpg in the images/ folder."
    )


def find_dots(image_path: str):
    # 1. Load the image
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot open {image_path}")

    # 2. Convert to grayscale (color is not needed for dot detection)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 3. Light blur to reduce paper grain without wiping out small dots
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # 4. Local adaptive threshold to handle uneven page lighting and shadows
    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=15,
        C=5,
    )

    # 5. Clean tiny specks with a small elliptical kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # 6. Find candidate dot contours
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    dots = []
    for c in contours:
        area = cv2.contourArea(c)
        if 8 <= area <= 180:
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity >= 0.45:
                (x, y), radius = cv2.minEnclosingCircle(c)
                if 1.5 <= radius <= 9.0:
                    dots.append((int(x), int(y), int(radius)))

    return image, dots


def main():
    image_path = resolve_image_path()
    image, dots = find_dots(image_path)
    print(f"Using image: {image_path}")
    print(f"Found {len(dots)} dots")

    # Ensure output directory exists and draw thin green circles on a copy
    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    vis = image.copy()
    for x, y, r in dots:
        cv2.circle(vis, (x, y), max(r + 2, 4), (0, 255, 0), 1)

    cv2.imwrite(OUTPUT_PATH, vis)
    print(f"Saved result to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()