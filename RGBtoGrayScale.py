import cv2

# Input image path
input_path = "img4.jpeg"

# Output grayscale image path
output_path = "grayscale_output.jpg"

# Read image
image = cv2.imread(input_path)

if image is None:
    raise FileNotFoundError("Image not found. Check the input path.")

# Convert RGB/BGR image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Save grayscale image
cv2.imwrite(output_path, gray)

print("Grayscale image saved at:", output_path)