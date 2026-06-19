import cv2

img = cv2.imread("delphi.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

num, _, stats, _ = cv2.connectedComponentsWithStats(binary)

for i in range(1, num):
    x, y, w, h, area = stats[i]
    color = (0, 200, 50) if area > 2000 else (0, 100, 255)  # เขียว=ตัวหลัก, ส้ม=สระ
    cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)

cv2.imshow("detected", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
