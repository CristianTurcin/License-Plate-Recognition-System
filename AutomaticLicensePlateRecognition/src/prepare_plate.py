import cv2

def prepare_plate(plate_roi, debug=False):


    gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)


    blur = cv2.GaussianBlur(gray, (5, 5), 0)


    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        9
    )


    h = 140
    scale = h / thresh.shape[0]
    resized = cv2.resize(thresh, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

    if debug:
        cv2.imshow("plate gray", gray)
        cv2.imshow("binary", thresh)
        cv2.imshow("resized", resized)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return resized

if __name__ == "__main__":
    plate = cv2.imread("../data/plates/test_plate.jpg")
    processed = prepare_plate(plate, debug=True)
    cv2.imwrite("../data/plates/test_plate_prepared.jpg", processed)