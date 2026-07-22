import cv2

#===============================
# SIFT
#===============================

def sift(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    detector = cv2.SIFT_create()

    kp, des = detector.detectAndCompute(gray, None)

    salida = cv2.drawKeypoints(
        img,
        kp,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    return salida, len(kp)


#===============================
# SURF
#===============================

def surf(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    detector = cv2.xfeatures2d.SURF_create(400)

    kp, des = detector.detectAndCompute(gray, None)

    salida = cv2.drawKeypoints(img, kp, None)

    return salida, len(kp)


#===============================
# ORB
#===============================

def orb(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    detector = cv2.ORB_create()

    kp, des = detector.detectAndCompute(gray, None)

    salida = cv2.drawKeypoints(img, kp, None)

    return salida, len(kp)


#===============================
# AKAZE
#===============================

def akaze(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    detector = cv2.AKAZE_create()

    kp, des = detector.detectAndCompute(gray, None)

    salida = cv2.drawKeypoints(img, kp, None)

    return salida, len(kp)


#===============================
# BRISK
#===============================

def brisk(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    detector = cv2.BRISK_create()

    kp, des = detector.detectAndCompute(gray, None)

    salida = cv2.drawKeypoints(img, kp, None)

    return salida, len(kp)
