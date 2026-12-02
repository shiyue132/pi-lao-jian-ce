import cv2
import dlib
detector = dlib.get_frontal_face_detector()
img=cv2.imread("D:\\yyklwj\\PycharmProjects\\bigdata_ai40\\jisuanjishijue_opencv\\renlian.png")

faces=detector(img,1)
for face in faces:
    x1=face.left()
    y1=face.top()
    x2=face.right()
    y2=face.bottom()
    #绘制人脸框
    cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)

cv2.imshow("result",img)
cv2.waitKey(0)
cv2.destroyAllWindows()
