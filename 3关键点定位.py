import numpy as np
import cv2
import dlib

img = cv2.imread("D:\\yyklwj\\PycharmProjects\\bigdata_ai40\\jisuanjishijue_opencv\\renlian.jpg")
detector = dlib.get_frontal_face_detector() #构造人脸检测器
faces = detector(img,0) #检测人脸

predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
for face in faces:
    shape=predictor(img,face)
    landmarks = np.array([[p.x,p.y]for p in shape.parts()])

    for idx,point in enumerate(landmarks):
        pos = [point[0],point[1]]  #当前关键点的坐标
        #针对当前的关键点，绘制一个实心圆
        cv2.circle(img,pos,2,color=(0,255,0),thickness=-1) #普通大小的等宽字体
        cv2.putText(img,str(idx),pos,cv2.FONT_HERSHEY_SIMPLEX,0.4,
        (255,255,255),1,cv2.LINE_AA)  #线条类型：抗锯齿线条

cv2.imshow('img',img)
cv2.waitKey()
cv2.destroyAllWindows()
