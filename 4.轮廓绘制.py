import numpy as np
import dlib
import cv2

def drawLine(start,end):  #将指定的点连接起来
    pts = shape[start:end]  #获取点集
    for l in range(1,len(pts)):
        ptA = tuple(pts[l - 1])
        ptB = tuple(pts[l])
        cv2.line(image,ptA,ptB,(0,255,0),2)

def drawConvexHull(start,end):
    # 将指定的点构成一个凸包，绘制成轮廓，一般眼睛、嘴使用凸包用来绘制
    Facial = shape[start:end+1]
    mouthHull = cv2.convexHull(Facial)
    cv2.drawContours(image,[mouthHull],-1,(0,255,0),2)

image=cv2.imread("D:\\yyklwj\\PycharmProjects\\bigdata_ai40\\jisuanjishijue_opencv\\renlian.jpg")
detector = dlib.get_frontal_face_detector()  # 构造脸部位置检测器
faces = detector(image, 0)  #检测人脸方框位置
#读取人脸关键点定位模型
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
for face in faces:  # 对检测到的rects，逐个遍历
    shape = predictor(image,face)
    # 将关键点转换为坐标(x，y)的形式
    shape=np.array([[p.x,p.y]for p in shape.parts()])
    drawConvexHull(36, 41)  #绘制右眼凸包
    drawConvexHull(42, 47)  #绘制左眼凸包
    drawConvexHull(48, 59)  # 绘制嘴外部凸包
    drawConvexHull(60, 67)  # 绘制嘴内部凸包

    drawLine(0, 17)   # 绘制脸颊点线
    drawLine(17, 22)  # 绘制左眉毛点线
    drawLine(22, 27)  # 绘制右眉毛点线
    drawLine(27, 36)  # 绘制鼻子点线
cv2.imshow("Frame", image)
cv2.waitKey()
cv2.destroyAllWindows()