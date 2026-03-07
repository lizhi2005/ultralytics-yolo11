# 禁用 NumPy 2.x 警告（可选）
import warnings
warnings.filterwarnings("ignore")


from ultralytics import YOLO
import socket
import json
yolo=YOLO(model="./yolo11n.pt")


#创建一个udp网络套接字
udpSocket=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
#绑定ip和port
saddr=("0.0.0.0",6666)
udpSocket.bind(saddr)

while True:

# 以读写（文件若不存在自动创建，若存在则清空文件内容后再写入）方式打开一个文件
    with open("./ultralytics/assets/t1.png", "wb") as f:
    # 接收qt发送的图片数据
        print("recvfrom...")
        recvData, caddr = udpSocket.recvfrom(80000)
        if recvData == b"stop":
            print("exit")
            break
    # 将图片数据写入打开的文件中
        f.write(recvData)
        print(f"file size: {len(recvData)}")
# 关闭文件

# result = yolo(source="./ultralytics/assets", save = True)

    results=yolo(source="./ultralytics/assets/t1.png")
    result=results[0]
    result.save(filename="./t1/t1.png")
    if result.boxes is not None:
        print(f"原始图片大小(h,w)：{result.orig_shape}")
        boxes =result.boxes
        for idx,box in enumerate(boxes):
            xyxy = box.xyxy.cpu().numpy()[0]
            xywh = box.xywh.cpu().numpy()[0]
            confidence = box.conf.cpu().numpy()[0]
            cls_idx = int(box.cls.cpu().numpy()[0])
            cls_name = result.names[cls_idx]

            print(f"\n目标{idx+1}:")
            print(f"类别：{cls_idx}:{cls_name}")
            print(f"置信度：{confidence:.4f}")
            print(f"坐标(xyxy):{xyxy.round(2)}")
            print(f"坐标(xywh):{xywh.round(2)}")

            #将结果通过json格式返回qt
            data={
                    "cls_idx":cls_idx,
                    "cls_name":cls_name,
                    "conf":round(float(confidence),2),
                    "lx":round(float(xyxy.round(2)[0]),2),
                    "ly":round(float(xyxy.round(2)[1]),2),
                    "rx":round(float(xyxy.round(2)[2]),2),
                    "ry":round(float(xyxy.round(2)[3]),2)
            }
            print(data)
            json_str = json.dumps(data)
            send_data =json_str.encode('utf-8')
            udpSocket.sendto(send_data,caddr)






# # 加载 YOLO11 轻量版模型
# model = YOLO("yolo11n.pt")

# # 本地图片测试（替换成你自己的图片路径，如 "D:/test.jpg"）
# results = model.predict(
#     source=r"C:\Users\lizhi\Desktop\photo\1.jpg",  # 在线测试图，无需本地文件
#     save=True,  # 保存检测结果
#     imgsz=640,  # 输入图片尺寸
#     conf=0.25   # 置信度阈值
# )

# # 打印检测结果
# print("✅ YOLO11 运行成功！")
# print("检测到的目标类别：", results[0].names)
# print("目标数量：", len(results[0].boxes))
