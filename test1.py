from ultralytics import YOLO
import socket
import os
import time
import keyboard
running = True
# 初始化YOLO模型
yolo = YOLO(model="./yolo11n.pt")

# 创建并绑定UDP套接字
udpSocket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
saddr = ("127.0.0.1", 6666)
udpSocket.bind(saddr)
def stop_receive():
    """终止接收的回调函数"""
    global running
    running = False
    print("\n🛑 已触发终止指令，接收完毕！")

# 绑定ESC快捷键
keyboard.on_press_key("esc", lambda _: stop_receive())

print("UDP服务已启动，等待接收图片... (按 Ctrl+C 退出)")

try:
    while True:
        # 接收并保存图片
        with open("./ultralytics/assets/t1.png", "wb") as f:
            print("recvfrom...")
            recvData, caddr = udpSocket.recvfrom(80000)
            print(f"收到来自 {caddr} 的数据，大小: {len(recvData)} 字节")
            f.write(recvData)
            print(f"文件大小: {len(recvData)} 字节")

        # YOLO目标检测
        results = yolo(source="./ultralytics/assets/t1.png")
        result = results[0]
        result.save(filename="./t1")

except KeyboardInterrupt:
    print("\n程序被用户中断")
finally:
    udpSocket.close()
    print("UDP套接字已关闭")