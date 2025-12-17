使用Yolov8训练使用道路车道线分割数据集  训练出道路路面交通标志标识数据集的权重 识别左车道线、右车道线和中线
@[toc]

车道线分割数据集 17000张 车道分割  voc yolo标注的数据集的训练
三类:
left
r-|- | ane
r ight
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e12897bdac4a40dbaa6b642c5226cfc1.png)

建立一个针对车道线分割的识别系统，17000张，VOC和YOLO格式，覆盖三类（左车道线、右车道线和中线），分步骤来完成。以下是一个详细的指南，包括如何组织数据集、训练模型以及创建一个简单的检测系统。

### 数据集准备

首先确保你的数据集是按照YOLO所需的格式进行组织的。YOLO要求的数据集结构如下：

```
dataset/
├── images/
│   ├── train/
│   │   └── *.jpg
│   └── val/
│       └── *.jpg
└── labels/
    ├── train/
    │   └── *.txt
    └── val/
        └── *.txt
```

每个标签文件（*.txt）对应一个图像文件，内容格式为：
```
class_id center_x center_y width height
```
所有值都是相对于图像尺寸归一化后的浮点数。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/80ded148938a4a3da91d984def9eb030.png)

### 转换VOC到YOLO格式

如果你的数据集是以VOC格式标注的，你需要将其转换为YOLO格式。可以编写一个Python脚本来完成这个任务。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3dc5e95b92894d6883976493aec5c57f.png)


### 训练代码

下面是一个基于`ultralytics/yolov5`或`ultralytics/ultralytics`库的示例训练代码。请根据实际情况调整路径和参数。

```python
from ultralytics import YOLO

def main_train():
    # 初始化YOLO模型
    model = YOLO('yolov8n.pt')  # 根据需要选择其他预训练模型
    
    # 开始训练
    results = model.train(
        data='./path/to/data.yaml',  # 数据配置文件路径
        epochs=300,  # 迭代次数
        imgsz=640,  # 输入图像尺寸
        batch=16,  # 批次大小
        project='./runs/detect',  # 输出目录
        name='lane_detection',  # 项目名称
        optimizer='SGD',  # 优化器类型
        device='0',  # 使用的GPU ID
        save=True,  # 是否保存模型
        cache=True,  # 是否缓存数据
    )

if __name__ == '__main__':
    main_train()
```

在开始训练之前，你需要创建一个`data.yaml`文件，定义数据集路径和类别信息：

```yaml
train: ./dataset/images/train/
val: ./dataset/images/val/

nc: 3  # 类别数量
names: ['left', 'r-|-|ane', 'right']  # 类别名
```

注意：由于类别名中存在特殊字符，你可能需要对其进行适当修改以避免潜在问题。

### 构建识别系统

一旦模型训练完成，你可以使用它来进行推理。下面是一个简单的示例代码，用于加载训练好的模型并执行推理。

```python
from ultralytics import YOLO
import cv2

model = YOLO('./runs/detect/lane_detection/weights/best.pt')

def detect_lane(image_path):
    results = model.predict(source=image_path)
    img = cv2.imread(image_path)
    for result in results:
        boxes = result.boxes.numpy()
        for box in boxes:
            r = box.xyxy
            x1, y1, x2, y2 = int(r[0]), int(r[1]), int(r[2]), int(r[3])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 绘制矩形框
    return img

# 示例调用
result_image = detect_lane('your_test_image.jpg')
cv2.imshow('Detection Result', result_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

训练YOLO模型及使用该模型进行推理。请根据你的具体需求和环境调整上述步骤中的细节。

为了构建一个完整的车道线分割识别系统，包括推理代码、模型优化以及界面设计的关键代码，我们将分为几个部分来详细说明。以下是每个部分的实现细节。

### 推理代码

首先，我们需要编写推理代码来加载训练好的YOLOv8模型，并对新的图像进行预测。

```python
from ultralytics import YOLO
import cv2
from PIL import Image

# 加载YOLO模型
def load_model():
    model = YOLO('./runs/detect/lane_detection/weights/best.pt')  # 确保路径正确
    return model

model = load_model()

# 使用YOLO模型检测车道线
def detect_lane(image_path):
    """使用YOLO模型检测车道线"""
    results = model.predict(source=image_path)
    img = cv2.imread(image_path)
    for result in results:
        boxes = result.boxes.numpy()
        for box in boxes:
            r = box.xyxy
            x1, y1, x2, y2 = int(r[0]), int(r[1]), int(r[2]), int(r[3])
            label = result.names[int(box.cls)]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 绘制矩形框
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return img

# 示例调用
result_image = detect_lane('your_test_image.jpg')
Image.fromarray(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)).show()  # 使用PIL显示图像
```

### 模型优化

对于模型优化，可以考虑以下几个方面：

1. **量化**：将模型权重转换为更低精度（如INT8），以减少计算需求。
2. **剪枝**：移除不重要的连接或神经元，减少模型大小和计算复杂度。
3. **混合精度训练**：在训练过程中使用半精度浮点数（FP16），加快训练速度并减少显存占用。

以下是一个简单的示例，展示如何使用混合精度训练：

```python
results = model.train(
    data='./path/to/data.yaml',
    epochs=300,
    imgsz=640,
    batch=16,
    project='./runs/detect',
    name='lane_detection',
    optimizer='SGD',
    device='0',
    save=True,
    cache=True,
    half=True  # 启用混合精度训练
)
```

### 界面设计

接下来，我们将创建一个简单的图形用户界面（GUI），允许用户选择图片并显示车道线检测结果。

```python
from tkinter import Tk, Label, Button, filedialog, Canvas, NW
from PIL import Image, ImageTk
import cv2

class App:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)

        self.canvas = Canvas(window, width=640, height=480)
        self.canvas.pack()

        self.btn_select_image = Button(window, text="选择图片", width=20, command=self.select_image)
        self.btn_select_image.pack(anchor='center', expand=True)

        self.window.mainloop()

    def select_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if len(path) > 0:
            image = detect_lane(path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
            self.image_on_canvas = ImageTk.PhotoImage(image)
            self.canvas.create_image(0, 0, anchor=NW, image=self.image_on_canvas)

if __name__ == '__main__':
    root = Tk()
    App(root, "车道线检测系统")
```


