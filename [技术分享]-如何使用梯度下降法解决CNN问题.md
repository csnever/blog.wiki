# 1. 前言
全部分享内容汇总: [Link](https://github.com/csnever/blog/wiki/Technique-skill-sharing) <br>
有兴趣进一步交流可以邮件联系 csnever163@gmail.com, csnever@163.com  <br>
## 1.1 本次分享面向的人群 
- 纯喜欢听工作内容无关的分享
- 对机器学习感兴趣的小伙伴
- 对于图像识别感兴趣的小伙伴
- 对深度学习感兴趣的小伙伴
- 想进一步了解深度学习原理的小伙伴
- 喜欢数学推理的小伙伴
## 1.2 内容结构和知识难度
<meta charset="utf-8"><div data-page-id="Fi5fdGzyEoH907xnQBylYy6ggEh" data-docx-has-block-data="true"><div>
章节 | 主要内容点 | 分享目标 | 难度系数 | 收听建议
-- | -- | -- | -- | --
第二章 | 梯度下降法推理介绍 | 介绍一下离散梯度、损失函数 以及 如何解决线性预测问题的。 | 3颗星 | 尽量跟上节奏，属于高等代数的基础知识。
第三章 | CNN简介 | 介绍一下卷积和神经网络等数学概念，简单普及一下常见的图像学计算方法 | 4颗星 | 跟不上就不要勉强自己，看看图片和host的口才表演
第四章 | 梯度下降法和反向传播算法 | CNN的核心数学原理，无论模型多么复杂，都是通过这个理论基础生成对应的数学计算过程 | 5颗星 | 能听懂和吸收就具备初级模型调参理论基础了。
第五章 | VGG16 | 分享一个经典网络结构。 深度模型本质是堆个几十几百层，但核心难点是为什么要这么设计网络层次，以及这么多层会产生何种问题？ | 3颗星 | 不听也罢，有点太絮叨了。没必要理解这么详细的内容
第六章 | 简单的宠物识别 | 简单展示一个宠物识别的demo, 轻松的收尾 | 1颗星 | 看看入门级代码是什么样的，建议放在开头讲解。

# 2. 梯度下降介绍
## 2.1 背景知识
### 2.1.1 梯度
首先 梯度是一个向量，包含了函数在每个方向上的偏导数，用于表示函数在多个维度上的变化率和方向. <br>
在三维[直角坐标系](https://zh.wikipedia.org/wiki/%E7%9B%B4%E8%A7%92%E5%9D%90%E6%A0%87%E7%B3%BB)中的梯度函数展开公式为<br>
$`grad (f)=\nabla f(x,y,z)=\frac{\partial}{\partial x}\vec{x} + \frac{\partial}{\partial y}\vec{y} + \frac{\partial}{\partial z}\vec{z}`$ <br>
其中 $`\vec{x},\vec{y},\vec{z}`$ 分别为平面直角坐标系中的单位方向向量。<br>
下图为一个曲面在直角坐标系中，各个整数坐标的梯度方向。假设最底端是我们想去的地方，那么需要在各个坐标的位置上不断的向**梯度的反方向**移动一小段距离△即可，注意每次移动都需要调整方向。这样即可把目标“如何达到最底端” 拆解成为一个可执行的数学公式。<br>
![image](https://github.com/csnever/blog/assets/6031989/fc4186a8-8307-4480-8ac1-25611f7396f0)
### 2.1.2 解空间介绍
其次 我们将问题简化成为**2维平面直角坐标系**，提出一个泛化的问题: 如何模拟一个函数，它有有限的输入样本和结果？这个问题目前来看是正向不可解的，就连高中数学的不定方程组还必须增加几个特定的条件：线性连续性，次方的数(一次，二次 )，问题的空间局限性(明确是直线在有限的角度中切割圆形/椭圆形/三角形/正弦余弦函数等)，结果是一个解空间。当问题脱离这些局限性后，就变成无固定数学公式可以套用的问题，而这类问题往往就是现实中最常见预测类问题。可以通过微分逼近的方式，在有限的样本中不断纠正模型的正确性，模拟出来问题的解空间，从而实现预测性。<br>
<font color='red'>假设一个问题：红色的点为房屋售价和面积的分布，如何拟合这个解空间？</font><br>
**直线拟合样本分布**<br>
![image](https://github.com/csnever/blog/assets/6031989/4b6c2fce-2816-4086-a3ba-96644aa0e479)
**曲线拟合样本分布**<br>
![image](https://github.com/csnever/blog/assets/6031989/b56359f7-4112-4b89-803b-fa81059c3e80)
## 2.2 梯度下降法介绍
### 2.2.1 简化问题为数学定义
假设样本空间定义为<br>
$`\vec{sample}=\sum\limits_{i=1}^N (x_i , y_i) `$<br>
假设解空间为线性函数(简化为只有一个变量x)<br>
$`f(x)=a_0 + a_1x`$<br>
**如何求解上述房价的拟合函数F(x,y)？**
### 2.2.2 损失函数
损失函数有很多种，[详见这里](https://zhuanlan.zhihu.com/p/58883095)和[这里](https://cloud.tencent.com/developer/article/1950150), 分别对应不同类型的问题规模：<br>
1. 0-1损失函数(zero-one loss)<br>
2. 绝对值损失函数<br>
3. log对数损失函数<br>
4. 平方损失函数 & 均方差损失<br>
5. 指数损失函数（exponential loss）<br>
6.  Hinge 损失函数<br>
7. 感知损失(perceptron loss)函数<br>
8. 交叉熵损失函数 (Cross-entropy loss function)<br>
这里因为预先假设了问题解空间为**线性空间**，所以采用**均方差损失函数**<br>
$`Loss=\frac{1}{2}\sum\limits_{i=1}^N (f(x_i) - y_i)^2`$<br>
通过样本迭代计算出min Loss的过程.<br>
### 2.2.3 梯度下降求解过程
上述损失函数的几何特性以为极限在下，向上开口的曲线，只需要计算曲线底部的**Loss**函数对应的**f(x)**表达式就可以得到目前为止最优的**Loss**函数。<br>
![image](https://github.com/csnever/blog/assets/6031989/bec8c236-2028-4e65-bdce-4708835e995e)
整个过程需要选择一个初始位置，不断的通过微分迭代调整下降的方向，直到达到这个“最底部”。整个过程类最直接的方式是沿着梯度反方向逐步向下尝试，类似于下山，俗称梯度下降法。<br>
![image](https://github.com/csnever/blog/assets/6031989/03ad536a-da3e-46a0-b668-a4efe71d50b0)
**计算过程如下:**
1. 针对Loss进行梯度计算<br>
$`\nabla Loss = 2*\frac{1}{2}\sum\limits_{i=1}^N d(f(x_i) - y_i)$$ 其中i为样本编号, N为样本空间<br>
2. 展开 Loss针对三个模型变量 a0, a1的偏导数:<br>
  因为$`f(x)=a_0 + a_1x`$<br>
  所以Loss的梯度可以展开为分别针对a0和a1的梯度公式:<br>
  $`\frac{\partial}{\partial a_0} Loss = \sum\limits_{i=1}^N (f(x_i) - y_i)\frac{\partial f(x_i)}{\partial a_0}= \sum\limits_{i=1}^N (f(x_i) - y_i)`$ <br>
  $`\frac{\partial}{\partial a_1} Loss = \sum\limits_{i=1}^N (f(x_i) - y_i)\frac{\partial f(x_i)}{\partial a_1}= \sum\limits_{i=1}^N (f(x_i) - y_i)x_i`$ <br>
3. 引入迭代次数k, 每一次迭代a0, a1都会向着梯度的反方向前进一小步α<br>
$`a_0^{(k+1)} = a_0^{(k)}-α \frac{\partial}{\partial a_0} Loss =  a_0^{(k)}-α\sum\limits_{i=1}^N (f(x_i) - y_i) = a_0^{(k)}-α\sum\limits_{i=1}^N (a_0^k + a_1^k x_i - y_i)`$<br>
$`a_1^{(k+1)} = a_1^{(k)}-α \frac{\partial}{\partial a_0} Loss =  a_0^{(k)}-α\sum\limits_{i=1}^N (f(x_i) - y_i)x_i= a_0^{(k)}-α\sum\limits_{i=1}^N (a_0^k + a_1^k x_i - y_i)x_i`$<br>
4. 初始化 a0=1, a1=1, 然后进行k=100的上述计算，直到如下条件收敛条件出现，否则算作收敛失败
$`\lim{a_i(k+1)-a_i(k)}\preccurlyeq \phi `$<br>
扩展为多变量时<br>
$`f(x)=a_0 + a_1x_1 + a_2x_2 + …… a_mx_m =\sum\limits_{j=0}^ma_jx_j, ( x_0=1)`$<br>
则迭代函数为<br>
$`a_j^{(k+1)} = a_j^{(k)}-α \frac{\partial}{\partial a_0} Loss = a_j^{(k)}-α\sum\limits_{i=1}^N (\sum\limits_{j=0}^ma_j^kx_j^i  - y_i)x_j^i`$<br>
### 2.2.4 梯度下降法的Python伪代码
``` Python
# 初始化参数, 这里为矩阵数组
theta = initial_theta

# 设置学习率和迭代次数
learning_rate = 0.01
max_iterations = 1000

# 设置提前收敛条件
tolerance = 0.0001

# Define a function to make predictions
def train(theta, features):
    # Initialize the predicted value
    predicted_value = 0
    
    # Calculate the predicted value as a weighted sum of features
    for i in range(len(theta)):
        predicted_value += theta[i] * features[i]
    
    return predicted_value
·
def calculate_loss_gradient(theta, data, labels):
    num_samples = len(data)
    num_features = len(theta)
    loss = 0
    
    # Initialize an array to store the gradient for each parameter
    gradient = [0] * num_features
    
    for i in range(num_samples):
        train_value = train(theta, data[i])  # Predicted value using the current theta
        error = train_value - labels[i]  # Error for the current sample
        loss += error**2  # Add squared error to the loss
        # Update the gradient for each parameter (feature)
        for j in range(num_features):
            gradient[j] += error * data[i][j]
    
    loss /= (2 * num_samples)  # Calculate the MSE loss
    
    for j in range(num_features):
        gradient[j] /= num_samples
    
    return gradient, loss


# 迭代优化过程
for i in range(max_iterations):
    # 计算梯度 和 损失函数
    gradient, loss = calculate_loss_gradient(theta)
    
    # 更新参数
    theta = theta - learning_rate * gradient
    
    # 检查是否达到提前收敛条件
    if abs(previous_loss - loss) < tolerance:
        break

    # 更新前一次的损失值
    previous_loss = loss
```
### 2.2.5 梯度下降法优化方案
详见：https://blog.csdn.net/weixin_44388679/article/details/102688964<br>
![image](https://github.com/csnever/blog/assets/6031989/c60abf09-b7c0-443f-a09b-529d1bc106b4) <br>
![image](https://github.com/csnever/blog/assets/6031989/65845039-a10d-4784-90c5-2beb69711478) <br>
# 3. CNN介绍
## 3.1 什么是卷积(Convolution)
[简易说明] 针对信号的一个叠加计算，使得输出的结果更加平整和容易理解，最早是用来对雷达波进行噪声过滤。在图形图像处理中，使用离散卷积计算叠加使得生成一个新的图片。离散卷积的计算公式如下: <br>
$`y[n]=\sum\limits_{i=0}^nP_i*Conv(n) =\sum\limits_{i=0}^n[P_i*Conv(i)]`$ 其中 Conv(n) 为卷积核, P为像素pixel, P(i)为第i个像素, Conv(i)为卷积核的第i个元素.
**卷积计算的过程展示**
![image](https://github.com/csnever/blog/assets/6031989/ec6b5ca7-bad9-4515-86c6-3d80fe69a6ad) <br>
### 3.1.1 常见的卷积核 以及 滤波后的效果 介绍
1. **均值滤波器 **& **高斯滤波器** -> 消除图像噪声点
![image](https://github.com/csnever/blog/assets/6031989/80634264-7f34-44e3-84c4-afa37e1ff7b4)
2.** Sobel 算子 **-> 提取图像边缘
![image](https://github.com/csnever/blog/assets/6031989/1e66c54e-e1ac-438d-b387-d1a9acc5783b)
3. **双边滤波器** -> 保留明显边缘的特征情况下，针对内部纹理进行高度模糊处理
![image](https://github.com/csnever/blog/assets/6031989/766c6be2-5a19-4a09-8c22-ef0dd1b05f0c)
### 3.1.2 早期的人脸识别是怎样的？
[我的归纳观点] 10年前传统的机器学习模型, 它们是人工做特征提取后再进行模型训练的方式，例如: 线性/逻辑回归, 朴素贝叶斯, 决策树, 随机森林, SVM, Booting家族(GBDT or Adaboost)。 举个例子，Haar特征(一类检测对称性的卷积核) 做人脸检测非常依赖对人脸对称性的特点理解，同时还需要辅助各种滤波器过滤阴影，敏感度等噪声因素，并且还需要针对图片局部关键信号区域做放大和缩小的处理，并且在这些不同scale的层次内撒下不同人工筛选的对称性相关的卷积核，然后让模型在样本空间中筛选出来最合适的解空间向量。<br>
![image](https://github.com/csnever/blog/assets/6031989/6a1c6c18-9ff8-4340-974f-9895dc95ddd1)
![image](https://github.com/csnever/blog/assets/6031989/bbf161fe-04e6-4a27-aff9-17f92fcd2a10)
## 3.2 什么是神经网络(Neural Network) 
### 3.2.1 基本概念
**神经元的数学表达式定义**
![image](https://github.com/csnever/blog/assets/6031989/2303c1a0-698b-40d5-a47d-2b2212f0e9af)
- a1~an为输入向量X的各个分量
- w1~wn为神经元各个突触的权重值(weight)
- **b为偏置(bias)**
- f为传递函数，通常为非线性函数。一般有traingd(),tansig(),hardlim()。以下默认为hardlim()
- t为神经元输出
**神经网络定义**
基本的神经元网络形式，由有限个神经元构成，所有神经元的输入向量都是同一个向量。由于每一个神经元都会产生一个标量结果，所以单层神经元的输出是一个向量，向量的维数等于神经元的数目。<br>
![image](https://github.com/csnever/blog/assets/6031989/d45831a4-a876-4f86-b3bd-617c4937e517)
### 3.2.2 神经网络的背后思想特点
[我的归纳观点]  神经网络模型认为人工提取特征的步骤是多余的，因为非常依赖算法工程师对于样本分布特性、领域建模和解空间的理解经验。人工筛选制造特征的过程会丢失大量的信号，因为每一个像素点都有可能对结果产生影响，谁也不能保证常见的haar特征枚举了全部的人脸特点，谁也不能保证尺度变化有没有丢失关键信号。唯有让所有像素点都参与决策计算，然后让模型计算出每个像素点对应的系数(可能大部分为0)。但是剩下的显著信号，就是这组样本空间中最显著的特征，这种方式比人工定义的Haar特征更靠谱。 因此诞生了BP神经网络的模型算法，因为其全连接的特性很像人类大脑神经元树突全连接的特性，因此命名为神经网络模型。在14年之前其他模型的学者所鄙视，认为其推理过程严重缺乏可解释性和数学的理性，全部依赖概率论，产出结果收敛性也不稳定，所以也被称为一把梭炼丹器，练出来的是神丹还是废丹完全看随机的效果。 当年由于算力的不足，备受各种鄙夷的指责。我曾经不止一次听到各个导师臭骂研究神经网络的学生。<br>
![image](https://github.com/csnever/blog/assets/6031989/4b4e0566-d721-4144-9ebb-d5d8c0baf7c9)
[我的归纳观点] 理论上神经网络模型层次越深效果越好，但是由于微分逼近的特性很有可能造成梯度消失(参考所有不可导的方式)从而让一个关键的神经元在前几层就失去了参数效果；也有一些不重要的神经元由于梯度的叠加，被放大的无数倍，最终成为了噪声点。一切的一切，都在Microsoft的 ResNet 残差神经网络模型提出后得到了有效的解决：引入了 残差块(residual block)的概念，可以绕过某一层计算，直接输入到下一层，避免了过多计算弱化或者过多叠加废信号。由模型在反向传播计算中选择是否绕过，有效的抑制了微分梯度下降法本身的梯度计算缺陷问题。<br>
![image](https://github.com/csnever/blog/assets/6031989/253b037e-43d8-43eb-83f3-f4f62bc3b70a)

## 3.3 卷积神经网络的特点
### 3.3.1 传统神经网络的缺陷
1. 图像需要处理的数据量太大，导致成本很高，效率很低。<br>
2. 图像在数字化的过程中很难保留原有的特征，导致图像处理的准确率不高。例如下图的两个例子本质内容是一样的，但是进行数字化后却不一样。<br>
![image](https://github.com/csnever/blog/assets/6031989/991eec6f-ad9d-45b5-9655-d33b0f3ca345)
### 3.3.2 卷积的使用
1.[**卷积层**] 突出局部特征. 例如如下卷积核的作用<br>
![image](https://github.com/csnever/blog/assets/6031989/05ffb6af-b330-42c4-8076-58d659cb068c)
2. [**池化层**] 降维: 1024 *1024 * RGB 3通道的 图形 被压缩成为 200像素的图像依然不影响视觉效果，狗还是狗、猫还是猫。<br>
  1. 最大池化<br>
  2. 平均池化<br>
![image](https://github.com/csnever/blog/assets/6031989/028ffa46-e920-43b0-b5f6-c012e91f08ee)
### 3.3.3 激活函数
针对信号进行放大和过滤计算，如果一个卷积层的output是负值，那么它一定会影响模型的稳定性；如果它数量级过大，同样对下一层的系数影响巨大。所以每层计算后都需要使用激活函数判断output是否、如何进入下一层的计算。
**ReLU家族激活函数:减少负数的影响**
![image](https://github.com/csnever/blog/assets/6031989/ebdc4ef3-883e-4e2c-83a3-d38c50fdc375)
**Sigmoid系列: 平滑、易于求导**
![image](https://github.com/csnever/blog/assets/6031989/7f778fcb-920d-42a0-9331-42acd5d99119)
### 3.3.4 Dropout
训练过程中随机丢掉一定量的神经元，防止出现过拟合
![image](https://github.com/csnever/blog/assets/6031989/ffee70bf-90de-42c9-bf01-d3319b02f521)

# 4. 梯度下降法与反向传播过程
## 4.1 基本概念
我们已经了解了CNN网络的基本概念，接下来需要继续了解**正向传导**和**反向传播**概念<br>
![image](https://github.com/csnever/blog/assets/6031989/97603a2d-a059-4aa0-964f-7efff131dcae)
- **正向传导**: 输入的图片信号按照顺序通过神经网络的每一层，直到最后产生预测的结果，也称为**推理过程**。<br>
- **反向传播**: 误差信息从末端传递到输入端的过程。误差就是损失函数，由于末端直面预测的输出结果，因此梯度下降计算损失函数的过程也应该是从末端逐步往首端传递，直到到一层网络为止，也称之为**训练过程**。<br>
## 4.2 推理反向传播的计算全连接神经网络过程
### 4.2.1 定义一个3层的单输入X, 单神经元Y的网络数学结构
假设单变量网络输入为x, **Y1**, **Y2**为中间层, 输出层为**Y3**,  **E**为均方差损失函数, t为标签。中间存在**Y1**, **Y2**中间过程均为标准神经元函数, 并且已知整体的信号传导公式如下图所示，<br>
![image](https://github.com/csnever/blog/assets/6031989/1dffcd81-133e-436d-a59d-858c0bd87d3e)
已知数学要素如下:<br>
$`E=(Y3(x)-t)^2/2, Y3(x)=w_3*Y2(x)+b_3, Y2(x)=w_2 * Y1(x) + b_2, Y1(x)=w_1*x+b_1`$<br>
**E**真多推导过程中所有参数的**梯度矩阵**为:<br>
$`gradient=[\frac{\partial E}{\partial w_1}, \frac{\partial E}{\partial b_1}, \frac{\partial E}{\partial w_1}, \frac{\partial E}{\partial b_2}, \frac{\partial E}{\partial w_3}, \frac{\partial E}{\partial b_3}]`$<br>
### 4.2.2 推理展开gradient矩阵中的每一个偏导数
1. 首先计算最后一层, 以**E**为结论推理倒数第2层的参数[**w3,b3**]. 由于Y1(x), Y2(x) 不包含该参数，因此求E针对[**w3,b3**]的偏导数时**Y1(x),Y2(x)**被视作常量<br>
$`\frac{\partial E}{\partial w_3}=\frac{\partial E}{\partial Y3}\cdot\frac{\partial Y3}{\partial w_3}=(Y3-t)\cdot \frac{\partial Y2}{\partial w_3}=(Y3-t)y_2`$<br>
$`\frac{\partial E}{\partial b_3}=\frac{\partial E}{\partial Y3}\cdot\frac{\partial Y3}{\partial b_3}=(Y3-t)\cdot \frac{\partial Y2}{\partial b_3}=Y3-t`$<br>
2. 往前传播一层，进一步计算以**E**为结论推理倒数第3层参数[**w3,b3**]. 由于**Y1(x)** 不包含该参数, **Y3**包含, 因此求E针对[**w2,b2**]的偏导数时Y1(x)被视作常量, **Y3(x)** 需要进一步展开<br>
$`\frac{\partial E}{\partial w_2}=\frac{\partial E}{\partial Y3}\cdot\frac{\partial Y3}{\partial Y_2}\cdot\frac{\partial Y2}{\partial w_2}=(Y3-t)\cdot w_3\cdot Y1`$ <br>
$`\frac{\partial E}{\partial b_2}=\frac{\partial E}{\partial Y3}\cdot\frac{\partial Y3}{\partial Y_2}\cdot\frac{\partial Y2}{\partial b_2}=(Y3-t)\cdot w_3`$ <br>
3. 继续反向传播到第一层, 进一步计算以E为结论推理倒数第4层参数[**w1,b1**], 由于**Y3**包含**Y2**包含**Y1**包含[**w1,b1**]，因此需要全部展开<br>
$`\frac{\partial E}{\partial w_1}=\frac{\partial E}{\partial Y3}\cdot\frac{\partial Y3}{\partial Y_2}\cdot\frac{\partial Y2}{\partial Y_1}\cdot\frac{\partial Y1}{\partial w_1}=(Y3-t)\cdot w_3\cdot w_2 \cdot x`$<br>
$`\frac{\partial E}{\partial b_1}=\frac{\partial E}{\partial Y3}\cdot\frac{\partial Y3}{\partial Y_2}\cdot\frac{\partial Y2}{\partial Y_1}\cdot\frac{\partial Y1}{\partial b_1}=(Y3-t)\cdot w_3\cdot w_2 `$<br>
### 4.2.3 局部梯度与参数梯度
**局部梯度**<br>
只看 **偏执值 [b3,b2,b1]**的偏导数[**d3,d2,d1**] 可以发现**损失函数**是一层层往前传递并逐层放大，数学上看是这样的<br>
$`\vec{d3}=\frac{\partial E}{\partial b_3}=Y3-t`$<br>
$`\vec{d2}=\frac{\partial E}{\partial b_2}=(Y3-t)\cdot w_3`$ 此时 Y3-t 上层已经计算好 (损失比上层放大 w3倍)<br>
$`\vec{d1}=\frac{\partial E}{\partial b_1}=(Y3-t)\cdot w_3\cdot w_2 `$ 此时 (Y3-t)*w3上层已经计算好 (损失比上层放大 w2倍)<br>
因此从网络传导图上就相当于每一层把**损失函数**乘以对应的系数, 如下图所示<br>
![image](https://github.com/csnever/blog/assets/6031989/c076811a-0843-45f6-a974-a05809ab2761)<br>
由于偏导数[**d3,d2,d1**] 与原始输入**X**无关, 它们也被称之为局部梯度, 表达目标函数对于本层的输入信号的偏导数<br>
**参数梯度**
当**局部梯度**计算完毕后，很容易根据输入**X**计算推理出[**w3,w2,w1**] 的偏导数，称之为**参数梯度**
![image](https://github.com/csnever/blog/assets/6031989/cdafa88e-1a07-4b16-8740-f754c9cac761)
### 4.2.4 梯度下降法计算gradient矩阵
根据 2.2.3 进行梯度下降推理，**E**为均方差损失函数, **α**为步长,** k **为迭代次数<br>
$`w_3^{(k+1)} = w_3^{(k)}-α \frac{\partial E}{\partial w_3}`$<br>
$`b_3^{(k+1)} = b_3^{(k)}-α \frac{\partial E}{\partial b_3}`$<br>
$`w_2^{(k+1)} = w_2^{(k)}-α \frac{\partial E}{\partial w_2}`$<br>
$`b_2^{(k+1)} = b_2^{(k)}-α \frac{\partial E}{\partial b_2}`$<br>
$`w_1^{(k+1)} = w_1^{(k)}-α \frac{\partial E}{\partial w_1}`$<br>
$`b_1^{(k+1)} = b_1^{(k)}-α \frac{\partial E}{\partial b_1}`$<br>
至此，我们已经完整的推理了一个**单X输入**的3层神经网络的整体模型求解过程。<br>
### 4.2.5 扩展X为矩阵, Y1为5个神经元的BP神经网络后的表达式<br>
如果把输入X扩展成4*4的矩阵后, 第一层 X->Y1 的计算表达式为:<br>
$`Y1(x)=\vec{w_1}*\vec{x}+\vec{b_1}`$ <br>
$`\vec{x}=\begin{bmatrix}
x_{1} & x_{2} & x_{3} & x_{4}\\
x_{5} & x_{6} & x_{7} & x_{8}\\
x_{9} & x_{10} & x_{11} & x_{12}\\
x_{13} & x_{14} & x_{15} & x_{16}\\
\end{bmatrix} \cdot 
\begin{bmatrix}
w_{11} & w_{21} & w_{31} & w_{41} & w_{51} \\
w_{12} & w_{22} & w_{32} & w_{42} & w_{52} \\
\cdot & \cdot & \cdot & \cdot & \cdot \\
\cdot & \cdot & \cdot & \cdot & \cdot \\
\cdot & \cdot & \cdot & \cdot & \cdot \\
w_{1-16} & w_{2-16} & w_{3-16} & w_{4-16} & w_{5-16} \\
\end{bmatrix} + 
\begin{bmatrix}
b1_1 & b1_2 & b1_3 & b1_4 & b1_5
\end{bmatrix} `$ <br>
$` \vec{Y1}= 
\begin{bmatrix}
b1_1+x_1 \cdot w_{11} + x_2 \cdot w_{12} + \cdot \cdot \cdot x_2 \cdot w_{1-16} \\
b1_2+x_1 \cdot w_{21} + x_2 \cdot w_{22} + \cdot \cdot \cdot x_2 \cdot w_{2-16} \\
b3_2+x_1 \cdot w_{31} + x_2 \cdot w_{32} + \cdot \cdot \cdot x_2 \cdot w_{3-16} \\
b4_2+x_1 \cdot w_{41} + x_2 \cdot w_{42} + \cdot \cdot \cdot x_2 \cdot w_{4-16} \\
b5_2+x_1 \cdot w_{51} + x_2 \cdot w_{52} + \cdot \cdot \cdot x_2 \cdot w_{5-16} \\
\end{bmatrix} `$ <br>
而针对**w1=[w11, w12, w13, w14, w15]**向量化的梯度下降计算公式$`\vec{w_1}^{(k+1)} = \vec{w_1}^{(k)}-α \frac{\partial E}{\partial w_1}`$展开为<br>
$`\begin{bmatrix}
w_{11} & w_{12} \cdot \cdot \cdot
w_{1-16} \\
w_{21} & w_{22} \cdot \cdot \cdot
w_{2-16} \\
w_{31} & w_{32} \cdot \cdot \cdot
w_{3-16} \\
w_{41} & w_{42} \cdot \cdot \cdot
w_{4-16} \\
w_{51} & w_{52} \cdot \cdot \cdot
w_{5-16} \\
\end{bmatrix} ^{(k+1)}=
\begin{bmatrix}
w_{11} & w_{12} \cdot \cdot \cdot
w_{1-16} \\
w_{21} & w_{22} \cdot \cdot \cdot
w_{2-16} \\
w_{31} & w_{32} \cdot \cdot \cdot
w_{3-16} \\
w_{41} & w_{42} \cdot \cdot \cdot
w_{4-16} \\
w_{51} & w_{52} \cdot \cdot \cdot
w_{5-16} \\
\end{bmatrix} ^{(k)}-α 
\begin{bmatrix}
\frac{\partial E}{\partial w_{11}} & 
\frac{\partial E}{\partial w_{12}}
\cdot \cdot \cdot
\frac{\partial E}{\partial w_{1-16}} \\
\frac{\partial E}{\partial w_{21}} & 
\frac{\partial E}{\partial w_{22}}
\cdot \cdot \cdot
\frac{\partial E}{\partial w_{2-16}} \\
\frac{\partial E}{\partial w_{31}} & 
\frac{\partial E}{\partial w_{32}}
\cdot \cdot \cdot
\frac{\partial E}{\partial w_{13-16}} \\
\frac{\partial E}{\partial w_{41}} & 
\frac{\partial E}{\partial w_{42}}
\cdot \cdot \cdot
\frac{\partial E}{\partial w_{41-16}} \\
\frac{\partial E}{\partial w_{51}} & 
\frac{\partial E}{\partial w_{52}}
\cdot \cdot \cdot
\frac{\partial E}{\partial w_{5-16}} \\
\end{bmatrix}`$ <br>
向量w1一共是 4*4*5=80个需要进行梯度下降的参数。 其他层的参数就不展开了.<br>
## 4.3 梯度下降法如何计算卷积
根据 **3.1 章节**可知 离散卷积的数学表达式为<br>
$`y[n]=\sum\limits_{i=0}^nP_i*Conv(n) =\sum\limits_{i=0}^n[P_i*Conv(i)]`$ <br>
具体把**P**展开成像素矩阵, **Conv**展开成卷积核矩阵后，数学表达式进一步为 <br>
![image](https://github.com/csnever/blog/assets/6031989/f2c6feaf-ef66-4a11-9dc9-0311e4226e43) <br>
计算过程是一个滑动窗口, 其中 第一个3*3 的像素xij 与 卷积核向量K 点积计算，然后加上偏执值向量B <br>
![image](https://github.com/csnever/blog/assets/6031989/80a641a9-dd3d-46e7-aa8f-b79a6498f365) <br>
从线性代数的计算过程来看，其是不是与** 4.2.5** 的 **[Y1] **神经元向量表达式类似。 <br>
虽然卷积计算和神经网络全连接计算目标不一样，但是从梯度下降和反向传播的数学推理公式来看是一模一样的。所以抽象的表达式 f(x)=wx+b 可以完全cover如下4个计算过程:<br>
1. 神经元的推理计算。 <br>
2. 卷积窗口的特征提取计算。<br>
3. 池化卷积窗口的降维计算。<br>
4. 激活函数的计算。<br>
其实还有其他的业务含义，例如Yolo3针对连续视频中的多目标分类结果，都可以融入梯度下降法解决 抽象的表达式 f(x)=wx+b 线性代数和离散微分计算框架中。<br>
# 5. VGG16模型介绍
## 5.1 VGG16神经网络层次说明
![image](https://github.com/csnever/blog/assets/6031989/80eb1268-8832-40fb-a485-3044fca1d8c2)<br>
- 输入图片格式要求为244*244 的 RGB 3通道图片<br>
- 13个卷积层，用conv3-xxx表示；<br>
- 5个池化层，用maxpool表示；<br>
- 3个全连接层，用FC-xxx表示。<br>
由于VGG16模型中只有13个卷积层和3个全连接层能产生权重参数，故VGG16的16来自于13+3。 <br>
下图为VGGNet模型有A-E五种结构网络<br>
![image](https://github.com/csnever/blog/assets/6031989/107d04e0-2ecf-4930-9596-4126fe3acaa6)
## 4.2 每层网络的入参出参详解，以及计算规模评估
### 4.2.1 基础知识
- 卷积核输出结果矩阵Size计算公式: <br>
- 卷积核输出结果矩阵Size计算公式: <br>
$`Output= \frac{Input - KernelSize + 2\cdot Padding}{Step}`$ + 1 其中 Input为输入矩阵的长宽, KernelSize为卷积核的长宽，<br>
- 感受野: Receptive Field, 也就是 Kernel Size, 表达了卷积窗口针对输入矩阵的感知区域大小。<br>
- Padding: <br>
  - Valid: 不填充像素(Padding=0)，直接进行卷积计算，会导致图像最终缩小。<br>
  - Same: 在图像外圈填充一圈值为0的像素, 保障图像的边缘边框像素能被卷积核捕捉到。<br>
### 4.2.1 从Input到 Conv1 的计算过程详解:
- 输入图像尺寸: 224 * 224 * 3 <br>
- 卷积尺寸: [3*3 *3], Padding=1, Step=1 则输出目标矩阵Output1 大小为依然为224 * 224, 计算公式如下<br>
$`W_{out}=\frac{W_{input} - W_{kernelSize} + 2\cdot Padding}{Step}+1=\frac{224 - 3 + 2 * 1} {1} + 1 = 224`$<br>
$`H_{out}=\frac{H_{input} - H_{kernelSize} + 2\cdot Padding}{Step}+1=\frac{224 - 3 + 2 * 1} {1} + 1 = 224`$<br>
- 单次神经元进行卷积的计算参数向量w为 3*3 *3 = 27个, 局部参数b为1个. 根据公式  f(x)=wx+b 成矩阵形式如下:
$`f(\vec{x})=\begin{bmatrix}
x_{1} & x_{2} & \cdot \cdot \cdot x_{27}
\end{bmatrix} \cdot 
\begin{bmatrix}
w_{1} & w_{2} & & \cdot \cdot \cdot w_{27}
\end{bmatrix} + b1`$ <br>
- 整体输出结果个数为 224 * 224 = 50176, 因此参数向量 W=50176 * 27 = 1354752 个。 局部参数b = 27 * 64 = 50176 个 <br>
- Conv1输出层深度为64, 表达卷积核 [3*3*3] 有64种变形种类，每一种都要进行一次上述矩阵的权重计算，因此第一层整体训练的参数向量 W= 1354752 * 64 = 86704128 个.  局部参数 b=50176 个 * 64 = 3211264个 <br>
所以最终输出 224 * 224 * 64 个神经元，需要进行梯度下降求解的参数数量为  86704128 个w + 3211264 个b1 <br>
### 4.2.2 从Conv1到 Conv2 的计算过程详解:
- 输入矩阵尺寸: 224 * 224 * 64 <br>
- 卷积尺寸: [3*3 *64], Padding=1, Step=1 则输出目标矩阵Output1 大小为依然为224 * 224 <br>
- 单次神经元进行卷积的计算参数向量w为 3*3 *64 = 576个, 局部参数b为1个 <br>
- 整体输出结果个数为224 * 224 = 50176, 参数向量 W = 50176 * 576= 28901376个; b=576个 <br>
- Conv2 深度为64,  卷积核 [3*3 *64] 有64个变种，每一个都需要进行一次上述权重计算，因此最终参数量为W=28901376 * 64 = 18.4亿个, b=576*64=36864个 <br>
## 4.3 使用Keras 语法搭建 VGG16 模型
```Python
 # Block 1
    x = Conv2D(64, (3, 3), activation='relu', padding='same', name='block1_conv1')(img_input)
    x = Conv2D(64, (3, 3), activation='relu', padding='same', name='block1_conv2')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), name='block1_pool')(x)

    # Block 2
    x = Conv2D(128, (3, 3), activation='relu', padding='same', name='block2_conv1')(x)
    x = Conv2D(128, (3, 3), activation='relu', padding='same', name='block2_conv2')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), name='block2_pool')(x)

    # Block 3
    x = Conv2D(256, (3, 3), activation='relu', padding='same', name='block3_conv1')(x)
    x = Conv2D(256, (3, 3), activation='relu', padding='same', name='block3_conv2')(x)
    x = Conv2D(256, (3, 3), activation='relu', padding='same', name='block3_conv3')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), name='block3_pool')(x)

    # Block 4
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block4_conv1')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block4_conv2')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block4_conv3')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), name='block4_pool')(x)

    # Block 5
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block5_conv1')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block5_conv2')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block5_conv3')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), name='block5_pool')(x)

    #
    if include_top:
        # 分类 block
        x = Flatten(name='flatten')(x)
        x = Dense(4096, activation='relu', name='fc1')(x)
        x = Dense(4096, activation='relu', name='fc2')(x)
        x = Dense(classes, activation='softmax', name='predictions')(x)
    else:
        # 当 include_top为False时，设置pooling
        if pooling == 'avg':
            x = GlobalAveragePooling2D()(x)
        elif pooling == 'max':
            x = GlobalMaxPooling2D()(x)
```
# 6. 简单的宠物识别功能演示
## 6.1 安装环境 
Anaconda 环境安装教程: https://blog.csdn.net/wejack/article/details/129414755
PIP安装: tensorflow, PIL, matplotlib
## 6.2 用inceptionV3 进行重新训练
训练代码 && 训练集 <br>

![image](https://github.com/csnever/blog/assets/6031989/1c237c55-35cb-4eec-b537-3b3df317963b) <br>
![image](https://github.com/csnever/blog/assets/6031989/4cdb8225-aad2-4d92-890d-167577b483f8) <br>
训练命令
``` Shell
python3 /Users/caisheng/code/tensorflow/tensorflow/examples/image_retraining/retrain.py --bottleneck_dir bottleneck --how_many_training_steps 200 --model_dir /Users/caisheng/code/pythonLearn/models/inception_model --output_graph output/graph.pb --output_labels output/labels.txt --image_dir  images/
pause
```
**识别模块代码(tensorflow) 和 测试集** <br>
```Python
import tensorflow as tf
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

## 测试集目录
input_path = "../test_sets/pets/"

## 模型路径
model_path = "../models/pets_model/"
model_file_name = model_path + "graph.pb"
label_file_name = model_path + "labels.txt"
label_chinese_name = model_path + "chinese.txt"

## 读取标签集合
uid_to_english = {}
labels = tf.io.gfile.GFile(label_file_name).readlines()
for uid, line in enumerate(labels):
    ##去掉换行符
    line = line.strip('\n')
    uid_to_english[uid] = line

##标签中文名
english_to_chinese = {}
chineseNames = tf.io.gfile.GFile(label_chinese_name).readlines()
for line in chineseNames:
    ##去掉换行符
    name_pair = line.strip('\n').split(',')
    english_to_chinese[name_pair[0]] = name_pair[1]

def id_to_string(node_id):
    if node_id not in uid_to_english:
        return ''

    english = uid_to_english[node_id]
    if english not in english_to_chinese:
        return english
    if not english_to_chinese[english].strip():
        return english
    return  english_to_chinese[english]

## 加载一个图存储自己训练好的宠物模型
with tf.io.gfile.GFile(model_file_name, 'rb') as f:
    graph_def = tf.compat.v1.GraphDef()
    graph_def.ParseFromString(f.read())
    tf.import_graph_def(graph_def, name = '')


## 识别宠物图像
with tf.compat.v1.Session() as sess:
    softmax_tensor = sess.graph.get_tensor_by_name('final_result:0')
    # 遍历图片目录
    for root, dirs, files in os.walk(input_path):
        for file in files:
            file_name, file_extend = os.path.splitext(file)
            if not file_extend == ".jpg":
                continue

            full_img_path = input_path + file
            ## 载入图片
            image_data = tf.io.gfile.GFile(full_img_path, 'rb').read()
            predictions = sess.run(softmax_tensor, {'DecodeJpeg/contents:0' : image_data})  ## 传入jpg格式的 图像tensor
            predictions = np.squeeze(predictions)  ## 结果转换为1维度数据

            ##打印数据
            print(full_img_path + " 可能是:")
            ## top3分类
            top_3 = predictions.argsort()[-3:][::-1]
            for node_id in top_3:
                human_string = id_to_string(node_id)
                #获取该分类的置信度
                score = predictions[node_id]
                print('%s (score = %.5f),' % (human_string, score))
            print("____________________________________\n")

            ## 显示图片
            img = Image.open(full_img_path)
            plt.imshow(img)
            plt.axis('off')
            plt.show()
```
## 6.3 识别效果
![image](https://github.com/csnever/blog/assets/6031989/41d53524-dff1-4541-b8fd-d3a97863b075) <br>
![image](https://github.com/csnever/blog/assets/6031989/5647139b-7027-4911-908e-0d3c1b5be22f) <br>
![image](https://github.com/csnever/blog/assets/6031989/da25cad4-d02c-4744-ad04-163a41248cd1) <br>
![image](https://github.com/csnever/blog/assets/6031989/bbcc0fe2-95ee-4713-92cf-24616d0f2845) <br>
![image](https://github.com/csnever/blog/assets/6031989/c1d9f031-b2b9-498c-a121-c4ba1f7cbdb3) <br>
![image](https://github.com/csnever/blog/assets/6031989/4b5c692b-b0b8-41ba-94df-850dc4e5d1c3) <br>


