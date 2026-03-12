# 最简单的测试
import numpy as np
import relu_extension  # 导入.so文件

# 创建数据
x = np.array([-2, -1, 0, 1, 2], dtype=np.float32)
y = np.zeros_like(x)

# 调用CUDA ReLU
relu_extension.relu_f32(x, y)

print("输入:", x)
print("输出:", y)