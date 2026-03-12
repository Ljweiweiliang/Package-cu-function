import torch
# 导入编译的模块
import relu_extension

# 最简单的测试
x = torch.tensor([[1.0, -2.0, 3.0],
                  [-4.0, 5.0, -6.0]], 
                 device='cuda', dtype=torch.float32)
y = torch.empty_like(x)

print("输入 x:")
print(x.cpu().numpy())

relu_extension.relu_f32(x, y)

print("\n你的 CUDA ReLU 输出 y:")
print(y.cpu().numpy())

print("\nPyTorch 标准 ReLU:")
print(torch.relu(x).cpu().numpy())

# 验证
if torch.allclose(y, torch.relu(x)):
    print("\n✅ 测试通过！CUDA ReLU 工作正常")
else:
    print("\n❌ 测试失败！结果不匹配")