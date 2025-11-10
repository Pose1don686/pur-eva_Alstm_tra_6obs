import pickle
import matplotlib.pyplot as plt
import numpy as np
with open('/home/csu317/DRL/tf2multiagentrl_code/pur-eva_Alstm_tra_6obs/results/sacred/April_1tar_1.5rule_6obs_30000_updaterate20_8_epoch30/rewards.pkl', 'rb') as tf:
    y = pickle.load(tf)

# 创建新列表
new_list = []
# 遍历原始列表，计算平均值并添加到新列表中
for i in range(0, len(y), 100):
    chunk = y[i:i+100]
    average = sum(chunk) / len(chunk)
    new_list.append(average)
y = new_list
print(y)
axis_x=len(y)
# for ag in range(3):
#     for i in range(0,axis_x):
#         ag_rew[ag] = ag_rew[ag] + [y[(ag+i*3)]]
x = np.linspace(1, axis_x, axis_x)
plt.figure()                    # 定义一个图像窗口
# plt.plot(x, ag_rew[2])          # 绘制曲线 y1
# print(ag_rew[2])
# plt.plot(x, new_list)          # 绘制曲线 y1
# plt.ylim(0.5, 2.0)
plt.plot(x, y)          # 绘制曲线 y1
# print(ag_rew[2])
plt.show()

# with open('/home/csu317/DRL/tf2multiagentrl_knnenv/results/sacred/pos_3target_angle_4/agrewards.pkl', 'rb') as tf:
#     y = pickle.load(tf)
# ag_rew=[[],[],[]]
# axis_x=200
# for ag in range(3):
#     for i in range(0,axis_x):
#         ag_rew[ag] = ag_rew[ag] + [y[(ag+i*3)]]
# x = np.linspace(1, axis_x, axis_x)
# plt.figure()                    # 定义一个图像窗口
# plt.plot(x, ag_rew[2])          # 绘制曲线 y1
# print(ag_rew[2])
# plt.show()