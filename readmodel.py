
from tensorflow.keras.models import load_model
import numpy as np

input_shape = 10
model = load_model('results/sacred/knn_3target_avoid_1/models/agent_0.h5')
input_data = np.random.rand(2, input_shape)  # 替换 input_shape 为你的输入形状
predictions = model.predict(input_data)
print(predictions)
# # 加载模型
# model = load_model('results/sacred/knn_3target_avoid_1/models/agent_0.h5')
#
# from tensorflow.keras.utils import plot_model
# plot_model(model, to_file='model_structure.png', show_shapes=True)
# 启动TensorBoard来查看模型图
# 在命令行中，运行以下命令：
# tensorboard --logdir=log_dir

# 然后，通过浏览器访问 http://localhost:6006 或者根据命令行中提供的链接来查看模型图。