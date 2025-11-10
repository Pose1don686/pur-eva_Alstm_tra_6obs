import numpy as np
import matplotlib.pyplot as plt
from tf2marl.multiagent.core import World, Agent, Landmark
from tf2marl.multiagent.scenario import BaseScenario
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from tf2marl.common.replay_buffer import TargetReplayBuffer
import time

class LstmModel(object):
    def __init__(self, train_shape_n, label_shape_n):
        self.fp = ''

        # 构建 LSTM 模型
        # init
        self.input_tensor = tf.keras.layers.Input(shape=(train_shape_n, 2), dtype=tf.float32)
        self.hidden_layers = tf.keras.layers.LSTM(units=16, input_shape=(train_shape_n, 2))
        self.output_layer = tf.keras.layers.Dense(units=2 * label_shape_n, activation='linear')  # Output 2D position
        # connect
        x = self.input_tensor
        x = self.hidden_layers(x)
        x = self.output_layer(x)

        self.model = tf.keras.Model(inputs=[self.input_tensor], outputs=[x])

        # # 构建 LSTM 模型
        # self.model = Sequential()
        # self.model.add(LSTM(50, input_shape=(train_shape_n, 2), return_sequences=False))
        # self.model.add(Dense(2 * label_shape_n, activation='linear'))  # 输出层
        # 编译模型
        self.model.compile(optimizer='adam', loss='mse')

    def train(self, train_n, label_n):
        # 设置 EarlyStopping
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

        # 训练模型
        self.model.fit(train_n, label_n, epochs=30, verbose=0, validation_split=0.2, callbacks=[early_stopping])

        # # 训练模型
        # self.model.fit(train_n, label_n, epochs=50, verbose=0, validation_split=0.2)

        # 评估模型
        loss = self.model.evaluate(train_n, label_n, verbose=0)
        # print(f'Mean Squared Error on Training Data: {loss}')
        return loss

    def load_best_weights(self):
        # 加载最佳模型的权重
        if self.fp != '':
            self.model.load_weights(self.fp)

    # # 定义 sigmoid 函数
    # def sigmoid(self, x):
    #     return 1 / (1 + np.exp(-x))

    @tf.function
    def _forward_pass(self, x):
        x = self.hidden_layers(x)
        outputs = self.output_layer(x)
        return outputs

    def forward_pass(self, input_data):

        return self._forward_pass(np.array(input_data, dtype=np.float32))
        """
        前向传播函数
        """
        # x = np.array(input_data, dtype=np.float32)
        # x = self.hidden_layers(x)
        # outputs = self.output_layer(x)
        # return outputs

        # """
        # 使用 NumPy 加速的 hand 前向传播函数
        #
        # Args:
        #   model: 神经网络模型
        #   input_data: 输入数据
        #
        # Returns:
        #   模型的输出
        # """
        #
        # # 输入层
        # x = np.array(input_data)
        #
        # # LSTM 层
        # h_t = None
        # for t in range(x.shape[0]):
        #     # # 将时间步长提取为 2D 数组（一个行）
        #     # x_t = x[:, t:t + 1]
        #     # print(np.array(x[:, t]).shape)
        #     # print(np.array(x_t).shape)
        #     # print(self.hidden_layers.weights[0])
        #     # 计算隐藏状态
        #     h_t = np.matmul(x[:, t], self.hidden_layers.weights[0].numpy()) + self.hidden_layers.weights[1].numpy()
        #     # 使用激活函数
        #     h_t = self.hidden_layers.activation(h_t)
        # print(self.output_layer.weights[0].numpy().shape)
        # print(h_t.numpy().shape)
        # # 输出层
        # y = np.matmul(h_t.numpy(), self.output_layer.weights[0].numpy()) + self.output_layer.bias.numpy()
        #
        # return y

        # obs = np.array(input_data)
        # # 执行前向传播函数
        #
        # # 获取LSTM层的权重和偏差
        # lstm_layer = self.model.layers[0]
        # lstm_params = lstm_layer.get_weights()
        # lstm_weights, lstm_biases = lstm_params[:2], lstm_params[2:]
        #
        # # 获取Dense层的权重和偏差
        # dense_layer = self.model.layers[1]
        # dense_weights, dense_biases = dense_layer.get_weights()
        #
        # # 初始化LSTM状态
        # h_t = np.zeros((lstm_layer.units,))
        # c_t = np.zeros((lstm_layer.units,))
        #
        # # 执行手动前向传播
        # x = obs
        # for t in range(x.shape[1]):
        #     x_t = x[:, t, :]
        #     print(x_t)
        #     print(h_t)
        #     # 计算LSTM层的输入
        #     z = np.dot(np.concatenate([x_t, np.expand_dims(h_t, axis=0)]), lstm_weights[:, :2]) + lstm_biases[:2]
        #
        #     # 拆分门的输出
        #     z_i, z_f, z_c, z_o = np.split(z, 4, axis=-1)
        #
        #     # 计算门的激活值
        #     i_t = self.sigmoid(z_i)
        #     f_t = self.sigmoid(z_f)
        #     c_tilde_t = np.tanh(z_c)
        #     o_t = self.sigmoid(z_o)
        #
        #     # 更新内部状态
        #     c_t = f_t * c_t + i_t * c_tilde_t
        #     h_t = o_t * np.tanh(c_t)
        #
        # # 计算Dense层的输入
        # dense_input = h_t
        #
        # # 计算Dense层的输出
        # outputs = np.dot(dense_input, dense_weights) + dense_biases
        #
        # return outputs

        # return self.model.predict(train_n)

class Scenario(BaseScenario):
    def make_world(self):
        world = World()
        world.num_leaders = 1
        world.predict_error = []
        world.mean_error = []
        world.target_arr = []

        world.num_agents = 3
        world.num_landmark = 6
        world.n_adversaries = 0
        world.success_count = 0
        world.success_rate = 0

        # target replay buffer init
        world.batch_size = 8
        buff_size = 1e6
        world.train_shape_n, world.label_shape_n = 5, 3
        # world.target_replay_buffer = TargetReplayBuffer(int(buff_size), world.train_shape_n)
        world.update_target = False
        # lstm init
        world.lstm_model = LstmModel(world.train_shape_n, world.label_shape_n)
        world.lstm_p = False
        world.display = False

        world.train_flag = True
        world.min_loss = float('inf')
        world.count_loss = 0
        world.fp = ''

        # add agents
        world.agents = [Agent() for i in range(world.num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = 'agent %d' % i
            agent.collide = True
            agent.silent = True
            # 这里定义第一个智能体是领导者
            # agent.leader = True if i == 0 else False
            agent.two = True if i == 0 else False
            agent.three = True if i == 1 else False
            agent.four = True if i == 2 else False
            agent.accel = 1.0
            # agent.accel = 20.0 if agent.adversary else 25.0
            agent.max_speed = 0.8
            agent.color = np.array([0.25, 0.24, 0.25])
            # 智能体的通信范围
            agent.com_range = 0.8
        # add landmarks
        world.landmarks = [Landmark() for i in range(world.num_landmark)]
        for i, landmark in enumerate(world.landmarks):
            landmark.name = 'landmark %d' % i
            landmark.collide = True
            landmark.movable = False
            landmark.size = 0.2  # 障碍物大小
            landmark.color = np.array([0.0, 0.0, 0.0])

        # # add leaders
        # world.leaders = [Agent() for i in range(world.num_leaders)]
        # for i, leader in enumerate(world.leaders):
        #     leader.name = 'leader %d' % i
        #     leader.collide = True
        #     leader.silent = True
        #     leader.max_speed = 1.5
        #     leader.accel = 1.0
        # make initial conditions
        self.reset_world(world)
        return world

    def reset_world(self, world):
        world.start_time = time.time()
        # world.success_count = 0
        # world.target_arr = np.empty((world.train_shape_n + world.label_shape_n) * 2)
        # world.target_arr = np.array([])
        # print(world.target_arr)
        if len(world.target_arr) > 1:
            world.target_replay_buffer.add(np.array(world.target_arr))
        world.target_arr = []
        if len(world.predict_error) != 0:
            # x_value = np.arange(len(world.predict_error))
            # plt.figure()
            # plt.plot(x_value, world.predict_error, label='mean error')
            # plt.show()

            # 找到最大值和最小值的索引
            max_index = np.argmax(world.predict_error)
            min_index = np.argmin(world.predict_error)
            # 移除最大值和最小值
            data = np.delete(world.predict_error, [max_index, min_index])
            # 计算平均值
            mean_error = np.mean(data)
            world.mean_error.append(mean_error)
        world.predict_error = []

        # 逃避者目标
        world.target_pos = np.array([3.5, 0])

        # 对照实验指标
        world.update_step = 0
        world.success = 0
        world.first_success = False

        # add leaders
        world.leaders = [Agent() for i in range(world.num_leaders)]
        for i, leader in enumerate(world.leaders):
            leader.name = 'leader %d' % i
            leader.collide = True
            leader.silent = True
            leader.max_speed = 1.5
            leader.accel = 1.0

        # set random initial states
        for agent in world.agents:
            # agent.state.p_pos = np.array([0.0, 0.0])
            pos_x = np.random.uniform(-2, 2, 1)
            agent.state.p_pos = np.array([3, pos_x[0]])
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
        for i, leader in enumerate(world.leaders):  # 2023.7.18 领导者设置
            leader.color = np.array([0.95, 0.45, 0.45])
            pos_y = np.random.uniform(-2, 2, 1)
            leader.state.p_pos = np.array([-3, pos_y[0]])
            leader.state.p_vel = np.zeros(world.dim_p)
            leader.ref_pos = np.zeros(world.dim_p)
            leader.movable = True
            # leader.state.p_vel = np.array([0.0, 0.0])
        for i, landmark in enumerate(world.landmarks):
            for i, landmark in enumerate(world.landmarks):
                # landmark.state.p_pos = np.random.uniform(-3, +3, world.dim_p)
                if i == 0:
                    landmark.state.p_pos = np.array([2.0, 0.0])
                    landmark.state.p_vel = np.zeros(world.dim_p)
                if i == 1:
                    landmark.state.p_pos = np.array([-1.5, 0.2])
                    landmark.state.p_vel = np.zeros(world.dim_p)
                if i == 2:
                    landmark.state.p_pos = np.array([-0.4, -0.8])
                    landmark.state.p_vel = np.zeros(world.dim_p)
                if i == 3:
                    landmark.state.p_pos = np.array([0.5, 1.2])
                    landmark.state.p_vel = np.zeros(world.dim_p)
                if i == 4:
                    landmark.state.p_pos = np.array([-1.5, 1.5])
                    landmark.state.p_vel = np.zeros(world.dim_p)
                if i == 5:
                    landmark.state.p_pos = np.array([1.3, -1.5])
                    landmark.state.p_vel = np.zeros(world.dim_p)

                # if i == 0:
                #     landmark.state.p_pos = np.array([0.0, 0.0])
                #     landmark.state.p_vel = np.zeros(world.dim_p)
                # if i == 1:
                #     landmark.state.p_pos = np.array([-1.5, -1.5])
                #     landmark.state.p_vel = np.zeros(world.dim_p)
                # if i == 2:
                #     landmark.state.p_pos = np.array([1.5, 1.5])
                #     landmark.state.p_vel = np.zeros(world.dim_p)
                # if i == 3:
                #     landmark.state.p_pos = np.array([1.5, -1.5])
                #     landmark.state.p_vel = np.zeros(world.dim_p)
                # if i == 4:
                #     landmark.state.p_pos = np.array([-1.5, 1.5])
                #     landmark.state.p_vel = np.zeros(world.dim_p)
                # if i == 5:
                #     landmark.state.p_pos = np.array([-0.5, -2])
                #     landmark.state.p_vel = np.zeros(world.dim_p)
                # if i == 6:
                #     landmark.state.p_pos = np.array([1.5, 0])
                #     landmark.state.p_vel = np.zeros(world.dim_p)
                # if i == 7:
                #     landmark.state.p_pos = np.array([0, 1.5])
                #     landmark.state.p_vel = np.zeros(world.dim_p)
                # if i == 8:
                #     landmark.state.p_pos = np.array([-0.8, 0.8])
                #     landmark.state.p_vel = np.zeros(world.dim_p)
                # if i == 9:
                #     landmark.state.p_pos = np.array([-0.8, -0.8])
                #     landmark.state.p_vel = np.zeros(world.dim_p)
                # if i == 10:
                #     landmark.state.p_pos = np.array([-1.5, 0])
                #     landmark.state.p_vel = np.zeros(world.dim_p)


    def outside_boundary(self, agent):               #边界约束 #位置范围[-1.7,1.7]vicon场景大小
        if agent.state.p_pos[0] > 3 or agent.state.p_pos[0] < -3 or agent.state.p_pos[1] > 3 or agent.state.p_pos[1] < -3:
            return True
        else:                         #返回真或假的逻辑变量bool
            return False

    def is_collision(self, agent1, agent2):          #判断是否相撞
        delta_pos = agent1.state.p_pos - agent2.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))       #平方和再开方
        dist_min = agent1.size + agent2.size
        return True if dist < dist_min + 0.25 else False      #返回逻辑变量      #0.25

    def reward(self, agent, world):
        # print(world.task)
        rew = 0.0
        agents = world.agents
        leaders = world.leaders
        landmarks = world.landmarks

        dist_sort = []
        obs_dist = 0.0
        r4 = 100.0
        r = 0.0
        w_all = []

        for lead in leaders:
            # 距离约束
            r = abs(np.linalg.norm(agent.state.p_pos - lead.state.p_pos) - 0.2)

            for ag in agents:
                # 避碰约束
                if ag.collide and ag != agent:
                    if self.is_collision(ag, agent):
                        # lead_rew[i] = lead_rew[i] - (1 / np.linalg.norm(agent.state.p_pos - ag.state.p_pos))
                        rew -= 5
                    if self.is_collision(agent, lead):
                        rew += 5  # 智能体之间与领导者的碰撞奖励

                # 智能体的通信范围约束
                com_dist = np.linalg.norm(agent.state.p_pos - ag.state.p_pos)
                if com_dist > agent.com_range:
                    rew -= 5

                # 与障碍物避撞
                for land in landmarks:
                    if land.collide and ag != agent:
                        if self.is_collision(agent, land):
                            obs_dist = 3 * np.square(1 / (np.linalg.norm(agent.state.p_pos - land.state.p_pos)) - 1 / 0.3)

                w_all.append(np.linalg.norm(ag.state.p_pos - lead.state.p_pos) - 0.2)

            for other in world.agents:
                # if other.name == "agent 0":  L3 = other.state.p_vel
                if other is agent: continue
                dist_sort.append(
                    [other.state.p_pos - agent.state.p_pos, np.linalg.norm(other.state.p_pos - agent.state.p_pos)])
            dist_sort.sort(key=lambda x: x[1])
            axis_other = [aaa[0] + agent.state.p_pos - lead.state.p_pos for aaa in dist_sort]  # 相距最近的两个智能体之间的向量
            dist_other = [np.linalg.norm(aaa) for aaa in axis_other]  # 相距最近的两个智能体之间的距离
            self_axis = agent.state.p_pos - lead.state.p_pos
            self_dist = np.linalg.norm(self_axis)
            # ---------------------
            theta1 = np.arccos(np.dot(axis_other[0], self_axis) / (dist_other[0] * self_dist + 1e-4))
            theta2 = np.arccos(np.dot(axis_other[1], self_axis) / (dist_other[1] * self_dist + 1e-4))
            r4_1 = abs(theta1 - 2 * np.pi / world.num_agents) + abs(theta2 - 2 * np.pi / world.num_agents)
            r4_2 = abs(theta1 - theta2)
            r4 = r4_1 + r4_2

        # 时间惩罚
        if world.first_success:
            r_time = 0
        else:
            # r_time = -5 + 0.25 * world.success
            r_time = -5

        if r > 0.5:
            # 追踪环节
            rew = rew - 2 * r - r4 - obs_dist + r_time
        else:
            #  形成包围圈
            rew = rew - r - 2 * r4 - obs_dist + r_time

        # print(world.success)
        # print(f"w_all:{w_all}")
        # print(f"5 * r4: {5 * r4}")
        # print(f"w:{w}")
        # print(f"r:{r}")
        # print(f"obs_dist:{obs_dist}")
        # print(f"r4:{r4}")
        # print(f"r_tar:{r_tar}")
        # print(f"r_time:{r_time}")
        # print(f"one:{ - 2 * r - r4 - 3 * obs_dist + r_time}")

        if all(-0.05 < x < 0.15 for x in w_all):
            rew = rew + 10
            if r4 < 1:
                world.success += 1
                rew = rew + 10
        if world.success >= 20:
            rew = rew + 100
        return rew

    def sliding_window(self, data, window_size=8, step=5):
        windows_A = []  # 存储数组A
        windows_B = []  # 存储数组B
        for i in range(0, len(data) - window_size + 1, step):
            window = data[i:i + window_size]
            array_A = window[:5]
            array_B = window[-3:]
            windows_A.append(array_A)
            windows_B.append(array_B)
        windows_A = np.stack(windows_A, axis=0)
        windows_B = np.stack(windows_B, axis=0)
        return [windows_A], [windows_B]

    def observation(self, agent, world):
        # get positions of all entities in this agent's reference frame
        target_pos = []
        predict_target = []
        predict_target_train = []
        other_com = []

        for leader in world.leaders:
            target_pos.append(leader.state.p_pos)
        # predict_target.append(np.concatenate(target_pos * 3))

        if len(world.target_arr) >= world.train_shape_n + world.label_shape_n:
            if world.display:
                # 加载最优模型权重
                world.lstm_model.fp = world.fp
                world.lstm_model.load_best_weights()
                if agent.two:
                    world.target_arr.append(target_pos[0].tolist())
                # start_time = time.time()
                #
                # end_time = time.time()
                # print(f"一次前向传播所需时间{end_time - start_time}")
                train_n = world.target_arr[:world.train_shape_n]
                label_n = world.target_arr[-world.label_shape_n:]
                input_n = world.target_arr[-world.train_shape_n:]
                # print(f"world.target_arr:{world.target_arr}")
                # print(f"input_n:{input_n}")
                # print(f"train_n:{train_n}")
                predict_target.append(world.lstm_model.forward_pass([input_n]))
                predict_target = [np.array(predict_target[0][0])]
                predict_target_train.append(world.lstm_model.forward_pass([train_n]))
                predict_target_train = np.array(predict_target_train[0][0])
                label_n_train = np.array(label_n).flatten()
                world.predict_error.append(np.mean(label_n_train - predict_target_train))
            else:
                train_n = world.target_arr[:world.train_shape_n]
                label_n = world.target_arr[-world.label_shape_n:]
                input_n = world.target_arr[-world.train_shape_n:]

                predict_target.append(world.lstm_model.forward_pass([input_n]))
                predict_target = [np.array(predict_target[0][0])]

                predict_target_train.append(world.lstm_model.forward_pass([train_n]))
                predict_target_train = np.array(predict_target_train[0][0])
                label_n_train = np.array(label_n).flatten()
                world.predict_error.append(np.mean(label_n_train - predict_target_train))
                # print(world.target_arr)
                if agent.two:
                    world.target_arr.append(target_pos[0].tolist())
                    if world.update_target and world.train_flag:
                        # print(len(world.target_replay_buffer))
                        world.update_target = False
                        # replay buffer采样输入和输出数据
                        tra_sample = world.target_replay_buffer.sample(world.batch_size)
                        # print(label_n_sa[0])
                        for tra_i in range(len(tra_sample)):
                            # print(tra_sample[0][tra_i])
                            # print(tra_i)
                            # 使用滑动窗口划分轨迹数据
                            train_n_sa, label_n_sa = self.sliding_window(tra_sample[0][tra_i])
                            # print(train_n_sa, label_n_sa)
                            label_n_sa = np.array(label_n_sa[0]).reshape(np.array(label_n_sa[0]).shape[0], -1)
                            # print(label_n_sa)
                            loss = world.lstm_model.train(train_n_sa, label_n_sa)
                        # world.count_loss += 1
                        # if loss < world.min_loss:
                        #     world.min_loss = loss
                        #     world.count_loss = 0
                        # elif world.count_loss > 9 and world.min_loss < 0.0005:
                        #     world.train_flag = False

        else:
            # print("wrong!!!!!")
            predict_target.append(np.concatenate(target_pos * 3))
            if agent.two:
                world.target_arr = np.append(world.target_arr, target_pos)
                world.target_arr = np.array([world.target_arr]).reshape(-1, 2).tolist()

        # if world.lstm_p:
        #     # print(world.target_arr)
        #     # print(train_n)
        #     # print(len(world.target_arr))
        #     world.lstm_p = False
        #     predict_target.append(world.lstm_model.forward_pass([train_n]))
        #     predict_target = [np.array(predict_target[0][0])]
        # else:
        #     predict_target.append(np.concatenate(target_pos * 3))

        # print(f"target_pos:{target_pos}")
        # print(len(world.target_arr))
        # print(f"world.target_arr:{world.target_arr}")

        for other in world.agents:
            if other is agent: continue
            if other.two:
                other_com.append(np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + target_pos))
            if other.three:
                obs_pos = []
                for land in world.landmarks:
                    obs_pos.append(land.state.p_pos - agent.state.p_pos)
                other_com.append(np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + obs_pos))
            if other.four:
                other_com.append(np.concatenate([agent.state.p_vel] + [agent.state.p_pos]))

        if world.success >= 20:
            if not world.first_success:
                world.success_rate += 1
            world.first_success = True
            if world.display:
                print("in")
            world.success = 0
            world.success_count = world.success_count + 1

        # print(world.target_arr)
        # print("\n")
        # print(f"predict_target:{predict_target}")
        # print(f"target_pos:{target_pos}")
        # print(f"target_pos:{target_pos}")
        # print(f"predict_target:{predict_target}")

        if agent.two:
            return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + target_pos + predict_target + other_com)
        if agent.three:
            obs_pos = []
            for land in world.landmarks:
                obs_pos.append(land.state.p_pos)
            return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + obs_pos + predict_target + other_com)
        if agent.four:

            return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + predict_target + other_com)

        # return np.concatenate([agent.state.p_pos] + entity_pos + target_pos)


