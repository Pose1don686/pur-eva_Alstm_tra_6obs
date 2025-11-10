import os
import time
import pickle

import numpy as np
import tensorflow as tf

class RLLogger(object):
    def __init__(self, exp_name, _run, n_agents, n_adversaries, save_rate, save_name, env, max_episode_len):
        '''
        Initializes a logger.
        This logger will take care of results, and debug info, but never the replay buffer.
        '''
        self._run = _run
        args = _run.config
        self.n_agents = n_agents
        self.n_adversaries = n_adversaries
        self.env = env

        # if not os.path.exists(os.path.join(save_dir)):
        #     os.makedirs(save_dir)
        # while os.path.exists(os.path.join(save_dir, exp_name)):
        #     print('WARNING: EXPERIMENT ALREADY EXISTS. APPENDING TO  TRIAL_NAME.')
        #     exp_name = exp_name + '_i'
        print(_run._id)
        if save_name == "":
            file_name = str(_run._id)
        else:
            file_name = save_name
        self.ex_path = os.path.join('results', 'sacred', file_name)
        os.makedirs(self.ex_path, exist_ok=True)
        self.model_path = os.path.join(self.ex_path, 'models')
        os.makedirs(self.model_path, exist_ok=True)
        self.tb_path = os.path.join(self.ex_path, 'tb_logs')
        os.makedirs(self.tb_path, exist_ok=True)
        self.tb_writer = tf.summary.create_file_writer(self.tb_path)
        self.tb_writer.set_as_default()

        # save arguments
        args_file_name = os.path.join(self.ex_path, 'args.pkl')
        with open(args_file_name, 'wb') as fp:
            pickle.dump(args, fp)

        self.episode_rewards = [0.0]
        self.ep_rewards = []
        self.agent_rewards = [[0.0] for _ in range(n_agents)]
        self.final_ep_rewards = []  # sum of rewards for training curve
        self.final_ep_ag_rewards = []  # agent rewards for training curve
        self.agent_info = [[[]]]  # placeholder for benchmarking info
        self.train_step = 0
        self.episode_step = 0
        self.episode_count = 0
        self.t_start = time.time()
        self.t_last_print = time.time()

        self.save_rate = save_rate
        self.max_episode_len = max_episode_len
        self.per_success = 0.0
        self.success_rate = 0.0
        self.success_rate_array = []
        self.success = []
        self.first_success_step = max_episode_len
        self.success_step = []

    def record_episode_end(self, agents):
        """
        Records an episode having ended.
        If save rate is reached, saves the models and prints some metrics.
        """
        # print(self.env.world.success_count)
        self.success_step.append(self.first_success_step)
        self.first_success_step = self.max_episode_len
        self.episode_count += 1
        self.episode_step = 0
        self.episode_rewards.append(0.0)
        for ag_idx in range(self.n_agents):
            self.agent_rewards[ag_idx].append(0.0)
        self.ep_rewards.append(self.episode_rewards[-2: -1][0])

        if self.episode_count % (self.save_rate / 10) == 0:
            mean_rew = np.mean(self.episode_rewards[-self.save_rate // 10 : -1])
            self._run.log_scalar('traning.episode_reward', mean_rew, self.train_step)
            for ag_idx in range(self.n_agents):
                mean_ag_rew = np.mean(self.agent_rewards[ag_idx][:-self.save_rate//10:-1])
                self._run.log_scalar('traning.ep_rew_ag{}'.format(ag_idx), mean_ag_rew, self.train_step)

        if self.episode_count % self.save_rate == 0:
            self.print_metrics()
            self.calculate_means()
            self.save_models(agents)

        if self.episode_count % 100 == 0:
            self.success_rate = round(self.env.world.success_rate / 100, 2)
            self.success_rate_array.append(self.success_rate)
            self.env.world.success_rate = 0

    def experiment_end(self):
        rew_file_name = os.path.join(self.ex_path, 'reward.pkl')
        with open(rew_file_name, 'wb') as fp:
            pickle.dump(self.final_ep_rewards, fp)
        agrew_file_name = os.path.join(self.ex_path, 'agrewards.pkl')
        with open(agrew_file_name, 'wb') as fp:
            pickle.dump(self.final_ep_ag_rewards, fp)
        # all rewards
        rew_file_name = os.path.join(self.ex_path, 'rewards.pkl')
        with open(rew_file_name, 'wb') as fp:
            pickle.dump(self.ep_rewards, fp)
        # 平均每次成功围捕次数
        success_file_name = os.path.join(self.ex_path, 'success.pkl')
        with open(success_file_name, 'wb') as fp:
            pickle.dump(self.success, fp)
        # 每次首次成功围捕的步长
        success_step_file_name = os.path.join(self.ex_path, 'success_step.pkl')
        with open(success_step_file_name, 'wb') as fp:
            pickle.dump(self.success_step, fp)
        # 平均预测误差
        predict_error_name = os.path.join(self.ex_path, 'mean_error.pkl')
        with open(predict_error_name, 'wb') as fp:
            pickle.dump(self.env.world.mean_error, fp)
        # 围捕成功率
        success_rate_name = os.path.join(self.ex_path, 'success_rate.pkl')
        with open(success_rate_name, 'wb') as fp:
            pickle.dump(self.success_rate_array, fp)
        print('...Finished total of {} episodes in {} minutes.'.format(self.episode_count,
                                                                       (time.time() - self.t_start) / 60))
        print(self._run._id)


    def print_metrics(self):
        if self.n_adversaries == 0:
            print('steps: {}, episodes: {}, mean episode reward: {}, time: {}'.format(
                self.train_step, self.episode_count, np.mean(self.episode_rewards[-self.save_rate:-1]),
                round(time.time() - self.t_last_print, 3)))
            print(f"{self.save_rate}回合总成功围捕次数:{self.env.world.success_count}")
            print(f"{self.save_rate}回合围捕成功率:{self.success_rate}")
            print(f"{self.save_rate}回合的平均预测误差:{np.mean(self.env.world.mean_error[-self.save_rate:-1])}")
            self.per_success = self.env.world.success_count / self.save_rate
            self.success.append(self.per_success)
            self.env.world.success_count = 0
        else:
            print('steps: {}, episodes: {}, mean episode reward: {}, agent episode reward: {}, time: {}'.format(
                self.train_step, self.episode_count, np.mean(self.episode_rewards[-self.save_rate:-1]),
                [np.mean(rew[-self.save_rate:-1]) for rew in self.agent_rewards], round(time.time() - self.t_last_print, 3)))
        self.t_last_print = time.time()

    def save_models(self, agents):
        for idx, agent in enumerate(agents):
            agent.save(os.path.join(self.model_path, 'agent_{}'.format(idx)))

    def calculate_means(self):
        self.final_ep_rewards.append(np.mean(self.episode_rewards[-self.save_rate:-1]))
        for ag_rew in self.agent_rewards:
            self.final_ep_ag_rewards.append(np.mean(ag_rew[-self.save_rate:-1]))


    def add_agent_info(self, agent, info):
        raise NotImplementedError()

    def get_sacred_results(self):
        return np.array(self.episode_rewards), np.array(self.agent_rewards)


    @property
    def cur_episode_reward(self):
        return self.episode_rewards[-1]

    @cur_episode_reward.setter
    def cur_episode_reward(self, value):
        self.episode_rewards[-1] = value


