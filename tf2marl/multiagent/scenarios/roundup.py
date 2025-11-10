import numpy as np
from tf2marl.multiagent.core import World, Agent, Landmark
from tf2marl.multiagent.scenario import BaseScenario
import time

class Scenario(BaseScenario):
    def make_world(self):
        world = World()
        world.num_leaders = 3
        world.num_agents = 3
        world.n_adversaries = 0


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
            agent.accel = 2.0
            # agent.accel = 20.0 if agent.adversary else 25.0
            agent.max_speed = 1.0
            agent.color = np.array([0.25, 0.24, 0.25])
        # add landmarks
        world.landmarks = [Landmark() for i in range(2)]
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
        world.t = 0

        world.task = 0
        world.success = 0
        world.tar = world.num_leaders - 1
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
            agent.state.p_pos = np.random.uniform(-1.7, +1.7, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
        for i, leader in enumerate(world.leaders):  # 2023.7.18 领导者设置
            leader.color = np.array([0.95, 0.45, 0.45])
            leader.state.p_pos = np.random.uniform(-0.5, +0.5, world.dim_p)
            leader.state.p_vel = np.zeros(world.dim_p)
            leader.ref_pos = np.zeros(world.dim_p)
            leader.movable = True
            # leader.state.p_vel = np.array([0.0, 0.0])
        for i, landmark in enumerate(world.landmarks):
            # landmark.state.p_pos = np.random.uniform(-1,+1, world.dim_p)
            if i==0:
                landmark.state.p_pos = np.array([0.7, 0.7])
                landmark.state.p_vel = np.zeros(world.dim_p)
            if i==1:
                landmark.state.p_pos = np.array([-0.7, -0.7])
                landmark.state.p_vel = np.zeros(world.dim_p)



    def outside_boundary(self, agent):               #边界约束 #位置范围[-1.7,1.7]vicon场景大小
        if agent.state.p_pos[0] > 1.7 or agent.state.p_pos[0] < -1.7 or agent.state.p_pos[1] > 1.7 or agent.state.p_pos[1] < -1.7:
            return True
        else:                         #返回真或假的逻辑变量bool
            return False

    def is_collision(self, agent1, agent2):          #判断是否相撞
        delta_pos = agent1.state.p_pos - agent2.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))       #平方和再开方
        dist_min = agent1.size + agent2.size
        return True if dist < dist_min + 0.15 else False      #返回逻辑变量      #0.25

    def reward(self, agent, world):
        # print(world.task)
        rew = 0.0
        agents = world.agents
        leaders = world.leaders
        landmarks = world.landmarks
        dist = 0.0
        dist_sort = []
        # r4 = [100] * len(world.leaders)
        r4 = 100.0
        # r = w = [0] * len(world.leaders)
        # lead_rew = [0] * len(world.leaders)
        lead_rew = r = 0.0
        w = 100.0
        lead_dis = [0] * len(world.leaders)

        if world.task == 0:
            for i, lead in enumerate(leaders):
                ag_tar = []
                for ag in agents:
                    ag_tar.append(np.linalg.norm(ag.state.p_pos - lead.state.p_pos))
                lead_dis[i] = sum(ag_tar)
            world.tar = lead_dis.index(min(lead_dis))
            world.task = 1
        for lead in [leaders[world.tar]]:
            for ag in agents:
                # 避碰约束
                if ag.collide and ag != agent:
                    if self.is_collision(ag, agent):
                        # lead_rew[i] = lead_rew[i] - (1 / np.linalg.norm(agent.state.p_pos - ag.state.p_pos))
                    #     # rew -= 5  # 智能体之间的避撞
                        lead_rew -= 5

                    # if self.is_collision(agent, lead):
                    #     # rew += 5  # 智能体之间与领导者的碰撞奖励
                    #     lead_rew += 5  # 智能体之间与领导者的碰撞奖励
                for land in landmarks:
                    if land.collide and ag != agent:
                        if self.is_collision(agent, land):
                            # rew -= 5  # 与障碍物避撞
                            lead_rew -= 5  # 与障碍物避撞
                            # lead_rew[i] = lead_rew[i] - (1 / np.linalg.norm(agent.state.p_pos - land.state.p_pos))
            # 边界约束
            if self.outside_boundary(agent) or self.outside_boundary(lead):
                # rew -= 5
                lead_rew -= 5
            # 智能体之间的距离和角度约束
            dist = np.linalg.norm(agent.state.p_pos - lead.state.p_pos)
            r = - dist
            w = np.linalg.norm(agent.state.p_pos - lead.state.p_pos) - 0.2
            lead_rew = lead_rew + r - w
        for other in world.agents:
            # if other.name == "agent 0":  L3 = other.state.p_vel
            if other is agent: continue
            dist_sort.append(
                [other.state.p_pos - agent.state.p_pos, np.linalg.norm(other.state.p_pos - agent.state.p_pos)])
        dist_sort.sort(key=lambda x: x[1])
        axis_other = [aaa[0] for aaa in dist_sort]
        dist_other = [aaa[1] for aaa in dist_sort]
        # ---------------------
        dot = np.dot(axis_other[0], axis_other[1])
        the_ta = np.arccos(dot / (dist_other[0] * dist_other[1] + 1e-4))
        r4 = abs(the_ta - (world.num_agents - 2) * np.pi / world.num_agents)
        lead_rew = lead_rew - r4
        #     print(r4)
        # print(world.tar)
        # print("--------------------------")
        if r4 < 0.1 and w < 0.01 and world.task == 1:
            # print(world.success)
            world.success += 1
            lead_rew = lead_rew + 20

        return lead_rew

    # def reward(self, agent, world):
    #     # print(world.task)
    #     rew = 0.0
    #     agents = world.agents
    #     leaders = world.leaders
    #     landmarks = world.landmarks
    #     dist = 0.0
    #     dist_sort = []
    #     # r4 = [100] * len(world.leaders)
    #     r4 = 100.0
    #     # r = w = [0] * len(world.leaders)
    #     # lead_rew = [0] * len(world.leaders)
    #     lead_rew = r = 0.0
    #     w = 100.0
    #     lead_dis = [0] * len(world.leaders)
    #
    #     if world.task == 0:
    #         for i, lead in enumerate(leaders):
    #             ag_tar = []
    #             for ag in agents:
    #                 ag_tar.append(np.linalg.norm(ag.state.p_pos - lead.state.p_pos))
    #             lead_dis[i] = sum(ag_tar)
    #         world.tar = lead_dis.index(min(lead_dis))
    #         world.task = 1
    #     for i, lead in enumerate(leaders):
    #         for ag in agents:
    #             # 避碰约束
    #             if ag.collide and ag != agent:
    #                 if self.is_collision(ag, agent):
    #                     # lead_rew[i] = lead_rew[i] - (1 / np.linalg.norm(agent.state.p_pos - ag.state.p_pos))
    #                 #     # rew -= 5  # 智能体之间的避撞
    #                     lead_rew[i] -= 5
    #
    #                 # if self.is_collision(agent, lead):
    #                 #     # rew += 5  # 智能体之间与领导者的碰撞奖励
    #                 #     lead_rew[i] += 5  # 智能体之间与领导者的碰撞奖励
    #             for land in landmarks:
    #                 if land.collide and ag != agent:
    #                     if self.is_collision(agent, land):
    #                         # rew -= 5  # 与障碍物避撞
    #                         lead_rew[i] -= 5  # 与障碍物避撞
    #                         # lead_rew[i] = lead_rew[i] - (1 / np.linalg.norm(agent.state.p_pos - land.state.p_pos))
    #         # 边界约束
    #         if self.outside_boundary(agent) or self.outside_boundary(lead):
    #             # rew -= 5
    #             lead_rew[i] -= 5
    #         # 智能体之间的距离和角度约束
    #         dist = np.linalg.norm(agent.state.p_pos - lead.state.p_pos)
    #         r[i] = - dist
    #         w[i] = np.linalg.norm(agent.state.p_pos - lead.state.p_pos) - 0.2
    #         lead_rew[i] = lead_rew[i] + r[i] - w[i]
    #     for other in world.agents:
    #         # if other.name == "agent 0":  L3 = other.state.p_vel
    #         if other is agent: continue
    #         dist_sort.append(
    #             [other.state.p_pos - agent.state.p_pos, np.linalg.norm(other.state.p_pos - agent.state.p_pos)])
    #     dist_sort.sort(key=lambda x: x[1])
    #     axis_other = [aaa[0] for aaa in dist_sort]
    #     dist_other = [aaa[1] for aaa in dist_sort]
    #     # ---------------------
    #     dot = np.dot(axis_other[0], axis_other[1])
    #     the_ta = np.arccos(dot / (dist_other[0] * dist_other[1] + 1e-4))
    #     r4 = abs(the_ta - (world.num_agents - 2) * np.pi / world.num_agents)
    #     lead_rew[world.tar] = lead_rew[world.tar] - r4
    #     #     print(r4[i])
    #     # print(world.tar)
    #     # print("--------------------------")
    #     if r4 < 0.1 and w[world.tar] < 0.01 and world.task == 1:
    #         # print(world.success)
    #         world.success += 1
    #         lead_rew[i] = lead_rew[i] + 20
    #
    #     return lead_rew[world.tar]

    # def observation(self, agent, world):
    #     # get positions of all entities in this agent's reference frame
    #     entity_pos = []
    #     target_pos = []
    #
    #     for entity in world.landmarks:
    #         entity_pos.append(entity.state.p_pos - agent.state.p_pos)
    #
    #     # if world.success >= 30:
    #     #     print("in")
    #     #     world.success = 0
    #     #     world.task = 0
    #     #     if len(world.leaders) != 1:
    #     #         world.leaders.pop(world.tar)
    #
    #     if world.tar > len(world.leaders) - 1:
    #         for leader in [world.leaders[world.tar - 1]]:
    #             target_pos.append(leader.state.p_pos)
    #     else:
    #         for leader in [world.leaders[world.tar]]:
    #             target_pos.append(leader.state.p_pos)
    #     # return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + entity_pos + target_pos)
    #     return np.concatenate([agent.state.p_pos] + entity_pos + target_pos)
