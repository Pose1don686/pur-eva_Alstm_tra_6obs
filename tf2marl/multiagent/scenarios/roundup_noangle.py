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
        # random properties for agents
        # for i, agent in enumerate(world.agents):
        #     agent.color = np.array([0.25, 0.25, 0.25])
        # random properties for landmarks
        # for i, landmark in enumerate(world.landmarks):
        #     landmark.color = np.array([0.75,0.75,0.75])
        # world.landmarks[0].color = np.array([0.75,0.25,0.25])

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
        # leaders = [world.leaders[1]]
        leaders = world.leaders
        landmarks = world.landmarks
        # r1 = r2 = r3 = 0.0
        # w1 = w2 = w3 = 0.0
        # lead_rew = 0.0
        dist = 0.0
        dist_sort = []
        r1 = r2 = r3 = [0] * len(world.leaders)
        w1 = w2 = w3 = [100] * len(world.leaders)
        lead_rew = [0] * len(world.leaders)
        lead_dis = [0] * len(world.leaders)

        if world.task == 0:
            for i, lead in enumerate(leaders):
                ag_tar = []
                for ag in agents:
                    ag_tar.append(np.linalg.norm(ag.state.p_pos - lead.state.p_pos))
                lead_dis[i] = sum(ag_tar)
            world.tar = lead_dis.index(min(lead_dis))
            world.task = 1
        for i, lead in enumerate(leaders):
            for ag in agents:
                # 避碰约束
                if ag.collide and ag != agent:
                    if self.is_collision(ag, agent):
                        lead_rew[i] = lead_rew[i] - (1 / np.linalg.norm(agent.state.p_pos - ag.state.p_pos))
                    #     # rew -= 5  # 智能体之间的避撞
                    #     lead_rew[i] -= 5

                    if self.is_collision(agent, lead):
                        # rew += 5  # 智能体之间与领导者的碰撞奖励
                        lead_rew[i] += 5  # 智能体之间与领导者的碰撞奖励
                for land in landmarks:
                    if land.collide and ag != agent:
                        if self.is_collision(agent, land):
                            # rew -= 5  # 与障碍物避撞
                            # lead_rew[i] -= 5  # 与障碍物避撞
                            lead_rew[i] = lead_rew[i] - (1 / np.linalg.norm(agent.state.p_pos - land.state.p_pos))
            # 边界约束
            if self.outside_boundary(agent) or self.outside_boundary(lead):
                # rew -= 5
                lead_rew[i] -= 5
            # 智能体之间的距离和角度约束
            # 2号智能体奖励
            if agent.two:
                dist2 = np.linalg.norm(agent.state.p_pos - lead.state.p_pos)
                r1[i] = -dist2
                w1[i] = np.linalg.norm(agent.state.p_pos - lead.state.p_pos - np.array([0.0, 0.2]))
                # # 任务完成奖励
                # if w1[i] < 0.04:
                #     lead_rew[i] = lead_rew[i] + 20

            # 3号智能体奖励
            if agent.three:
                dist3 = np.linalg.norm(agent.state.p_pos - lead.state.p_pos)
                r2[i] = - dist3
                w2[i] = np.linalg.norm(agent.state.p_pos - lead.state.p_pos - np.array([-0.2, -0.2]))
                # # 任务完成奖励
                # if w2[i] < 0.04:
                #     lead_rew[i] = lead_rew[i] + 20

            # 4号智能体奖励
            if agent.four:
                dist4 = np.linalg.norm(agent.state.p_pos - lead.state.p_pos)
                r3[i] = - dist4
                w3[i] = np.linalg.norm(agent.state.p_pos - lead.state.p_pos - np.array([0.2, -0.2]))
                # # 任务完成奖励
                # if w3[i] < 0.04:
                #     lead_rew[i] = lead_rew[i] + 20

            lead_rew[i] = lead_rew[i] + (r1[i] - w1[i]) + (r2[i] - w2[i]) + (r3[i] - w3[i])
            # rew = rew + lead_rew[i]
        #     print(r4[i])
        # print(world.tar)
        # print("--------------------------")
        if w1[world.tar] < 0.04 and w2[world.tar] < 0.04 and w3[world.tar] < 0.04 and world.task == 1:
            world.success += 1
            lead_rew[world.tar] = lead_rew[world.tar] + 20
        if world.success >= 10:
            lead_rew[world.tar] = lead_rew[world.tar] + r1[world.tar] + r2[world.tar] + r3[world.tar]

        return lead_rew[world.tar]
        # for lead in [world.leaders[world.tar]]:
        #     # 智能体之间的距离和角度约束
        #     # 2号智能体奖励
        #     if agent.two:
        #         dist2 = np.linalg.norm(agent.state.p_pos - lead.state.p_pos)
        #         # if dist2 > agent.detect :
        #         #     r1 = - 1/dist2
        #         # if dist2 <= agent.detect and dist2 > lead.detect:
        #         #     r1 = 0
        #         # if dist2 < lead.detect:
        #         #     r1 = - dist2
        #         # r1[i] = -dist2
        #         # w1[i] = np.linalg.norm(agent.state.p_pos - lead.state.p_pos - np.array([0.0, 0.2]))
        #         r1 = -dist2
        #         w1 = np.linalg.norm(agent.state.p_pos - lead.state.p_pos - np.array([0.0, 0.2]))
        #         # 任务完成奖励
        #         if w1 < 0.1:
        #             lead_rew = lead_rew + 20
        #
        #     # 3号智能体奖励
        #     if agent.three:
        #         dist3 = np.linalg.norm(agent.state.p_pos - lead.state.p_pos)
        #         # if dist3 > agent.detect:
        #         #     r2 = - 1 / dist3
        #         # if dist3 <= agent.detect and dist3 > lead.detect:
        #         #     r2 = 0
        #         # if dist3 < lead.detect:
        #         #     r2 = - dist3
        #         # r2[i] = - dist3
        #         # w2[i] = np.linalg.norm(agent.state.p_pos - lead.state.p_pos - np.array([-0.2, -0.2]))
        #         r2 = - dist3
        #         w2 = np.linalg.norm(agent.state.p_pos - lead.state.p_pos - np.array([-0.2, -0.2]))
        #         # 任务完成奖励
        #         if w2 < 0.1:
        #             lead_rew = lead_rew + 20
        #
        #     # 4号智能体奖励
        #     if agent.four:
        #         dist4 = np.linalg.norm(agent.state.p_pos - lead.state.p_pos)
        #         # if dist4 > agent.detect:
        #         #     r3 = - 1 / dist4
        #         # if dist4 <= agent.detect and dist4 > lead.detect:
        #         #     r3 = 0
        #         # if dist4 < lead.detect:
        #         #     r3 = - dist4
        #         # r3[i] = - dist4
        #         # w3[i] = np.linalg.norm(agent.state.p_pos - lead.state.p_pos - np.array([0.2, -0.2]))
        #         r3 = - dist4
        #         w3 = np.linalg.norm(agent.state.p_pos - lead.state.p_pos - np.array([0.2, -0.2]))
        #         # 任务完成奖励
        #         if w3 < 0.1:
        #             lead_rew = lead_rew + 20
        #     rew = rew + lead_rew + (r1-w1) + (r2-w2) + (r3-w3)
        #     if w1 + w2 + w3 < 0.3:
        #         world.task = 0
        #         leaders.pop(world.tar)

    def observation(self, agent, world):
        # get positions of all entities in this agent's reference frame
        entity_pos = []
        target_pos = []

        for entity in world.landmarks:
            entity_pos.append(entity.state.p_pos - agent.state.p_pos)

        # if world.success >= 30:
        #     print("in")
        #     world.success = 0
        #     world.task = 0
        #     if len(world.leaders) != 1:
        #         world.leaders.pop(world.tar)

        if world.tar > len(world.leaders) - 1:
            for leader in [world.leaders[world.tar - 1]]:
                target_pos.append(leader.state.p_pos)
        else:
            for leader in [world.leaders[world.tar]]:
                target_pos.append(leader.state.p_pos)
        # for leader in [world.leaders[world.tar]]:
        #     target_pos.append(leader.state.p_pos)
        # print(world.success)
        # return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + entity_pos + target_pos)
        return np.concatenate([agent.state.p_pos] + entity_pos + target_pos)
