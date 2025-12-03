from tensorboardX import SummaryWriter

from datetime import datetime
from SAC_Transformer_MoE import SAC_countinuous

import os, shutil
import argparse
import torch
import math
import random
import numpy as np

from env import IRS_ISAC

env = IRS_ISAC(4, 10)
torch.manual_seed(1)
np.random.seed(1)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
M = env.BS_antennas
K = env.user_number
power_t = env.BS_power

device = 'cuda:1' if torch.cuda.is_available() else 'cpu'


def normalize_and_build_full_action_from_Gonly(a):
    """
    接受只含 G 的 action（shape (1, 2*M*K) 或 (2*M*K,)）
    返回可直接传入 r_isac.step 的完整 action (1, 2*M*K + 2*N^2)
    说明：不改变 r_isac.Phi（保持环境内 Phi 不变）；将 G 缩放到满足 power_t。
    """
    # 规范形状
    # 重构复数 G (1, M, K)
    G_real = a[:, :M*(K+1)].reshape(1, M, K+1)
    G_imag = a[:, M*(K+1):2*(M*(K+1))].reshape(1, M, K+1)
    G_complex = G_real + 1j * G_imag   # shape (1, M, K)

    # 计算当前（未缩放）Frobenius 范数 s = sqrt(sum |G|^2)
    # 先计算 G @ G^H 的 trace
    GG_H = np.matmul(G_complex, np.transpose(G_complex.conj(), (0,2,1)))  # shape (1, M, M)
    # trace each batch sample
    s = np.sqrt(np.real(np.trace(GG_H, axis1=1, axis2=2))).reshape(-1)  # shape (1,)

    # 计算缩放因子，使得 sum(|G_scaled|^2) == power_t
    scale = (np.sqrt(power_t) / (s + + 1e-8)).reshape(-1,1,1)  # shape (1,1,1)

    G_scaled = G_complex * scale  # shape (1, M, K)


    # 构造完整 action： [G_real(flat), G_imag(flat), Phi_real, Phi_imag]
    G_real_new = np.real(G_scaled).reshape(1, -1)  # shape (1, M*K)
    G_imag_new = np.imag(G_scaled).reshape(1, -1)



    full_action = np.concatenate([G_real_new, G_imag_new], axis=1)  # shape (1, 2*M*K + 2*N^2)
    return full_action


def main():
    # 6e-4
    agent = SAC_countinuous(state_dim, action_dim, 256, 3e-4, 3e-4, M, K, power_t, device) # var: transfer argparse to dictionary

    total_steps = 0
    writer = SummaryWriter("SAC")
    T = 60
    for i_episode in range(20000):
        s = env.reset()  # Do not use opt.seed directly, or it can overfit to opt.seed

        episode_reward = 0
        episode_Rate = 0
        episode_Beampattern_gain = 0

        for t in range(T):
            if i_episode < 5:
                # act = env.action_space.sample()  # act∈[-max,max]

                act = np.zeros((1, env.action_space.shape[0]))
                for n in range(env.action_space.shape[0]):
                    act[0][n] = random.uniform(-1, 1)
                act = normalize_and_build_full_action_from_Gonly(act)
                print("Random o")

            else:
                act = agent.select_action(s, deterministic=False)  # a∈[-1,1]

            next_state, reward, done, rate, beampattern_gain = env.step(act, i_episode, t)  # dw: dead&win; tr: truncated
            # s_next, r, dw, info, AoI, Energy, chargeEnergy, FlyEnergy, CommEnergy
            if t == T-1:
                dw = 1
            else:
                dw = 0

            agent.replay_buffer.add(s, act, reward, next_state, dw)
            s = next_state

            episode_reward += reward
            episode_Rate += rate
            episode_Beampattern_gain += beampattern_gain

            total_steps += 1

            '''train if it's time'''
            # train 50 times every 50 steps rather than 1 training per step. Better!
            if i_episode > 2:
                    agent.train()

        writer.add_scalar("Reward", episode_reward / T, i_episode)
        writer.add_scalar("Rate", episode_Rate / T, i_episode)
        writer.add_scalar("CRB", episode_Beampattern_gain / T, i_episode)

        print("Episode:", i_episode, "Reward:", episode_reward / T, "Rate:", episode_Rate / T, "CRB:", episode_Beampattern_gain / T)



if __name__ == '__main__':
    main()