import csv
import math

import numpy as np

import warnings
import random

import pandas as pd
from gym.spaces import Box

warnings.filterwarnings("ignore")

np.random.seed(1)

class IRS_ISAC(object):
    def __init__(self, BS_antennas, IRS_elements):
        self.BS_antennas = BS_antennas
        self.user_number = 3
        self.action_space = Box(low=np.array([-1] * (2*self.BS_antennas*(self.user_number+1))),
                                high=np.array([1] * (2*self.BS_antennas*(self.user_number+1))))
        # 状态空间：时隙，IRS位置，用户位置，eavesdropper位置，target位置以及clutter位置
        # self.observation_space = Box(
        #     low=np.array([-1]*(1+3+3*self.user_number+3+3*self.target_number+self.clutter_number*3)),
        #     high=np.array([1]*(1+3+3*self.user_number+3+3*self.target_number+self.clutter_number*3)))

        self.observation_space = Box(
            low=np.array([-1] * (self.BS_antennas*self.user_number*2)),
            high=np.array([1] * (self.BS_antennas*self.user_number*2)))
        self.BS_location = np.array([25, 50, 5])
        self.user_location = np.array([[12, 30, 0], [5, 10, 0], [20, 13, 0]])

        self.target_location = np.array([35, 20, 0])

        self.BS_power = 10 #1w
        self.Rate_params = {"sigma2": 10 ** (-12), "B": 10 ** 8, "lambda": 3 * 10 ** 8 / 10 ** 8, "Rm": 1,
                            "alpha0": 10 ** (-3), "PL1":4, "PL2":2}  # sigma2:10**(-17.4)*10**3 10**(-17.4)*10**3

        self.G = np.eye(self.BS_antennas, dtype=complex)  # 对角线为1，其余为0
        self.F = np.ones(self.BS_antennas, dtype=complex)

        self.user_channels = []

        self.NLoS_user = np.array([1.20775287 - 0.2221373j, 0.71207513 - 1.79708062j, -0.0055616 - 0.44838334j, 0.31167336 - 0.66487847j])

        self.NLoS_eavesdropper = np.array([ 0.64185787-1.00565655j,  0.8483372 -0.52536957j, -0.25617425+0.22146796j, 0.23216019-0.71654337j])

        self.NLoS_clutter = np.array([ 0.60640514-0.07022449j, -1.17987817-0.08151321j,  0.16782338+0.72135471j, 0.96563161+0.40745651j])

        np.random.seed(1)

    def reset(self):
        '''
        state: t, UAV_location, Rate, Beampattern gain, UAV energy
        :return:
        '''
        self.G = np.eye(self.BS_antennas, dtype=complex)  # 对角线为1，其余为0
        self.F = np.ones(self.BS_antennas, dtype=complex)
        self.user_channels = []
        for user_loc in self.user_location:
            channel = self.BS_user_channel(user_loc, type)
            self.user_channels.append(channel)
        state = self.channels_to_realvec(self.user_channels)

        return state


    def step(self, action, episode, t):

        # print(action)
        self.user_channels = []
        for user_loc in self.user_location:
            channel = self.BS_user_channel(user_loc, type)
            self.user_channels.append(channel)

        action = action.reshape(1, -1)

        length = self.BS_antennas * (self.user_number + 1)
        G_real = action[:, :length]  # 实际上应该是 :self.M*self.K
        G_imag = action[:, length:2 * length]

        self.G = G_real.reshape(self.BS_antennas, self.user_number+1) + 1j * G_imag.reshape(self.BS_antennas, self.user_number+1)
        # print(Phi_imag)
        # print(self.Phi)
        # print(self.G.shape, self.Phi.shape)
        # power_t = np.real(np.diag(self.G.conjugate().T @ self.G)).reshape(1, -1) ** 2
        # print(np.sum(abs(self.G)**2))
        if(np.sum(abs(self.G)**2) > (self.BS_power+0.1)):
            print("Power Error~",np.sum(abs(self.G)**2))

        Rate = self.Rate()
        crb = self.CRB()

        reward = (10 * np.mean(Rate) - crb)
        # reward = (np.sum(Rate) * crb)
        # reward = 10 * np.mean(Rate) / crb


        # state = np.concatenate((np.array([t]),self.IRS_location, self.user_location, self.eavesdropper_location, self.target_location[0][t], self.target_location[1][t], self.clutter_location))
        # print(np.array([t]), self.eavesdropper_location)
        state = self.channels_to_realvec(self.user_channels)
        info = {}

        print("Episode:", episode, "Timeslot:", t, "Reward:", reward, "Rate:", np.sum(Rate), "CRB:", crb)

        return state, reward, info, np.sum(Rate), crb


    def BS_user_channel(self, user_location, type):
        '''
        :param user_location: 用户的位置
        :return: BS-user channel gain
        Shape: (self.BS_antennas, 1)
        '''
        channel_power_gain = 10 ** (-2)
        path_loss = 3.5
        Rician_factor = 1

        d = np.sqrt((self.BS_location[0] - user_location[0]) ** 2
                    + (self.BS_location[1] - user_location[1]) ** 2
                    + (self.BS_location[2] - user_location[2]) ** 2)

        # LoS = self.generate_complex_gaussian(self.BS_antennas)
        # sin_eta = -self.BS_location[2]/d
        eta = math.atan((user_location[1]-self.BS_location[1])/(user_location[0]-self.BS_location[0]))
        LoS = np.exp(-1j * np.pi * np.arange(self.BS_antennas) * math.sin(eta))  # Shape (M,)

        NLoS = self.generate_complex_gaussian(self.BS_antennas)

        channel = np.sqrt(channel_power_gain/d**path_loss)*\
                  (np.sqrt(Rician_factor/(Rician_factor+1))*LoS.reshape(-1, 1) + np.sqrt(1/(Rician_factor+1))*NLoS.reshape(-1, 1))
        # print("BS User Channel:", channel.shape)


        return channel

    def channels_to_realvec(self, user_channels, type=None):
        '''
        将K个用户的复数信道转换为实值向量拼接
        排列顺序：用户1实部, 用户1虚部, 用户2实部, 用户2虚部, ...

        :param user_locations: 用户位置列表，形状为 (K, 3) 的数组
        :param type: 信道类型参数（可选）
        :return: 实值向量, shape (2*M*K, )
        '''
        # 为每个用户计算信道

        # 将信道列表转换为形状为 (M, K) 的数组
        channels_matrix = np.hstack(user_channels)  # 形状: (M, K)

        # 转换为实值向量
        real_imag_parts = []
        for i in range(channels_matrix.shape[1]):
            user_channel = channels_matrix[:, i]  # 获取第i个用户的信道
            real_part = np.real(user_channel).flatten()  # 实部
            imag_part = np.imag(user_channel).flatten()  # 虚部
            # 将每个用户的实部和虚部交替拼接
            real_imag_parts.extend([real_part, imag_part])

        # 将所有用户的实部和虚部按顺序拼接
        state_vec = np.concatenate(real_imag_parts, axis=0)
        return state_vec

    def Rate(self):
        rate = np.ones(self.user_number)
        G = self.G[:, :self.user_number]
        for k in range(self.user_number):
            BU_channel = self.user_channels[k]

            channel = np.conjugate(BU_channel).T

            g_k = G[:, k].reshape(-1, 1) #分配给第k个用户的beamforming M*1
            x = np.abs(channel @ g_k) ** 2 # 1*1
            x = x.item()
            G_removed = np.delete(G, k, axis=1)
            interference = np.sum(np.abs(channel @ G_removed) ** 2) #其他用户的干扰
            y = interference + self.Rate_params.get("sigma2")
            rho_k = x / y
            rate[k] = np.log2(1 + rho_k)

        return rate


    def E(self, theta):
        a = np.exp(1j * np.pi * np.arange(self.BS_antennas) * math.sin(theta)).reshape(1, -1).T  # 发射转向矢量
        a_bl = np.exp(1j * np.pi * np.arange(self.BS_antennas) * math.sin(theta)).reshape(1, -1).T  # 接收转向矢量
        return a_bl @ a.T

    def dE_dtheta(self, theta):
        n = np.arange(self.BS_antennas)
        a = np.exp(1j * np.pi * n * math.sin(theta))[:, np.newaxis]  # M×1
        diag_n = np.diag(n)
        dE = 1j * np.pi * math.cos(theta) * (diag_n @ a @ a.T + a @ a.T @ diag_n)
        return dE

    def beta_cal(self):
        lambda_bc = 0.0499654
        distance = np.sqrt((self.BS_location[0]-self.target_location[0])**2+(self.BS_location[1]-self.target_location[1])**2+(self.BS_location[2]-self.target_location[2])**2)
        return lambda_bc/((4*math.pi)**(3/2)*distance**2)*1*np.exp(-1j*4*math.pi*distance/lambda_bc)

    def compute_CRB_theta_compact(self, J_theta_theta, J_theta_beta_tilde, J_beta_tilde_beta_tilde):
        """
        紧凑版本：一行代码实现
        """
        return 1.0 / (
                    J_theta_theta - J_theta_beta_tilde @ np.linalg.inv(J_beta_tilde_beta_tilde) @ J_theta_beta_tilde.T)

    # def CRB(self):
    #     L = 64
    #     delta_s = 10**(-12)
    #     beta = self.beta_cal()
    #     sin_theta = (self.target_location[1]-self.BS_location[1])/(math.sqrt((self.target_location[0]-self.BS_location[0])**2+(self.target_location[1]-self.BS_location[1])**2))
    #     theta = math.asin(sin_theta)
    #     E_d  = self.dE_dtheta(theta) # 形状 Ns N
    #     E = self.E(theta)
    #     Rx = (1/64)*self.G@np.conjugate(self.G).T
    #     J_theta_theta = (2/delta_s)*abs(beta)**2*L*np.trace(E_d@Rx@np.conjugate(E_d).T)
    #     J_theta_beta = (2/delta_s)*L*np.real(np.conjugate(beta)*np.trace(E@Rx@np.conjugate(E_d).T)*np.array([1,1j]))
    #     J_beta_beta = (2/delta_s)*L*np.trace(E@Rx@np.conjugate(E).T)*np.eye(2)
    #
    #     crb = abs(self.compute_CRB_theta_compact(J_theta_theta, J_theta_beta, J_beta_beta))
    #     print((2/delta_s)*L,self.compute_CRB_theta_compact(J_theta_theta, J_theta_beta, J_beta_beta))
    #     return crb

    def CRB(self):
        L = 64
        sigma_r2 = 10**(-12) #10**(-12) W
        beta = self.beta_cal()

        # 角度计算（保数值稳定）
        dx = (self.target_location[0] - self.BS_location[0])
        dy = (self.target_location[1] - self.BS_location[1])
        horiz = math.sqrt(dx * dx + dy * dy) + 1e-12
        sin_theta = dy / horiz
        theta = math.asin(np.clip(sin_theta, -0.999999, 0.999999))

        E_d = self.dE_dtheta(theta)  # M x M
        E = self.E(theta)  # M x M

        # 发送协方差 Sx 和 Rx
        Sx = self.G @ np.conjugate(self.G).T  # M x M, 总发射协方差
        Rx = Sx

        # J_theta_theta (保证取实部)
        J_tt = (2.0 / sigma_r2) * (abs(beta) ** 2) * L * np.trace(E_d @ Rx @ np.conjugate(E_d).T).real

        # complex helper t = conj(beta) * tr(E * Rx * E_d^H)
        t_complex = np.conjugate(beta) * np.trace(E @ Rx @ np.conjugate(E_d).T)

        # J_theta_beta: 1x2 real vector [Re(t), -Im(t)] (符号约定见注)
        J_tbeta = (2.0 / sigma_r2) * L * np.array([[np.real(t_complex), -np.imag(t_complex)]])  # shape (1,2)

        # J_beta_beta: 2x2 (Re,Im) -> scalar * I2
        scalar_bb = (2.0 / sigma_r2) * L * np.trace(E @ Rx @ np.conjugate(E).T)
        J_bb = scalar_bb * np.eye(2)

        # invert J_bb safely
        try:
            inv_Jbb = np.linalg.inv(J_bb)
        except np.linalg.LinAlgError:
            inv_Jbb = np.linalg.pinv(J_bb)

        denom = J_tt - (J_tbeta @ inv_Jbb @ J_tbeta.T).item()

        # debug print（可注释）
        # print("DEBUG CRB: J_tt=", J_tt, "t_complex=", t_complex, "scalar_bb=", scalar_bb, "denom=", denom)

        eps = 1e-300
        if denom <= 0:
            crb = float(1.0 / (eps))  # 数值病态时返回很大值
        else:
            crb = float(1.0 / denom)

        crb = max(crb, eps)
        # print("crb:", 10*math.log10(crb))
        return 10*math.log10(crb)

    # def Beampatter_gain(self, t):
    #
    #     beampattern_gain_array = np.ones(self.target_number)
    #     for k in range(self.target_number):
    #         # BS_IRS = self.BS_IRS_channel()
    #
    #         dx = self.target_location[k][t][0] - self.IRS_location[0]
    #         dy = self.target_location[k][t][1] - self.IRS_location[1]
    #         dz = self.target_location[k][t][2] - self.IRS_location[2]
    #         r_h = math.sqrt(dx * dx + dy * dy)  # horizontal distance
    #         d = math.sqrt(r_h * r_h + dz * dz)  # total distance
    #
    #         # 用向量分量直接得到 sin/cos，**无象限歧义**
    #         sin_phi = dy / (r_h + 1e-12)  # = sin(phi)
    #         cos_phi = dx / (r_h + 1e-12)  # = cos(phi)
    #         cos_theta = dz / (d + 1e-12)  # = sin(theta)
    #         sin_theta = r_h / (d + 1e-12)  # = cos(theta)
    #
    #         # print(math.asin(sin_theta), math.asin(sin_phi))
    #         IRS_LoS_row = np.zeros(self.IRS_elements, dtype=complex)
    #         IRS_LoS_col = np.zeros(self.IRS_elements, dtype=complex)
    #         for i in range(self.IRS_elements):
    #             IRS_LoS_row[i] = np.exp(-1j * np.pi * (i) * sin_phi * cos_theta)
    #         for i in range(self.IRS_elements):
    #             IRS_LoS_col[i] = np.exp(-1j * np.pi * (i) * sin_phi * sin_theta)
    #
    #
    #         IRS_target = np.kron(IRS_LoS_row.reshape(-1, 1), IRS_LoS_col.reshape(-1, 1))
    #         channel = np.conjugate(IRS_target).T @ np.diag(self.Phi) @ self.BI_channel
    #         channel_verse = np.conjugate(self.BI_channel).T @ np.conjugate(np.diag(self.Phi)).T @ IRS_target
    #         power = np.zeros((self.BS_antennas, self.BS_antennas), dtype=complex)
    #         for m in range(self.user_number):
    #             omega_m = self.G[:, m].reshape(-1, 1)  # M×1
    #             power += omega_m @ np.conjugate(omega_m).T  # M×M
    #         # print(channel)
    #         # print("IRS-target:", IRS_target)
    #         # print(np.sum(abs(self.G)**2))
    #         value = np.real(channel @ power @ channel_verse).item()
    #         # clutter_interence_power_array[q] = 10 * math.log10(value)
    #         beampattern_gain_array[k] = math.log10(value)
    #     return beampattern_gain_array




    def generate_complex_gaussian(self, size, mean_real=0, std_real=1, mean_imag=0, std_imag=1):

        real_part = np.random.normal(mean_real, std_real, size)
        imag_part = np.random.normal(mean_imag, std_imag, size)

        # 组合成复数数组
        complex_array = real_part + 1j * imag_part

        return complex_array





# ======= 从这里开始替换主函数中 r_isac 之后的部分 =======
r_isac = IRS_ISAC(4, 4)
print(r_isac.CRB)
M = r_isac.BS_antennas
K = r_isac.user_number
power_t = r_isac.BS_power

eps = 1e-12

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
    scale = (np.sqrt(power_t) / (s + eps)).reshape(-1,1,1)  # shape (1,1,1)

    G_scaled = G_complex * scale  # shape (1, M, K)

    # 构造完整 action： [G_real(flat), G_imag(flat), Phi_real, Phi_imag]
    G_real_new = np.real(G_scaled).reshape(1, -1)  # shape (1, M*K)
    G_imag_new = np.imag(G_scaled).reshape(1, -1)



    full_action = np.concatenate([G_real_new, G_imag_new], axis=1)  # shape (1, 2*M*K + 2*N^2)
    return full_action


# print("After step: sum(|G|^2) in env =", np.sum(np.abs(r_isac.G)**2))  # 应接近 r_isac.BS_power
# print("beampattern_gain_array:", beampattern_gain_array)
# ======= 替换段结束 =======

# action = np.zeros((1, r_isac.action_space.shape[0]))
# for n in range(r_isac.action_space.shape[0]):
#     action[0][n] = random.uniform(-1,1)
# action = normalize_and_build_full_action_from_Gonly(action)
# next_state, reward, done, rate, beampattern_gain = r_isac.step(action, 1, 0)