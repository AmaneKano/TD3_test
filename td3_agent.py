import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# GPUが利用可能な場合はGPUを使用する
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Actor(nn.Module):
    """
    Actorネットワーククラス。
    状態を受け取り、行動を出力します。
    """
    def __init__(self, state_dim, action_dim, max_action, hidden_dims=[256, 256]):
        """
        初期化メソッド
        :param state_dim: 状態空間の次元数
        :param action_dim: 行動空間の次元数
        :param max_action: 行動の最大値（スケーリング用）
        :param hidden_dims: 隠れ層のユニット数のリスト
        """
        super(Actor, self).__init__()
        self.layers = nn.ModuleList()
        input_dim = state_dim

        # 隠れ層の構築
        for h_dim in hidden_dims:
            self.layers.append(nn.Linear(input_dim, h_dim))
            input_dim = h_dim

        self.l_out = nn.Linear(input_dim, action_dim)
        self.max_action = max_action

    def forward(self, state):
        """
        順伝播処理
        """
        a = state
        for layer in self.layers:
            a = F.relu(layer(a))
        # 出力をtanhで-1~1にし、max_action倍する
        return self.max_action * torch.tanh(self.l_out(a))


class Critic(nn.Module):
    """
    Criticネットワーククラス。
    状態と行動を受け取り、Q値を出力します。
    TD3のために2つのQネットワーク（Twin Critic）を持ちます。
    """
    def __init__(self, state_dim, action_dim, hidden_dims=[256, 256]):
        """
        初期化メソッド
        :param state_dim: 状態空間の次元数
        :param action_dim: 行動空間の次元数
        :param hidden_dims: 隠れ層のユニット数のリスト
        """
        super(Critic, self).__init__()

        # Q1アーキテクチャ
        self.q1_layers = nn.ModuleList()
        input_dim = state_dim + action_dim
        for h_dim in hidden_dims:
            self.q1_layers.append(nn.Linear(input_dim, h_dim))
            input_dim = h_dim
        self.q1_out = nn.Linear(input_dim, 1)

        # Q2アーキテクチャ
        self.q2_layers = nn.ModuleList()
        input_dim = state_dim + action_dim
        for h_dim in hidden_dims:
            self.q2_layers.append(nn.Linear(input_dim, h_dim))
            input_dim = h_dim
        self.q2_out = nn.Linear(input_dim, 1)

    def forward(self, state, action):
        """
        順伝播処理。両方のQ値を返します。
        """
        sa = torch.cat([state, action], 1)

        q1 = sa
        for layer in self.q1_layers:
            q1 = F.relu(layer(q1))
        q1 = self.q1_out(q1)

        q2 = sa
        for layer in self.q2_layers:
            q2 = F.relu(layer(q2))
        q2 = self.q2_out(q2)
        return q1, q2

    def Q1(self, state, action):
        """
        1つ目のQ値のみを返します（行動選択時の評価などに使用）。
        """
        sa = torch.cat([state, action], 1)
        q1 = sa
        for layer in self.q1_layers:
            q1 = F.relu(layer(q1))
        q1 = self.q1_out(q1)
        return q1


class TD3(object):
    """
    Twin Delayed DDPG (TD3) エージェントクラス。
    """
    def __init__(
        self,
        state_dim,
        action_dim,
        max_action,
        hidden_dims=[256, 256],
        actor_lr=3e-4,
        critic_lr=3e-4,
        discount=0.99,
        tau=0.005,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_freq=2
    ):
        """
        初期化メソッド
        :param state_dim: 状態空間の次元数
        :param action_dim: 行動空間の次元数
        :param max_action: 行動の最大値
        :param hidden_dims: 隠れ層のサイズのリスト
        :param actor_lr: Actorの学習率
        :param critic_lr: Criticの学習率
        :param discount: 割引率 (gamma)
        :param tau: ターゲットネットワークのソフト更新係数
        :param policy_noise: ターゲット行動に加えるノイズの標準偏差
        :param noise_clip: ノイズのクリップ範囲
        :param policy_freq: Actor更新の頻度（Critic更新回数に対する比率）
        """
        self.device = device

        # Actorネットワークの初期化
        self.actor = Actor(state_dim, action_dim, max_action, hidden_dims).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)

        # Criticネットワークの初期化
        self.critic = Critic(state_dim, action_dim, hidden_dims).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.max_action = max_action
        self.discount = discount
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq

        self.total_it = 0

    def select_action(self, state):
        """
        現在の状態に対して行動を選択します。
        :param state: 現在の状態 (numpy array)
        :return: 選択された行動 (numpy array)
        """
        # numpy配列をTensorに変換
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        # 勾配計算なしで推論
        return self.actor(state).cpu().data.numpy().flatten()

    def train(self, batch):
        """
        モデルの学習を行います。
        :param batch: (state, action, next_state, reward, not_done) のタプル
                      各要素はnumpy array または Tensor
        """
        self.total_it += 1

        # バッチデータの展開とTensorへの変換
        state, action, next_state, reward, not_done = batch

        # numpy arrayの場合はTensorに変換
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).to(self.device)
            action = torch.FloatTensor(action).to(self.device)
            next_state = torch.FloatTensor(next_state).to(self.device)
            reward = torch.FloatTensor(reward).to(self.device)
            not_done = torch.FloatTensor(not_done).to(self.device)

        # 安全策: rewardとnot_doneのシェイプを (batch_size, 1) に変形
        # これにより、ブロードキャストによる意図しない行列演算を防ぐ
        if len(reward.shape) == 1:
            reward = reward.view(-1, 1)
        if len(not_done.shape) == 1:
            not_done = not_done.view(-1, 1)

        with torch.no_grad():
            # ターゲット行動の計算（ノイズ追加含む）
            noise = (
                torch.randn_like(action) * self.policy_noise
            ).clamp(-self.noise_clip, self.noise_clip)

            next_action = (
                self.actor_target(next_state) + noise
            ).clamp(-self.max_action, self.max_action)

            # ターゲットQ値の計算
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (not_done * self.discount * target_Q)

        # 現在のQ値の計算
        current_Q1, current_Q2 = self.critic(state, action)

        # Criticの損失関数の計算
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        # Criticの最適化
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Actorの更新（遅延更新）
        if self.total_it % self.policy_freq == 0:

            # Actorの損失関数の計算
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()

            # Actorの最適化
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # ターゲットネットワークのソフト更新
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save(self, filename):
        """
        モデルの状態を保存します。
        :param filename: 保存ファイル名のプレフィックス
        """
        torch.save(self.critic.state_dict(), filename + "_critic")
        torch.save(self.actor_optimizer.state_dict(), filename + "_actor_optimizer")
        torch.save(self.critic_optimizer.state_dict(), filename + "_critic_optimizer")
        torch.save(self.actor.state_dict(), filename + "_actor")

    def load(self, filename):
        """
        モデルの状態を読み込みます。
        :param filename: 読み込みファイル名のプレフィックス
        """
        self.critic.load_state_dict(torch.load(filename + "_critic"))
        self.actor_optimizer.load_state_dict(torch.load(filename + "_actor_optimizer"))
        self.critic_optimizer.load_state_dict(torch.load(filename + "_critic_optimizer"))
        self.actor.load_state_dict(torch.load(filename + "_actor"))
