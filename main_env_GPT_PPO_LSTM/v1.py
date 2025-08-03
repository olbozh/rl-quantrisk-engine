import os
import glob
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter


# ========================== СРЕДА ==========================

class SimpleFuturesEnv:
    """
    Упрощённая среда для фьючерсов (Long only, без комиссий, без плеча, награда=ΔEquity).
    Можно включить «кастомную» нормализацию (rolling-std для неограниченных, (x-50)/50 для [0..100]).
    """

    def __init__(
        self,
        csv_file_path: str,
        balance: float = 1000.0,
        sequence_length: int = 1,
        normalization: str = "custom",   # "none", "standard", "minmax", "log_return", "custom"
        rolling_window: int = 30
    ):
        if not os.path.isfile(csv_file_path):
            raise FileNotFoundError(f"Файл {csv_file_path} не найден: {csv_file_path}")

        self.df = pd.read_csv(csv_file_path)
        if 'close' not in self.df.columns:
            raise ValueError("В CSV-файле должен быть столбец 'close'.")

        self.df.dropna(inplace=True)
        self.df.reset_index(drop=True, inplace=True)

        self.initial_balance = balance
        self.balance = balance
        self.position = "flat"  # "long" или "flat"
        self.open_price = None

        self.sequence_length = sequence_length
        self.normalization = normalization
        self.rolling_window = rolling_window

        self.done = False
        self.current_step = 0
        self.prev_equity = balance

        # Готовим нормализованные данные (если надо)
        self.df_scaled = self._prepare_data()
        # Можно взять self.max_steps = len(self.df), чтобы шагать по исходному DF
        self.max_steps = len(self.df)

    # ---------- Нормализация ----------
    def _prepare_data(self):
        if self.normalization == "none":
            return self.df.copy()
        elif self.normalization == "standard":
            return self._standard_normalization()
        elif self.normalization == "minmax":
            return self._minmax_normalization()
        elif self.normalization == "log_return":
            return self._log_return_normalization()
        elif self.normalization == "custom":
            return self._custom_normalization()
        else:
            raise ValueError(f"Неизвестный метод нормализации: {self.normalization}")

    def _standard_normalization(self):
        df_copy = self.df.copy()
        numeric_cols = [c for c in df_copy.columns if c != 'datetime']
        for col in numeric_cols:
            mean_ = df_copy[col].mean()
            std_ = df_copy[col].std()
            if std_ == 0:
                std_ = 1e-8
            df_copy[col] = (df_copy[col] - mean_) / std_
        df_copy.dropna(inplace=True)
        df_copy.reset_index(drop=True, inplace=True)
        return df_copy

    def _minmax_normalization(self):
        df_copy = self.df.copy()
        numeric_cols = [c for c in df_copy.columns if c != 'datetime']
        for col in numeric_cols:
            mn = df_copy[col].min()
            mx = df_copy[col].max()
            if mx - mn == 0:
                df_copy[col] = 0.0
            else:
                df_copy[col] = (df_copy[col] - mn) / (mx - mn)
        df_copy.dropna(inplace=True)
        df_copy.reset_index(drop=True, inplace=True)
        return df_copy

    def _log_return_normalization(self):
        df_copy = self.df.copy()
        df_copy['close'] = np.log(df_copy['close'] / df_copy['close'].shift(1))
        df_copy['close'].fillna(0.0, inplace=True)
        df_copy.dropna(inplace=True)
        df_copy.reset_index(drop=True, inplace=True)
        return df_copy

    def _custom_normalization(self):
        """
        Rolling-стд для "unbounded" столбцов + (x-50)/50 для "bounded" [0..100].
        Пример: group_A=['close','volume'], group_B=['RSI']. Меняйте под себя.
        """
        df_copy = self.df.copy()

        group_A = ['close', 'volume']  # unbounded
        group_B = ['RSI']              # bounded [0..100]

        group_A = [c for c in group_A if c in df_copy.columns]
        group_B = [c for c in group_B if c in df_copy.columns]

        df_A = df_copy[group_A].copy() if group_A else None
        df_B = df_copy[group_B].copy() if group_B else None

        # Rolling std для A
        if df_A is not None:
            df_A.replace([np.inf, -np.inf], np.nan, inplace=True)
            df_A.fillna(method='ffill', inplace=True)
            rolling_mean = df_A.rolling(window=self.rolling_window).mean()
            rolling_std = df_A.rolling(window=self.rolling_window).std()
            rolling_std.replace(0, 1e-8, inplace=True)
            df_A = (df_A - rolling_mean) / rolling_std
            df_A = df_A.iloc[self.rolling_window - 1:].reset_index(drop=True)

        # (x-50)/50 для B
        if df_B is not None:
            df_B.replace([np.inf, -np.inf], np.nan, inplace=True)
            df_B.fillna(method='ffill', inplace=True)
            df_B = df_B.iloc[self.rolling_window - 1:].reset_index(drop=True)
            for col in df_B.columns:
                df_B[col] = (df_B[col] - 50.0) / 50.0

        if df_A is not None and df_B is not None:
            df_out = pd.concat([df_A, df_B], axis=1)
        elif df_A is not None:
            df_out = df_A
        elif df_B is not None:
            df_out = df_B
        else:
            df_out = pd.DataFrame()

        df_out.dropna(inplace=True)
        df_out.reset_index(drop=True, inplace=True)
        return df_out

    # ---------- Gym-API ----------
    def reset(self):
        self.balance = self.initial_balance
        self.position = "flat"
        self.open_price = None
        self.done = False
        self.current_step = 0
        self.prev_equity = self.balance
        return self._get_state()

    def step(self, action: int):
        if self.done:
            return self._get_state(), 0.0, True, {}

        if self.current_step >= self.max_steps:
            self.done = True
            return self._get_state(), 0.0, True, {}

        current_price = float(self.df['close'].iloc[self.current_step])
        old_equity = self._compute_equity(current_price)

        if action == 1:  # Buy
            if self.position == "flat":
                self.position = "long"
                self.open_price = current_price
        elif action == 2:  # Sell
            if self.position == "long" and self.open_price is not None:
                pnl = current_price - self.open_price
                self.balance += pnl
                self.position = "flat"
                self.open_price = None

        new_equity = self._compute_equity(current_price)
        reward = new_equity - old_equity  # абсолютная награда

        self.prev_equity = new_equity
        self.current_step += 1

        # Если достигли конца нормализованных данных
        if self.current_step >= len(self.df_scaled):
            self.done = True
        if self.balance <= 0:
            self.balance = 0
            self.done = True

        next_state = self._get_state()
        info = {
            "Balance": self.balance,
            "Position": self.position,
            "OpenPrice": self.open_price if self.open_price else 0.0,
            "Equity": new_equity
        }
        return next_state, reward, self.done, info

    def _compute_equity(self, current_price: float):
        equity = self.balance
        if self.position == "long" and self.open_price is not None:
            floating_pnl = (current_price - self.open_price)
            equity += floating_pnl
        return equity

    def _get_state(self):
        """
        Возвращаем окно [sequence_length] из df_scaled + столбец pos_flag (1=long, 0=flat).
        """
        shift_idx = self.current_step - (self.rolling_window - 1)
        if shift_idx < 0:
            shift_idx = 0
        if shift_idx >= len(self.df_scaled):
            # Нет данных => вернём нули
            return np.zeros((self.sequence_length, 1), dtype=np.float32)

        start_idx = max(shift_idx - (self.sequence_length - 1), 0)
        end_idx = shift_idx + 1

        slice_df = self.df_scaled.iloc[start_idx:end_idx]
        if len(slice_df) < self.sequence_length:
            missing = self.sequence_length - len(slice_df)
            first_row = slice_df.iloc[[0]]
            for _ in range(missing):
                slice_df = pd.concat([first_row, slice_df], ignore_index=True)

        data_np = slice_df.values  # (sequence_length, num_features)

        # Добавим pos_flag
        pos_flag = 1.0 if self.position == "long" else 0.0
        pos_col = np.full((data_np.shape[0], 1), pos_flag, dtype=np.float32)

        data_np = np.hstack([data_np, pos_col])  # (sequence_length, num_features+1)

        return data_np.astype(np.float32)

    def render(self):
        print(f"Step={self.current_step}, Balance={self.balance}, Position={self.position}")

    def close(self):
        pass


# ========================== PPO АГЕНТ ==========================

GAMMA = 0.99
EPS_CLIP = 0.2
K_EPOCH = 3
LR = 3e-5            # <-- более низкий, для стабильности
LAMBDA_GAE = 0.95

CRITIC_COEF = 0.5
ENTROPY_COEF = 0.005  # <-- слегка уменьшили энтропию

ROLLOUT_LENGTH = 512  # <-- увеличили (больше шагов до update)
MIN_ROLLOUT_LENGTH = 20
CHECKPOINT_FREQ = 1000

class ActorCritic(nn.Module):
    def __init__(self, state_dim, n_actions=3, hidden_dim=64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions)
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x):
        logits = self.actor(x)
        value = self.critic(x)
        return logits, value

class PPOAgent:
    def __init__(self, state_dim, n_actions=3):
        self.policy = ActorCritic(state_dim, n_actions)
        self.policy_old = ActorCritic(state_dim, n_actions)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer = optim.Adam(self.policy.parameters(), lr=LR)
        self.memory = []

    def select_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.policy_old(state_t)
            dist = Categorical(logits=logits)
            action = dist.sample()
            logprob = dist.log_prob(action)
        return action.item(), logprob.item()

    def store_transition(self, transition):
        self.memory.append(transition)

    def update(self):
        if len(self.memory) < MIN_ROLLOUT_LENGTH:
            return 0.0, 0.0, 0.0

        states = torch.FloatTensor([t['state'] for t in self.memory])
        actions = torch.LongTensor([t['action'] for t in self.memory])
        old_logprobs = torch.FloatTensor([t['logprob'] for t in self.memory])
        rewards = [t['reward'] for t in self.memory]
        dones = [t['done'] for t in self.memory]
        next_states = torch.FloatTensor([t['next_state'] for t in self.memory])

        with torch.no_grad():
            _, values_old = self.policy_old(states)
            values_old = values_old.squeeze(-1)
            _, next_values = self.policy_old(next_states)
            next_values = next_values.squeeze(-1)

        advantages = []
        gae = 0.0
        values_old_np = values_old.cpu().numpy()
        next_values_np = next_values.cpu().numpy()

        # GAE(λ)
        for i in reversed(range(len(self.memory))):
            if i == len(self.memory) - 1:
                next_non_terminal = 1.0 - float(dones[i])
                next_val = next_values_np[i]
            else:
                next_non_terminal = 1.0 - float(dones[i])
                next_val = values_old_np[i+1]

            delta = rewards[i] + GAMMA * next_val * next_non_terminal - values_old_np[i]
            gae = delta + GAMMA * LAMBDA_GAE * next_non_terminal * gae
            advantages.append(gae)

        advantages.reverse()
        advantages = torch.FloatTensor(advantages)
        returns = advantages + values_old

        # Нормализация advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        actor_losses = []
        critic_losses = []
        entropies = []

        for _ in range(K_EPOCH):
            logits, value = self.policy(states)
            value = value.squeeze(-1)

            dist = Categorical(logits=logits)
            new_logprobs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_logprobs - old_logprobs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - EPS_CLIP, 1 + EPS_CLIP) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = F.mse_loss(value, returns)

            loss = actor_loss + CRITIC_COEF * critic_loss - ENTROPY_COEF * entropy

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
            self.optimizer.step()

            actor_losses.append(actor_loss.item())
            critic_losses.append(critic_loss.item())
            entropies.append(entropy.item())

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.memory.clear()

        return (np.mean(actor_losses), np.mean(critic_losses), np.mean(entropies))


def compute_equity_metrics(equity_curve):
    if len(equity_curve) < 2:
        return 0.0, 0.0, 0.0

    eq0 = equity_curve[0]
    eqN = equity_curve[-1]
    total_return = (eqN - eq0) / (eq0 + 1e-8)
    total_return_pct = total_return * 100.0

    peak = eq0
    max_drawdown = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak
        if dd > max_drawdown:
            max_drawdown = dd
    mdd_pct = max_drawdown * 100.0

    calmar_ratio = float('inf') if max_drawdown < 1e-12 else (total_return / max_drawdown)
    return total_return_pct, mdd_pct, calmar_ratio

def main():
    writer = SummaryWriter(log_dir="./logs/ppo_training")  # <-- папка для логов не меняется

    data_folder = "/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks"
    csv_files = sorted(glob.glob(os.path.join(data_folder, "*.csv")))

    global_epoch = 0
    best_avg_reward_per_step = -999999.0

    NUM_EPOCHS_PER_FILE = 5  # при желании увеличить

    for file_idx, csv_file in enumerate(csv_files, start=1):
        print(f"=== Обучение на файле: {csv_file} ===")

        env = SimpleFuturesEnv(
            csv_file_path=csv_file,
            balance=1000.0,
            sequence_length=1,
            normalization="custom",   # можно "none","standard","minmax","log_return","custom"
            rolling_window=30
        )

        first_state = env.reset()
        if first_state is None or first_state.size == 0:
            print("  [WARN] Пустое состояние, пропускаем файл.")
            continue

        state_dim = first_state.size  # (sequence_length, num_features+1) => flatten
        print(f"  Determined state_dim={state_dim} from shape={first_state.shape}")

        agent = PPOAgent(state_dim=state_dim, n_actions=3)
        original_len = len(env.df)

        for local_epoch in range(NUM_EPOCHS_PER_FILE):
            global_epoch += 1

            raw_state = env.reset()
            if raw_state is None or raw_state.size == 0:
                break

            state = raw_state.reshape(-1)
            done = False
            total_reward = 0.0
            step_count = 0
            rollout_steps = 0

            equity_curve = []
            actor_losses = []
            critic_losses = []
            entropies = []

            while not done:
                action, logprob = agent.select_action(state)
                raw_next_state, reward, done, info = env.step(action)

                if "Equity" in info:
                    equity_curve.append(info["Equity"])

                if raw_next_state is None or raw_next_state.size == 0:
                    next_state = np.zeros_like(state)
                    done = True
                else:
                    next_state = raw_next_state.reshape(-1)

                agent.store_transition({
                    'state': state,
                    'action': action,
                    'logprob': logprob,
                    'reward': reward,  # абсолютная награда
                    'done': done,
                    'next_state': next_state
                })

                state = next_state
                total_reward += reward
                step_count += 1
                rollout_steps += 1

                if rollout_steps >= ROLLOUT_LENGTH:
                    a_loss, c_loss, ent = agent.update()
                    if a_loss != 0:
                        actor_losses.append(a_loss)
                        critic_losses.append(c_loss)
                        entropies.append(ent)
                    rollout_steps = 0

            # update PPO в конце эпизода
            if len(agent.memory) >= MIN_ROLLOUT_LENGTH:
                a_loss, c_loss, ent = agent.update()
                if a_loss != 0:
                    actor_losses.append(a_loss)
                    critic_losses.append(c_loss)
                    entropies.append(ent)

            avg_actor_loss = np.mean(actor_losses) if actor_losses else 0.0
            avg_critic_loss = np.mean(critic_losses) if critic_losses else 0.0
            avg_entropy = np.mean(entropies) if entropies else 0.0
            avg_reward_per_step = total_reward / step_count if step_count > 0 else 0.0

            if len(equity_curve) > 1:
                total_ret_pct, mdd_pct, calmar = compute_equity_metrics(equity_curve)
            else:
                total_ret_pct, mdd_pct, calmar = (0.0, 0.0, 0.0)

            writer.add_scalar("Loss/Actor", avg_actor_loss, global_epoch)
            writer.add_scalar("Loss/Critic", avg_critic_loss, global_epoch)
            writer.add_scalar("Loss/Entropy", avg_entropy, global_epoch)

            writer.add_scalar("Reward/Total", total_reward, global_epoch)
            writer.add_scalar("Reward/AvgRewardPerStep", avg_reward_per_step, global_epoch)

            writer.add_scalar("Equity/TotalReturn(%)", total_ret_pct, global_epoch)
            writer.add_scalar("Equity/MaxDrawdown(%)", mdd_pct, global_epoch)
            writer.add_scalar("Equity/CalmarRatio", calmar, global_epoch)

            print(f"[GlobalEpoch={global_epoch}] File={csv_file} (length={original_len}), "
                  f"local_epoch={local_epoch+1}, steps={step_count}, total_reward={total_reward:.2f}, "
                  f"actor_loss={avg_actor_loss:.3f}, critic_loss={avg_critic_loss:.3f}, "
                  f"entropy={avg_entropy:.3f}, AvgReward/Step={avg_reward_per_step:.3f}")

            # Лучшая модель
            if avg_reward_per_step > best_avg_reward_per_step:
                best_avg_reward_per_step = avg_reward_per_step
                torch.save(agent.policy.state_dict(), "best_model.pth")
                print(f"   >>> New best model (AvgReward/Step={best_avg_reward_per_step:.3f}) <<<")

            if global_epoch % CHECKPOINT_FREQ == 0:
                ckpt_path = f"checkpoint_{global_epoch}.pth"
                torch.save(agent.policy.state_dict(), ckpt_path)
                print(f"   >>> Saved checkpoint: {ckpt_path}")

    writer.close()
    print("=== Обучение завершено. ===")


if __name__ == "__main__":
    main()