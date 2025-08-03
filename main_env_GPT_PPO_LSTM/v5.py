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
from collections import Counter

# ========================== СРЕДА ==========================
class RealisticFuturesEnv:
    """
    Среда с дискретными действиями (0=Hold,1=Buy,2=Sell(long),3=Short,4=Cover(short)).
    - Комиссия (transaction_cost).
    - Награда = лог-доходность с учётом drawdown-пенальти:
         reward = ln(Equity_after / Equity_before) - penalty_if_drawdown>0.1
    - Кастомная нормализация:
         используются только выбранные признаки:
             Group A: "close", "volume" – rolling стандартизация.
             Group B: "RSI" – преобразование (x-50)/50.
             Group C: "ATR", "ADX", "SMA14" – rolling стандартизация.
    - Нет стоп-лоссов.
    """

    def __init__(
        self,
        csv_file_path: str,
        balance: float = 1000.0,
        transaction_cost: float = 0.001,
        sequence_length: int = 16,
        normalization: str = "custom",
        rolling_window: int = 30,
        risk_penalty_coef: float = 5.0
    ):
        if not os.path.isfile(csv_file_path):
            raise FileNotFoundError(f"Файл {csv_file_path} не найден.")

        self.df = pd.read_csv(csv_file_path)
        if 'close' not in self.df.columns:
            raise ValueError("В CSV должен быть столбец 'close'.")

        self.df.dropna(inplace=True)
        self.df.reset_index(drop=True, inplace=True)

        self.initial_balance = balance
        self.balance = balance
        self.position = "flat"  # "flat", "long", "short"
        self.open_price = None

        self.transaction_cost = transaction_cost
        self.sequence_length = sequence_length
        self.normalization = normalization
        self.rolling_window = rolling_window

        self.done = False
        self.current_step = 0
        self.prev_equity = balance

        # Отслеживание максимального equity за эпизод
        self.max_equity_so_far = balance

        self.risk_penalty_coef = risk_penalty_coef

        self.df_scaled = self._prepare_data()
        self.max_steps = len(self.df)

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
        Выбираем только основные признаки и нормализуем их отдельно:
            Group A: "close", "volume" – rolling стандартизация.
            Group B: "RSI" – преобразование (x-50)/50.
            Group C: "ATR", "ADX", "SMA14" – rolling стандартизация.
        """
        desired_cols = {
            "group_a": ["close", "volume"],
            "group_b": ["RSI"],
            "group_c": ["ATR", "ADX", "SMA14"]
        }
        df_copy = self.df.copy()

        group_a = [col for col in desired_cols["group_a"] if col in df_copy.columns]
        group_b = [col for col in desired_cols["group_b"] if col in df_copy.columns]
        group_c = [col for col in desired_cols["group_c"] if col in df_copy.columns]

        # Group A: rolling стандартизация
        if group_a:
            df_a = df_copy[group_a].replace([np.inf, -np.inf], np.nan).fillna(method='ffill')
            rolling_mean_a = df_a.rolling(window=self.rolling_window).mean()
            rolling_std_a = df_a.rolling(window=self.rolling_window).std().replace(0, 1e-8)
            df_a = (df_a - rolling_mean_a) / rolling_std_a
            df_a = df_a.iloc[self.rolling_window - 1:].reset_index(drop=True)
        else:
            df_a = None

        # Group B: RSI преобразование
        if group_b:
            df_b = df_copy[group_b].replace([np.inf, -np.inf], np.nan).fillna(method='ffill')
            df_b = df_b.iloc[self.rolling_window - 1:].reset_index(drop=True)
            for col in df_b.columns:
                df_b[col] = (df_b[col] - 50.0) / 50.0
        else:
            df_b = None

        # Group C: rolling стандартизация
        if group_c:
            df_c = df_copy[group_c].replace([np.inf, -np.inf], np.nan).fillna(method='ffill')
            rolling_mean_c = df_c.rolling(window=self.rolling_window).mean()
            rolling_std_c = df_c.rolling(window=self.rolling_window).std().replace(0, 1e-8)
            df_c = (df_c - rolling_mean_c) / rolling_std_c
            df_c = df_c.iloc[self.rolling_window - 1:].reset_index(drop=True)
        else:
            df_c = None

        # Объединяем группы
        if df_a is not None and df_b is not None and df_c is not None:
            df_out = pd.concat([df_a, df_b, df_c], axis=1)
        elif df_a is not None and df_b is not None:
            df_out = pd.concat([df_a, df_b], axis=1)
        elif df_a is not None and df_c is not None:
            df_out = pd.concat([df_a, df_c], axis=1)
        elif df_b is not None and df_c is not None:
            df_out = pd.concat([df_b, df_c], axis=1)
        elif df_a is not None:
            df_out = df_a.copy()
        elif df_b is not None:
            df_out = df_b.copy()
        elif df_c is not None:
            df_out = df_c.copy()
        else:
            df_out = pd.DataFrame()

        df_out.dropna(inplace=True)
        df_out.reset_index(drop=True, inplace=True)
        return df_out

    def reset(self):
        self.balance = self.initial_balance
        self.position = "flat"
        self.open_price = None
        self.done = False
        self.current_step = 0
        self.prev_equity = self.balance
        self.max_equity_so_far = self.balance
        return self._get_state()

    def step(self, action: int):
        """
        Действия:
          0: Hold, 1: Buy (Long), 2: Sell (закрыть Long), 3: Short, 4: Cover (закрыть Short)
        """
        if self.done:
            return self._get_state(), 0.0, True, {}

        if self.current_step >= self.max_steps:
            self.done = True
            return self._get_state(), 0.0, True, {}

        current_price = float(self.df['close'].iloc[self.current_step])
        old_equity = self._compute_equity(current_price)

        if action == 1:  # Buy (Long)
            if self.position == "flat":
                cost = current_price
                commission = cost * self.transaction_cost
                if self.balance >= (cost + commission):
                    self.balance -= (cost + commission)
                    self.position = "long"
                    self.open_price = current_price

        elif action == 2:  # Sell (закрыть Long)
            if self.position == "long" and self.open_price is not None:
                revenue = current_price
                commission = revenue * self.transaction_cost
                pnl = revenue - commission
                self.balance += pnl
                self.position = "flat"
                self.open_price = None

        elif action == 3:  # Short
            if self.position == "flat":
                cost = current_price
                commission = cost * self.transaction_cost
                self.balance += (cost - commission)
                self.position = "short"
                self.open_price = current_price

        elif action == 4:  # Cover (закрыть Short)
            if self.position == "short" and self.open_price is not None:
                buy_cost = current_price
                commission = buy_cost * self.transaction_cost
                pnl = (self.open_price - buy_cost) - commission
                self.balance += pnl
                self.position = "flat"
                self.open_price = None

        new_equity = self._compute_equity(current_price)
        if new_equity > self.max_equity_so_far:
            self.max_equity_so_far = new_equity

        if old_equity <= 0:
            reward = -1.0
        else:
            reward = np.log(max(new_equity, 1e-8) / max(old_equity, 1e-8))

        drawdown = 0.0
        if new_equity < self.max_equity_so_far:
            drawdown = (self.max_equity_so_far - new_equity) / (self.max_equity_so_far + 1e-8)
        if drawdown > 0.1:
            penalty = (drawdown - 0.1) * self.risk_penalty_coef
            reward -= penalty

        self.prev_equity = new_equity
        self.current_step += 1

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
            "Equity": new_equity,
            "Drawdown": drawdown
        }
        return next_state, reward, self.done, info

    def _compute_equity(self, current_price: float):
        equity = self.balance
        if self.position == "long" and self.open_price is not None:
            equity += (current_price - self.open_price)
        elif self.position == "short" and self.open_price is not None:
            equity += (self.open_price - current_price)
        return equity

    def _get_state(self):
        shift_idx = self.current_step - (self.rolling_window - 1)
        if shift_idx < 0:
            shift_idx = 0
        if shift_idx >= len(self.df_scaled):
            return np.zeros((self.sequence_length, self.df_scaled.shape[1] + 1), dtype=np.float32)

        end_idx = shift_idx + 1
        start_idx = end_idx - self.sequence_length
        if start_idx < 0:
            start_idx = 0

        slice_df = self.df_scaled.iloc[start_idx:end_idx]
        if len(slice_df) < self.sequence_length:
            missing = self.sequence_length - len(slice_df)
            first_row = slice_df.iloc[[0]]
            for _ in range(missing):
                slice_df = pd.concat([first_row, slice_df], ignore_index=True)

        data_np = slice_df.values
        # Флаг позиции: long=1, short=-1, flat=0.
        pos_flag = 1.0 if self.position == "long" else (-1.0 if self.position == "short" else 0.0)
        pos_col = np.full((data_np.shape[0], 1), pos_flag, dtype=np.float32)
        data_np = np.hstack([data_np, pos_col])
        return data_np.astype(np.float32)

    def render(self):
        print(f"Step: {self.current_step}, Balance: {self.balance}, Position: {self.position}")

    def close(self):
        pass

# ========================== LSTM ACTOR-CRITIC ==========================
GAMMA = 0.99
EPS_CLIP = 0.2
K_EPOCH = 3
LR = 1e-5
LAMBDA_GAE = 0.95

CRITIC_COEF = 0.5
ENTROPY_COEF = 0.005

ROLLOUT_LENGTH = 512
MIN_ROLLOUT_LENGTH = 20
CHECKPOINT_FREQ = 1000

MIN_FILE_LENGTH = 500

class ActorCriticLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, n_actions=5):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.actor_head = nn.Linear(hidden_dim, n_actions)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, x, hx=None):
        if hx is None:
            batch_size = x.size(0)
            h0 = torch.zeros(1, batch_size, self.hidden_dim, device=x.device)
            c0 = torch.zeros(1, batch_size, self.hidden_dim, device=x.device)
            hx = (h0, c0)
        lstm_out, (hn, cn) = self.lstm(x, hx)
        last_out = lstm_out[:, -1, :]
        logits = self.actor_head(last_out)
        value = self.critic_head(last_out)
        return logits, value, (hn, cn)

class PPOLSTMAgent:
    def __init__(self, input_dim, n_actions=5, hidden_dim=256):
        self.n_actions = n_actions
        self.policy = ActorCriticLSTM(input_dim, hidden_dim, n_actions)
        self.policy_old = ActorCriticLSTM(input_dim, hidden_dim, n_actions)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LR)
        self.memory = []

    def select_action(self, state):
        state_t = torch.from_numpy(np.array(state)).float().unsqueeze(0)  # (1, seq_len, input_dim)
        with torch.no_grad():
            logits, value, _ = self.policy_old(state_t, hx=None)
            dist = Categorical(logits=logits)
            action = dist.sample()
            logprob = dist.log_prob(action)
        return action.item(), logprob.item()

    def store_transition(self, transition):
        self.memory.append(transition)

    def update(self):
        if len(self.memory) < MIN_ROLLOUT_LENGTH:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        states = []
        actions = []
        old_logprobs = []
        rewards = []
        dones = []
        next_states = []

        for t in self.memory:
            states.append(t['state'])
            actions.append(t['action'])
            old_logprobs.append(t['logprob'])
            rewards.append(t['reward'])
            dones.append(t['done'])
            next_states.append(t['next_state'])

        # Преобразуем списки в numpy-массивы, затем в тензоры
        states = torch.from_numpy(np.array(states)).float()       # (batch, seq_len, input_dim)
        actions = torch.tensor(actions, dtype=torch.long)
        old_logprobs = torch.from_numpy(np.array(old_logprobs)).float()
        next_states = torch.from_numpy(np.array(next_states)).float()

        with torch.no_grad():
            logits_old, values_old, _ = self._forward_lstm_batch(self.policy_old, states)
            values_old = values_old.squeeze(-1)
            _, next_values, _ = self._forward_lstm_batch(self.policy_old, next_states)
            next_values = next_values.squeeze(-1)

        advantages = []
        gae = 0.0
        values_old_np = values_old.cpu().numpy()
        next_values_np = next_values.cpu().numpy()

        for i in reversed(range(len(self.memory))):
            next_non_terminal = 1.0 - float(dones[i])
            next_val = next_values_np[i] if i == len(self.memory) - 1 else values_old_np[i+1]
            delta = rewards[i] + GAMMA * next_val * next_non_terminal - values_old_np[i]
            gae = delta + GAMMA * LAMBDA_GAE * next_non_terminal * gae
            advantages.append(gae)

        advantages.reverse()
        advantages = torch.from_numpy(np.array(advantages)).float()
        returns = advantages + values_old

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        logits, value, _ = self._forward_lstm_batch(self.policy, states)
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

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.memory.clear()

        a_loss = actor_loss.item()
        c_loss = critic_loss.item()
        ent_ = entropy.item()
        avg_adv = advantages.mean().item()
        avg_r = np.mean(rewards)
        avg_logits = logits.mean().item()

        return a_loss, c_loss, ent_, avg_adv, avg_r, avg_logits

    def _forward_lstm_batch(self, model, x):
        logits, value, _ = model(x, hx=None)
        return logits, value, None

def compute_equity_metrics(equity_curve):
    if len(equity_curve) < 2:
        return 0.0, 0.0, 0.0

    eq0 = equity_curve[0]
    eqN = equity_curve[-1]
    if eqN < 0:
        eqN = 0
    total_return = (eqN - eq0) / (eq0 + 1e-8)
    if total_return < -1.0:
        total_return = -1.0
    total_return_pct = total_return * 100.0

    peak = eq0
    max_drawdown = 0.0
    for eq in equity_curve:
        if eq < 0:
            eq = 0
        if eq > peak:
            peak = eq
        dd = (peak - eq) / (peak + 1e-8)
        if dd > max_drawdown:
            max_drawdown = dd
    mdd_pct = max_drawdown * 100.0

    calmar_ratio = total_return / max_drawdown if max_drawdown >= 1e-12 else float('inf')
    return total_return_pct, mdd_pct, calmar_ratio

def main():
    writer = SummaryWriter(log_dir="./logs/ppo_training")
    data_folder = "/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks"
    csv_files = sorted(glob.glob(os.path.join(data_folder, "*.csv")))

    global_epoch = 0
    best_avg_reward_per_step = -999999.0
    NUM_EPOCHS_PER_FILE = 5

    # Если хотите видеть вывод в консоли, включите render_mode
    render_mode = False

    # Инициализируем агента один раз
    dummy_env = RealisticFuturesEnv(
        csv_file_path=csv_files[0],
        balance=1000.0,
        transaction_cost=0.001,
        sequence_length=16,
        normalization="custom",
        rolling_window=30
    )
    first_state = dummy_env.reset()
    input_dim = first_state.shape[-1]
    agent = PPOLSTMAgent(input_dim=input_dim, n_actions=5, hidden_dim=256)

    for file_idx, csv_file in enumerate(csv_files, start=1):
        df_test = pd.read_csv(csv_file)
        if len(df_test) < MIN_FILE_LENGTH:
            print(f"[WARN] File {csv_file} has only {len(df_test)} rows (<{MIN_FILE_LENGTH}), skipping.")
            continue

        print(f"=== Обучение на файле: {csv_file} ===")
        env = RealisticFuturesEnv(
            csv_file_path=csv_file,
            balance=1000.0,
            transaction_cost=0.001,
            sequence_length=16,
            normalization="custom",
            rolling_window=30,
            risk_penalty_coef=5.0
        )
        original_len = len(env.df)

        for local_epoch in range(NUM_EPOCHS_PER_FILE):
            global_epoch += 1
            raw_state = env.reset()
            if raw_state is None or raw_state.size == 0:
                break

            state = raw_state
            done = False
            total_reward = 0.0
            step_count = 0
            rollout_steps = 0

            equity_curve = []
            actor_losses = []
            critic_losses = []
            entropies = []
            adv_list = []
            rew_list = []
            logits_list = []
            action_counts = Counter()

            while not done:
                action, logprob = agent.select_action(state)
                action_counts[action] += 1

                raw_next_state, reward, done, info = env.step(action)
                if "Equity" in info:
                    equity_curve.append(info["Equity"])

                if render_mode:
                    env.render()

                if raw_next_state is None or raw_next_state.size == 0:
                    next_state = np.zeros_like(state)
                    done = True
                else:
                    next_state = raw_next_state

                agent.store_transition({
                    'state': state,
                    'action': action,
                    'logprob': logprob,
                    'reward': reward,
                    'done': done,
                    'next_state': next_state
                })

                state = next_state
                total_reward += reward
                step_count += 1
                rollout_steps += 1

                if rollout_steps >= ROLLOUT_LENGTH:
                    res = agent.update()
                    if res[0] != 0:
                        a_loss, c_loss, ent, avg_adv, avg_r, avg_logit = res
                        actor_losses.append(a_loss)
                        critic_losses.append(c_loss)
                        entropies.append(ent)
                        adv_list.append(avg_adv)
                        rew_list.append(avg_r)
                        logits_list.append(avg_logit)
                    rollout_steps = 0

            # Обновление PPO в конце эпизода
            if len(agent.memory) >= MIN_ROLLOUT_LENGTH:
                res = agent.update()
                if res[0] != 0:
                    a_loss, c_loss, ent, avg_adv, avg_r, avg_logit = res
                    actor_losses.append(a_loss)
                    critic_losses.append(c_loss)
                    entropies.append(ent)
                    adv_list.append(avg_adv)
                    rew_list.append(avg_r)
                    logits_list.append(avg_logit)

            avg_actor_loss = np.mean(actor_losses) if actor_losses else 0.0
            avg_critic_loss = np.mean(critic_losses) if critic_losses else 0.0
            avg_entropy = np.mean(entropies) if entropies else 0.0
            avg_advantages = np.mean(adv_list) if adv_list else 0.0
            avg_rewards = np.mean(rew_list) if rew_list else 0.0
            avg_logits_val = np.mean(logits_list) if logits_list else 0.0
            avg_reward_per_step = total_reward / step_count if step_count > 0 else 0.0

            if len(equity_curve) > 1:
                total_ret_pct, mdd_pct, calmar = compute_equity_metrics(equity_curve)
            else:
                total_ret_pct, mdd_pct, calmar = (0.0, 0.0, 0.0)

            writer.add_scalar("Loss/Actor", avg_actor_loss, global_epoch)
            writer.add_scalar("Loss/Critic", avg_critic_loss, global_epoch)
            writer.add_scalar("Loss/Entropy", avg_entropy, global_epoch)
            writer.add_scalar("Extra/AvgAdvantages", avg_advantages, global_epoch)
            writer.add_scalar("Extra/AvgRewards", avg_rewards, global_epoch)
            writer.add_scalar("Extra/AvgLogits", avg_logits_val, global_epoch)
            writer.add_scalar("Reward/Total", total_reward, global_epoch)
            writer.add_scalar("Reward/AvgRewardPerStep", avg_reward_per_step, global_epoch)
            writer.add_scalar("Equity/TotalReturn(%)", total_ret_pct, global_epoch)
            writer.add_scalar("Equity/MaxDrawdown(%)", mdd_pct, global_epoch)
            writer.add_scalar("Equity/CalmarRatio", calmar, global_epoch)
            for act in range(agent.n_actions):
                writer.add_scalar(f"Actions/Action_{act}", action_counts[act], global_epoch)

            print(f"[GlobalEpoch={global_epoch}] File={csv_file} (len={original_len}), "
                  f"local_epoch={local_epoch+1}, steps={step_count}, total_reward={total_reward:.2f}, "
                  f"actor_loss={avg_actor_loss:.3f}, critic_loss={avg_critic_loss:.3f}, "
                  f"entropy={avg_entropy:.3f}, AvgR/Step={avg_reward_per_step:.3f}, "
                  f"AvgAdv={avg_advantages:.3f}, AvgLogits={avg_logits_val:.3f}, "
                  f"MDD%={mdd_pct:.2f}, Return%={total_ret_pct:.2f}")

            if avg_reward_per_step > best_avg_reward_per_step:
                best_avg_reward_per_step = avg_reward_per_step
                torch.save(agent.policy.state_dict(), "best_model_lstm_risk_aware.pth")
                print(f"   >>> New best model (AvgReward/Step={best_avg_reward_per_step:.3f}) <<<")

            if global_epoch % CHECKPOINT_FREQ == 0:
                ckpt_path = f"checkpoint_lstm_risk_aware_{global_epoch}.pth"
                torch.save(agent.policy.state_dict(), ckpt_path)
                print(f"   >>> Saved checkpoint: {ckpt_path}")

    writer.close()
    print("=== Обучение завершено. ===")

if __name__ == "__main__":
    main()