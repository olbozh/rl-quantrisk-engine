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
import random

# ========================== ГИПЕРПАРАМЕТРЫ PPO ==========================
GAMMA = 0.99
EPS_CLIP = 0.2
K_EPOCH = 5
LR = 1e-4
LAMBDA_GAE = 0.95

CRITIC_COEF = 0.5
ENTROPY_COEF = 0.01   # Чуть уменьшили, чтобы политика была менее рандомной
ROLLOUT_LENGTH = 256  # Уменьшили для более частых обновлений
MIN_ROLLOUT_LENGTH = 20
CHECKPOINT_FREQ = 1000

MIN_FILE_LENGTH = 500

# ========================== СРЕДА (ТОЛЬКО ЛОНГ) ==========================
class SimpleLongEnv:
    """
    Упрощённая среда только для лонга (Buy/Sell). Нет шорта, нет штрафа за drawdown.
    Действия:
      0 = hold
      1 = открыть лонг (если flat)
      2 = закрыть лонг (если в лонге)

    Награда: (new_equity - old_equity) / old_equity
    """

    def __init__(
        self,
        csv_file_path: str,
        balance: float = 1000.0,
        transaction_cost: float = 0.00005,
        sequence_length: int = 16,
        normalization: str = "custom",
        rolling_window: int = 30,
        trade_fraction: float = 0.1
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
        self.transaction_cost = transaction_cost
        self.sequence_length = sequence_length
        self.normalization = normalization
        self.rolling_window = rolling_window
        self.trade_fraction = trade_fraction

        # Состояние позиции
        self.position = "flat"
        self.open_price = None
        self.position_size = 0.0
        self.used_cash = 0.0

        self.done = False
        self.current_step = 0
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
        Пример «кастомной» нормализации: rolling стандартизация close и volume, RSI => (RSI-50)/50,
        остальное по желанию. Можно упростить.
        """
        df_copy = self.df.copy()

        # Для примера возьмём лишь close и volume
        # Можно расширить, если нужно
        keep_cols = ['close', 'volume', 'RSI', 'ATR', 'ADX', 'SMA14']
        keep_cols = [c for c in keep_cols if c in df_copy.columns]

        df_copy = df_copy[keep_cols].copy()
        df_copy.fillna(method='ffill', inplace=True)
        df_copy.dropna(inplace=True)
        df_copy.reset_index(drop=True, inplace=True)

        # Rolling standard для close, volume, ATR, ADX, SMA14
        rolling_cols = [c for c in ['close', 'volume', 'ATR', 'ADX', 'SMA14'] if c in df_copy.columns]
        for c in rolling_cols:
            roll_mean = df_copy[c].rolling(self.rolling_window).mean()
            roll_std = df_copy[c].rolling(self.rolling_window).std().replace(0, 1e-8)
            df_copy[c] = (df_copy[c] - roll_mean) / roll_std

        # RSI => (RSI - 50)/50
        if 'RSI' in df_copy.columns:
            df_copy['RSI'] = (df_copy['RSI'] - 50.0) / 50.0

        df_copy.dropna(inplace=True)
        df_copy.reset_index(drop=True, inplace=True)
        return df_copy

    def reset(self):
        self.balance = self.initial_balance
        self.position = "flat"
        self.open_price = None
        self.position_size = 0.0
        self.used_cash = 0.0

        self.done = False
        self.current_step = 0
        return self._get_state()

    def _compute_equity(self, current_price: float):
        if self.position == "long" and self.open_price is not None:
            return self.balance + self.position_size * (current_price - self.open_price)
        else:
            return self.balance

    def step(self, action: int):
        if self.done:
            return self._get_state(), 0.0, True, {}

        if self.current_step >= self.max_steps:
            self.done = True
            return self._get_state(), 0.0, True, {}

        current_price = float(self.df['close'].iloc[self.current_step])
        old_equity = self._compute_equity(current_price)
        reward = 0.0

        # Действия: 0 = hold, 1 = открыть лонг, 2 = закрыть лонг
        if action == 1:  # Buy (open long)
            if self.position == "flat":
                self.used_cash = self.balance * self.trade_fraction
                commission = self.used_cash * self.transaction_cost
                if self.used_cash + commission <= self.balance:
                    self.balance -= (self.used_cash + commission)
                    self.open_price = current_price
                    self.position_size = self.used_cash / current_price
                    self.position = "long"

        elif action == 2:  # Sell (close long)
            if self.position == "long":
                pnl = self.position_size * (current_price - self.open_price)
                commission = self.used_cash * self.transaction_cost
                self.balance += (pnl - commission + self.used_cash)
                self.position = "flat"
                self.open_price = None
                self.position_size = 0.0
                self.used_cash = 0.0

        new_equity = self._compute_equity(current_price)
        # Награда = процентное изменение эквити
        if old_equity > 0:
            reward += (new_equity - old_equity) / (old_equity + 1e-8)

        self.current_step += 1
        if self.balance <= 0:
            self.balance = 0
            self.done = True
        if self.current_step >= self.max_steps:
            self.done = True

        next_state = self._get_state()
        info = {
            "Balance": self.balance,
            "Position": self.position,
            "OpenPrice": self.open_price if self.open_price else 0.0,
            "Equity": new_equity
        }
        return next_state, reward, self.done, info

    def _get_state(self):
        """
        Возвращаем последний sequence_length с учётом rolling_window.
        """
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
        # Признак позиции (0 = flat, 1 = long)
        pos_flag = 1.0 if self.position == "long" else 0.0
        pos_col = np.full((data_np.shape[0], 1), pos_flag, dtype=np.float32)
        data_np = np.hstack([data_np, pos_col])
        return data_np.astype(np.float32)

    def render(self):
        print(f"Step: {self.current_step}, Balance: {self.balance:.2f}, Position: {self.position}")

    def close(self):
        pass

# ========================== МОДЕЛЬ ACTOR-CRITIC LSTM ==========================
class ActorCriticLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, n_actions=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.actor_head = nn.Linear(hidden_dim, n_actions)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, x, hx, cx):
        lstm_out, (hn, cn) = self.lstm(x, (hx, cx))
        last_out = lstm_out[:, -1, :]  # (batch_size, hidden_dim)
        logits = self.actor_head(last_out)
        value = self.critic_head(last_out)
        return logits, value, (hn, cn)

# ========================== АГЕНТ PPO-LSTM c Epsilon-Greedy ==========================
class PPOLSTMAgent:
    def __init__(self, input_dim, n_actions=3, hidden_dim=256, epsilon=0.1):
        self.n_actions = n_actions
        self.epsilon = epsilon
        self.policy = ActorCriticLSTM(input_dim, hidden_dim, n_actions)
        self.policy_old = ActorCriticLSTM(input_dim, hidden_dim, n_actions)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LR)
        self.memory = []

    def init_hidden(self):
        return (torch.zeros(1, 1, self.policy.hidden_dim),
                torch.zeros(1, 1, self.policy.hidden_dim))

    def select_action(self, state, hidden_state):
        """
        Epsilon-greedy: с вероятностью epsilon делаем случайное действие,
        иначе используем policy_old.
        """
        if random.random() < self.epsilon:
            action = random.randint(0, self.n_actions - 1)
            logprob = 0.0
            return action, logprob, hidden_state
        else:
            state_t = torch.from_numpy(np.array([state])).float()
            hx, cx = hidden_state
            with torch.no_grad():
                logits, _, (hn, cn) = self.policy_old(state_t, hx, cx)
                dist = Categorical(logits=logits.squeeze(0))
                act_t = dist.sample()
                action = act_t.item()
                logprob = dist.log_prob(act_t).item()
            return action, logprob, (hn, cn)

    def store_transition(self, transition):
        self.memory.append(transition)

    def update(self):
        if len(self.memory) < MIN_ROLLOUT_LENGTH:
            self.memory.clear()
            return 0, 0, 0, 0, 0, 0

        states, actions, old_logprobs, rewards, dones = [], [], [], [], []
        for t in self.memory:
            states.append(t['state'])
            actions.append(t['action'])
            old_logprobs.append(t['logprob'])
            rewards.append(t['reward'])
            dones.append(t['done'])

        states_last = [s[-1] for s in states]
        states_last = np.array(states_last)
        states_t = torch.from_numpy(states_last).float().unsqueeze(0)

        actions_t = torch.tensor(actions, dtype=torch.long)
        rewards_t = torch.tensor(rewards, dtype=torch.float32)
        dones_t = torch.tensor(dones, dtype=torch.float32)

        with torch.no_grad():
            hx_old, cx_old = self.init_hidden()
            values_old_list = []
            logprobs_old_list = []
            for t_idx in range(states_t.size(1)):
                obs_t = states_t[:, t_idx:t_idx+1, :]
                logits_old, value_old, (hx_old, cx_old) = self.policy_old(obs_t, hx_old, cx_old)
                dist_old = Categorical(logits=logits_old.squeeze(0))
                if value_old.dim() == 0:
                    value_old = value_old.unsqueeze(0)
                else:
                    value_old = value_old.squeeze(0)
                values_old_list.append(value_old)
                act_t = actions_t[t_idx].unsqueeze(0)
                logprob_t = dist_old.log_prob(act_t)
                if logprob_t.dim() == 0:
                    logprob_t = logprob_t.unsqueeze(0)
                logprobs_old_list.append(logprob_t)
            values_old_cat = torch.cat(values_old_list, dim=0)
            logprobs_old_cat = torch.cat(logprobs_old_list, dim=0)

        hx, cx = self.init_hidden()
        values_list, logprobs_list, entropy_list, logits_list = [], [], [], []
        for t_idx in range(states_t.size(1)):
            obs_t = states_t[:, t_idx:t_idx+1, :]
            logits, value, (hx, cx) = self.policy(obs_t, hx, cx)
            dist = Categorical(logits=logits.squeeze(0))
            if value.dim() == 0:
                value = value.unsqueeze(0)
            else:
                value = value.squeeze(0)
            values_list.append(value)
            act_t = actions_t[t_idx].unsqueeze(0)
            logprob_t = dist.log_prob(act_t)
            if logprob_t.dim() == 0:
                logprob_t = logprob_t.unsqueeze(0)
            logprobs_list.append(logprob_t)
            ent_t = dist.entropy()
            if ent_t.dim() == 0:
                ent_t = ent_t.unsqueeze(0)
            entropy_list.append(ent_t)
            logits_list.append(logits)

        values_cat = torch.cat(values_list, dim=0)
        new_logprobs_cat = torch.cat(logprobs_list, dim=0)
        entropy_cat = torch.cat(entropy_list, dim=0)
        avg_entropy = entropy_cat.mean()

        advantages = []
        gae = 0.0
        values_old_np = values_old_cat.cpu().numpy()
        for i in reversed(range(len(rewards_t))):
            if i == len(rewards_t) - 1:
                next_val = 0.0 if dones_t[i] == 1.0 else values_old_np[i]
            else:
                next_val = values_old_np[i + 1] * (1.0 - dones_t[i])
            delta = rewards_t[i] + GAMMA * next_val - values_old_np[i]
            gae = delta + GAMMA * LAMBDA_GAE * (1.0 - dones_t[i]) * gae
            advantages.insert(0, gae)
        advantages = torch.tensor(advantages, dtype=torch.float32)
        returns = advantages + values_old_cat
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        ratio = torch.exp(new_logprobs_cat - logprobs_old_cat)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - EPS_CLIP, 1 + EPS_CLIP) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()
        critic_loss = F.mse_loss(values_cat, returns)
        loss = actor_loss + CRITIC_COEF * critic_loss - ENTROPY_COEF * avg_entropy

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())

        a_loss = actor_loss.item()
        c_loss = critic_loss.item()
        ent_ = avg_entropy.item()
        avg_adv = advantages.mean().item()
        avg_r = rewards_t.mean().item()
        avg_logit = torch.cat(logits_list, dim=0).mean().item()

        self.memory.clear()
        return a_loss, c_loss, ent_, avg_adv, avg_r, avg_logit

# ========================== ФУНКЦИЯ ДЛЯ РАСЧЁТА МЕТРИК ==========================
def compute_equity_metrics(equity_curve):
    if len(equity_curve) < 2:
        return 0.0, 0.0, 0.0, 0.0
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
        eq = max(eq, 0)
        peak = max(peak, eq)
        dd = (peak - eq) / (peak + 1e-8)
        max_drawdown = max(max_drawdown, dd)
    mdd_pct = max_drawdown * 100.0
    calmar_ratio = total_return / max_drawdown if max_drawdown >= 1e-12 else float('inf')
    returns = []
    for i in range(1, len(equity_curve)):
        if equity_curve[i-1] > 0:
            ret = np.log(equity_curve[i] / equity_curve[i-1])
            returns.append(ret)
    if len(returns) < 2:
        sharpe = 0.0
    else:
        mean_r = np.mean(returns)
        std_r = np.std(returns) + 1e-8
        sharpe = mean_r / std_r
    return total_return_pct, mdd_pct, calmar_ratio, sharpe

# ========================== ОСНОВНАЯ ФУНКЦИЯ ТРЕНИРОВКИ ==========================
def main():
    writer = SummaryWriter(log_dir="./logs/ppo_training")

    data_folder = "/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks"
    csv_files = sorted(glob.glob(os.path.join(data_folder, "*.csv")))

    if len(csv_files) == 0:
        print("No CSV files found in", data_folder)
        return

    # Берём только ПЕРВЫЙ файл и тренируемся дольше
    csv_files = [csv_files[0]]
    NUM_EPOCHS_PER_FILE = 100

    global_epoch = 0
    best_avg_reward_per_step = -999999.0
    render_mode = False

    # Создаём среду по первому файлу
    env = SimpleLongEnv(
        csv_file_path=csv_files[0],
        balance=1000.0,
        transaction_cost=0.00005,
        sequence_length=16,
        normalization="custom",
        rolling_window=30,
        trade_fraction=0.1
    )
    # Инициализируем агента
    first_state = env.reset()
    input_dim = first_state.shape[-1]
    agent = PPOLSTMAgent(input_dim=input_dim, n_actions=3, hidden_dim=256, epsilon=0.1)

    print(f"=== Тренируемся на файле: {csv_files[0]} ===")
    original_len = len(env.df)

    for local_epoch in range(NUM_EPOCHS_PER_FILE):
        global_epoch += 1
        raw_state = env.reset()
        if raw_state is None or raw_state.size == 0:
            break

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

        hx, cx = agent.init_hidden()
        state = raw_state

        while not done:
            action, logprob, (hx, cx) = agent.select_action(state, (hx, cx))
            action_counts[action] += 1

            next_state, reward, done, info = env.step(action)
            if "Equity" in info:
                equity_curve.append(info["Equity"])

            if render_mode:
                env.render()

            if next_state is None or next_state.size == 0:
                next_state = np.zeros_like(state)
                done = True

            agent.store_transition({
                'state': state,
                'action': action,
                'logprob': logprob,
                'reward': reward,
                'done': done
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
                hx, cx = agent.init_hidden()

        # Финальный update, если остались переходы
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
            total_ret_pct, mdd_pct, calmar, sharpe = compute_equity_metrics(equity_curve)
        else:
            total_ret_pct, mdd_pct, calmar, sharpe = (0.0, 0.0, 0.0, 0.0)

        # Логируем в TensorBoard
        writer.add_scalar("Loss/Actor", avg_actor_loss, global_epoch)
        writer.add_scalar("Loss/Critic", avg_critic_loss, global_epoch)
        writer.add_scalar("Loss/Entropy", avg_entropy, global_epoch)
        writer.add_scalar("Extra/AvgAdvantages", avg_advantages, global_epoch)
        writer.add_scalar("Extra/AvgRewards", avg_rewards, global_epoch)
        writer.add_scalar("Extra/AvgLogits", avg_logits_val, global_epoch)
        writer.add_scalar("Equity/TotalReturn(%)", total_ret_pct, global_epoch)
        writer.add_scalar("Equity/MaxDrawdown(%)", mdd_pct, global_epoch)
        writer.add_scalar("Equity/CalmarRatio", calmar, global_epoch)
        writer.add_scalar("Equity/SharpeRatio", sharpe, global_epoch)
        for act in range(agent.n_actions):
            writer.add_scalar(f"Actions/Action_{act}", action_counts[act], global_epoch)

        print(f"[Epoch={global_epoch}] Steps={step_count}, avg_reward/step={avg_reward_per_step:.3f}, "
              f"actor_loss={avg_actor_loss:.3f}, critic_loss={avg_critic_loss:.3f}, "
              f"entropy={avg_entropy:.3f}, MDD%={mdd_pct:.2f}, Return%={total_ret_pct:.2f}, Sharpe={sharpe:.3f}")

        # Сохраняем лучшую модель
        if avg_reward_per_step > best_avg_reward_per_step:
            best_avg_reward_per_step = avg_reward_per_step
            torch.save(agent.policy.state_dict(), "best_model_lstm_simple_long.pth")
            print(f"   >>> New best model (AvgReward/Step={best_avg_reward_per_step:.3f}) <<<")

        # Периодический чекпоинт
        if global_epoch % CHECKPOINT_FREQ == 0:
            ckpt_path = f"checkpoint_lstm_simple_long_{global_epoch}.pth"
            torch.save(agent.policy.state_dict(), ckpt_path)
            print(f"   >>> Saved checkpoint: {ckpt_path}")

    writer.close()
    print("=== Обучение завершено. ===")

if __name__ == "__main__":
    main()