import numpy as np
import collections
import os
import glob

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

from env_test_lite import TradingEnv

GAMMA = 0.99
EPS_CLIP = 0.2
K_EPOCH = 5       # Сколько эпох оптимизации внутри одного update()
LR = 1e-4
LAMBDA_GAE = 0.95

CRITIC_COEF = 0.5           # Коэффициент при critic_loss
ENTROPY_COEF = 0.05         # Коэффициент при энтропии (для исследования)

NUM_EPOCHS_PER_FILE = 10     # Сколько эпох «прогонять» по одному файлу
ROLLOUT_LENGTH = 512         # Порог накопленных переходов, после которого делаем update
MIN_ROLLOUT_LENGTH = 5      # Минимальное число переходов, чтобы делать update
CHECKPOINT_FREQ = 10000     # Как часто (в “глобальных эпохах”) сохранять чекпоинт

# ====== Вспомогательная функция для расчёта метрик на кривой баланса ======
def compute_equity_metrics(equity_curve):
    """
    equity_curve: список балансов (float), отсортированных по времени (шагам).
    Возвращаем (total_return_percent, mdd_percent, calmar_ratio).
      - total_return_percent = (equity_end - equity_start)/equity_start * 100
      - mdd_percent = max drawdown в %
      - calmar_ratio = (total_return) / (mdd), оба в долях (не в %), при mdd=0 → 999 или 0
    """
    if len(equity_curve) < 2:
        return 0.0, 0.0, 0.0

    equity_start = equity_curve[0]
    equity_end = equity_curve[-1]
    total_return = (equity_end - equity_start) / equity_start  # в долях (пример: 0.25 = +25%)
    total_return_percent = total_return * 100.0

    # max drawdown
    peak = equity_curve[0]
    max_drawdown = 0.0  # в абсолютных долях, например 0.15 = 15%
    for e in equity_curve:
        if e > peak:
            peak = e
        drawdown = (peak - e) / peak
        if drawdown > max_drawdown:
            max_drawdown = drawdown
    mdd_percent = max_drawdown * 100.0

    if max_drawdown < 1e-12:  # почти ноль
        calmar_ratio = float('inf')  # или 999
    else:
        calmar_ratio = total_return / max_drawdown

    return total_return_percent, mdd_percent, calmar_ratio

class ActorCritic(nn.Module):
    def __init__(self, state_dim=3, n_actions=3, hidden_dim=64):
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
        # x: shape (batch_size, state_dim)
        logits = self.actor(x)
        value = self.critic(x)
        return logits, value

class PPOAgent:
    def __init__(self, state_dim=3, n_actions=3):
        self.policy = ActorCritic(state_dim, n_actions)
        self.policy_old = ActorCritic(state_dim, n_actions)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer = optim.Adam(self.policy.parameters(), lr=LR)
        self.memory = []

    def select_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)  # (1, state_dim)
        with torch.no_grad():
            logits, _ = self.policy_old(state_t)
            dist = Categorical(logits=logits)
            action = dist.sample()
            logprob = dist.log_prob(action)
        return action.item(), logprob.item()

    def store_transition(self, transition):
        self.memory.append(transition)

    def update(self):
        """
        Возвращаем (avg_actor_loss, avg_critic_loss, avg_entropy).
        Если данных слишком мало, возвращаем (0,0,0).
        """
        if len(self.memory) < MIN_ROLLOUT_LENGTH:
            return 0.0, 0.0, 0.0

        # Сбор данных
        states = torch.FloatTensor([t['state'] for t in self.memory])
        actions = torch.LongTensor([t['action'] for t in self.memory])
        old_logprobs = torch.FloatTensor([t['logprob'] for t in self.memory])
        rewards = [t['reward'] for t in self.memory]
        dones = [t['done'] for t in self.memory]
        next_states = torch.FloatTensor([t['next_state'] for t in self.memory])

        # Считаем values_old
        with torch.no_grad():
            _, values_old = self.policy_old(states)
            values_old = values_old.squeeze(-1)

            _, next_values = self.policy_old(next_states)
            next_values = next_values.squeeze(-1)

        # GAE
        advantages = []
        gae = 0.0
        values_old_np = values_old.cpu().numpy()
        next_values_np = next_values.cpu().numpy()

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

        actor_losses = []
        critic_losses = []
        entropies = []

        # K_EPOCH циклов оптимизации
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
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)      # !!!
            self.optimizer.step()

            actor_losses.append(actor_loss.item())
            critic_losses.append(critic_loss.item())
            entropies.append(entropy.item())

        # Обновляем policy_old
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.memory.clear()

        return (np.mean(actor_losses), np.mean(critic_losses), np.mean(entropies))

def main():
    writer = SummaryWriter(log_dir="./logs/ppo_training")

    data_folder = "./dummy_data_folder"
    csv_files = sorted(glob.glob(os.path.join(data_folder, "*.csv")))
    agent = PPOAgent(state_dim=3, n_actions=3)

    global_epoch = 0
    best_reward_per_step = -999999.0

    for file_idx, csv_file in enumerate(csv_files, start=1):
        print(f"=== Обучение на файле: {csv_file} ===")
        env = TradingEnv(csv_file)
        original_length = env.length

        for local_epoch in range(NUM_EPOCHS_PER_FILE):
            global_epoch += 1

            # Сбрасываем среду
            state = env.reset()
            done = False

            # Собираем метрики за текущую эпоху
            actor_losses = []
            critic_losses = []
            entropies = []

            equity_curve = []

            rollout_steps = 0
            total_reward = 0.0
            step_count = 0

            while not done:
                action, logprob = agent.select_action(state)
                next_state, reward, done, info = env.step(action)

                if "Balance" in info:
                    equity_curve.append(info["Balance"])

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

                # Если накопили ROLLOUT_LENGTH, делаем update
                if rollout_steps >= ROLLOUT_LENGTH:
                    a_loss, c_loss, ent = agent.update()
                    if a_loss != 0:
                        actor_losses.append(a_loss)
                        critic_losses.append(c_loss)
                        entropies.append(ent)
                    rollout_steps = 0

            # Когда эпизод завершился, если что-то осталось в памяти
            if len(agent.memory) >= MIN_ROLLOUT_LENGTH:
                a_loss, c_loss, ent = agent.update()
                if a_loss != 0:
                    actor_losses.append(a_loss)
                    critic_losses.append(c_loss)
                    entropies.append(ent)

            # Усредняем лоссы за эту эпоху
            avg_actor_loss = np.mean(actor_losses) if actor_losses else 0.0
            avg_critic_loss = np.mean(critic_losses) if critic_losses else 0.0
            avg_entropy = np.mean(entropies) if entropies else 0.0
            avg_reward_per_step = total_reward / step_count if step_count > 0 else 0.0

            # Расчёт метрик Equity по накопленному списку balances (equity_curve)
            if len(equity_curve) > 1:
                total_ret_pct, mdd_pct, calmar = compute_equity_metrics(equity_curve)
            else:
                total_ret_pct, mdd_pct, calmar = (0.0, 0.0, 0.0)    # Если почему-то нет данных, пусть будут нули

            # Пишем в TensorBoard
            writer.add_scalar("Equity/TotalReturn(%)", total_ret_pct, global_epoch)
            writer.add_scalar("Equity/MaxDrawdown(%)", mdd_pct, global_epoch)
            writer.add_scalar("Equity/CalmarRatio", calmar, global_epoch)

            writer.add_scalar("Loss/Actor", avg_actor_loss, global_epoch)
            writer.add_scalar("Loss/Critic", avg_critic_loss, global_epoch)
            writer.add_scalar("Loss/Entropy", avg_entropy, global_epoch)

            writer.add_scalar("Reward/Total", total_reward, global_epoch)
            writer.add_scalar("Reward/AvgRewardPerStep", avg_reward_per_step, global_epoch)

            print(f"[GlobalEpoch={global_epoch}] File={csv_file} (length={original_length}), "
                  f"local_epoch={local_epoch+1}, steps={step_count}, total_reward={total_reward:.2f}, "
                  f"actor_loss={avg_actor_loss:.3f}, critic_loss={avg_critic_loss:.3f}, entropy={avg_entropy:.3f}, "
                  f"AvgReward/Step={avg_reward_per_step:.3f}")

            # Cохраняем лучшую модель
            if avg_reward_per_step > best_reward_per_step:
                best_reward_per_step = avg_reward_per_step
                torch.save(agent.policy.state_dict(), "best_model.pth")
                print(f"   >>> New best model (AvgReward/Step={best_reward_per_step:.3f}) <<<")

            # Сохранение чекпоинта каждые N эпох
            if global_epoch % CHECKPOINT_FREQ == 0:
                ckpt_path = f"checkpoint_{global_epoch}.pth"
                torch.save(agent.policy.state_dict(), ckpt_path)
                print(f"   >>> Saved checkpoint: {ckpt_path}")

    writer.close()
    print("=== Обучение завершено. ===")

if __name__ == "__main__":
    main()
