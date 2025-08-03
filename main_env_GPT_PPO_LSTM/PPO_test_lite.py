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

# Импортируем вашу среду, которую НЕ меняем
# from env_v2_lite import TradingEnv  # Или env_test_lite, смотря как она у вас называется
from env_v3_test import TradingEnv  # Или env_test_lite, смотря как она у вас называется

GAMMA = 0.99
EPS_CLIP = 0.2
K_EPOCH = 5       # Сколько эпох оптимизации внутри одного update()
LR = 1e-4
LAMBDA_GAE = 0.95

CRITIC_COEF = 0.5           # Коэффициент при critic_loss
ENTROPY_COEF = 0.05         # Коэффициент при энтропии (для исследования)

NUM_EPOCHS_PER_FILE = 10     # Сколько эпох «прогонять» по одному файлу
ROLLOUT_LENGTH = 512         # Порог накопленных переходов, после которого делаем update
MIN_ROLLOUT_LENGTH = 5       # Минимальное число переходов, чтобы делать update
CHECKPOINT_FREQ = 10000      # Как часто (в “глобальных эпохах”) сохранять чекпоинт


def compute_equity_metrics(equity_curve):
    """ Подсчёт TotalReturn, MaxDrawdown и CalmarRatio. """
    if len(equity_curve) < 2:
        return 0.0, 0.0, 0.0

    equity_start = equity_curve[0]
    equity_end = equity_curve[-1]
    total_return = (equity_end - equity_start) / (equity_start + 1e-12)
    total_return_percent = total_return * 100.0

    peak = equity_curve[0]
    max_drawdown = 0.0
    for e in equity_curve:
        if e > peak:
            peak = e
        drawdown = (peak - e) / peak
        if drawdown > max_drawdown:
            max_drawdown = drawdown
    mdd_percent = max_drawdown * 100.0

    calmar_ratio = float('inf') if max_drawdown < 1e-12 else (total_return / max_drawdown)
    return total_return_percent, mdd_percent, calmar_ratio


class ActorCritic(nn.Module):
    def __init__(self, state_dim, n_actions=3, hidden_dim=64):
        """
        state_dim: число вещественных признаков на входе (уже после flatten),
                   т.е. если окно 60x10, то state_dim=600.
        n_actions: количество дискретных действий (Hold=0, Buy=1, Sell=2).
        """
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
    def __init__(self, state_dim, n_actions=3):
        """
        state_dim и n_actions задаём при создании агента.
        """
        self.policy = ActorCritic(state_dim, n_actions)
        self.policy_old = ActorCritic(state_dim, n_actions)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer = optim.Adam(self.policy.parameters(), lr=LR)
        self.memory = []

    def select_action(self, state):
        """
        state: np.array shape (state_dim,)
        """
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

        states = torch.FloatTensor([t['state'] for t in self.memory])      # (batch, state_dim)
        actions = torch.LongTensor([t['action'] for t in self.memory])
        old_logprobs = torch.FloatTensor([t['logprob'] for t in self.memory])
        rewards = [t['reward'] for t in self.memory]
        dones = [t['done'] for t in self.memory]
        next_states = torch.FloatTensor([t['next_state'] for t in self.memory])  # (batch, state_dim)

        with torch.no_grad():
            _, values_old = self.policy_old(states)
            values_old = values_old.squeeze(-1)

            _, next_values = self.policy_old(next_states)
            next_values = next_values.squeeze(-1)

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


def main():
    writer = SummaryWriter(log_dir="./logs/ppo_training")

    data_folder = "./dummy_data_folder"
    csv_files = sorted(glob.glob(os.path.join(data_folder, "*.csv")))

    global_epoch = 0
    best_reward_per_step = -999999.0

    for file_idx, csv_file in enumerate(csv_files, start=1):
        print(f"=== Обучение на файле: {csv_file} ===")
        env = TradingEnv(csv_file)

        # Сбрасываем среду и получаем "сырое" начальное состояние
        raw_state = env.reset()

        # Если None или пустое - сразу пропускаем (или завершаем)
        if raw_state is None or raw_state.size == 0:
            print("  [WARN] Среда вернула пустое или None-состояние при reset. Пропускаем файл.")
            continue

        # Определяем размерность (flatten) автоматически
        state_dim = raw_state.size  # просто количество элементов в массиве
        print(f"  Determined state_dim={state_dim} from shape={raw_state.shape}")

        # Создаём/инициализируем агента под эту размерность
        agent = PPOAgent(state_dim=state_dim, n_actions=3)

        # Чтобы знать, сколько баров в исходном df
        original_length = env.df.shape[0]

        for local_epoch in range(NUM_EPOCHS_PER_FILE):
            global_epoch += 1

            # Сбросим среду каждый раз
            raw_state = env.reset()
            if raw_state is None or raw_state.size == 0:
                print("  [WARN] reset() вернул None/пустой массив.")
                break  # Закончим обучение на этом файле

            # Развёртка в вектор
            state = raw_state.reshape(-1)
            done = False

            # Метрики за эпоху
            actor_losses = []
            critic_losses = []
            entropies = []

            equity_curve = []

            rollout_steps = 0
            total_reward = 0.0
            step_count = 0

            while not done:
                # Выбираем действие
                action, logprob = agent.select_action(state)

                # Делаем шаг в среде
                raw_next_state, reward, done, info = env.step(action)

                # Ведём учёт баланса для метрик
                if "Balance" in info:
                    equity_curve.append(info["Balance"])

                if raw_next_state is None or raw_next_state.size == 0:
                    # Среда закончилась, дальше нет данных
                    next_state = np.zeros(state_dim, dtype=np.float32)
                    done = True
                else:
                    # Flatten
                    next_state = raw_next_state.reshape(-1)

                # Пишем опыт
                agent.store_transition({
                    'state': state,
                    'action': action,
                    'logprob': logprob,
                    'reward': reward,
                    'done': done,
                    'next_state': next_state
                })

                # Обновляем для следующего шага
                state = next_state
                total_reward += reward
                step_count += 1
                rollout_steps += 1

                # update PPO, если накопили rollout
                if rollout_steps >= ROLLOUT_LENGTH:
                    a_loss, c_loss, ent = agent.update()
                    if a_loss != 0:
                        actor_losses.append(a_loss)
                        critic_losses.append(c_loss)
                        entropies.append(ent)
                    rollout_steps = 0

            # В конце эпизода (done=True) делаем update, если есть накопленные переходы
            if len(agent.memory) >= MIN_ROLLOUT_LENGTH:
                a_loss, c_loss, ent = agent.update()
                if a_loss != 0:
                    actor_losses.append(a_loss)
                    critic_losses.append(c_loss)
                    entropies.append(ent)

            # Усредняем лоссы
            avg_actor_loss = np.mean(actor_losses) if actor_losses else 0.0
            avg_critic_loss = np.mean(critic_losses) if critic_losses else 0.0
            avg_entropy = np.mean(entropies) if entropies else 0.0
            avg_reward_per_step = total_reward / step_count if step_count > 0 else 0.0

            # Метрики по балансу
            if len(equity_curve) > 1:
                total_ret_pct, mdd_pct, calmar = compute_equity_metrics(equity_curve)
            else:
                total_ret_pct, mdd_pct, calmar = (0.0, 0.0, 0.0)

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

            # Сохранение лучшей модели
            if avg_reward_per_step > best_reward_per_step:
                best_reward_per_step = avg_reward_per_step
                torch.save(agent.policy.state_dict(), "best_model.pth")
                print(f"   >>> New best model (AvgReward/Step={best_reward_per_step:.3f}) <<<")

            # Чекпоинт каждые N эпох
            if global_epoch % CHECKPOINT_FREQ == 0:
                ckpt_path = f"checkpoint_{global_epoch}.pth"
                torch.save(agent.policy.state_dict(), ckpt_path)
                print(f"   >>> Saved checkpoint: {ckpt_path}")

    writer.close()
    print("=== Обучение завершено. ===")


if __name__ == "__main__":
    main()