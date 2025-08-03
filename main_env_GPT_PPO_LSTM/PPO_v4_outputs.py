# agent.py

from environment_v8_outputs_SL_TP import TradingEnv

# Импорт необходимых библиотек
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal, Categorical, Beta
import numpy as np
import pandas as pd

import collections

import logging
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

import os
import glob


writer = SummaryWriter(log_dir='./logs/ppo_training')


# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - Epoch: %(message)s",
    filename="training_PPO_outputs_softmax_Все_стокс.log",  # Если хотите писать в файл. Уберите параметр, если выводить в консоль.
    filemode="w",  # Перезапись файла на каждой итерации
)
logger = logging.getLogger()

# Для хранения метрик
metrics = collections.defaultdict(list)


# Гиперпараметры
LEARNING_RATE = 1e-5   # ключевой параметр скорости сходимости
# TODO: Можно рассмотреть применение scheduler-а (например, CosineAnnealingLR), чтобы динамически уменьшать скорость обучения по мере приближения к локальному минимуму.

GAMMA = 0.99  # дисконт-фактор, помогает учитывать долгосрочные последствия своих действий
EPS_CLIP = 0.2  # скорость изменений политики, иногда используют 0.2.
# Если политика меняется слишком резко или наоборот не адаптируется – можно поэкспериментировать с этим параметром.

K_EPOCH = 2
LAMBDA_GAE = 0.95   # коэффициент “заглядывания вперёд” (Обычно этот параметр оставляют в районе 0.95–0.97)

# Это будет «порог» количества собранных переходов, после которого делаем agent.update(), даже если эпизод не закончился.
ROLLOUT_LENGTH = 1024    # Можно 1024, 256 и т.д. – подбирается экспериментально
MIN_ROLLOUT_LENGTH = 5     # Минимальное значение шагов, что бы корректно расчитывать градиент и небыло взрывов для категориала

K_entropy_loss = 0.01   # Больше - Агент будет дольше искать новые действия вместо зажатой политики.
K_critic_loss = 0.3



MIN_DATA_LENGTH = 500  # минимально допустимая длина DF (файла) для обучения
NUM_EPOCHS_PER_FILE = 10
CHECKPOINT_FREQ = 10000  # каждые 10 эпох сохраняем чекпоинт


# Определение модели актёр-критик
class TradingAgent(nn.Module):
    def __init__(self, input_dim, sequence_length):
        super(TradingAgent, self).__init__()

        self.input_dim = input_dim
        self.sequence_length = sequence_length

        # Сверточные слои для извлечения признаков
        self.conv1 = nn.Conv1d(in_channels=self.input_dim, out_channels=64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.maxpool = nn.MaxPool1d(kernel_size=2)

        # LSTM слой для временных зависимостей
        self.lstm = nn.LSTM(input_size=128, hidden_size=256, batch_first=True)
        self.dropout = nn.Dropout(0.2)

        # Полносвязный слой для актёра (общая обработка)
        self.actor_fc = nn.Linear(256, 128)
        # self.actor_out_mu = nn.Linear(128, 2)   # Выходы для mu: trade_volume и leverage
        # self.actor_out_log_std = nn.Parameter(torch.zeros(1, 2))    # Обучаемый параметр лог-стандартного отклонения

        # --- Новые головы для действий ---
        # 1. Направление (3 класса: например, лонг, шорт, холд)
        self.actor_direction = nn.Linear(128, 3)

        # 2. Размер позиции (два новых линейных слоя, которые будут выдавать «сырые» параметры для Beta‑распределения)
        self.actor_position_alpha = nn.Linear(128, 1)
        self.actor_position_beta = nn.Linear(128, 1)

        # 3. Плечо (дискретное, 10 вариантов)
        self.actor_leverage = nn.Linear(128, 10)
        # ------------------------------------


        # Полносвязные слои для критика
        self.critic_fc = nn.Linear(256, 128)
        self.critic_out = nn.Linear(128, 1)

    def forward(self, x):
        # x имеет форму (batch_size, sequence_length, num_features)
        batch_size, sequence_length, num_features = x.size()

        # Сверточные слои
        x = x.permute(0, 2, 1)  # Перестановка для Conv1d:  x: torch.Size([1, 54, 60]); вход должен быть (batch_size, num_features, sequence_length)
        x = F.leaky_relu(self.bn1(self.conv1(x)))
        x = F.leaky_relu(self.bn2(self.conv2(x)))
        x = self.maxpool(x)  # Уменьшаем последовательность в 2 раза и извлекает важные признаки.

        # LSTM слой
        x = x.permute(0, 2, 1)  # Перестановка обратно для LSTM:   x: torch.Size([1, 30, 128]); вход должен быть (batch_size, sequence_length, num_features)
        lstm_out, _ = self.lstm(x)  # Выходы для всех временных шагов lstm_out: torch.Size([1, 30, 256])

        # # Актёр: обрабатываем всю последовательность
        # actor_out = F.leaky_relu(self.actor_fc(lstm_out))  # actor_out: torch.Size([1, 30, 128])  (batch_size, sequence_length, 128)
        #
        # mu = self.actor_out_mu(actor_out)  # mu: torch.Size([1, 30, 2]) (batch_size, sequence_length, 2)
        # # Это “лучшее предположение” агента о том, какое действие нужно предпринять в текущем состоянии.
        # # Со временем mu становится всё более точным благодаря обучению через обратное распространение ошибки (backpropagation).
        #
        # # Почему это нужно в PPO?
        # # PPO использует вероятностную политику (стохастическую), а не детерминированную.
        # # Логарифм стандартного отклонения, обучаемый параметр. Он показывает, насколько уверенным агент считает свои действия.
        # # Это позволяет агенту исследовать среду, не застревая в локальных оптимумах.
        # # Во время обучения агент регулирует log_std, обучаясь балансировать между исследованием и эксплуатацией.
        # # Большое значение log_std → Агент не уверен, поведение более случайное (исследование среды).
        # # Малое значение log_std → Агент более уверен (эксплуатация лучших действий).
        # #
        # # Почему это работает?
        # # В начале обучения std велико, потому что агент ничего не знает о среде. Он активно пробует разные действия.
        # # С течением времени, когда агент находит оптимальные действия, std уменьшается, и mu становится точным, фокусируясь на “лучшем действии”.
        # #
        # # Как помогает обратное распространение?
        # # Когда агент совершает действие, система оценивает, было ли оно правильным с точки зрения функции награды.
        # # Если действие было плохим: mu корректируется в сторону лучших действий.
        # # Если действие было хорошим: std уменьшается, делая действия более детерминированными.
        # log_std = torch.clamp(self.actor_out_log_std, min=-2, max=2)   # log_std: torch.Size([1, 2])
        # log_std_expanded = log_std.expand(mu.shape)     # log_std_expanded: torch.Size([1, 30, 2])
        # # Для корректного вычисления стандартного отклонения (std) на каждом временном шаге и для каждого батча.
        # # Расширение log_std позволяет применить одинаковые значения к каждому элементу последовательности.
        # std = torch.exp(log_std_expanded)    # std(Стандартное отклонение распределения): torch.Size([1, 30, 2])
        # std = torch.clamp_min(std, 1e-4)  # Обеспечиваем, чтобы std не был слишком маленьким
        #
        # if torch.isnan(mu).any() or torch.isnan(std).any():
        #     print(f"NaN detected in forward(): mu={mu}, std={std}")
        #     raise ValueError("NaN detected in forward()")

        # Актёр: берём только последний временной шаг
        actor_features = F.leaky_relu(self.actor_fc(lstm_out[:, -1, :]))  # (B, 128)

        # Голова 1: Направление (дискретное, 3 класса)
        direction_logits = self.actor_direction(actor_features)  # (B, 3)

        # Голова 2: Размер позиции через Beta‑распределение
        raw_alpha = self.actor_position_alpha(actor_features)  # (B,1)
        raw_beta = self.actor_position_beta(actor_features)  # (B,1)
        position_alpha = F.softplus(raw_alpha) + 1e-5  # гарантируем, что α > 0
        position_beta = F.softplus(raw_beta) + 1e-5  # гарантируем, что β > 0

        # Голова 3: Плечо (дискретное, 10 вариантов)
        leverage_logits = self.actor_leverage(actor_features)  # (B, 10)


        # Критик: обрабатываем всю последовательность
        critic_out = F.leaky_relu(self.critic_fc(lstm_out))  # critic_out: torch.Size([1, 30, 128]); (batch_size, sequence_length, 128)
        state_value = self.critic_out(critic_out)  # state_value: torch.Size([1, 30, 1]); (batch_size, sequence_length, 1)

        # return mu, std, state_value

        # Возвращаем словарь с выходами актёра и критика
        return {
            "direction_logits": direction_logits,    # для категориального распределения
            "position_params": (position_alpha, position_beta),     # для Beta
            "leverage_logits": leverage_logits,        # для категориального распределения
            "value": state_value                       # оценка состояния критиком
        }

# Класс для управления обучением агента
class PPOAgent:
    def __init__(self, input_dim, sequence_length):
        self.policy = TradingAgent(input_dim, sequence_length)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LEARNING_RATE)
        self.policy_old = TradingAgent(input_dim, sequence_length)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.memory = []    # Списки для хранения переходов

    def select_action(self, state):
        """
        Возвращает:
          action – список из 3 элементов: [direction (int), position (float), leverage (int)]
          action_logprob – суммарный log_prob (torch.Tensor размера (1,))
        """
        with torch.no_grad():
            output = self.policy_old(state)

            # Доступ к выходам:
            direction_logits = output["direction_logits"]   # (B,3)
            position_alpha, position_beta = output["position_params"]   # (B,1) each
            leverage_logits = output["leverage_logits"]     # (B,10)

            # Создаём распределения для каждой головы:
            direction_dist = Categorical(logits=direction_logits)
            position_dist = Beta(position_alpha, position_beta)
            leverage_dist = Categorical(logits=leverage_logits)

            # Семплируем действия
            direction_action = direction_dist.sample()  # (B,)
            position_action = position_dist.sample()    # (B,1) – гарантированно в [0,1]
            leverage_action = leverage_dist.sample()    # (B,)

            # Вычисляем log_prob для каждой части
            direction_logprob = direction_dist.log_prob(direction_action).unsqueeze(-1)  # (B,1)
            position_logprob = position_dist.log_prob(position_action)  # (B,1)
            leverage_logprob = leverage_dist.log_prob(leverage_action).unsqueeze(-1)  # (B,1)

            # Суммируем log_prob'ы для общей вероятности действия
            action_logprob = direction_logprob + position_logprob + leverage_logprob  # (B,1)

            # Собираем итоговое действие. Приводим к нужным типам: дискретные значения для direction и leverage,
            # а для позиции оставляем как число с плавающей точкой.
            action = [direction_action.item(), position_action.item(), leverage_action.item()]

        return action, action_logprob

    def store_transition(self, transition):
        self.memory.append(transition)

    def update(self):
        if 'actor_loss' not in metrics:
            metrics['actor_loss'] = []
        if 'critic_loss' not in metrics:
            metrics['critic_loss'] = []
        if 'entropy_loss' not in metrics:
            metrics['entropy_loss'] = []
        if 'rewards' not in metrics:
            metrics['rewards'] = []

        states = torch.cat([t['state'] for t in self.memory], dim=0)
        actions = torch.stack([t['action'] for t in self.memory], dim=0)  # (B, 3)
        rewards = torch.tensor([t['reward'] for t in self.memory],
                               dtype=torch.float32)  # (B) -- не добавляем .unsqueeze(1)
        old_logprobs = torch.stack([t['logprob'] for t in self.memory], dim=0).squeeze(
            -1)  # (B) тоже убираем одну размерность
        dones = torch.tensor([t['done'] for t in self.memory], dtype=torch.float32)  # (B)

        print(f"State shape before forward: {states.shape}")

        # ---- Расчёт GAE ----
        with torch.no_grad():
            out = self.policy(states)
            # Берем последний временной шаг критика: (B, T, 1)->(B,1)->(B)
            state_values = out["value"][:, -1, :].squeeze(-1)  # (B)
            # Добавляем нулевой элемент
            state_values = torch.cat([state_values, torch.zeros(1, device=state_values.device)], dim=0)  # (B+1,)

        returns = []
        advantages = []
        gae = 0.0
        for i in reversed(range(len(rewards))):
            delta = rewards[i] + GAMMA * state_values[i + 1] * (1 - dones[i]) - state_values[i]
            gae = delta + GAMMA * LAMBDA_GAE * (1 - dones[i]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + state_values[i])

        advantages = torch.stack(advantages)  # (B)
        returns = torch.stack(returns)  # (B)

        # Нормируем преимущества (B)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)

        # ---- Обновление политики ----
        for _ in range(K_EPOCH):
            out = self.policy(states)

            direction_logits = out["direction_logits"]  # (B,3)
            position_alpha, position_beta = out["position_params"]  # (B,1) each
            leverage_logits = out["leverage_logits"]  # (B,10)

            value_all = out["value"]  # (B,T,1)
            value_last = value_all[:, -1, :].squeeze(-1)  # (B)

            # Распределения
            direction_dist = Categorical(logits=direction_logits)
            position_dist = Beta(position_alpha, position_beta)
            leverage_dist = Categorical(logits=leverage_logits)

            # Извлекаем действия
            direction_actions = actions[:, 0].long()  # (B,)
            position_actions = actions[:, 1].unsqueeze(-1)  # (B,1)
            leverage_actions = actions[:, 2].long()  # (B,)

            # Новые log_probs (B,1) ⇒ переведём в (B)
            new_logprob_dir = direction_dist.log_prob(direction_actions)
            new_logprob_pos = position_dist.log_prob(position_actions).squeeze(-1)     # position_actions берутся из сохранённых переходов (их индекс остаётся тот же: actions[:, 1])
            new_logprob_lev = leverage_dist.log_prob(leverage_actions)

            new_logprobs = new_logprob_dir + new_logprob_pos + new_logprob_lev  # (B,)
            # old_logprobs у нас (B), без лишней размерности

            # Энтропия
            ent_dir = direction_dist.entropy()  # (B,)
            ent_pos = position_dist.entropy().squeeze(-1)  # (B,)
            ent_lev = leverage_dist.entropy()  # (B,)
            entropy = ent_dir + ent_pos + ent_lev  # (B,)

            # ratios (B) = exp( new_logprobs(B) - old_logprobs(B) )
            ratios = torch.exp(new_logprobs - old_logprobs.detach())  # (B,)

            # advantages (B)
            surr1 = ratios * advantages  # (B,)
            surr2 = torch.clamp(ratios, 1 - EPS_CLIP, 1 + EPS_CLIP) * advantages  # (B,)
            actor_loss = -torch.min(surr1, surr2).mean()

            # critic_loss: value_last(B) vs returns(B)
            critic_loss = F.mse_loss(value_last, returns)

            loss = actor_loss + K_critic_loss * critic_loss + K_entropy_loss * entropy.mean()

            metrics['actor_loss'].append(actor_loss.item())
            metrics['critic_loss'].append(critic_loss.item())
            metrics['entropy_loss'].append(entropy.mean().item())

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.memory = []


if __name__ == "__main__":
    folder_with_csv = "/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/"
    file_list = sorted(glob.glob(os.path.join(folder_with_csv, "*.csv")))

    best_avg_reward = -999999  # для отслеживания лучшей средней награды
    global_epoch = 0  # сквозной счётчик эпох по всем файлам
    agent = None  # Пока не создан

    for file_idx, csv_file in enumerate(file_list, start=1):

        # Пропускайем файлы, которые короче длины до нормализации + немного шагов
        original_length = len(pd.read_csv(csv_file))
        if original_length < MIN_DATA_LENGTH:
            logging.info(f"Файл {csv_file} пропущен (слишком короткий).")
            continue

        # Инициализация среды для каждого файла
        print(f"=====   Обучение на файле: {csv_file}   =====")
        print(f"Длина файла с абсолютными значениями: {original_length}")

        env = TradingEnv(csv_file)
        state = env.reset()

        sequence_length = state.shape[0]  # Длина последовательности
        input_dim = state.shape[1]  # Размер данных на один временной шаг

        # Если агент ещё не создан, создаём на основании этого файла
        if agent is None:
            agent = PPOAgent(input_dim, sequence_length)

        # Запуск обучения на N эпох по ОДНОМУ файлу
        for local_epoch in range(NUM_EPOCHS_PER_FILE):
            global_epoch += 1
            state = env.reset()     # Сбрасываем окружение
            done = False
            rollout_steps = 0

            metrics.clear()     # Сбрасываем метрики (actor_loss, critic_loss, entropy_loss, ... )

            total_rewards = 0.0
            total_steps = 0
            min_balance = float('inf')  # Для минимального баланса
            max_balance = float('-inf')  # Для максимального баланса

            # Проходим один эпизод (до done=True)
            while not done:
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                action, action_logprob = agent.select_action(state_tensor)

                next_state, reward, done, info = env.step(action)
                balance = info["Balance"]  # Получаем текущий баланс

                # Обновляем минимальный и максимальный баланс
                min_balance = min(min_balance, balance)
                max_balance = max(max_balance, balance)

                total_rewards += reward
                total_steps += 1

                agent.store_transition({
                    'state': state_tensor,
                    'action': torch.FloatTensor(action),
                    'reward': reward,
                    'logprob': action_logprob,
                    'done': done
                })

                rollout_steps += 1
                if rollout_steps >= ROLLOUT_LENGTH or done:
                    if len(agent.memory) >= MIN_ROLLOUT_LENGTH:
                        agent.update()
                    rollout_steps = 0  # Сбрасываем счётчик, т.к. мы очистили memory внутри agent.update()

                state = next_state

            # Когда эпизод завершился, вызываем agent.update()
            # agent.update()

            # Считаем среднюю награду за шаг
            avg_reward_this_epoch = (total_rewards / total_steps) if total_steps > 0 else 0.0

            # Агрегация метрик после обновления:
            avg_actor_loss = np.mean(metrics['actor_loss']) if metrics['actor_loss'] else 0.0
            avg_critic_loss = np.mean(metrics['critic_loss']) if metrics['critic_loss'] else 0.0
            avg_entropy_loss = np.mean(metrics['entropy_loss']) if metrics['entropy_loss'] else 0.0

            # Логируем
            logging.info(
                f"[File {file_idx}/{len(file_list)} | {csv_file}, length: {original_length} ] "
                f"Global Epoch {global_epoch} | Avg Actor Loss: {avg_actor_loss:.4f}, "
                f"Avg Critic Loss: {avg_critic_loss:.4f}, "
                f"Avg Entropy: {avg_entropy_loss:.4f}, "
                f"Total Reward: {total_rewards:.4f}, "
                f"Avg Reward/Step: {avg_reward_this_epoch:.4f}, "
                f"Min Balance: {min_balance:.2f}, Max Balance: {max_balance:.2f}"
            )

            writer.add_scalar('Loss/Avg Actor Loss', avg_actor_loss, global_epoch)
            writer.add_scalar('Loss/Avg Critic Loss', avg_critic_loss, global_epoch)
            writer.add_scalar('Loss/Avg Entropy Loss', avg_entropy_loss, global_epoch)
            writer.add_scalar('Reward/Total Reward', total_rewards, global_epoch)
            writer.add_scalar('Reward/Avg Reward per Step', avg_reward_this_epoch, global_epoch)
            writer.add_scalar('Balance/Min Balance', min_balance, global_epoch)
            writer.add_scalar('Balance/Max Balance', max_balance, global_epoch)

            print(
                f"Global Epoch {global_epoch} | Avg Actor Loss: {avg_actor_loss:.4f}, "
                f"Avg Critic Loss: {avg_critic_loss:.4f}, Entropy: {avg_entropy_loss:.4f}, "
                f"Avg Reward/Step: {avg_reward_this_epoch:.4f}"
            )

            # Проверяем, не побили ли мы рекорд по средней награде
            if avg_reward_this_epoch > best_avg_reward:
                best_avg_reward = avg_reward_this_epoch
                torch.save(agent.policy.state_dict(), "best_model.pth")     # Сохраняем как новую "best_model"
                print(f">>> New best model saved (Avg reward = {best_avg_reward:.4f}) <<<")

            # Сохранение чекпоинтов каждые N эпох
            if global_epoch % CHECKPOINT_FREQ == 0:
                checkpoint_path = f"checkpoint_epoch_{global_epoch}.pth"
                torch.save(agent.policy.state_dict(), checkpoint_path)
                print(f"Checkpoint saved: {checkpoint_path}")

    # По завершении цикла по файлам (или если все короткие — agent останется None)
    if agent is not None:
        torch.save(agent.policy.state_dict(), "final_model.pth")
        print(f"=== All files processed. Final model saved. ===")
    else:
        print("Все файлы были слишком короткие, агент так и не был создан.")
    writer.close()  # Закрываем writer даже в случае отсутствия обучения

