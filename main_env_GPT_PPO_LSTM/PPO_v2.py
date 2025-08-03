# agent.py

from environment_v7 import TradingEnv

# Импорт необходимых библиотек
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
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
    filename="training_PPO_моя_asymmetric_clipping_Все_стокс.log",  # Если хотите писать в файл. Уберите параметр, если выводить в консоль.
    filemode="w",  # Перезапись файла на каждой итерации
)
logger = logging.getLogger()

# Для хранения метрик
metrics = collections.defaultdict(list)


# Гиперпараметры
LEARNING_RATE = 5e-5   # ключевой параметр скорости сходимости
GAMMA = 0.99  # помогает учитывать долгосрочные последствия своих действий
EPS_CLIP = 0.1  # скорость изменений политики
K_EPOCH = 2
LAMBDA_GAE = 0.95


K_entropy_loss = 0.05   # Больше - Агент будет дольше искать новые действия вместо зажатой политики.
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

        # Полносвязные слои для актёра
        self.actor_fc = nn.Linear(256, 128)
        self.actor_out_mu = nn.Linear(128, 2)   # Выходы для mu: trade_volume и leverage
        self.actor_out_log_std = nn.Parameter(torch.zeros(1, 2))    # Обучаемый параметр лог-стандартного отклонения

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

        # Актёр: обрабатываем всю последовательность
        actor_out = F.leaky_relu(self.actor_fc(lstm_out))  # actor_out: torch.Size([1, 30, 128])  (batch_size, sequence_length, 128)

        mu = self.actor_out_mu(actor_out)  # mu: torch.Size([1, 30, 2]) (batch_size, sequence_length, 2)
        # Это “лучшее предположение” агента о том, какое действие нужно предпринять в текущем состоянии.
        # Со временем mu становится всё более точным благодаря обучению через обратное распространение ошибки (backpropagation).

        # Почему это нужно в PPO?
        # PPO использует вероятностную политику (стохастическую), а не детерминированную.
        # Логарифм стандартного отклонения, обучаемый параметр. Он показывает, насколько уверенным агент считает свои действия.
        # Это позволяет агенту исследовать среду, не застревая в локальных оптимумах.
        # Во время обучения агент регулирует log_std, обучаясь балансировать между исследованием и эксплуатацией.
        # Большое значение log_std → Агент не уверен, поведение более случайное (исследование среды).
        # Малое значение log_std → Агент более уверен (эксплуатация лучших действий).
        #
        # Почему это работает?
        # В начале обучения std велико, потому что агент ничего не знает о среде. Он активно пробует разные действия.
        # С течением времени, когда агент находит оптимальные действия, std уменьшается, и mu становится точным, фокусируясь на “лучшем действии”.
        #
        # Как помогает обратное распространение?
        # Когда агент совершает действие, система оценивает, было ли оно правильным с точки зрения функции награды.
        # Если действие было плохим: mu корректируется в сторону лучших действий.
        # Если действие было хорошим: std уменьшается, делая действия более детерминированными.
        log_std = torch.clamp(self.actor_out_log_std, min=-2, max=2)   # log_std: torch.Size([1, 2])
        log_std_expanded = log_std.expand(mu.shape)     # log_std_expanded: torch.Size([1, 30, 2])
        # Для корректного вычисления стандартного отклонения (std) на каждом временном шаге и для каждого батча.
        # Расширение log_std позволяет применить одинаковые значения к каждому элементу последовательности.
        std = torch.exp(log_std_expanded)    # std(Стандартное отклонение распределения): torch.Size([1, 30, 2])
        std = torch.clamp_min(std, 1e-4)  # Обеспечиваем, чтобы std не был слишком маленьким

        if torch.isnan(mu).any() or torch.isnan(std).any():
            print(f"NaN detected in forward(): mu={mu}, std={std}")
            raise ValueError("NaN detected in forward()")

        # Критик: обрабатываем всю последовательность
        critic_out = F.leaky_relu(self.critic_fc(lstm_out))  # critic_out: torch.Size([1, 30, 128]); (batch_size, sequence_length, 128)
        state_value = self.critic_out(critic_out)  # state_value: torch.Size([1, 30, 1]); (batch_size, sequence_length, 1)

        return mu, std, state_value


# Класс для управления обучением агента
class PPOAgent:
    def __init__(self, input_dim, sequence_length):
        self.policy = TradingAgent(input_dim, sequence_length)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LEARNING_RATE)
        self.policy_old = TradingAgent(input_dim, sequence_length)
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Списки для хранения переходов
        self.memory = []

    def select_action(self, state):
        """
        Возвращает:
          action.shape == (2,)   — действие для 2-мерного action space
          action_logprob.shape == (1,) — log_prob одного действия
        """
        with torch.no_grad():
            mu, std, _ = self.policy_old(state)
            # mu,std имеют форму torch.Size([1, 30, 2]); (B, T, 2).

        mu_last = mu[:, -1, :]  # (B, 2)
        std_last = std[:, -1, :]  # (B, 2)

        dist = Normal(mu_last, std_last)
        action = dist.sample()  # (B, 2), при B=1 -> (1,2)
        action_logprob = dist.log_prob(action).sum(dim=-1, keepdim=True)  # (B, 1)

        # Ограничиваем действия в диапазонах
        action[..., 0] = torch.clamp(action[..., 0], -1.0, 1.0)  # trade_volume
        action[..., 1] = torch.clamp(action[..., 1], 0.0, 1.0)  # leverage

        # Если у нас B=1 (одна среда), "схлопываем" batch размер
        action = action.squeeze(0)  # (2,)
        action_logprob = action_logprob.squeeze(0)  # (1,)

        return action.cpu().numpy(), action_logprob

    def store_transition(self, transition):
        self.memory.append(transition)

    def update(self):

        # Проверка на существование метрик
        if 'actor_loss' not in metrics:
            metrics['actor_loss'] = []
        if 'critic_loss' not in metrics:
            metrics['critic_loss'] = []
        if 'entropy_loss' not in metrics:
            metrics['entropy_loss'] = []
        if 'rewards' not in metrics:
            metrics['rewards'] = []



        # Стохастическое обучение (Мини-батчи)
        # Обновления происходят через мини-батчи из памяти агента.
        # Как это помогает?
        # 	•	Мини-батчи уменьшают перекос данных и позволяют агенту избежать переобучения на одной траектории.
        # Сбор данных из памяти
        states = torch.cat([t['state'] for t in self.memory], dim=0)
        # Если каждый state.shape == (1, sequence_length, input_dim),
        # то здесь получится (B, sequence_length, input_dim).

        # ВАЖНО: вместо torch.cat(...) используем torch.stack(...),
        # т.к. каждый t['action'] имеет shape (2,). После stack -> (B, 2)
        actions = torch.stack([t['action'] for t in self.memory], dim=0)
        # (B, 2)

        rewards = torch.tensor([t['reward'] for t in self.memory], dtype=torch.float32).unsqueeze(1)
        # (B, 1)

        # Аналогично, stack для log_probs:
        # каждый t['logprob'] имеет shape (1,). После stack -> (B, 1)
        old_logprobs = torch.stack([t['logprob'] for t in self.memory], dim=0)
        # (B, 1)

        dones = torch.tensor([t['done'] for t in self.memory], dtype=torch.float32).unsqueeze(1)
        # (B, 1)

        print(f"State shape before forward: {states.shape}")
        # Теперь actions.shape = (B,2)
        # old_logprobs.shape = (B,1)




        # Вычисление возвратов и преимуществ с использованием GAE (Обобщённая оценка преимущества)
        # Почему это работает?
        # 	•	GAE разглаживает обновления, избегая шумных оценок награды.
        # 	•	Это помогает сохранять стабильные улучшения, уменьшая влияние локальных минимумов.
        with torch.no_grad():
            _, _, state_values = self.policy(states)
            # state_values.shape = (B, T, 1)
            state_values = state_values[:, -1, :]  # (B, 1)
            state_values = state_values.squeeze(-1)  # (B,)
            state_values = torch.cat([
                state_values,
                torch.zeros(1, device=state_values.device)
            ], dim=0)

        # Нормализация наград перед расчетом возвратов
        # rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

        returns = []
        advantages = []
        gae = 0
        for i in reversed(range(len(rewards))):  # len(rewards) = B
            delta = rewards[i] + GAMMA * state_values[i + 1] * (1 - dones[i]) - state_values[i]
            gae = delta + GAMMA * LAMBDA_GAE * (1 - dones[i]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + state_values[i])

        advantages = torch.stack(advantages)
        returns = torch.stack(returns)

        # Нормализация преимуществ
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)

        # Обновление политики
        for _ in range(K_EPOCH):
            # Получаем новые параметры распределения и значения
            mu, std, state_values = self.policy(states)
            mu = mu[:, -1, :]  # (B, 2)
            std = std[:, -1, :]  # (B, 2)

            dist = Normal(mu, std)
            new_logprobs = dist.log_prob(actions).sum(dim=-1, keepdim=True)     # actions.shape должно быть (B, 2)

            entropy = dist.entropy().sum(dim=-1, keepdim=True)      # Энтропийная регуляризация (Исследование в награде)
            # Агент добавляет энтропию распределения действий в функцию потерь
            #
            # Почему это важно?
            # 	•	Энтропия измеряет неопределённость агента.
            # 	•	Если агент становится слишком уверенным в своих действиях, энтропийный штраф заставляет его сохранять исследовательское поведение.


            # Основной механизм PPO — ограничение изменений политики:
            # Как это помогает?
            # 	•	Агент ограничивает слишком резкие изменения политики с помощью EPS_CLIP.
            # 	•	Это защищает от разрушения политики, что помогает избегать локальных минимумов.
            ratios = torch.exp(new_logprobs - old_logprobs.detach())    # Вычисление отношений вероятностей

            # Вычисление потерь
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - EPS_CLIP, 1 + EPS_CLIP) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            # Добавляем:
            state_values = state_values[:, -1, :]  # (B, 1), если ещё не "схлопнули" выше.
            # ЛИБО если вы уже "схлопнули" вместе с mu,std, делаете сразу:
            # state_values = state_values.squeeze(-1)  # (B,)
            # возвращая returns.shape = (B,). Тогда используйте .view(-1) в MSE.

            critic_loss = F.mse_loss(state_values.view(-1, 1), returns)
            # entropy_loss = -0.05 * entropy.mean()
            # loss = actor_loss + K_critic_loss * critic_loss + K_entropy_loss * entropy_loss


            # тест
            entropy_loss = entropy.mean()
            loss = actor_loss + K_critic_loss * critic_loss + K_entropy_loss * entropy.mean()
            # Поначалу энтропия может быть (2D действия) > 1.
            # Но если энтропия стремится к 0, значит политика становится жёстко детерминированной.
            # Если она слишком быстро убывает, нужно увеличить K_entropy_loss.

            # Добавление метрик в логирование
            metrics['actor_loss'].append(actor_loss.item())
            metrics['critic_loss'].append(critic_loss.item())
            metrics['entropy_loss'].append(entropy_loss.item())

            # Вывод значений потерь каждой K_EPOCH
            # print(
            #     f"Actor loss: {actor_loss.item()}, Critic loss: {critic_loss.item()}, Entropy loss: {entropy_loss.item()}")


            # Ограничение градиентов
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)

            # Оптимизация, не трогать
            self.optimizer.zero_grad()

            loss.backward()
            self.optimizer.step()

        # Обновляем старую политику
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Очищаем память
        self.memory = []


# if __name__ == "__main__":
#     from environment_v7 import TradingEnv
#
#     # Инициализация среды
#     env = TradingEnv('/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/aaba.us_norm.csv')
#     state = env.reset()
#
#     sequence_length = state.shape[0]  # Длина последовательности
#     input_dim = state.shape[1]  # Размер данных на один временной шаг
#
#     agent = PPOAgent(input_dim, sequence_length)
#
#     # Параметры
#     num_epochs = 10
#     global_step = 0  # Для отслеживания общего количества шагов
#
#     # Определение количества шагов
#     total_steps = len(state)  # Используем начальное состояние для определения длины данных
#
#
#     for epoch in range(num_epochs):
#         state = env.reset()
#         done = False
#
#         # Сбрасываем метрики
#         metrics.clear()
#         total_rewards = 0
#
#         while not done:
#
#
#             # 1) Преобразуем текущее состояние в тензор (1, T, input_dim)
#             state_tensor = torch.FloatTensor(state).unsqueeze(0)
#
#             # 2) Вызываем select_action у агента
#             action, action_logprob = agent.select_action(state_tensor)
#             # Теперь:
#             #   action.shape -> (2,)
#             #   action_logprob.shape -> (1,)
#
#             # 3) Делаем шаг в среде, передавая действие
#             next_state, reward, done, _ = env.step(action)
#             total_rewards += reward
#
#             # 4) Сохраняем переход в память
#             agent.store_transition({
#                 'state': state_tensor,  # (1, T, input_dim)
#                 'action': torch.FloatTensor(action),  # (2,)
#                 'reward': reward,
#                 'logprob': action_logprob,  # (1,)
#                 'done': done
#             })
#
#             # 5) Обновляем состояние
#             state = next_state
#             global_step += 1
#
#             # Если эпизод закончился, запускаем обновление агента
#             if done:
#
#                 '''
#                 логи одной эпохи должны выглядеть вот так:
#                 2025-01-05 23:14:45,914 - Epoch: 1
#                 Actor Loss: 2.2323 | Critic Loss: 3465.7652 | Entropy: -0.1419
#                 Total Reward: -105.6404
#                 Actor Gradient Norm: 0.1234 | Critic Gradient Norm: 1.2345
#                 KL Divergence: 0.0123 | Clipped Updates Ratio: 15.23%
#                 Avg Advantage: 0.2345 | Avg Episode Length: 45.3
#                 Learning Rate: 0.0003 | Gamma: 0.99 | Lambda: 0.95
#                 '''
#
#                 agent.update()
#
#                 # Агрегация метрик после обновления
#                 avg_actor_loss = np.mean(metrics['actor_loss']) if metrics['actor_loss'] else 0.0
#                 avg_critic_loss = np.mean(metrics['critic_loss']) if metrics['critic_loss'] else 0.0
#                 avg_entropy_loss = np.mean(metrics['entropy_loss']) if metrics['entropy_loss'] else 0.0
#
#                 # Логирование итоговых значений
#                 logging.info(
#                     f"Epoch {epoch + 1} | Avg Actor Loss: {avg_actor_loss:.4f}, "
#                     f"Avg Critic Loss: {avg_critic_loss:.4f}, "
#                     f"Avg Entropy: {avg_entropy_loss:.4f}, "
#                     f"Total Rewards: {total_rewards:.4f}"
#                 )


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

                state = next_state

            # Когда эпизод завершился, вызываем agent.update()
            agent.update()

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

            # 3) Проверяем, не побили ли мы рекорд по средней награде
            if avg_reward_this_epoch > best_avg_reward:
                best_avg_reward = avg_reward_this_epoch
                # Сохраняем как новую "best_model"
                torch.save(agent.policy.state_dict(), "best_model.pth")
                print(f">>> New best model saved (Avg reward = {best_avg_reward:.4f}) <<<")

            # 4) Сохранение чекпоинтов каждые N эпох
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

