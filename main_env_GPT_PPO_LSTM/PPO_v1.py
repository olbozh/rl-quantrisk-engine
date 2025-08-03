# agent.py

# Импорт необходимых библиотек
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
import collections

import logging
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - Epoch: %(message)s",
    filename="training1.log",  # Если хотите писать в файл. Уберите параметр, если выводить в консоль.
    filemode="w",  # Перезапись файла на каждой итерации
)
logger = logging.getLogger()

# Для хранения метрик
metrics = collections.defaultdict(list)
# Инициализация TensorBoard
writer = SummaryWriter(log_dir="logs")


# Гиперпараметры
LEARNING_RATE = 1e-3   # ключевой параметр скорости сходимости
GAMMA = 0.99  # помогает учитывать долгосрочные последствия своих действий
EPS_CLIP = 0.2  # скорость изменений политики
K_EPOCH = 4
LAMBDA_GAE = 0.95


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
        x = x.permute(0, 2, 1)  # Перестановка для Conv1d: (batch_size, num_features, sequence_length)
        x = F.leaky_relu(self.bn1(self.conv1(x)))
        x = F.leaky_relu(self.bn2(self.conv2(x)))
        x = self.maxpool(x)  # Уменьшаем последовательность в 2 раза

        # LSTM слой (вход должен быть (batch_size, sequence_length, num_features))
        x = x.permute(0, 2, 1)  # Перестановка обратно для LSTM
        lstm_out, _ = self.lstm(x)  # Выходы для всех временных шагов (batch_size, sequence_length, hidden_dim)

        # Актёр: обрабатываем всю последовательность
        actor_out = F.leaky_relu(self.actor_fc(lstm_out))  # (batch_size, sequence_length, 128)
        mu = self.actor_out_mu(actor_out)  # (batch_size, sequence_length, 2)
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
        log_std = torch.clamp(self.actor_out_log_std, min=-10, max=2)
        log_std_expanded = log_std.expand(mu.shape)  # (B, T, 2)
        std = torch.exp(log_std_expanded)  # (B, T, 2)        # Стандартное отклонение распределения.
        # std = torch.clamp_min(std, 1e-6)  # Обеспечиваем, чтобы std не был слишком маленьким

        if torch.isnan(mu).any() or torch.isnan(std).any():
            print(f"NaN detected in forward(): mu={mu}, std={std}")
            raise ValueError("NaN detected in forward()")

        # Критик: обрабатываем всю последовательность
        critic_out = F.leaky_relu(self.critic_fc(lstm_out))  # (batch_size, sequence_length, 128)
        state_value = self.critic_out(critic_out)  # (batch_size, sequence_length, 1)



        # Добавь вывод значений перед созданием распределения Normal(mu, std):
        # print(f"mu: {mu}, std: {std}, state_values: {state_value}")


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
            # mu,std имеют форму (B, T, 2).
            # Если B=1 и T=sequence_length, то (1, sequence_length, 2).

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
            entropy_loss = -0.05 * entropy.mean()
            loss = actor_loss + 0.5 * critic_loss + 0.01 * entropy_loss

            # Добавление метрик в логирование
            metrics['actor_loss'].append(actor_loss.item())
            metrics['critic_loss'].append(critic_loss.item())
            metrics['entropy_loss'].append(entropy_loss.item())

            # Вывод значений потерь
            print(
                f"Actor loss: {actor_loss.item()}, Critic loss: {critic_loss.item()}, Entropy loss: {entropy_loss.item()}")


            # Ограничение градиентов
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)

            # Оптимизация, не трогать
            self.optimizer.zero_grad()




            # # что то он мне подсунул
            # loss = actor_loss + 0.5 * critic_loss + 0.01 * entropy_loss





            loss.backward()
            self.optimizer.step()

        # Обновляем старую политику
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Очищаем память
        self.memory = []


if __name__ == "__main__":
    from environment_v7 import TradingEnv

    # Инициализация среды
    env = TradingEnv('/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/aaba.us_norm.csv')
    state = env.reset()

    sequence_length = state.shape[0]  # Длина последовательности
    input_dim = state.shape[1]  # Размер данных на один временной шаг

    agent = PPOAgent(input_dim, sequence_length)

    # Параметры
    num_epochs = 100
    global_step = 0  # Для отслеживания общего количества шагов

    # Определение количества шагов
    total_steps = len(state)  # Используем начальное состояние для определения длины данных

    # # Инициализация метрик
    # metrics = {'actor_loss': [], 'critic_loss': [], 'entropy_loss': [], 'rewards': []}

    for epoch in range(num_epochs):
        state = env.reset()
        done = False

        # Сбрасываем метрики
        metrics.clear()
        total_reward = 0

        with tqdm(total=total_steps, desc=f"Epoch {epoch + 1}/{num_epochs}") as pbar:
            while not done:
                # 1) Преобразуем текущее состояние в тензор (1, T, input_dim)
                state_tensor = torch.FloatTensor(state).unsqueeze(0)

                # 2) Вызываем select_action у агента
                action, action_logprob = agent.select_action(state_tensor)
                # Теперь:
                #   action.shape -> (2,)
                #   action_logprob.shape -> (1,)

                # 3) Делаем шаг в среде, передавая действие
                next_state, reward, done, _ = env.step(action)
                total_reward += reward

                # 4) Сохраняем переход в память
                agent.store_transition({
                    'state': state_tensor,  # (1, T, input_dim)
                    'action': torch.FloatTensor(action),  # (2,)
                    'reward': reward,
                    'logprob': action_logprob,  # (1,)
                    'done': done
                })

                # 5) Обновляем состояние
                state = next_state
                global_step += 1

                # Если эпизод закончился, запускаем обновление агента
                if done:
                    agent.update()

                    # Агрегация метрик
                    avg_actor_loss = np.mean(metrics['actor_loss']) if metrics['actor_loss'] else 0.0
                    avg_critic_loss = np.mean(metrics['critic_loss']) if metrics['critic_loss'] else 0.0
                    avg_entropy_loss = np.mean(metrics['entropy_loss']) if metrics['entropy_loss'] else 0.0
                    total_rewards = total_reward

                    # Логирование метрик
                    logging.info(
                        f"Epoch {epoch + 1} | Actor Loss: {avg_actor_loss:.4f}, "
                        f"Critic Loss: {avg_critic_loss:.4f}, "
                        f"Entropy: {avg_entropy_loss:.4f}, "
                        f"Total Reward: {total_rewards:.4f}"
                    )

                    # Логирование в TensorBoard
                    writer.add_scalar("Reward/Total", total_rewards, epoch)
                    writer.add_scalar("Loss/Actor", avg_actor_loss, epoch)
                    writer.add_scalar("Loss/Critic", avg_critic_loss, epoch)
                    writer.add_scalar("Entropy", avg_entropy_loss, epoch)

                # Обновление прогресс-бара
                pbar.update(1)

    writer.close()
