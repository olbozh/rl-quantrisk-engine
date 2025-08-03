
from environment_PPO_v3 import TradingEnv,TradingEnvConfig

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.models import Model
import pandas as pd

# Подготовка данных и конфигурации
df = pd.read_csv('/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/aaba.us_norm.csv')
config = TradingEnvConfig()
data_folder = '/Users/olbozh/Ai_database/processing'  # Выберите папку, куда вы хотите сохранять данные во время обучения

# Создание экземпляра среды
env_instance = TradingEnv(df, config, data_folder)



class PPOAgent:
    def __init__(self, input_shape, action_shape, learning_rate=0.001, gamma=0.99, clip_epsilon=0.2):
        self.input_shape = input_shape
        self.action_shape = action_shape
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon

        self.actor_model = self.build_actor_model()
        self.critic_model = self.build_critic_model()
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)

    def build_actor_model(self):
        inputs = Input(shape=self.input_shape)
        x = LSTM(128, return_sequences=True)(inputs)
        x = LSTM(64)(x)
        out_actions = Dense(self.action_shape, activation='tanh')(x)

        model = Model(inputs=inputs, outputs=out_actions)
        return model

    def build_critic_model(self):
        inputs = Input(shape=self.input_shape)
        x = LSTM(128, return_sequences=True)(inputs)
        x = LSTM(64)(x)
        value = Dense(1)(x)

        model = Model(inputs=inputs, outputs=value)
        return model

    def policy(self, state):
        return self.actor_model.predict(state)

    def value(self, state):
        return self.critic_model.predict(state)

    def compute_advantage(self, rewards, values, next_values, dones):
        td_targets = rewards + self.gamma * next_values * (1 - dones)
        advantages = td_targets - values
        return advantages

    def train(self, states, actions, advantages, td_targets):
        with tf.GradientTape() as tape:
            # Predicting the probabilities of current state-action pairs
            probs = self.actor_model(states)
            old_probs = probs.numpy()
            probs = tf.reduce_sum(actions * probs, axis=1)

            # Getting the value predictions
            values = self.critic_model(states)
            values = tf.squeeze(values)

            # Computing the critic loss
            critic_loss = tf.reduce_mean(tf.math.square(values - td_targets))

            # Computing the actor loss
            ratio = probs / old_probs
            surr1 = ratio * advantages
            surr2 = tf.clip_by_value(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            actor_loss = -tf.reduce_mean(tf.minimum(surr1, surr2))

            # Computing the total loss
            total_loss = 0.5 * critic_loss + actor_loss - 0.001 * tf.reduce_mean(tf.math.log(probs + 1e-10))

        # Getting the gradients
        grads = tape.gradient(total_loss, self.actor_model.trainable_variables + self.critic_model.trainable_variables)

        # Applying the gradients
        self.optimizer.apply_gradients(
            zip(grads, self.actor_model.trainable_variables + self.critic_model.trainable_variables))

        return total_loss


# Test the PPOAgent
agent = PPOAgent((120, len(env_instance.observation_space.shape)), len(env_instance.action_space.shape))
print(agent.actor_model.summary())
print(agent.critic_model.summary())


def collect_data(env, agent, steps=1000):
    states = []
    actions = []
    rewards = []
    next_states = []
    dones = []

    state = env.reset()
    print("State type:", type(state))
    print("State content:", state)

    for _ in range(steps):
        action = agent.policy(np.expand_dims(state[0], axis=0))
        next_state, reward, done, _ = env.step(action)

        states.append(state)
        actions.append(action)
        rewards.append(reward)
        next_states.append(next_state)
        dones.append(done)

        state = next_state
        if done:
            state = env.reset()

    return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)


def train_agent(agent, env, epochs=10, steps_per_epoch=1000):
    for epoch in range(epochs):
        states, actions, rewards, next_states, dones = collect_data(env, agent, steps=steps_per_epoch)

        # Вычисляем преимущества и TD-цели
        values = agent.value(states)
        next_values = agent.value(next_states)
        advantages = agent.compute_advantage(rewards, values, next_values, dones)
        td_targets = rewards + agent.gamma * next_values

        # Обучаем агента
        agent.train(states, actions, advantages, td_targets)

        # Оцениваем производительность агента (можно добавить ваш метод оценки)
        total_reward = np.sum(rewards)
        print(f"Epoch: {epoch + 1}, Total Reward: {total_reward}")


# Создание агента PPO
input_shape = env_instance.observation_space.shape
action_shape = env_instance.action_space.shape[0]
# Replace the original line initializing the PPOAgent with:
agent = PPOAgent((120, len(env_instance.observation_space.shape)), len(env_instance.action_space.shape))
# Обучаем агента
train_agent(agent, env_instance)

