from environment_PPO_v5 import TradingEnv

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.models import Model
import pandas as pd

# Подготовка данных и конфигурации
df = pd.read_csv('/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/aaba.us_norm.csv')

# Создание экземпляра среды
env = TradingEnv(df)

class PPOAgent:
    def __init__(self, initial_state, action_shape):
        self.input_shape = initial_state.shape      # Автоматическое определение размерности входных данных
        self.action_shape = action_shape        # Определение выходных
        self.learning_rate = 0.001
        self.gamma = 0.99
        self.clip_epsilon = 0.2
        self.actor_model = self.build_actor_model()
        self.critic_model = self.build_critic_model()
        self.optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=self.learning_rate)

    def build_actor_model(self):
        inputs = Input(shape=self.input_shape)
        x = LSTM(128, return_sequences=True)(inputs)
        x = LSTM(64)(x)
        out_actions = Dense(2, activation='tanh')(x)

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
        print(f"State shape inside policy method: {state.shape}")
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
            probs_for_actions = tf.reduce_sum(actions * probs, axis=1)  # probabilities for taken actions

            # Getting the value predictions
            values = self.critic_model(states)
            values = tf.squeeze(values)

            # Computing the critic loss
            critic_loss = tf.reduce_mean(tf.math.square(values - td_targets))

            # Computing the actor loss
            old_probs_for_actions = tf.reduce_sum(actions * probs.numpy(), axis=1)
            ratio = probs_for_actions / old_probs_for_actions
            surr1 = ratio * advantages
            surr2 = tf.clip_by_value(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            actor_loss = -tf.reduce_mean(tf.minimum(surr1, surr2))

            # Computing the total loss
            total_loss = 0.5 * critic_loss + actor_loss - 0.001 * tf.reduce_mean(tf.math.log(probs_for_actions + 1e-10))

        # Getting the gradients
        grads = tape.gradient(total_loss, self.actor_model.trainable_variables + self.critic_model.trainable_variables)

        # Applying the gradients
        self.optimizer.apply_gradients(
            zip(grads, self.actor_model.trainable_variables + self.critic_model.trainable_variables))

        return total_loss


# Test the PPOAgent
initial_state = env.reset()
agent = PPOAgent(initial_state, len(env.action_space.shape))

print(agent.actor_model.summary())
print(agent.critic_model.summary())


def collect_data(env, agent, steps=1000):
    states = []
    actions = []
    rewards = []
    next_states = []
    dones = []

    state = env.reset()
    print("Initial State type:", type(state))
    print("Initial State content:", state)

    for _ in range(steps):
        assert state.shape == (120, 54), f"Unexpected state shape: {state.shape}"

        state_array_reshaped = state.reshape(1, *state.shape)
        print("\nCurrent step:", _)
        print("State shape after reshape:", state_array_reshaped.shape)

        action = agent.policy(state_array_reshaped)
        action = np.squeeze(action)  # Преобразование (1, 2) в (2,)
        print("Chosen action:", action)

        next_step_state, reward, done, info = env.step(action)
        print(f"Next state shape inside collect_data: {next_step_state.shape}")

        states.append(state)
        actions.append(action)
        rewards.append(reward)
        next_states.append(next_step_state)
        dones.append(done)

        state = next_step_state
        if done:
            print("Environment returned 'done'. Resetting environment.")
            state = env.reset()

    return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)


def train_agent(agent, env, epochs=100, steps_per_epoch=5000):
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
        env.save_training_data("training_data.csv")

# Обучаем агента
train_agent(agent, env)

