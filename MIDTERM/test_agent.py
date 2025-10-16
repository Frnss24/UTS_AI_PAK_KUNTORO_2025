from rocket_env import SimpleRocketEnv
from stable_baselines3 import DQN

# Path ke model DQN yang sudah dilatih
MODEL_PATH = "models/dqn_large_network_model_500000.zip"

# 1. Muat model
model = DQN.load(MODEL_PATH)

# 2. Buat environment dengan mode render 'human' agar bisa dilihat
env = SimpleRocketEnv(render_mode='human')

# 3. Jalankan beberapa episode untuk pengujian
episodes = 5

for ep in range(episodes):
    obs, _ = env.reset()
    done = False
    episode_reward = 0

    while not done:
        # Prediksi aksi terbaik (deterministik: tidak ada eksplorasi acak)
        action, _ = model.predict(obs, deterministic=True)

        # Lakukan aksi di environment
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        episode_reward += reward

        # Render simulasi ke layar
        env.render()

    print(f"Episode {ep + 1}: Total Reward = {episode_reward:.2f}")

# Tutup environment
env.close()
