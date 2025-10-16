import os
from rocket_env import SimpleRocketEnv
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

# Buat direktori untuk menyimpan log dan model
log_dir = "logs/"
model_dir = "models/"
os.makedirs(log_dir, exist_ok=True)
os.makedirs(model_dir, exist_ok=True)

# 1. Inisialisasi Lingkungan
# Kita nonaktifkan render_mode ('human') saat pelatihan agar berjalan lebih cepat.
# render_mode=None
env = SimpleRocketEnv(render_mode=None) 
env = Monitor(env, log_dir) # Wrapper untuk memonitor reward
env = DummyVecEnv([lambda: env]) # Vectorize environment

# 2. Definisikan Model DQN
# 'MlpPolicy' adalah arsitektur jaringan saraf default (Multi-Layer Perceptron).
# Kita aktifkan tensorboard_log untuk memvisualisasikan proses belajar.
# verbose=1 akan menampilkan progress pelatihan di terminal.
model = DQN(
    'MlpPolicy', 
    env, 
    verbose=1, 
    tensorboard_log=log_dir,
    learning_rate=0.0005,
    buffer_size=100000,
    learning_starts=1000,
    batch_size=64,
    gamma=0.99,
    tau=1.0,
    train_freq=4,
    gradient_steps=1,
    target_update_interval=500,
    exploration_fraction=0.5,
    exploration_final_eps=0.05
)

# 3. Latih Model
# total_timesteps adalah jumlah langkah simulasi yang akan dijalankan.
# 200,000 adalah titik awal yang baik. Anda bisa menaikkannya untuk hasil yang lebih baik.
TIMESTEPS = 500000
model.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False, tb_log_name="DQN_baseline")

# 4. Simpan Model yang Sudah Dilatih
model.save(f"{model_dir}/dqn_rocket_model_{TIMESTEPS}")
print("--- Pelatihan Selesai ---")
print(f"Model disimpan di: {model_dir}/dqn_rocket_model_{TIMESTEPS}.zip")
print(f"Log TensorBoard disimpan di: {log_dir}")

env.close()