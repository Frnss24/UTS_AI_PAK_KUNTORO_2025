import os
from rocket_env import SimpleRocketEnv
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

# --- KONFIGURASI VARIAN ---
LOG_DIR = "logs/"
MODEL_DIR = "models/"
TB_LOG_NAME = "DQN_LargeNetwork"  # Nama log berbeda untuk perbandingan
MODEL_SAVE_NAME = "dqn_large_network_model" # Nama file model berbeda
TIMESTEPS_TO_TRAIN = 500000

# Buat direktori jika belum ada
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# 1. Inisialisasi Lingkungan (Sama seperti baseline)
env = SimpleRocketEnv(render_mode=None) 
env = Monitor(env, LOG_DIR)
env = DummyVecEnv([lambda: env])

# 2. Definisikan Model DQN (Varian Jaringan Besar)
#    PERBEDAAN UTAMA ADA DI SINI
#    Kita mendefinisikan arsitektur jaringan yang lebih besar.
policy_kwargs = dict(net_arch=[256, 256])

model = DQN(
    'MlpPolicy', 
    env, 
    policy_kwargs=policy_kwargs,  # Ini menggunakan arsitektur baru kita
    verbose=1, 
    tensorboard_log=LOG_DIR,
    learning_rate=0.0005,
    buffer_size=100000,
    learning_starts=1000,
    batch_size=64,
    gamma=0.99,
    exploration_fraction=0.5,
    exploration_final_eps=0.05
)

# 3. Latih Model Varian
print(f"--- Memulai Pelatihan Model Varian: {TB_LOG_NAME} ---")
model.learn(
    total_timesteps=TIMESTEPS_TO_TRAIN, 
    reset_num_timesteps=False, 
    tb_log_name=TB_LOG_NAME
)
print("--- Pelatihan Model Varian Selesai ---")

# 4. Simpan Model yang Sudah Dilatih
model_path = f"{MODEL_DIR}/{MODEL_SAVE_NAME}_{TIMESTEPS_TO_TRAIN}.zip"
model.save(model_path)
print(f"Model varian disimpan di: {model_path}")
print(f"Log TensorBoard disimpan di folder: {LOG_DIR}/{TB_LOG_NAME}_*")

env.close()