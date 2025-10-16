import os
from rocket_env import SimpleRocketEnv
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

# --- KONFIGURASI VARIAN MYOPIC (GAMMA RENDAH) ---
LOG_DIR = "logs/"
MODEL_DIR = "models/"
TB_LOG_NAME = "DQN_Myopic_gamma_0.9" # Nama log baru
MODEL_SAVE_NAME = "dqn_myopic_model" # Nama file model baru
TIMESTEPS_TO_TRAIN = 500000

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

env = SimpleRocketEnv(render_mode=None) 
env = Monitor(env, LOG_DIR)
env = DummyVecEnv([lambda: env])

model = DQN(
    'MlpPolicy', 
    env, 
    verbose=1, 
    tensorboard_log=LOG_DIR,
    learning_rate=0.0005,
    buffer_size=100000,
    learning_starts=1000,
    batch_size=64,
    gamma=0.9, # <--- PERUBAHAN UTAMA: Agen menjadi "Myopic"
    train_freq=4,
    gradient_steps=1,
    target_update_interval=500,
    exploration_fraction=0.5,
    exploration_final_eps=0.05
)

print(f"--- Memulai Pelatihan Model Varian: {TB_LOG_NAME} ---")
model.learn(
    total_timesteps=TIMESTEPS_TO_TRAIN, 
    reset_num_timesteps=False, 
    tb_log_name=TB_LOG_NAME
)
print(f"--- Pelatihan Model {TB_LOG_NAME} Selesai ---")

model_path = f"{MODEL_DIR}/{MODEL_SAVE_NAME}_{TIMESTEPS_TO_TRAIN}.zip"
model.save(model_path)
print(f"Model varian disimpan di: {model_path}")

env.close()