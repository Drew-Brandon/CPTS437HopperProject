import os
import warnings
import argparse
import pandas as pd
import seaborn as sns
import gymnasium as gym
from argparse import Namespace
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics


class JumpHeightRewardWrapper(gym.Wrapper):
    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.starting_height = float(observation[0])
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        jump_height_reward = 10.0 * max(0.0, float(observation[0]) - self.starting_height)
        info = dict(info)
        info["jump_height_reward"] = jump_height_reward
        return observation, reward + jump_height_reward, terminated, truncated, info


def clear_dir(path: str):
    for content_name in os.listdir(path):
        content_path = os.path.join(path, content_name)

        if os.path.isfile(content_path):
            os.remove(content_path)
        elif os.path.isdir(content_path):
            clear_dir(content_path)
            os.rmdir(content_path)


def create_env(video_prefix: str, video_dir: str = "videos", record_period: int = 500) -> gym.Env|None:
    if os.path.exists(video_dir):
        if not os.path.isdir(video_dir):
            print(f"{video_dir} is not a directory.")
            return None
        elif len(os.listdir(video_dir)) > 0:
            while True:
                answer = input(f"{video_dir} is not empty. Would you still like to continue? (y/n) ").lower()

                if answer == "y":
                    clear_dir(video_dir)
                    break
                elif answer == "n":
                    return
    else:
        os.mkdir(video_dir)

    # Create and wrap the environment
    print("Creating environment...")
    env = gym.make(
        "Hopper-v5",
        render_mode="rgb_array",
        ctrl_cost_weight=1e-3,
        forward_reward_weight=0.0,
    )
    env = JumpHeightRewardWrapper(env)
    
    with warnings.catch_warnings(action="ignore"):
        env = RecordVideo(
            env,
            video_folder=video_dir,
            name_prefix=video_prefix,
            episode_trigger=lambda x: x % record_period == 0
        )

    return RecordEpisodeStatistics(env, 50)


def ppo_train_env(env: gym.Env, model_name: str, total_timesteps: int):
    print("Training model...")
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        verbose=1
    )

    model.learn(total_timesteps=total_timesteps, log_interval=100)
    model.save(model_name)
    return model


def test_ppo_on_env(env: gym.Env, model: PPO, total_timesteps: int):
    print("Testing model...")
    obs, _ = env.reset()
    reward_num = 0
    reward_sum = 0

    for _ in range(total_timesteps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        env.render()
        reward_num += 1
        reward_sum += reward

        if done:
            break

    print(f"Test Reward Mean: {reward_sum / reward_num}")
    env.close()


def plot_rewards(rewards: list):
    df1 = pd.DataFrame(rewards).melt()
    df1.rename(columns={"variable": "episodes", "value": "reward"}, inplace=True)
    sns.set_theme(style="darkgrid", context="talk", palette="rainbow")
    sns.lineplot(x="episodes", y="reward", data=df1).set(
        title="PPO for Hopper-v5"
    )
    plt.show()


def main(will_train: bool, training_timesteps: int, will_test: bool, testing_timesteps: int, model_name: str, video_dir: str = "videos", record_period: int = 500):
    if will_train:
        video_prefix = "training"
    elif will_test:
        video_prefix = "testing"
    else:
        video_prefix = ""
    
    env = create_env(video_prefix, video_dir, record_period)

    if env is None:
        return

    if will_train:
        model = ppo_train_env(env, model_name, training_timesteps)
    else:
        model = PPO.load(model_name)

    if will_test:
        test_ppo_on_env(env, model, testing_timesteps)


def parse_args() -> tuple[bool, int, bool, int, str, str, int]|None:
    NULL_AMOUNT = 0
    DEF_TRAIN_TIMESTEP_AMOUNT = 500000
    DEF_TEST_TIMESTEP_AMOUNT = 50000
    DEF_MODEL_NAME = "ppo_hopper"
    DEFAULT_VIDEO_DIR = "videos"

    parser = argparse.ArgumentParser()

    # Training arguments
    parser.add_argument("--train", action="store_true")
    parser.add_argument("-tr_ti", action="store", type=int, default=NULL_AMOUNT)

    # Testing arguments
    parser.add_argument("--test", action="store_true")
    parser.add_argument("-te_ti", action="store", type=int, default=NULL_AMOUNT)

    #  Misc arguments
    parser.add_argument("-m", action="store", type=str, default=DEF_MODEL_NAME)
    parser.add_argument("-v", action="store", type=str, default=DEFAULT_VIDEO_DIR)
    parser.add_argument("-r", action="store", type=int, default=500)

    args = parser.parse_args()
    will_train = args.train
    will_test = args.test

    if not will_test and not will_train:
        print("Must train and/or test a model.")
        return None

    training_timesteps = args.tr_ti

    if will_train:
        if training_timesteps == NULL_AMOUNT:
            training_timesteps = DEF_TRAIN_TIMESTEP_AMOUNT
    else:
        if training_timesteps != NULL_AMOUNT:
            print("Specifying training timesteps isn't necessary when the model won't be trained.")

    testing_timesteps = args.te_ti

    if will_test:
        if testing_timesteps == NULL_AMOUNT:
            testing_timesteps = DEF_TEST_TIMESTEP_AMOUNT
    else:
        if testing_timesteps != NULL_AMOUNT:
            print("Specifying the number of testing episodes isn't necessary when the model won't be trained.")

    return will_train, training_timesteps, will_test, testing_timesteps, args.m, args.v, args.r


if __name__ == "__main__":
    args = parse_args()

    if args is not None:
        (will_train, training_timesteps, will_test, testing_timesteps, model_name, video_dir, record_period) = args
        main(will_train, training_timesteps, will_test, testing_timesteps, model_name, video_dir, record_period)
