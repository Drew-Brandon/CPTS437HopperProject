import os
import warnings
import argparse
import numpy as np
import pandas as pd
import seaborn as sns
import gymnasium as gym
import torch
import random
from reinforce import Reinforce
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics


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
    env = gym.make("Hopper-v5", render_mode="rgb_array", ctrl_cost_weight=1e-3)
    
    with warnings.catch_warnings(action="ignore"):
        env = RecordVideo(
            env,
            video_folder=video_dir,
            name_prefix=video_prefix,
            episode_trigger=lambda x: x % record_period == 0
        )

    return RecordEpisodeStatistics(env, 50)


def reinforce_train_env(env: gym.Env, total_timesteps: int, seed: int|None) -> list:
    if seed is not None:
        print(f"Using seed: {seed}")
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

    agent = Reinforce(env.observation_space.shape[0], env.action_space.shape[0])
    reward_over_episodes = []
    timesteps = 0

    while timesteps < total_timesteps:
        # gymnasium v26 requires users to set seed while resetting the environment
        obs, _ = env.reset(seed=seed)

        done = False
        while not done:
            timesteps += 1
            action = agent.sample_action(obs)

            # Step return type - `tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]`
            # These represent the next observation, the reward from the step,
            # if the episode is terminated, if the episode is truncated and
            # additional info from the step
            obs, reward, terminated, truncated, _ = env.step(action)
            agent.rewards.append(reward)

            # End the episode when either truncated or terminated is true
            #  - truncated: The episode duration reaches max number of timesteps
            #  - terminated: Any of the state space values is no longer finite.
            #
            done = terminated or truncated or timesteps >= total_timesteps

        reward_over_episodes.append(np.mean(env.return_queue[-1]))
        agent.update()

    return reward_over_episodes


class PPOCallback(BaseCallback):
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.rewards = []


    def _on_step(self):
        return super()._on_step()

    def _on_rollout_end(self):
        REWARDS_KEY = "rewards"

        if REWARDS_KEY in self.locals:
            self.rewards.append(np.mean(self.locals[REWARDS_KEY]))

def ppo_train_env(env: gym.Env, model_name: str, total_timesteps: int, seed: int|None) -> tuple[PPO, list]:
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        verbose=1,
        seed=seed
    )

    callback = PPOCallback()
    model.learn(total_timesteps=total_timesteps, log_interval=100, callback=callback)
    model.save(model_name)
    return model, callback.rewards


def test_ppo_on_env(env: gym.Env, model: PPO, total_timesteps: int, seed: int|None):
    print("Testing model...")
    obs, _ = env.reset(seed=seed)
    reward_num = 0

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


def plot_rewards(rewards: list, title: str):
    data = pd.Series(rewards)
    data.plot(title=title, xlabel="Episode", ylabel="Average Reward")
    plt.show()


def main(will_use_reinforce: bool, will_train: bool, training_timesteps: int, seed: int|None, will_test: bool, testing_timesteps: int, model_name: str, video_dir: str = "videos", record_period: int = 500):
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
        print("Training model...")

        if will_use_reinforce:
            rewards = reinforce_train_env(env, training_timesteps, seed)
            plot_rewards(rewards, "REINFORCE for Hopper-v5")
        else:
            model, rewards = ppo_train_env(env, model_name, training_timesteps, seed)
            plot_rewards(rewards, "PPO for Hopper-v5")
    else:
        model = PPO.load(model_name)

    if will_test:
        test_ppo_on_env(env, model, testing_timesteps, seed)


def parse_args() -> tuple[bool, bool, int, int, bool, int, str, str, int]|None:
    NULL_AMOUNT = 0
    DEF_TRAIN_TIMESTEP_AMOUNT = 1000000
    DEF_TEST_TIMESTEP_AMOUNT = 10000
    DEF_MODEL_NAME = "ppo_hopper"
    DEFAULT_VIDEO_DIR = "videos"

    parser = argparse.ArgumentParser()

    parser.add_argument("--legacy_reinforce", action="store_true")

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
    parser.add_argument("-s", action="store", type=int, default=None)

    args = parser.parse_args()

    will_use_reinforce = args.legacy_reinforce

    will_train = args.train
    will_test = args.test

    if will_use_reinforce:
        if will_test:
            print("Cannot test a REINFORCE model.")
            return None

        if not will_train:
            print("Must train a REINFORCE model.")
            return None
    elif not will_test and not will_train:
        print("Must train and/or test a PPO model.")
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
            print("Specifying the number of testing episodes isn't necessary when the model won't be tested.")

    return will_use_reinforce, will_train, training_timesteps, args.s, will_test, testing_timesteps, args.m, args.v, args.r


if __name__ == "__main__":
    args = parse_args()

    if args is not None:
        (will_use_reinforce, will_train, training_timesteps, seed, will_test, testing_timesteps, model_name, video_dir, record_period) = args
        main(will_use_reinforce, will_train, training_timesteps, seed, will_test, testing_timesteps, model_name, video_dir, record_period)
