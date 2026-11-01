import os
import torch
import random
import warnings
import argparse
import numpy as np
import pandas as pd
import seaborn as sns
import gymnasium as gym
import matplotlib.pyplot as plt
from reinforce import Reinforce
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics


def create_env(total_num_episodes: int = 5000, video_folder: str = "videos", record_period: int = 500) -> RecordEpisodeStatistics:
    if len(os.listdir(video_folder)) > 0:
        while True:
            answer = input(f"Warning: {video_folder} is not empty. Would you still like to continue? (y/n) ").lower()

            if answer == "y":
                break
            elif answer == "n":
                return

    # Create and wrap the environment
    print("Creating environment...")
    print(f"Total number of episodes: {total_num_episodes}")
    env = gym.make("Hopper-v5", render_mode="rgb_array")

    with warnings.catch_warnings(action="ignore"):
        video_env = RecordVideo(
            env,
            video_folder=video_folder,
            name_prefix="training",
            episode_trigger=lambda x: x % record_period == 0 or x == total_num_episodes - 1
        )

    return RecordEpisodeStatistics(video_env, 50)  # Records episode-reward

def train_env(obs_space_dims, action_space_dims, env, log_period: int = 500) -> list:
    rewards_over_seeds = []

    for seed in [1, 2, 3, 5, 8]:  # Fibonacci seeds
        # set seed
        print(f"Using seed: {seed}")
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

        # Reinitialize agent every seed
        agent = Reinforce(obs_space_dims, action_space_dims)
        reward_over_episodes = []

        for episode in range(total_num_episodes):
            # gymnasium v26 requires users to set seed while resetting the environment
            obs, _ = env.reset(seed=seed)

            done = False
            while not done:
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
                done = terminated or truncated

            reward_over_episodes.append(env.return_queue[-1])
            agent.update()

            if episode % log_period == 0:
                avg_reward = int(np.mean(env.return_queue))
                print("Episode:", episode, "Average Reward:", avg_reward)

        rewards_over_seeds.append(reward_over_episodes)

    return rewards_over_seeds


def plot_rewards(rewards: list):
    df1 = pd.DataFrame(rewards).melt()
    df1.rename(columns={"variable": "episodes", "value": "reward"}, inplace=True)
    sns.set_theme(style="darkgrid", context="talk", palette="rainbow")
    sns.lineplot(x="episodes", y="reward", data=df1).set(
        title="REINFORCE for InvertedPendulum-v4"
    )
    plt.show()


def main(total_num_episodes: int = 5000, video_folder: str = "videos", record_period: int = 500, log_period: int = 500):
    env = create_env(total_num_episodes, video_folder, record_period)

    # Observation-space of InvertedPendulum-v5
    obs_space_dims = env.observation_space.shape[0]
    # Action-space of InvertedPendulum-v5
    action_space_dims = env.action_space.shape[0]
    
    rewards = train_env(obs_space_dims, action_space_dims, env, log_period)
    plot_rewards(rewards)


if __name__ == "__main__":
    # Use -e to specify the total number of episodes.
    # Less episodes are faster but less effective.
    # More episodes are slower but more effective.
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", action="store", type=int, default=5000)
    parser.add_argument("-v", action="store", type=str, default="videos")
    parser.add_argument("-r", action="store", type=int, default=500)
    parser.add_argument("-l", action="store", type=int, default=500)

    args = parser.parse_args()
    total_num_episodes = args.e
    video_folder = args.v
    record_period = args.r
    log_period = args.l

    main(total_num_episodes, video_folder, record_period, log_period)
