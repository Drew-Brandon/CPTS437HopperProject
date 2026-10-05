import torch
import random
import argparse
import numpy as np
import pandas as pd
import seaborn as sns
import gymnasium as gym
import matplotlib.pyplot as plt
from reinforce import Reinforce
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics


def main(total_num_episodes = 5000, video_folder = "videos", record_period = 500, log_period = 500):
    print(f"Total number of episodes: {total_num_episodes}")

    # Create and wrap the environment
    print("Creating environment...")
    env = gym.make("InvertedPendulum-v5", render_mode="rgb_array")

    video_env = RecordVideo(
        env,
        video_folder="videos",
        name_prefix="training",
        episode_trigger=lambda x: x % record_period == 0 or x % total_num_episodes == total_num_episodes - 1
    )

    wrapped_env = RecordEpisodeStatistics(video_env, 50)  # Records episode-reward

    # Observation-space of InvertedPendulum-v5
    obs_space_dims = env.observation_space.shape[0]
    # Action-space of InvertedPendulum-v5
    action_space_dims = env.action_space.shape[0]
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
            obs, info = wrapped_env.reset(seed=seed)

            done = False
            while not done:
                action = agent.sample_action(obs)

                # Step return type - `tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]`
                # These represent the next observation, the reward from the step,
                # if the episode is terminated, if the episode is truncated and
                # additional info from the step
                obs, reward, terminated, truncated, info = wrapped_env.step(action)
                agent.rewards.append(reward)

                # End the episode when either truncated or terminated is true
                #  - truncated: The episode duration reaches max number of timesteps
                #  - terminated: Any of the state space values is no longer finite.
                #
                done = terminated or truncated

            reward_over_episodes.append(wrapped_env.return_queue[-1])
            agent.update()

            if episode % log_period == 0 or episode == total_num_episodes - 1:
                avg_reward = int(np.mean(wrapped_env.return_queue))
                print("Episode:", episode, "Average Reward:", avg_reward)

        rewards_over_seeds.append(reward_over_episodes)

    df1 = pd.DataFrame(rewards_over_seeds).melt()
    df1.rename(columns={"variable": "episodes", "value": "reward"}, inplace=True)
    sns.set_theme(style="darkgrid", context="talk", palette="rainbow")
    sns.lineplot(x="episodes", y="reward", data=df1).set(
        title="REINFORCE for InvertedPendulum-v4"
    )
    plt.show()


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
