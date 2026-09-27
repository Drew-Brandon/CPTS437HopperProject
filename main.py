import gymnasium as gym


def main():
    env = gym.make("Hopper-v5", render_mode="human", width = 1280, height = 720, ctrl_cost_weight=1e-3)
    print(f"Starting observation: {env}")

    for _ in range(100):
        env.reset()
        episode_over = False
        total_reward = 0

        while not episode_over:
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            env.render()

            total_reward += reward
            episode_over = terminated or truncated

        print(f"Episode finished! Total reward: {total_reward}")
    
    env.close()


if __name__ == "__main__":
    main()
