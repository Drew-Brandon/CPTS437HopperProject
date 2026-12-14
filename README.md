# Overview
This version includes the first training system working with the hopper model.
The Hopper reward favors jumping upward: it adds a reward for height above the
hopper's height at the start of each episode and disables the forward-progress
reward. The environment's survival reward and control cost are retained.

# Setup
1. Create a new python virtual environment in the project's directory.
2. Use the command `pip install -r requirements.txt` to install the required dependencies.
3. Run the main script using something like `py main.py` or `python main.py`.

# Program Arguments
* --train: Trains the model.
* -tr_ti n: The number of timesteps to train on. Defaults to 100000.
* --test: Tests the model.
* -te_ti n: The number of timesteps to test on. Defaults to 10000.
* -m s: The name to save the training model under or the name of the training model to load. Defaults to "ppo_hopper".
* -v s: Specifies the training videos to be outputted into the directory path s. Defaults to "videos".
* -r n: Records the training output every n episodes. Each recording is outputted into the specified videos directory. Defaults to 500.
