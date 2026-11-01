# Overview
This version includes the first training system working with the hopper model.

# Setup
1. Create a new python virtual environment in the project's directory.
2. Use the command `pip install -r requirements.txt` to install the required dependencies.
3. Run the main script using something like `py main.py` or `python main.py`.

# Program Arguments
* -e n: Trains the model over n episodes. More episodes means better results but longer training times. Defaults to 5000.
* -v s: Specifies the training videos to be outputted into the directory path s. Defaults to videos.
* -r n: Records the training output every n episodes. Each recording is outputted into the specified videos directory. Defaults to 500.
* -l n: Logs the training progress every n episodes. Defaults to 500.
