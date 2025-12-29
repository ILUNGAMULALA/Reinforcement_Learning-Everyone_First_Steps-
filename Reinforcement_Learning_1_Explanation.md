# A Reinforcement Learning Programming Tutorial

## Introduction

_Reinforcement Learning_ is a machine learning paradigm where an agent learns to make decisions by interacting with an environment. Unlike supervised learning, where the agent learns from labeled examples, or unsupervised learning, where patterns are discovered in data, reinforcement learning involves learning through trial and error, receiving rewards or penalties for actions taken. The agent's goal is to maximize cumulative reward over time by discovering an optimal policy—a mapping from states to actions.

This tutorial is designed to take you, step by step, through the process of creating and training reinforcement learning agents using the Stable-Baselines3 library. We will work with the CartPole-v1 environment, a classic control problem that serves as an excellent introduction to reinforcement learning. The tutorial is divided into 4 main parts:

- **Part A**: Environment Setup and Exploration - We begin by setting up our development environment, installing necessary packages, and understanding the CartPole environment. We'll explore action and observation spaces, and establish a baseline by testing a random agent.

- **Part B**: Training with PPO - We introduce Proximal Policy Optimization (PPO), one of the most popular and effective policy gradient algorithms. You'll learn how to create, train, save, and evaluate a PPO agent.

- **Part C**: Advanced Training Features - We explore more sophisticated training techniques including callbacks for early stopping, model checkpointing, custom network architectures, and TensorBoard logging for monitoring training progress.

- **Part D**: Alternative Algorithms - We demonstrate how to use Deep Q-Network (DQN), a value-based algorithm, showing the flexibility of the Stable-Baselines3 framework and comparing different approaches to reinforcement learning.

It is always good to have a final product in mind when we start the learning task, so here is ours:

We are trying to train an agent to balance a pole on a cart. The CartPole problem involves a pole attached to a cart that moves along a frictionless track. The agent must learn to push the cart left or right to keep the pole balanced upright for as long as possible. A perfect agent can maintain balance for 500 time steps, which is the maximum episode length.

## Conventions used in this document

Code examples are written in typewriter font. When code should be entered in a Jupyter notebook cell, it appears in code blocks with appropriate syntax highlighting. Python code is shown with line-by-line explanations.

When you need to do something (as opposed to just read), the text will be set against a highlighted background. For example:

type this

means "type this in a Jupyter notebook cell or add it to your program".

## Prerequisites

Before beginning this tutorial, you should have:

- Python 3.7 or higher installed
- Jupyter Notebook or JupyterLab installed
- Basic understanding of Python programming
- Familiarity with machine learning concepts (helpful but not required)

The tutorial uses the following main libraries:
- **Gymnasium** (formerly OpenAI Gym): Provides the CartPole-v1 environment
- **Stable-Baselines3**: A set of reliable implementations of reinforcement learning algorithms
- **NumPy**: For numerical computations
- **PyTorch**: The deep learning framework used by Stable-Baselines3

---

# Part A: Environment Setup and Exploration

## Installing Required Packages

The first step in creating our reinforcement learning model is to ensure we have all the necessary packages installed. Stable-Baselines3 is a comprehensive library that provides implementations of state-of-the-art reinforcement learning algorithms. The `[extra]` specification installs additional dependencies that are useful for visualization and advanced features.

### Cell 0: Installing Stable-Baselines3 and NumPy

```python
!pip install stable-baselines3[extra]
!pip install numpy==1.26.4
```

**Line 1:** `!pip install stable-baselines3[extra]`

This command installs the Stable-Baselines3 library with extra dependencies. The exclamation mark (`!`) tells Jupyter to execute this as a shell command rather than Python code. The `[extra]` part installs additional optional dependencies including:
- `gymnasium[atari]` for Atari game environments
- `opencv-python` for image processing
- `pillow` for image manipulation
- `pygame` for rendering environments
- `matplotlib` and `pandas` for visualization and data handling

Stable-Baselines3 is built on PyTorch and provides implementations of algorithms like PPO, DQN, A2C, SAC, and many others. It's designed to be easy to use while maintaining high performance.

**Line 2:** `!pip install numpy==1.26.4`

This installs a specific version of NumPy (1.26.4). Pinning the version ensures reproducibility—your code will work the same way across different machines and times. NumPy is a fundamental library for numerical computing in Python, providing support for large, multi-dimensional arrays and matrices, along with a collection of mathematical functions to operate on these arrays.

**Note:** If you see "Requirement already satisfied" messages, that means the packages are already installed in your environment. This is perfectly fine and means you can proceed to the next step.

### Cell 1: Installing Gymnasium and Shimmy

```python
%pip install gymnasium
%pip install shimmy
```

**Line 1:** `%pip install gymnasium`

The `%pip` magic command is the recommended way to install packages in Jupyter notebooks. It ensures packages are installed in the same Python environment that the notebook kernel is using. Gymnasium is the maintained fork of OpenAI Gym, providing a standard API for reinforcement learning environments. It includes the CartPole-v1 environment we'll be using.

**Line 2:** `%pip install shimmy`

Shimmy is a compatibility layer that allows you to use older OpenAI Gym environments with the newer Gymnasium API. While not strictly necessary for CartPole-v1 (which is available in Gymnasium), it's useful if you want to work with legacy environments or ensure compatibility across different environment versions.

## Importing Libraries and Creating the Environment

Now that we have our packages installed, we need to import the necessary modules and create our first reinforcement learning environment.

### Cell 2: Importing Essential Libraries

```python
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy
```

**Line 1:** `import gymnasium as gym`

This imports the Gymnasium library and gives it the alias `gym`. Gymnasium provides the `gym.make()` function to create environments. We use the alias `gym` because it's shorter to type and matches the convention from the original OpenAI Gym library, making code more readable for those familiar with the ecosystem.

**Line 2:** `import numpy as np`

This imports NumPy with the conventional alias `np`. NumPy arrays are the standard data structure used throughout machine learning libraries in Python. The environment will return observations as NumPy arrays, and we'll use NumPy for any numerical computations we need.

**Line 3:** `from stable_baselines3 import PPO`

This imports the PPO (Proximal Policy Optimization) algorithm class. PPO is a policy gradient method that has become one of the most popular algorithms in reinforcement learning due to its stability and good performance across a wide range of tasks. We'll use this to train our agent.

**Line 4:** `from stable_baselines3.common.vec_env import DummyVecEnv`

This imports `DummyVecEnv`, which is a vectorized environment wrapper. Vectorized environments allow you to run multiple environments in parallel, which can significantly speed up training. `DummyVecEnv` is a simple wrapper that doesn't actually parallelize (it runs environments sequentially), but it provides the vectorized interface that Stable-Baselines3 algorithms expect. This is useful when you only have one environment but want to use the standard API.

**Line 5:** `from stable_baselines3.common.evaluation import evaluate_policy`

This imports the `evaluate_policy` function, which provides a convenient way to evaluate a trained agent. It runs the agent for a specified number of episodes and returns statistics like mean reward and standard deviation. This is much more convenient than manually writing evaluation loops.

### Cell 3: Creating the CartPole Environment

```python
environment_name = "CartPole-v1"
env = gym.make(environment_name)
```

**Line 1:** `environment_name = "CartPole-v1"`

This creates a string variable containing the name of the environment we want to use. CartPole-v1 is a classic control problem that's perfect for learning reinforcement learning. The environment consists of:
- A cart that can move left or right along a frictionless track
- A pole attached to the cart by an unactuated joint
- The goal: keep the pole balanced upright for as long as possible

The "v1" indicates this is version 1 of the CartPole environment. Using a variable for the environment name makes it easy to change environments later—you only need to modify this one line.

**Line 2:** `env = gym.make(environment_name)`

This creates an instance of the CartPole-v1 environment. The `gym.make()` function is a factory function that creates environment objects based on their registered names. The returned `env` object is an instance of `gymnasium.Env` and provides the standard reinforcement learning interface:
- `env.reset()`: Resets the environment to an initial state and returns the initial observation
- `env.step(action)`: Takes an action and returns the next observation, reward, termination flag, truncation flag, and info dictionary
- `env.render()`: Renders the environment (optional, for visualization)
- `env.close()`: Cleans up resources when done

The environment is now ready to use, but we haven't started interacting with it yet.

### Cell 4: Verifying the Environment Name

```python
environment_name
```

This simple line displays the value of `environment_name`. In Jupyter notebooks, when you put a variable name on its own line, it will display the variable's value. This is a quick way to verify that the variable contains what you expect. The output should be `'CartPole-v1'`.

## Understanding the Environment: Action and Observation Spaces

Before we can train an agent, we need to understand what actions the agent can take and what information (observations) it receives from the environment. This is crucial for understanding how the agent will interact with the environment.

### Cell 5: Testing with a Random Agent

Before training a sophisticated agent, it's always a good idea to establish a baseline by testing a random agent. This gives us a sense of what performance we should expect to beat, and helps verify that the environment is working correctly.

```python
import gym

env = gym.make("CartPole-v1", render_mode="human")

episodes = 20

for episode in range(1, episodes + 1):
    state, info = env.reset()
    terminated = False
    truncated = False
    score = 0

    while not (terminated or truncated):
        env.render()
        action = env.action_space.sample()
        state, reward, terminated, truncated, info = env.step(action)
        score += reward

    print(f"Episode: {episode} Score: {score}")

env.close()
```

**Line 1:** `import gym`

Note that this cell uses `import gym` instead of `import gymnasium as gym`. In newer versions, Gymnasium is the maintained fork, but the API is largely compatible. The `gym` import here might be using an older version or an alias. For consistency, you could use `gymnasium` throughout.

**Line 2:** `env = gym.make("CartPole-v1", render_mode="human")`

This creates the CartPole environment with `render_mode="human"`. The render mode determines how the environment is visualized:
- `"human"`: Opens a window showing the cart and pole animation
- `"rgb_array"`: Returns an array of pixel values (useful for recording videos)
- `None` or omitted: No rendering (faster, used during training)

**Line 3:** `episodes = 20`

This sets the number of episodes we want to run. An episode is one complete interaction sequence from initial state to termination. In CartPole, an episode ends when the pole falls too far from vertical or the cart moves too far from center.

**Line 4:** `for episode in range(1, episodes + 1):`

This starts a loop that will run 20 episodes. We use `range(1, episodes + 1)` so that episode numbers start at 1 (more intuitive) rather than 0.

**Line 5:** `state, info = env.reset()`

This resets the environment to a random initial state. The `reset()` method returns two values:
- `state` (also called `observation`): A NumPy array containing the current state of the environment. For CartPole-v1, this is a 4-element array: [cart position, cart velocity, pole angle, pole angular velocity]
- `info`: A dictionary containing additional information (usually empty for CartPole)

Each time you call `reset()`, the environment starts a new episode with a new random initial state.

**Line 6:** `terminated = False`

This initializes a flag to track whether the episode has terminated. Termination occurs when the agent reaches a terminal state (like the pole falling). In Gymnasium, termination is distinct from truncation.

**Line 7:** `truncated = False`

This initializes a flag to track whether the episode has been truncated. Truncation occurs when the episode is cut short for reasons other than reaching a terminal state, such as reaching a maximum time limit. CartPole-v1 has a maximum episode length of 500 steps, after which the episode is truncated.

**Line 8:** `score = 0`

This initializes the episode score (cumulative reward) to zero. In CartPole, the agent receives a reward of +1 for every time step the pole remains balanced. The maximum possible score is 500 (the episode length limit).

**Line 9:** `while not (terminated or truncated):`

This starts the main episode loop. The loop continues as long as the episode hasn't terminated or been truncated. The condition `not (terminated or truncated)` means "continue while the episode is still active."

**Line 10:** `env.render()`

This renders the environment, displaying the cart and pole in a window. During training, you typically don't render because it slows things down significantly. Here, we render to visualize what the random agent is doing.

**Line 11:** `action = env.action_space.sample()`

This is the key line that makes this a "random agent." `env.action_space` is a property that describes what actions are possible. For CartPole, the action space is discrete with 2 actions:
- Action 0: Push cart to the left
- Action 1: Push cart to the right

The `.sample()` method randomly selects one of these actions. This is what makes the agent random—it has no strategy, it just picks actions at random.

**Line 12:** `state, reward, terminated, truncated, info = env.step(action)`

This is the core of reinforcement learning interaction. The `step()` method takes an action and advances the simulation by one time step. It returns:
- `state`: The new observation after taking the action
- `reward`: The reward received for this action (always +1 in CartPole as long as the pole is balanced)
- `terminated`: Boolean indicating if a terminal state was reached (pole fell)
- `truncated`: Boolean indicating if the episode was cut short (reached time limit)
- `info`: Dictionary with additional information

**Line 13:** `score += reward`

This accumulates the total reward for the episode. Since CartPole gives +1 reward per step, the score equals the number of time steps the pole stayed balanced.

**Line 14:** `print(f"Episode: {episode} Score: {score}")`

This prints the episode number and final score. The f-string format allows us to embed variables directly in the string. You should see scores typically ranging from about 10 to 50 for a random agent, with occasional higher scores due to luck.

**Line 15:** `env.close()`

This properly closes the environment and frees any resources (like rendering windows). Always call `close()` when you're done with an environment.

**Expected Output:** You should see output like:
```
Episode: 1 Score: 10.0
Episode: 2 Score: 27.0
Episode: 3 Score: 38.0
...
```

The random agent performs poorly because it has no strategy. Our goal is to train an agent that can consistently achieve scores near 500.

### Cell 6: Exploring the Action Space

```python
env.action_space.sample()
```

This line demonstrates how to sample a random action from the action space. The output will be either `0` or `1`, representing the two possible actions (push left or push right). The action space for CartPole is a `Discrete(2)` space, meaning there are 2 discrete actions available.

You can also inspect the action space properties:
- `env.action_space.n` gives the number of actions (2 for CartPole)
- `env.action_space` itself shows the space type

### Cell 7: Exploring the Observation Space

```python
env.observation_space.sample()
```

This line samples a random observation from the observation space. The output will be a NumPy array with 4 floating-point values, for example:
```
array([-2.1304066e+00, -1.3631702e+38, -1.2752360e-01, -2.6716280e+38], dtype=float32)
```

These values represent:
1. **Cart position**: Position of the cart on the track (typically between -2.4 and 2.4)
2. **Cart velocity**: How fast the cart is moving
3. **Pole angle**: Angle of the pole from vertical (in radians)
4. **Pole angular velocity**: How fast the pole is rotating

The observation space is a `Box(4,)` space, meaning it's a 4-dimensional continuous space. The agent receives this 4-element array at each time step and must decide which action to take based on these values.

**Note:** The sampled values might look extreme because `sample()` returns values from anywhere in the valid range, not necessarily values you'd see during normal gameplay. During actual episodes, the values are constrained by the physics of the system.

---

# Part B: Training with PPO

Now that we understand the environment and have established a baseline with the random agent, we're ready to train a real reinforcement learning agent. We'll use Proximal Policy Optimization (PPO), which is one of the most popular and effective algorithms for policy gradient methods.

## Understanding PPO

Proximal Policy Optimization is a policy gradient algorithm that improves upon earlier methods by using a "clipped" objective function. This prevents the policy from changing too drastically in a single update, which makes training more stable. PPO alternates between:
1. **Collecting data**: The agent interacts with the environment, collecting trajectories (sequences of states, actions, and rewards)
2. **Updating the policy**: The collected data is used to update the neural network that represents the policy

The policy is a function that maps observations to action probabilities. PPO learns this function through trial and error, gradually improving the agent's performance.

## Creating and Training a PPO Agent

### Cell 8: Setting Up the Training Environment and Model

```python
##Training
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import gymnasium as gym

environment_name = "CartPole-v1"
env = DummyVecEnv([lambda: gym.make(environment_name)])
model = PPO("MlpPolicy", env, verbose=1)
```

**Line 1:** `##Training`

This is a markdown-style comment (using `##` for a heading in some notebook formats) indicating that this section is about training. In Jupyter, you'd typically use a markdown cell for this, but it works as a comment here.

**Line 2:** `from stable_baselines3 import PPO`

This imports the PPO class. We're re-importing it here even though we imported it earlier—this is common in notebooks where cells might be run independently.

**Line 3:** `from stable_baselines3.common.vec_env import DummyVecEnv`

This imports `DummyVecEnv` again. As mentioned earlier, this wrapper provides a vectorized interface even for a single environment.

**Line 4:** `import gymnasium as gym`

Re-importing gymnasium for consistency.

**Line 5:** `environment_name = "CartPole-v1"`

Setting the environment name. Using a variable makes it easy to switch environments.

**Line 6:** `env = DummyVecEnv([lambda: gym.make(environment_name)])`

This is a crucial line that requires some explanation. `DummyVecEnv` expects a list of functions that create environments. We use a lambda function (anonymous function) that, when called, creates a new CartPole environment.

Why use a lambda? `DummyVecEnv` needs to be able to create fresh environment instances. If we passed `gym.make(environment_name)` directly, it would create the environment once, and `DummyVecEnv` wouldn't be able to reset it properly. The lambda defers the creation until `DummyVecEnv` needs it.

The list `[lambda: ...]` contains one function because we're only using one environment. If you wanted to run multiple environments in parallel, you'd add more lambda functions to the list.

**Line 7:** `model = PPO("MlpPolicy", env, verbose=1)`

This creates a PPO model instance. Let's break down the parameters:

- `"MlpPolicy"`: This specifies the type of policy network to use. "MlpPolicy" means a Multi-Layer Perceptron (a standard fully-connected neural network). Other options include "CnnPolicy" for convolutional networks (useful for image inputs) and "MlpLstmPolicy" for recurrent networks.

- `env`: The environment to train on. PPO will interact with this environment to collect training data.

- `verbose=1`: This controls how much information is printed during training. Level 1 provides progress updates. Higher levels provide more detail, level 0 provides minimal output.

When you create the model, Stable-Baselines3 automatically:
- Builds the neural network architecture
- Initializes the network weights randomly
- Sets up optimizers and other training components
- Detects whether to use CPU or GPU (you'll see "Using cpu device" or "Using cuda device" in the output)

The model is now ready to be trained, but no training has occurred yet.

### Cell 9: Training the Model

```python
model.learn(total_timesteps=20000)
```

**Line 1:** `model.learn(total_timesteps=20000)`

This is where the magic happens—this single line starts the training process. The `learn()` method is the main training function that:

1. **Collects rollouts**: The agent interacts with the environment, collecting experiences (state, action, reward tuples)
2. **Computes advantages**: Uses the collected data to estimate how good each action was
3. **Updates the policy**: Performs gradient descent to improve the policy network
4. **Repeats**: Continues this process until `total_timesteps` interactions have occurred

The `total_timesteps=20000` parameter specifies that training should continue until the agent has taken 20,000 actions in the environment. This is a relatively small amount for CartPole (which can be solved with less), but it's a good starting point.

**What happens during training:**

The training process works in iterations. Each iteration:
- Collects a batch of experiences (typically 2048 steps for PPO)
- Updates the policy network multiple times (usually 10-20 times) on this batch
- Logs metrics about the training progress

You'll see output like:
```
-----------------------------
| time/              |      |
|    fps             | 802  |
|    iterations      | 1    |
|    time_elapsed    | 2    |
|    total_timesteps | 2048 |
-----------------------------
```

This shows:
- `fps`: Frames per second (how fast training is running)
- `iterations`: Which training iteration this is
- `time_elapsed`: How long training has been running (in seconds)
- `total_timesteps`: Total number of environment steps taken so far

After the first iteration, you'll see more detailed metrics:
```
-----------------------------------------
| time/                   |             |
|    fps                  | 534         |
|    iterations           | 2           |
|    time_elapsed         | 7           |
|    total_timesteps      | 4096        |
| train/                  |             |
|    approx_kl            | 0.008409448 |
|    clip_fraction        | 0.0931      |
|    clip_range           | 0.2         |
|    entropy_loss         | -0.686      |
|    explained_variance   | -0.0068     |
|    learning_rate        | 0.0003      |
|    loss                 | 7.99        |
|    n_updates            | 10          |
|    policy_gradient_loss | -0.0146     |
|    value_loss           | 49.3        |
-----------------------------------------
```

Key metrics explained:
- `approx_kl`: Approximate Kullback-Leibler divergence between old and new policy (measures how much the policy changed)
- `clip_fraction`: Fraction of updates that were clipped (PPO's clipping mechanism in action)
- `entropy_loss`: Policy entropy (higher = more exploration, lower = more exploitation)
- `explained_variance`: How well the value function predicts returns (closer to 1 is better)
- `loss`: Total training loss (combination of policy loss, value loss, and entropy)
- `n_updates`: Number of gradient descent steps taken in this iteration
- `policy_gradient_loss`: Loss from improving the policy
- `value_loss`: Loss from learning the value function (how good each state is)

Training will continue until 20,000 timesteps are reached. The model object now contains a trained neural network that (hopefully) performs better than the random agent!

## Saving and Loading Models

Once you've trained a model, you'll want to save it so you can use it later without retraining. This is especially important for long training runs.

### Cell 10: Setting Up the Save Path

```python
import os
PPO_path = os.path.join('Training', 'Saved Models', 'PPO_model')
```

**Line 1:** `import os`

This imports Python's `os` module, which provides functions for interacting with the operating system, including file path operations.

**Line 2:** `PPO_path = os.path.join('Training', 'Saved Models', 'PPO_model')`

This creates a file path using `os.path.join()`, which is the cross-platform way to build file paths. It will create a path like `'Training/Saved Models/PPO_model'` on Unix/Mac or `'Training\Saved Models\PPO_model'` on Windows. The `os.path.join()` function automatically uses the correct path separator for your operating system.

The path points to where we want to save the model. The directory structure will be:
- `Training/` (main directory)
  - `Saved Models/` (subdirectory for saved models)
    - `PPO_model.zip` (the actual model file, created when we save)

**Note:** The directories don't need to exist beforehand—Stable-Baselines3 will create them when you save the model.

### Cell 11: Deleting the Model from Memory

```python
del model
```

**Line 1:** `del model`

This deletes the model object from memory. This is done here to demonstrate that we can load a saved model later. In practice, you might skip this step if you want to continue using the model immediately after training.

The `del` statement removes the reference to the model object. Python's garbage collector will free the memory when it's ready. This is useful if you're working with large models and want to free up memory before loading a different model.

### Cell 12: Loading a Saved Model

```python
model = PPO.load('Training/Saved Models/PPO_model.zip', env=env)
```

**Line 1:** `model = PPO.load('Training/Saved Models/PPO_model.zip', env=env)`

This loads a previously saved PPO model from disk. The `load()` class method:
- Reads the model file (a ZIP archive containing the neural network weights and hyperparameters)
- Reconstructs the PPO model object
- Optionally takes an `env` parameter to set the environment (useful for some algorithms that need environment information)

**Important:** You need to have saved the model first (which happens automatically during training if you set it up, or you can call `model.save(PPO_path)`). If the file doesn't exist, this will raise an error.

The loaded model is identical to the one that was saved—it has the same network architecture and the same trained weights. You can now use it for evaluation or further training.

**Note:** The path uses forward slashes (`/`) which work on all operating systems in Python. You could also use the `PPO_path` variable we created earlier, but you'd need to add `.zip` to it.

## Evaluating the Trained Agent

After training, we want to see how well our agent performs. There are two main ways to evaluate: using the built-in `evaluate_policy` function, or manually running episodes.

### Cell 13: Using the Evaluation Function

```python
##Evaluation

from stable_baselines3.common.evaluation import evaluate_policy
evaluate_policy(model, env, n_eval_episodes=10, render=True)
```

**Line 1:** `##Evaluation`

A comment/heading indicating this section is about evaluation.

**Line 2:** `from stable_baselines3.common.evaluation import evaluate_policy`

Re-importing the evaluation function (it was imported earlier, but this ensures it's available).

**Line 3:** `evaluate_policy(model, env, n_eval_episodes=10, render=True)`

This function provides a convenient way to evaluate your trained agent. Parameters:
- `model`: The trained model to evaluate
- `env`: The environment to test in (should be the same type used for training)
- `n_eval_episodes=10`: Number of episodes to run. More episodes give more reliable statistics but take longer.
- `render=True`: Whether to render the environment during evaluation (shows the cart and pole)

The function will:
1. Run the agent for 10 episodes
2. Collect statistics (mean reward, standard deviation)
3. Return a tuple: `(mean_reward, std_reward)`

The output will show the agent balancing the pole, and you should see it performing much better than the random agent—likely achieving scores close to 500 (the maximum).

### Cell 14: Closing the Environment

```python
env.close()
```

**Line 1:** `env.close()`

This properly closes the environment, freeing any resources. It's good practice to always close environments when you're done with them.

### Cell 15: Manual Evaluation with Visualization

```python
import gymnasium as gym

env = gym.make("CartPole-v1", render_mode="human")

episodes = 20
for episode in range(episodes):
    obs, info = env.reset()
    terminated = False
    truncated = False
    score = 0

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        score += reward

    print(f"Episode {episode+1}: Score={score}")

env.close()
```

This cell demonstrates how to manually evaluate the agent, giving you more control over the evaluation process. Most of this code is similar to the random agent code from Cell 5, but with one crucial difference.

**Line 1:** `import gymnasium as gym`

Importing gymnasium for creating a fresh environment for evaluation.

**Line 2:** `env = gym.make("CartPole-v1", render_mode="human")`

Creating a new environment with rendering enabled so we can watch the agent perform.

**Line 3:** `episodes = 20`

Setting the number of evaluation episodes.

**Line 4:** `for episode in range(episodes):`

Looping through episodes. Note: this uses `range(episodes)` which gives 0-19, so we'll add 1 when printing.

**Line 5:** `obs, info = env.reset()`

Resetting the environment. Using `obs` (observation) instead of `state`—both are common names for the same thing.

**Line 6-8:** Initializing episode tracking variables (same as before).

**Line 9:** `while not (terminated or truncated):`

The main episode loop.

**Line 10:** `action, _ = model.predict(obs, deterministic=True)`

**This is the key difference from the random agent!** Instead of `env.action_space.sample()`, we use `model.predict()` to get an action from the trained agent.

- `model.predict(obs)`: Takes an observation and returns the action the agent thinks is best
- `deterministic=True`: When True, the agent always picks the action with highest probability (no randomness). When False, it samples from the action distribution (useful during training for exploration, but we want deterministic behavior during evaluation)
- The `_` captures the second return value (the internal state, which is None for non-recurrent policies)

**Line 11:** `obs, reward, terminated, truncated, info = env.step(action)`

Takes the predicted action and steps the environment forward.

**Line 12:** `score += reward`

Accumulates the episode reward.

**Line 13:** `print(f"Episode {episode+1}: Score={score}")`

Prints the episode results.

**Line 14:** `env.close()`

Closes the environment.

**Expected Output:** You should see scores consistently at or near 500:
```
Episode 1: Score=500.0
Episode 2: Score=500.0
Episode 3: Score=500.0
...
```

If your agent is achieving scores of 500 consistently, congratulations! You've successfully trained a reinforcement learning agent that solves the CartPole problem. The agent has learned to balance the pole by observing the cart position, cart velocity, pole angle, and pole angular velocity, and choosing the appropriate action (push left or right) to maintain balance.

---

# Part C: Advanced Training Features

Now that we've covered the basics of training and evaluation, let's explore more advanced features that make training more efficient and give you better control over the process. We'll learn about callbacks, early stopping, custom network architectures, and logging.

## Understanding Callbacks

Callbacks are functions (or objects) that are called at specific points during training. They allow you to:
- Save the best model automatically
- Stop training early when a performance threshold is reached
- Log metrics to TensorBoard
- Perform custom evaluations
- And much more

Stable-Baselines3 provides several built-in callbacks, and you can create custom ones.

### Cell 16: Importing Callback Classes

```python
## Adding a callback to the training

from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
import os
```

**Line 1:** `## Adding a callback to the training`

A comment indicating this section introduces callbacks.

**Line 2:** `from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold`

This imports two important callback classes:
- `EvalCallback`: Periodically evaluates the agent during training and can save the best model
- `StopTrainingOnRewardThreshold`: Stops training early when the agent reaches a certain reward threshold

**Line 3:** `import os`

Importing the `os` module for path operations (we'll need it for setting up save directories).

### Cell 17: Setting Up Save and Log Directories

```python
save_path = os.path.join('Training', 'Saved Models')
log_path = os.path.join('Training', 'Logs')
```

**Line 1:** `save_path = os.path.join('Training', 'Saved Models')`

This creates a path for saving model checkpoints. The `EvalCallback` will save the best-performing model to this directory.

**Line 2:** `log_path = os.path.join('Training', 'Logs')`

This creates a path for TensorBoard log files. TensorBoard is a visualization tool that allows you to monitor training metrics in real-time. We'll set this up so you can track training progress graphically.

### Cell 18: Creating a Fresh Environment for Training

```python
env = gym.make(environment_name)
env = DummyVecEnv([lambda: env])
```

**Line 1:** `env = gym.make(environment_name)`

Creates a new CartPole environment. We're creating a fresh one here to ensure we have a clean environment for training with callbacks.

**Line 2:** `env = DummyVecEnv([lambda: env])`

Wraps the environment in `DummyVecEnv`. Note the subtle difference from before: here we're wrapping an already-created environment, whereas earlier we wrapped a lambda that creates the environment. Both approaches work, but the lambda approach is more common because it allows `DummyVecEnv` to create fresh instances when needed.

### Cell 19: Creating Callback Objects

```python
stop_callback = StopTrainingOnRewardThreshold(reward_threshold=200, verbose=1)
eval_callback = EvalCallback(env, 
                             callback_on_new_best=stop_callback, 
                             eval_freq=10000, 
                             best_model_save_path=save_path, 
                             verbose=1)
```

**Line 1:** `stop_callback = StopTrainingOnRewardThreshold(reward_threshold=200, verbose=1)`

This creates a callback that will stop training early if the agent achieves a mean reward of 200 or higher during evaluation. Parameters:
- `reward_threshold=200`: The reward threshold to trigger early stopping. For CartPole, 200 is a reasonable target (the maximum is 500, so 200 indicates the agent is learning well)
- `verbose=1`: Print messages when the callback is triggered

Early stopping is useful because:
- It saves time if the agent learns quickly
- It prevents overfitting (though less of a concern in RL than in supervised learning)
- It automatically stops when you've achieved your goal

**Line 2-6:** `eval_callback = EvalCallback(...)`

This creates the main evaluation callback that will be used during training. Parameters:
- `env`: The environment to use for evaluation. This should be a separate environment from the training environment (to get unbiased performance estimates)
- `callback_on_new_best=stop_callback`: A callback to trigger when a new best model is found. We pass our `stop_callback` here, so training will stop when the agent reaches 200 reward
- `eval_freq=10000`: Evaluate the agent every 10,000 timesteps. More frequent evaluation gives better feedback but slows training slightly
- `best_model_save_path=save_path`: Directory where the best model will be saved automatically
- `verbose=1`: Print evaluation results

The `EvalCallback` will:
1. Every 10,000 timesteps, pause training
2. Run the agent for several episodes in the evaluation environment
3. Calculate the mean reward
4. If this is the best performance so far, save the model
5. If `callback_on_new_best` is set, trigger that callback (which might stop training)

### Cell 20: Creating a Model with TensorBoard Logging

```python
model = PPO('MlpPolicy', env, verbose = 1, tensorboard_log=log_path)
```

**Line 1:** `model = PPO('MlpPolicy', env, verbose = 1, tensorboard_log=log_path)`

This creates a new PPO model with TensorBoard logging enabled. The new parameter is:
- `tensorboard_log=log_path`: Directory where TensorBoard log files will be written

With this enabled, you can monitor training in real-time by running:
```bash
tensorboard --logdir=Training/Logs
```

Then open your browser to `http://localhost:6006` to see graphs of:
- Training loss over time
- Episode rewards
- Policy entropy
- Value function estimates
- And many other metrics

This is extremely useful for debugging training issues and understanding how your agent is learning.

### Cell 21: Training with Callbacks

```python
model.learn(total_timesteps=20000, callback=eval_callback)
```

**Line 1:** `model.learn(total_timesteps=20000, callback=eval_callback)`

This starts training, but now with the callback attached. The `callback` parameter can take:
- A single callback object
- A list of callback objects (for multiple callbacks)
- `None` (no callbacks, default behavior)

During training, the `EvalCallback` will:
- Evaluate the agent every 10,000 timesteps
- Save the best model automatically
- Trigger the early stopping callback if the threshold is reached

If the agent reaches a mean reward of 200 during evaluation, training will stop early with a message like:
```
Stopping training because the mean reward 200.0 is above the threshold 200
```

This saves time and computational resources. The best model will be saved in the `Training/Saved Models/` directory with the name `best_model.zip`.

### Cell 22: Loading the Best Model

```python
model_path = os.path.join('Training', 'Saved Models', 'best_model')
model = PPO.load(model_path, env=env)
```

**Line 1:** `model_path = os.path.join('Training', 'Saved Models', 'best_model')`

Creates the path to the best model that was automatically saved by `EvalCallback`.

**Line 2:** `model = PPO.load(model_path, env=env)`

Loads the best-performing model. Note that Stable-Baselines3 automatically adds `.zip` to the filename when saving, so `load()` will look for `best_model.zip`.

This model represents the agent at its peak performance during training, which may be better than the final model (especially if training continued after the best performance was achieved).

### Cell 23: Evaluating the Best Model

```python
evaluate_policy(model, env, n_eval_episodes=10, render=True)
```

**Line 1:** `evaluate_policy(model, env, n_eval_episodes=10, render=True)`

Evaluates the best model using the same evaluation function we saw earlier. This should show good performance, though it might vary since the early stopping threshold was set to 200 (which is below the maximum of 500).

### Cell 24: Manual Evaluation of Best Model

```python
import gymnasium as gym

env = gym.make("CartPole-v1", render_mode="human")

episodes = 10
for episode in range(episodes):
    obs, info = env.reset()
    terminated = False
    truncated = False
    score = 0

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        score += reward

    print(f"Episode {episode+1}: Score={score}")

env.close()
```

This is the same manual evaluation code we saw before, but now evaluating the best model instead of the final model. The scores might be more variable than the model trained for the full 20,000 timesteps, since the early stopping threshold was relatively low (200).

**Expected Output:** You might see scores like:
```
Episode 1: Score=306.0
Episode 2: Score=196.0
Episode 3: Score=500.0
...
```

The variability comes from the fact that the model was saved when it first reached 200 mean reward, which might not be its absolute best performance.

## Customizing Network Architectures

By default, PPO uses a simple two-layer neural network. For more complex problems, you might want a deeper or wider network. Stable-Baselines3 allows you to customize the network architecture.

### Cell 25: Defining a Custom Network Architecture

```python
##Changing Policies

net_arch = dict(
    pi=[128, 128, 128, 128],   # Policy network
    vf=[128, 128, 128, 128]    # Value network
)
```

**Line 1:** `##Changing Policies`

Comment indicating this section is about customizing the policy network.

**Line 2-5:** `net_arch = dict(...)`

This defines a custom network architecture. PPO uses two separate networks:
- **Policy network (`pi`)**: Takes observations and outputs action probabilities. This is what the agent uses to decide what action to take.
- **Value network (`vf`)**: Takes observations and estimates the expected future reward (the "value" of being in that state). This is used to compute advantages during training.

The dictionary structure:
- `pi=[128, 128, 128, 128]`: The policy network will have 4 hidden layers, each with 128 neurons
- `vf=[128, 128, 128, 128]`: The value network will also have 4 hidden layers with 128 neurons each

The default architecture is `[64, 64]` for both networks (2 layers of 64 neurons each). This custom architecture is deeper and wider, which can:
- Learn more complex policies
- Potentially overfit if the problem is simple (like CartPole)
- Take longer to train
- Use more memory

For CartPole, the default architecture is usually sufficient, but this demonstrates how to customize it for more complex problems.

### Cell 26: Testing Current Model Performance

```python
import gymnasium as gym

env = gym.make("CartPole-v1") ###EvalCallback is for background evaluation, not visualization. Reason why we have removed the render_mode .

episodes = 5
for episode in range(episodes):
    obs, info = env.reset()
    terminated = False
    truncated = False
    score = 0

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        score += reward

    print(f"Episode {episode+1}: Score={score}")

env.close()
```

This cell tests the current model (the best model from earlier) before training a new one with the custom architecture. The comment explains that `render_mode` is removed because `EvalCallback` runs evaluations in the background without visualization.

The code is the same evaluation loop we've seen before, just with 5 episodes instead of 10 or 20.

### Cell 27: Creating a Model with Custom Architecture

```python
model = PPO('MlpPolicy', env, verbose=1, policy_kwargs={'net_arch': net_arch})
```

**Line 1:** `model = PPO('MlpPolicy', env, verbose=1, policy_kwargs={'net_arch': net_arch})`

This creates a new PPO model with the custom network architecture. The key parameter is:
- `policy_kwargs={'net_arch': net_arch}`: A dictionary of arguments to pass to the policy constructor. Here we're overriding the default `net_arch` with our custom one.

The `policy_kwargs` parameter allows you to customize many aspects of the policy:
- `net_arch`: Network architecture (as we're doing here)
- `activation_fn`: Activation function (ReLU, tanh, etc.)
- `ortho_init`: Whether to use orthogonal initialization
- And many others (see Stable-Baselines3 documentation)

When you create this model, you'll see output indicating that the environment is being wrapped (this is normal—Stable-Baselines3 adds monitoring wrappers automatically).

### Cell 28: Training with Custom Architecture

```python

model.learn(total_timesteps=20000, callback=eval_callback)
```

**Line 1:** `model.learn(total_timesteps=20000, callback=eval_callback)`

This trains the model with the custom architecture. The training process is the same, but now the neural networks are deeper (4 layers instead of 2) and wider (128 neurons instead of 64).

You might notice:
- Training might be slightly slower (more parameters to update)
- The agent might learn faster initially (more capacity to represent complex functions)
- Or it might learn slower (harder to optimize deeper networks)

The output will show similar metrics to before, but the specific values will depend on how the deeper network learns.

**Note:** For CartPole, the deeper network is probably overkill—the problem is simple enough that the default architecture works well. However, for more complex environments (like Atari games or robotics tasks), deeper networks are often necessary.

---

# Part D: Alternative Algorithms

So far, we've focused on PPO, which is a policy gradient method. Now let's explore Deep Q-Network (DQN), which represents a different approach to reinforcement learning. Understanding multiple algorithms helps you choose the right tool for different problems.

## Understanding DQN vs PPO

**Policy Gradient Methods (like PPO):**
- Learn a policy directly (a function mapping states to action probabilities)
- Can handle both discrete and continuous actions
- Generally more sample-efficient
- On-policy (must use data from current policy)

**Value-Based Methods (like DQN):**
- Learn a value function (how good each state-action pair is)
- The policy is derived from the value function (pick the action with highest value)
- Typically only for discrete actions
- Off-policy (can learn from old data using experience replay)
- Often more stable but may require more samples

Both approaches have their strengths, and the choice depends on your specific problem.

### Cell 29: Importing DQN

```python
###Using an Alternate Algorithm

from stable_baselines3 import DQN
```

**Line 1:** `###Using an Alternate Algorithm`

Comment indicating we're switching to a different algorithm.

**Line 2:** `from stable_baselines3 import DQN`

This imports the DQN (Deep Q-Network) class. DQN was one of the first algorithms to successfully combine deep learning with reinforcement learning, achieving human-level performance on many Atari games.

DQN learns a Q-function: Q(s, a) = expected future reward when taking action a in state s and then following the optimal policy. The optimal policy is then: always take the action with the highest Q-value.

### Cell 30: Creating a DQN Model

```python
model = DQN('MlpPolicy', env, verbose = 1, tensorboard_log=log_path)
```

**Line 1:** `model = DQN('MlpPolicy', env, verbose = 1, tensorboard_log=log_path)`

This creates a DQN model. The parameters are similar to PPO:
- `'MlpPolicy'`: Multi-layer perceptron policy (same as before)
- `env`: The environment to train on
- `verbose=1`: Print training progress
- `tensorboard_log=log_path`: Enable TensorBoard logging (so we can compare DQN and PPO training)

DQN has some different hyperparameters than PPO (like exploration rate, replay buffer size, etc.), but Stable-Baselines3 uses sensible defaults. You can customize these if needed.

### Cell 31: Training the DQN Model

```python
model.learn(total_timesteps=60000, callback=eval_callback)
```

**Line 1:** `model.learn(total_timesteps=60000, callback=eval_callback)`

This trains the DQN model. Note that we're using 60,000 timesteps instead of 20,000. DQN often requires more samples than PPO to learn effectively because:
- It's off-policy and uses experience replay (learning from old experiences)
- Value-based methods can be less sample-efficient than policy gradient methods for some problems

However, DQN can be more stable and is often easier to tune.

The training output will look similar to PPO, but you'll see some DQN-specific metrics:
```
----------------------------------
| rollout/            |          |
|    ep_len_mean      | 26.2     |
|    ep_rew_mean      | 26.2     |
|    exploration_rate | 0.983    |
| time/               |          |
|    episodes         | 4        |
|    fps              | 1843     |
|    time_elapsed     | 0        |
|    total_timesteps  | 105      |
| train/              |          |
|    learning_rate    | 0.0001   |
|    loss             | 0.521    |
|    n_updates        | 1        |
----------------------------------
```

Key differences:
- `exploration_rate`: DQN uses epsilon-greedy exploration (with probability epsilon, take a random action; otherwise take the best action). This rate typically decays over time.
- `loss`: This is the Q-learning loss (how well the Q-function predicts the true Q-values)
- Different from PPO's policy gradient loss

The `exploration_rate` starts high (near 1.0) and decreases over time as the agent becomes more confident in its learned policy.

### Cell 32: Setting Up DQN Save Path

```python
dqn_path = os.path.join('Training', 'Saved Models', 'DQN_model')
```

**Line 1:** `dqn_path = os.path.join('Training', 'Saved Models', 'DQN_model')`

Creates a file path for saving the DQN model, separate from the PPO model path. This allows you to keep both models for comparison.

### Cell 33: Saving the DQN Model

```python
model.save(dqn_path)
```

**Line 1:** `model.save(dqn_path)`

Saves the DQN model to disk. Unlike the automatic saving by `EvalCallback`, this saves the current model (after all training is complete) rather than the best model during training.

The model will be saved as `DQN_model.zip` in the `Training/Saved Models/` directory.

### Cell 34: Loading the DQN Model

```python
model = DQN.load(dqn_path, env=env)
```

**Line 1:** `model = DQN.load(dqn_path, env=env)`

Loads the saved DQN model. The process is the same as loading a PPO model, but we use `DQN.load()` instead of `PPO.load()`.

### Cell 35: Evaluating the DQN Model

```python
evaluate_policy(model, env, n_eval_episodes=10, render=True)
```

**Line 1:** `evaluate_policy(model, env, n_eval_episodes=10, render=True)`

Evaluates the DQN model using the same evaluation function. The function works with any Stable-Baselines3 algorithm, so the code is identical regardless of whether you're evaluating PPO, DQN, or another algorithm.

### Cell 36: Closing the Environment

```python
env.close()
```

**Line 1:** `env.close()`

Closes the environment to free resources.

### Cell 37: Loading DQN for Visualization

```python
from stable_baselines3 import DQN

env = gym.make("CartPole-v1", render_mode="human")

model = DQN.load(
    "Training/Saved Models/DQN_model",
    env=env,
    device="cpu"  # or "cuda"
)
```

**Line 1:** `from stable_baselines3 import DQN`

Re-importing DQN (ensuring it's available).

**Line 2:** `env = gym.make("CartPole-v1", render_mode="human")`

Creating a new environment with rendering enabled for visualization.

**Line 3-6:** `model = DQN.load(...)`

Loading the DQN model with some additional parameters:
- `"Training/Saved Models/DQN_model"`: Path to the saved model
- `env=env`: The environment to use (needed for some algorithms)
- `device="cpu"`: Explicitly specify to use CPU. You could use `"cuda"` if you have a GPU and want to use it for faster inference (though for CartPole, the difference is negligible)

### Cell 38: Evaluating DQN with Visualization

```python
##Evaluation

from stable_baselines3.common.evaluation import evaluate_policy
evaluate_policy(model, env, n_eval_episodes=10, render=True)
```

**Line 1-3:** Same evaluation code as before, but now evaluating the DQN model. You can watch the DQN agent perform and compare its behavior to the PPO agent.

### Cell 39: Closing the Environment

```python
env.close()
```

**Line 1:** `env.close()`

Closes the visualization environment.

### Cell 40: Manual Evaluation of DQN

```python
import gymnasium as gym

env = gym.make("CartPole-v1", render_mode="human")

episodes = 20
for episode in range(episodes):
    obs, info = env.reset()
    terminated = False
    truncated = False
    score = 0

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        score += reward

    print(f"Episode {episode+1}: Score={score}")

env.close()
```

This is the same manual evaluation loop we've used before, but now testing the DQN agent. The code is identical because both PPO and DQN use the same `.predict()` interface.

**Expected Output:** You might see scores like:
```
Episode 1: Score=149.0
Episode 2: Score=173.0
Episode 3: Score=147.0
...
```

The DQN performance might be lower than PPO for CartPole because:
- DQN was trained for 60,000 timesteps, but the early stopping callback might have stopped it early
- DQN can be less sample-efficient than PPO for this particular problem
- The hyperparameters might not be optimally tuned for CartPole

However, DQN is excellent for many other problems, especially those with discrete actions and where off-policy learning is beneficial.

## Comparing PPO and DQN

Both algorithms successfully solve CartPole, but they have different characteristics:

**PPO Advantages:**
- Generally more sample-efficient
- Works well with the default hyperparameters
- Can handle both discrete and continuous actions
- Often faster to train for simple problems

**DQN Advantages:**
- Can learn from old experiences (experience replay)
- Often more stable during training
- Good for problems with discrete actions
- Well-studied and understood

The choice between them depends on your specific problem, computational resources, and requirements.

---

# Conclusion

Congratulations! You've completed a comprehensive tutorial on reinforcement learning with Stable-Baselines3. You've learned:

1. **Environment Setup**: How to install packages, create environments, and understand action/observation spaces
2. **Random Baseline**: How to test environments with random agents to establish performance baselines
3. **PPO Training**: How to train agents using Proximal Policy Optimization
4. **Model Management**: How to save, load, and evaluate trained models
5. **Advanced Features**: How to use callbacks, early stopping, custom architectures, and TensorBoard logging
6. **Alternative Algorithms**: How to use Deep Q-Networks as an alternative approach

## Next Steps

Now that you understand the fundamentals, you can:

- **Try Different Environments**: Experiment with other Gymnasium environments (LunarLander, MountainCar, Atari games, etc.)
- **Tune Hyperparameters**: Adjust learning rates, network architectures, and other parameters to improve performance
- **Implement Custom Environments**: Create your own environments for specific problems
- **Explore Other Algorithms**: Try A2C, SAC, TD3, or other algorithms in Stable-Baselines3
- **Read the Documentation**: Stable-Baselines3 has extensive documentation with many advanced features

## Key Takeaways

- Reinforcement learning involves an agent learning through trial and error
- Stable-Baselines3 provides easy-to-use implementations of state-of-the-art algorithms
- The same code structure works across different algorithms and environments
- Callbacks and logging make training more manageable and debuggable
- Different algorithms have different strengths—choose based on your problem

Happy learning, and good luck with your reinforcement learning projects!

