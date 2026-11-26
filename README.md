Formula E Racing Agent – Autonomous Learning & Optimisation
Game URL

Official game: https://game.agenticengineering.aveva.com/

The agent will interact with this browser-based game to learn the vehicle configuration, understand the racing environment, optimise electric energy usage and develop an autonomous racing strategy.

1. Project Overview

The objective of this project is to build an autonomous AI agent capable of learning how to play a browser-based Formula E racing game.

The agent will interact with the actual game, understand the car configuration and performance parameters, learn the characteristics of the track, recognise obstacles and opportunities, and progressively improve its racing strategy.

Rather than relying on a fixed set of instructions, the agent should learn through observation, experimentation, analysis and repeated racing attempts.

The ultimate goal is:

Complete the full race distance specified by the game in the shortest possible time.

The agent should learn not only how to drive efficiently, but also how to configure the car to achieve the best possible overall performance.

2. Primary Objectives

The project has five main learning objectives:

Understand the car: Investigate the vehicle configuration, specifications, upgrade levels and available options.
Optimise performance: Discover which car parameters have the greatest impact on speed, acceleration, handling, energy consumption and overall race performance.
Understand energy management: Learn how the available electric energy is consumed, recovered and balanced throughout a race.
Understand the track: Recognise obstacles, road features, opportunities and sections of the track that offer advantages.
Optimise racing strategy: Learn how to complete the full distance as quickly as possible while avoiding crashes, unnecessary delays and inefficient energy usage.
3. Learning the Car Configuration

An important part of the learning process will involve visiting the game's website and exploring the Garage or car configuration sections.

The game provides a tab or interface where the different aspects of the car can be inspected.

The agent must investigate this area before attempting to optimise its racing performance.

3.1 Car specifications

The agent should systematically explore:

Every available aspect of the car.
The specifications associated with each component.
The current level of each specification.
The available upgrade levels.
The performance implications of changing individual parameters.
Any dependencies or interactions between different specifications.

The agent should build a structured understanding of the available car configuration.

3.2 Electric energy management

This is particularly important because the game is based on Formula E.

The agent must investigate the available options that affect electric energy usage and understand how these interact with vehicle performance.

It should learn:

Which settings increase or reduce energy consumption.
Which options influence acceleration and maximum speed.
How energy usage changes under different driving conditions.
Whether particular settings improve efficiency at the expense of performance.
How to balance energy consumption against the need to maintain racing speed.
How to achieve the best overall energy strategy across the complete race distance.

The objective is not necessarily to maximise speed at every moment.

Instead, the agent must discover the best combination of vehicle setup and energy management that produces the fastest successful completion of the entire race.

3.3 Configuration experimentation

The agent should experiment with different car configurations.

Each experiment should record:

The initial car specifications.
The selected component levels.
The selected energy-management options.
The race distance completed.
The total race time.
Energy consumption.
Any crashes or failed attempts.

By comparing results, the agent should gradually identify which configurations produce the best results.

It should retain successful configurations and avoid repeatedly testing combinations that have already demonstrated poor performance, unless further experimentation is justified.

4. Learning the Race Environment

The agent must learn to understand the actual racing environment through continuous observation.

It should initially use screen recognition and computer vision to identify relevant elements of the game.

Where useful game-state information is accessible through the browser, the agent may also use that information to improve its understanding.

4.1 Track recognition

The agent should learn to identify:

The available racing lanes.
The player's current position.
The position of other vehicles.
Obstacles and hazards.
Road markings and track features.
Changes in road conditions.
Distance travelled.
Remaining race distance.
Vehicle speed and energy levels.

It should also track objects over multiple frames to estimate their movement and predict potential collisions.

4.2 Understanding rewarding road features

An important learning objective is to discover which sections and features of the road are most beneficial to the player.

The agent should investigate:

Which road positions or sections provide advantages.
Whether particular lanes offer better racing opportunities.
Whether certain road features improve energy recovery or reduce energy consumption.
Whether particular sections allow higher speeds.
Whether there are opportunities to gain time by selecting a particular route.
Whether some apparently rewarding features introduce additional risks.

The agent should not assume that a road feature is beneficial simply because it looks advantageous.

It must observe the outcome, measure the effect and learn whether using that feature improves the overall race result.

4.3 Obstacle recognition

The agent must learn to recognise and classify obstacles.

It should understand:

The different types of obstacles.
Their positions across the available lanes.
Their movement and approach speed.
The distance at which they become dangerous.
Whether they can be avoided by changing lanes or jumping.
Whether combinations of obstacles require advance planning.

The agent should learn to anticipate obstacles rather than react only when they are immediately in front of the car.

5. Autonomous Driving

The game uses keyboard controls to operate the vehicle.

The agent must learn to control the car autonomously through these controls.

The initial control system should support:

Switching between the three available lanes.
Jumping over obstacles where appropriate.
Maintaining a safe racing line.
Avoiding collisions.
Selecting actions based on predicted obstacles and available opportunities.

The agent should consider what is happening ahead of the vehicle rather than making decisions based exclusively on the current screen.

For example, moving into an apparently clear lane may be a poor decision if another obstacle is approaching that lane.

The agent should therefore evaluate the next several seconds of the race before selecting an action.

6. Learning and Optimisation Strategy

The project should be developed in stages.

Stage 1 – Game Understanding

Explore the game and understand its mechanics.

Tasks:

Open https://game.agenticengineering.aveva.com/.
Identify the different game screens and menus.
Understand how a race starts and finishes.
Identify the car configuration interface.
Catalogue the available specifications and upgrade levels.
Understand the energy-management options.
Identify the available keyboard controls.
Understand the full race distance and scoring system.

Deliverable: A structured description of the game, its configuration options and its mechanics.

Stage 2 – Car Configuration Learning

Investigate how the vehicle setup affects performance.

Tasks:

Record the initial configuration.
Understand each available specification.
Experiment with individual configuration changes.
Measure their effects on speed, energy and race performance.
Identify interactions between different settings.
Establish promising baseline configurations.

Deliverable: A car configuration knowledge base and an initial optimised setup.

Stage 3 – Visual Recognition

Build the system that observes the actual game.

Tasks:

Capture the browser screen.
Identify the three racing lanes.
Detect obstacles and other vehicles.
Track object movement.
Read the distance and performance indicators.
Identify road features and potential rewards.

Deliverable: A working visual recognition system that can describe the current racing situation.

Stage 4 – Autonomous Driving

Build an initial driving agent.

Tasks:

Control the vehicle using keyboard inputs.
Switch lanes when appropriate.
Jump over obstacles.
Predict collisions.
Record decisions and their outcomes.

Initially, the agent can use a relatively simple decision-making strategy.

Deliverable: An agent capable of completing autonomous racing attempts.

Stage 5 – Reinforcement Learning

Introduce a learning mechanism that improves through experience.

The agent should record:

What it observed.
What action it selected.
Why it selected that action, where available.
What happened after the action.
Whether the action improved or worsened the race.
The distance travelled.
The time taken.
The remaining energy.
Whether the run ended in a collision or successful completion.

Use these experiences to improve future decisions.

Potential learning techniques include:

Q-learning for relatively simple state representations.
Deep reinforcement learning where the state space is more complex.
PPO (Proximal Policy Optimization) for more advanced decision-making.

The algorithm should be selected based on the complexity of the game and the quality of the available observations.

Deliverable: An agent that improves its driving decisions through repeated experience.

Stage 6 – Full Race Optimisation

The final stage combines all the learning components.

The agent should optimise:

Car configuration.
Electric energy management.
Lane selection.
Obstacle avoidance.
Jump timing.
Road-feature selection.
Driving speed.
Overall race strategy.

The objective is to find the best combination of setup and driving behaviour that completes the entire race in the shortest possible time.

A race that achieves a high speed but crashes before the finish must not be considered a successful result.

7. Performance Measurement

The main performance metric is the time required to complete the full race distance.

Other metrics should help explain how the agent achieves its results.

Metric	Purpose
Total race time	Primary optimisation objective
Race completion	Confirms the full distance was achieved
Distance travelled	Measures progress
Average speed	Measures overall pace
Energy consumed	Measures energy efficiency
Remaining energy	Helps evaluate energy strategy
Number of collisions	Measures driving safety
Number of lane changes	Evaluates driving efficiency
Successful obstacle avoidance	Measures obstacle-handling ability
Car configuration	Connects setup to performance

The agent should maintain a record of its best successful race.

It should also distinguish between:

Fast but unsuccessful attempts.
Successful but inefficient attempts.
Successful and optimised attempts.
8. Experience Database

All experiments and races should be recorded.

A database should contain the following information.

Car configurations
Configuration identifier.
Component specifications.
Component levels.
Energy-management settings.
Experiment date.
Race results
Race identifier.
Configuration identifier.
Total distance.
Completion status.
Total race time.
Average speed.
Energy usage.
Collisions.
Final race state.
Driving decisions
Current game state.
Player lane.
Nearby obstacles.
Available opportunities.
Selected action.
Outcome.
Reward or penalty.
Learning history
Number of training runs.
Policy or model version.
Average completion time.
Best completion time.
Successful completion rate.
Changes in performance over time.

This information will allow the agent to understand why certain configurations and driving strategies perform better than others.

9. Technical Architecture

The initial implementation will use Python.

Component	Proposed technology
Browser interaction	Playwright or browser automation
Screen capture	MSS
Image processing	OpenCV
Keyboard control	PyAutoGUI or browser input
Learning engine	PyTorch
Reinforcement learning	Stable-Baselines3 / PPO
Experience database	SQLite
Data analysis	Pandas
Monitoring dashboard	Streamlit

Where the game exposes reliable internal state information, the agent may use it as an additional observation source.

However, the system should retain the ability to interpret the game visually.

This will make the project less dependent on any particular implementation of the game.

10. Important Design Principles

The project should follow these principles:

Learn before optimising: Understand the game and the vehicle specifications before attempting complex optimisation.
Experiment systematically: Change parameters in a controlled way so that their effects can be measured.
Measure actual performance: Do not assume that a configuration or strategy is beneficial without testing it.
Learn from failure: Every collision and unsuccessful race should provide useful information.
Consider the complete race: Optimise the entire distance, not just individual sections.
Balance speed and energy: A fast start is not necessarily the fastest overall race.
Preserve successful discoveries: Store configurations and strategies that produce good results.
Improve continuously: Use historical performance to guide future experiments.
11. Final Goal

The finished system should be capable of:

Visiting and understanding the game's configuration interface.
Reading and interpreting the car specifications.
Learning how the available upgrades affect performance.
Understanding and optimising electric energy usage.
Observing the actual racing environment.
Recognising obstacles and rewarding road features.
Driving autonomously using keyboard controls.
Learning from hundreds of racing attempts.
Improving both its car setup and driving strategy.
Completing the full race distance in the shortest possible time.

Ultimately, the goal is to create an autonomous Formula E racing agent that can independently discover the most effective vehicle configuration, energy strategy and driving behaviour.

Success is measured by the fastest verified completion of the full race distance, not simply by the longest survival time.