import numpy as np
import torch
import torch.nn as nn
import sklearn
import scipy
from env import Environment as Env
from torch.distributions import Beta
class Agent:
    """""
    RL Agent Template.

    Students should implement:
    - learn(): training logic that interacts with environment
    - get_action(): policy that returns action given state
    """

    def __init__(self):
        # TODO: Initialize any parameters, Q-table, neural network, etc.
        self.model = nn.Sequential(
                nn.Linear(2,64),
                nn.ReLU(),
                nn.Linear(64,64),
                nn.ReLU(),
                nn.Linear(64, 2),
        )
        self.goal_optim = torch.optim.Adam(self.model.parameters(), lr = 1e-3)
        # self.distLoss = torch.norm(currentState - goalState)

        #Adding a baseline in order to reward movements that actually improve positon
        self.baseline_t = 0.0
        self.baseline_beta = 0.98

        pass

    def learn(self, env):
        """
        Train the agent by interacting with the environment.

        Args:
            env: Environment instance with reset() and step() methods

        *** STUDENTS IMPLEMENT THIS ***
        """
        # TODO: Implement learning algorithm
        # Example structure:
        # for episode in range(num_episodes):
        #     state = env.reset()
        #     done = False
        #     while not done:
        #         action = ...  # select action
        #         next_state, reward, done, info = env.step(action)
        #         ...  # update policy/value function
        #         state = next_state
        episodes = 100


        for i in range(episodes):
            state = env.reset()
            done = False
            while not done:
                stateTensor = torch.from_numpy(state.astype(np.float32))
                
                AlphaBeta = self.model(stateTensor)
                alpha = torch.nn.functional.softplus(AlphaBeta[0]) + 1e-3
                beta  = torch.nn.functional.softplus(AlphaBeta[1]) + 1e-3

                dist = torch.distributions.Beta(alpha, beta)
                a = dist.rsample()
                self._last_logp = dist.log_prob(a)

                action = np.array([a.item()], dtype=np.float32)  

                #model_action = self.model(stateTensor)
                #actionVal = model_action.item()
                #actionVal = np.clip(actionVal, 0.0, 1.0)
                #action = np.array([actionVal], dtype=np.float32)

                next_state, reward, done, info = env.step(action)
                # newStateTensor = torch.from_numpy(next_state.astype(np.float32))
                # goalTensor = torch.from_numpy(env.goal.astype(np.float32))

                self.baseline_t = self.baseline_beta * self.baseline_t + ( 1-self.baseline_beta)*float(reward)

                logp = dist.log_prob(a)
                
                advantage = float(reward)  - self.baseline_t
                advantage = np.clip(advantage, -5.0, 5.0)
                entropy = dist.entropy()
                loss = -(logp * advantage) - 0.01 * entropy

                #sets gradients to 0
                self.goal_optim.zero_grad()
                #performs gradient calculations using the our pre-determined loss value.
                loss.backward()
                # The weights of our more complex agent are then updated here.
                self.goal_optim.step()

                state = next_state


        pass

    def get_action(self, state):
        """
        Return action for given state using learned policy.

        Args:
            state: Current state (numpy array)

        Returns:
            action: Action in [A_low_limits, A_upper_limits]

        *** STUDENTS IMPLEMENT THIS ***
        """
        # TODO: Return action based on learned policy
        '''
        Do we need to do this if we can call our model that we created in __init__?
        yes
        '''
        stateTensor = torch.from_numpy(state.astype(np.float32))
        #return Alpha and Beta values so we an optimize learning.s
        AlphaBeta = self.model(stateTensor)
        alpha = torch.nn.functional.softplus(AlphaBeta[0]) + 1e-3
        beta  = torch.nn.functional.softplus(AlphaBeta[1]) + 1e-3

        dist = torch.distributions.Beta(alpha, beta)
        a = dist.sample()
        self._last_logp = dist.log_prob(a)

        mean_a = (alpha / (alpha+beta)).clamp(0.0,1.0)

        action = np.array([mean_a.item()], dtype=np.float32)  
        
        return action   # placeholder
    
