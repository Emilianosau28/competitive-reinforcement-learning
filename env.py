import numpy as np
import torch
import torch.nn as nn
import sklearn
import scipy

class Environment:
    """
    MDP Environment Template.

    Students should implement:
    - step(): state transition logic
    - reward(): reward function
    """

    def __init__(self):
        # State space bounds
        self.S_low_limits = np.array([0., 0.])
        self.S_upper_limits = np.array([1., 1.])

        # Action space bounds
        self.A_low_limits = np.array([0.])
        self.A_upper_limits = np.array([1.])

        # Current state
        self.s = None

        # Episode settings
        self.max_steps = 100
        self.current_step = 0

        self.net = nn.Sequential(
                nn.Linear(4,6), # We do 4 neurons of input for  g[0] g[1] s[1] and s[0]
                nn.GELU(),
                nn.Linear(6,6),
                nn.ReLU(),
                nn.Linear(6,2),
        )
        self.goal_optim = torch.optim.Adam(self.net.parameters(), lr = 1e-4)


    def reset(self):
        """Reset environment to initial state. Returns initial state."""
        self.current_step = 0
        self.s = np.random.uniform(self.S_low_limits, self.S_upper_limits)
        #self.s = np.array([0.2, 0.3])
        #simple goal: we did this
        self.goal = np.random.uniform(self.S_low_limits, self.S_upper_limits)
        #self.goal = np.array([0.2, 0.3])
        return self.s.copy()

    def step(self, action):
        """
        Execute action and transition to next state.

        Args:
            action: Action in [A_low_limits, A_upper_limits]

        Returns:
            next_state: The resulting state
            reward: The reward for this transition
            done: Whether the episode has ended
            info: Additional information (dict)

        *** STUDENTS IMPLEMENT THIS ***
        """
        self.current_step += 1

        # TODO: Implement state transition logic

        #The three lines of code below, where we define step size, move, and next state are used to adjust the current location
        # of the agent. step size is a constant to adjust how aggressively we move. 
        step_size = 0.2 * (1 - self.current_step / self.max_steps) + 0.05
        # Move is determined by first subtracting .5 from the action, which is clipped from [0,1], so that half of the potential
        # action values will be negative. We then multiply by 2 and our step size to scale our movements so that we don't move
        # too aggressively/timidly.
        theta = float(2*(np.pi)*action)        # or action.item()
        direction = np.array([0.15*np.cos(theta), 0.15*np.sin(theta)],dtype=np.float32)

        #move[0] = (direction[0] - 0.5) * 2 * step_size 
        #move[1] = (direction[1] - 0.5) * 2 * step_size 

        #move = (direction - 0.5) * 2 * step_size

        move = direction * step_size

        # We now adjust our current agent location using the move calculated.
        #next_state[0] = self.s[0] + move[0]
        #next_state[1] = self.s[1] + move[1]

        next_state = self.s + move

        next_state = np.clip(next_state, self.S_low_limits,self.S_upper_limits) #keeps the next state within the bounds
        
        # Update state
        self.s = next_state
       

        # TODO: Implement reward function
        '''
        This reward function is a binary reward, where a reward is returned if you reach the goal state.'''

        dist = 1-np.linalg.norm(self.s - self.goal)
        r = dist   
        if dist < 0.05:
            r += 1.0
        


        #After updating the state, we then call this function/method, which updates the weights of the 
        # adversarial model, hopefully training it to "run away". It also adjusts the location of the "goal state",
        # this essentially makes it a game of tag.
        self.prey()

        # Check termination
        done = self.current_step >= self.max_steps

        
        return next_state.copy(), r, done, {}
    
    def prey(self):
        
        #Creates valid input for our dueling agent 
        input_0 = np.concatenate([self.s, self.goal]).astype(np.float32)
        #converts our location information into a proper format to be able to determine distance and prediction
        input_1 = torch.from_numpy(input_0)
        stateTensor = torch.from_numpy(self.s.astype(np.float32))
        goalTensor = torch.from_numpy(self.goal.astype(np.float32))

        #New goal location is computed for loss calculation.
        new_goal = goalTensor - (0.1 *self.net(input_1))
        new_goal = torch.clamp(new_goal,0.0,1.0)

        distance = torch.norm(new_goal - stateTensor)
#
        # negative distance because the goal of the machine is the minimize loss therefore it will make the  -distance more negative 
        loss = -distance

        #sets gradients to 0
        self.goal_optim.zero_grad()
        #performs gradient calculations using the our pre-determined loss value.
        loss.backward()
        # The weights of the agent are then updated here.
        self.goal_optim.step()

        #The goal location is then recomputed to actually update the goal location?
        with torch.no_grad():
            new_goal = goalTensor - (0.1 *self.net(input_1))
            new_goal = torch.clamp(new_goal,0.0,1.0)

        #Update the goal
        self.goal = new_goal.detach().cpu().numpy()   