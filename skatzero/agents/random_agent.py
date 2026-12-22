import numpy as np

class RandomAgent():
    def __init__(self, num_actions):
        self.num_actions = num_actions

    @staticmethod
    def step(state):
        return np.random.choice(list(state['legal_actions'].keys()))

    def eval_step(self, state):
        prob = 1 / len(state['legal_actions'])

        info = {}
        info['probs'] = {tuple(action) if isinstance(action, list) else action: prob for action in state['raw_legal_actions']}

        return self.step(state), info
