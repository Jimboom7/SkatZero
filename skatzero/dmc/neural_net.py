import contextlib

import numpy as np

import torch
from torch import nn
from torch.nn import functional as F

class DMCNet(nn.Module):
    def __init__(
        self,
        state_shape,
        action_shape,
        mlp_layers=[512,512,512,512,512]
    ):
        super().__init__()
        input_dim = np.prod(state_shape) + np.prod(action_shape) + 128
        layer_dims = [input_dim] + mlp_layers
        fc = []
        for i in range(len(layer_dims)-1):
            fc.append(nn.Linear(layer_dims[i], layer_dims[i+1]))
            fc.append(nn.ReLU())
        fc.append(nn.Linear(layer_dims[-1], 1))
        self.fc_layers = nn.Sequential(*fc)
        self.lstm = nn.LSTM(105, 128, batch_first=True)

    def forward(self, obs, history, actions):
        lstm_out, (_, _) = self.lstm(history)
        if history.dim() == 2:
            lstm_out = lstm_out[-1:,:] # transforms lstm output to shape (batch_size, hidden_dim)
            lstm_out = torch.repeat_interleave(lstm_out, obs.shape[0], dim=0)
        else:
            lstm_out = lstm_out[:,-1,:] # transforms lstm output to shape (batch_size, hidden_dim)
        obs = torch.cat([lstm_out, obs], dim=-1)
        #obs = torch.flatten(obs, 1)
        #actions = torch.flatten(actions, 1)
        x = torch.cat((obs, actions), dim=1)
        values = self.fc_layers(x).flatten()
        return values

    def action_values(self, obs, history, rows, *cards, amp=False):
        """
        Same values as forward, but every state is only calculated once, no matter how many actions it has.
        rows: index of the state for every action, cards: index (0-31) of its card. Discards have two of them.
        amp: hidden layers with float16, faster on the GPU and exact enough to choose a card
        """
        lstm_out, (_, _) = self.lstm(history)
        weight, bias = self.fc_layers[0].weight, self.fc_layers[0].bias
        x = F.linear(torch.cat([lstm_out[:,-1,:], obs], dim=-1), weight[:,:-32], bias)[rows]
        for card in cards:
            x = x + weight[:,-32:].t()[card] # The action is one hot: Its part of the first layer is one column of the weights
        if amp:
            with torch.autocast(x.device.type, torch.float16):
                x = F.relu(x) / 16 # float16 ends at 65504, so calculate with smaller values
                for layer in self.fc_layers[2:-1:2]:
                    x = F.relu(F.linear(x, layer.weight, layer.bias / 16))
            x = x.float() * 16
        else:
            x = self.fc_layers[1:-1](x)
        return self.fc_layers[-1](x).flatten()

class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.first, self.second = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, x):
        return x + self.second(F.relu(self.first(F.relu(self.norm(x)))))

class DMCNetGrown(DMCNet):
    """
    DMCNet with residual blocks that see the state, but not the card. Their result is added in front of all hidden layers.
    New blocks have no effect at the beginning, so the training of a DMCNet can be continued without losing anything.
    """
    def __init__(
        self,
        state_shape,
        action_shape,
        mlp_layers=[512,512,512,512,512],
        width=1024,
        blocks=4
    ):
        super().__init__(state_shape, action_shape, mlp_layers)
        self.hidden_sizes = mlp_layers
        self.blocks = nn.Sequential(
            nn.Linear(np.prod(state_shape) + 128, width),
            *[ResidualBlock(width) for _ in range(blocks)],
            nn.LayerNorm(width), nn.ReLU(),
            nn.Linear(width, sum(mlp_layers)))
        nn.init.zeros_(self.blocks[-1].weight)
        nn.init.zeros_(self.blocks[-1].bias)

    @staticmethod
    def get_size(weights):
        """ Width and number of the blocks in a state_dict, None for the other networks """
        return (weights['blocks.0.bias'].shape[0], sum(name.endswith('.norm.bias') for name in weights)) if 'blocks.0.bias' in weights else None

    def forward(self, obs, history, actions):
        rows = slice(None)
        if history.dim() == 2: # One state with several actions
            history, obs, rows = history[None], obs[:1], torch.zeros(len(actions), dtype=torch.int64, device=actions.device)
        state = self.get_state(obs, history)
        return self.rate(state, self.fc_layers[0](torch.cat((state[rows], actions), 1)), rows)

    def action_values(self, obs, history, rows, *cards, amp=False):
        """ See DMCNet """
        state = self.get_state(obs, history)
        weight, bias = self.fc_layers[0].weight, self.fc_layers[0].bias
        x = F.linear(state, weight[:,:-32], bias)[rows]
        for card in cards:
            x = x + weight[:,-32:].t()[card]
        return self.rate(state, x, rows, amp)

    def get_state(self, obs, history):
        return torch.cat([self.lstm(history)[0][:,-1,:], obs], dim=-1)

    def rate(self, state, x, rows, amp=False):
        """ x: Result of the first layer for every action, rows: index of its state """
        scale = 16 if amp else 1 # See DMCNet.action_values
        with torch.autocast(x.device.type, torch.float16) if amp else contextlib.nullcontext(): # PyTorch 2.1 has no float16 for the CPU
            additions = (self.blocks(state) / scale).split(self.hidden_sizes, 1)
            x = F.relu(x / scale + additions[0][rows])
            for layer, addition in zip(self.fc_layers[2:-1:2], additions[1:]):
                x = F.relu(F.linear(x, layer.weight, layer.bias / scale) + addition[rows])
        return self.fc_layers[-1](x.float() * scale).flatten()

class DMCNetLSTM(DMCNet):
    """ Compatibility for older models"""
    def __init__(
        self,
        state_shape,
        action_shape,
        mlp_layers=[512,512,512,512,512]
    ):
        super().__init__(state_shape, action_shape, mlp_layers)