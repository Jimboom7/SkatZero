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

class DMCNetLSTM(DMCNet):
    """ Compatibility for older models"""
    def __init__(
        self,
        state_shape,
        action_shape,
        mlp_layers=[512,512,512,512,512]
    ):
        super().__init__(state_shape, action_shape, mlp_layers)