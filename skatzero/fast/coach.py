"""
Coach-guided learning (DouZero+, https://arxiv.org/abs/2204.02558): Most deals are decided before the first card and teach nothing but noise.
A small network sees all cards and predicts if the soloplayer wins, then mainly the open deals are played.

The bidding needs realistic values for discarding and for hand games, so these must not be learned from filtered deals:
A part of the deals is never filtered, discards are only learned from them, and hand games are only removed randomly.
"""
import torch
from torch import nn

UNFILTERED = 0.25 # Share of the played deals


class Coach:
    def __init__(self, device, learning_rate=0.001, batch_size=512): # With 0.0001 as in DouZero+ it learns 10 times slower, but not better
        self.device = device
        self.batch_size = batch_size
        self.kept = 1.0 # Share of the deals that pass the filter
        self.start_frames = 0
        self.net = nn.Sequential(
            nn.Linear(4 * 32 + 3 + 1, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)).to(device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate)

    @staticmethod
    def get_features(deals):
        """ All cards before discarding (the skat is only filled in hand games), forehand, hand game """
        start = deals['start'][:, None] == torch.arange(3, device=deals['start'].device)
        return torch.cat((deals['hands'].flatten(1), deals['skat'], start, deals['blind_hand'][:, None]), 1).float()

    @torch.no_grad()
    def predict(self, deals):
        """ Probability that the soloplayer wins """
        return torch.sigmoid(self.net(self.get_features(deals))[:, 0])

    def choose_deals(self, generator, n, beta):
        """
        Returns n deals and which of them are unfiltered. In the others the probability to win is between beta and 1 - beta.
        """
        unfiltered = round(n * UNFILTERED)
        parts, count = [generator.deal(unfiltered)], unfiltered
        while count < n:
            deals = generator.deal(n)
            probability, blind_hand = self.predict(deals), deals['blind_hand']
            keep = ~((probability < beta) | (probability > 1 - beta))
            share = (keep & ~blind_hand).sum() / (~blind_hand).sum()
            keep = torch.where(blind_hand, torch.rand(n, device=self.device) < share, keep) # Same share of hand games as before
            idx = keep.nonzero()[:, 0]
            parts.append({key: value[idx] for key, value in deals.items()})
            count += len(idx)
            self.kept = 0.95 * self.kept + 0.05 * len(idx) / n
        deals = {key: torch.cat([part[key] for part in parts])[:n] for key in parts[0]}
        return deals, torch.arange(n, device=self.device) < unfiltered

    def learn(self, deals, won):
        """ The filter only depends on the input of the coach, so it can learn from all games. Returns the loss of every deal before learning. """
        features, won = self.get_features(deals), won.float()
        losses = torch.zeros_like(won)
        for rows in torch.randperm(len(won), device=self.device).split(self.batch_size):
            loss = nn.functional.binary_cross_entropy_with_logits(self.net(features[rows])[:, 0], won[rows], reduction='none')
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            losses[rows] = loss.detach()
        return losses

    def state_dict(self):
        return {'net': self.net.state_dict(), 'optimizer': self.optimizer.state_dict(), 'kept': self.kept, 'start_frames': self.start_frames}

    def load_state_dict(self, state):
        self.net.load_state_dict(state['net'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.kept, self.start_frames = state['kept'], state['start_frames']
