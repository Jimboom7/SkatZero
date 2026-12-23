import unittest

import numpy as np
import torch

from skatzero.env.feature_transformations import convert_card_to_action_id, get_card_encoding
from skatzero.env.skat import SkatEnv
from skatzero.evaluation.vec_engine import CARD_ID, VecGames, to_mask
from skatzero.fast.engine import Games, encode_cards
from skatzero.game.game import Game


def play_random_games(gametype, n, seed):
    """ Random games with SkatEnv: deals before discarding, [player, cards, obs, history, legal actions, action] of every decision, rewards """
    rng = np.random.default_rng(seed)
    env = SkatEnv(seed=seed, gametype=gametype)
    deals = {key: [] for key in ('hands', 'skat', 'start', 'blind_hand', 'bids', 'bid_jacks')}
    games, rewards = [], []
    for _ in range(n):
        state, player = env.reset()
        dealer = env.game.round.dealer
        dealer.bid_jacks = rng.integers(5, size=3).tolist() # High values are rare
        state['raw_obs']['bid_jacks'] = dealer.bid_jacks
        state = env.extract_state(state['raw_obs'])
        deals['hands'].append([to_mask(p.current_hand) for p in env.game.players])
        deals['skat'].append(to_mask(dealer.skat))
        deals['start'].append(player)
        deals['blind_hand'].append(bool(env.game.round.blind_hand))
        deals['bids'].append([[bid[suit] == 1 for suit in 'DHSCN'] for bid in dealer.bids])
        deals['bid_jacks'].append(dealer.bid_jacks)

        steps = []
        def choose(player, state):
            action = state['raw_legal_actions'][rng.integers(len(state['raw_legal_actions']))]
            action_id = convert_card_to_action_id(action, get_card_encoding(env.game.state))
            cards = [CARD_ID[card] for card in ([action] if isinstance(action, str) else action)]
            steps.append((player, cards, state['obs'], state['history'], np.array(list(state['legal_actions'].values())), state['legal_actions'][action_id]))
            return action, action_id

        if not env.game.round.blind_hand: # Same steps as in SkatEnv.run
            env.game.state = env.game.get_state(0)
            action, _ = choose(0, env.extract_state(env.game.state))
            state = env.extract_state(env.game.druecken(action))
        while not env.is_over():
            _, action_id = choose(player, state)
            state, player = env.step(action_id)
        games.append(steps)
        rewards.append((env.get_rewards(False), env.get_rewards(True)))
    return {key: np.array(value) for key, value in deals.items()}, games, np.array(rewards)


class TestGames(unittest.TestCase):
    def compare_with_env(self, gametype, n, seed):
        deals, steps, rewards = play_random_games(gametype, n, seed)
        rng = np.random.default_rng(seed)
        games = Games(gametype, {key: torch.from_numpy(value) for key, value in deals.items()})

        def compare(idx, player, steps, discard=False):
            obs, history, encoding = games.features(idx, player, discard)
            self.assertTrue(np.array_equal(obs.numpy(), np.array([step[2] for step in steps])))
            self.assertTrue(np.array_equal(history.numpy(), np.array([step[3] for step in steps])))
            cards = torch.tensor([step[1] for step in steps])
            actions = torch.zeros(len(idx), 32).scatter_(1, encode_cards(encoding, torch.arange(len(idx))[:, None], cards), 1)
            self.assertTrue(np.array_equal(actions.numpy(), np.array([step[5] for step in steps])))
            return cards, encoding

        discards = (~games.blind_hand).nonzero()[:, 0]
        self.assertLess(0, len(discards))
        self.assertLess(len(discards), n) # Hand games are tested too
        discards = discards[rng.permutation(len(discards))]
        cards, _ = compare(discards, 0, [steps[i][0] for i in discards], discard=True)
        games.discard(discards, cards)
        self.assertEqual(games.hands.sum((1, 2)).unique().tolist(), [30])

        after_discard = {key: getattr(games, key).numpy().copy() for key in ('hands', 'skat', 'start', 'blind_hand', 'bids', 'bid_jacks')}
        vec_games = VecGames(gametype, after_discard)
        for step_nr in range(30):
            current = [game[step_nr - 30] for game in steps]
            self.assertEqual(games.player.tolist(), [step[0] for step in current])
            legal = games.legal_cards()
            self.assertTrue(np.array_equal(legal.numpy(), vec_games.legal_cards()))
            for player in range(3):
                idx = (games.player == player).nonzero()[:, 0]
                idx = idx[rng.permutation(len(idx))] # Every order has to work
                if len(idx) == 0:
                    self.assertEqual(games.features(idx, player)[0].shape, (0, 555 if player == 0 else 573))
                    continue
                _, encoding = compare(idx, player, [current[i] for i in idx])
                rows, cards = legal[idx].nonzero(as_tuple=True)
                actions = torch.zeros(len(idx), 32).index_put_((rows, encode_cards(encoding, rows, cards)), torch.tensor(1.0))
                self.assertTrue(np.array_equal(actions.numpy(), np.array([current[i][4].sum(0) for i in idx])))
                obs, history, vec_encoding = vec_games.features(idx.numpy(), player)
                fast_obs, fast_history, _ = games.features(idx, player)
                self.assertTrue(np.array_equal(obs, fast_obs.numpy()) and np.array_equal(history, fast_history.numpy()) and np.array_equal(vec_encoding, encoding.numpy()))
            cards = torch.tensor([step[1][0] for step in current])
            games.step(cards)
            vec_games.step(cards.numpy())
        for is_training in (False, True):
            solo = games.rewards(is_training)
            self.assertTrue(np.array_equal(torch.stack((solo, -solo / 4, -solo / 4), 1).numpy(), rewards[:, int(is_training)]))
        self.assertTrue(np.array_equal(games.rewards(False).numpy(), vec_games.rewards()))
        self.assertTrue(torch.equal(games.solo_points + (games.skat * games.points).sum(1) + games.opponent_points, torch.full((n,), 120)))

    def test_suit_game(self):
        self.compare_with_env('D', 80, 1)

    def test_grand(self):
        self.compare_with_env('G', 80, 2)

    def test_deals_are_not_changed(self):
        deals = {key: torch.from_numpy(value) for key, value in play_random_games('D', 5, 3)[0].items()}
        before = {key: value.clone() for key, value in deals.items()}
        games = Games('D', deals)
        idx = (~games.blind_hand).nonzero()[:, 0]
        games.discard(idx, games.hands[idx, 0].int().topk(2)[1])
        for _ in range(30):
            games.step(games.legal_cards().int().argmax(1))
        self.assertTrue(all(torch.equal(before[key], deals[key]) for key in deals))
        deals['blind_hand'].fill_(True) # And the other way round
        self.assertTrue(torch.equal(games.blind_hand, before['blind_hand']))

    def test_all_rewards(self):
        # Random games rarely end with Schwarz or exactly 30, 60 or 90 points
        states = [(points, solo, opponent, blind) for points in range(121) for solo in (True, False) for opponent in (True, False) for blind in (True, False)]
        points, solo_has_trick, opponent_has_trick, blind_hand = (torch.tensor(values) for values in zip(*states))
        n = len(states)
        for gametype in ('D', 'G'):
            games = Games(gametype, {'hands': torch.zeros((n, 3, 32), dtype=torch.bool), 'skat': torch.zeros((n, 32), dtype=torch.bool),
                                     'start': torch.zeros(n, dtype=torch.int64), 'blind_hand': blind_hand,
                                     'bids': torch.zeros((n, 3, 5), dtype=torch.bool), 'bid_jacks': torch.zeros((n, 3), dtype=torch.int64)})
            games.solo_points, games.solo_has_trick, games.opponent_has_trick = points, solo_has_trick, opponent_has_trick
            game = Game(gametype)
            game.init_game()
            for is_training in (False, True):
                expected = []
                for game.round.solo_points, solo, opponent, game.round.blind_hand in states:
                    game.black_soloplayer, game.black_opponent = not solo, not opponent
                    expected.append(game.compute_rewards(is_training)[0])
                self.assertEqual(games.rewards(is_training).tolist(), expected)

if __name__ == '__main__':
    unittest.main()
