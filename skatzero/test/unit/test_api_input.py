import unittest

from api_input import InputError, check_arguments

HAND = 'CJ,DJ,DA,DK,DQ,D7,C9,HA,HT,HK'
VALID = [
    f'BID {HAND} 0',
    f'SKAT_OR_HAND_DECL {HAND} 0 0 0 18',
    f'DISCARD_AND_DECL {HAND},CT,ST 0 0 0 18',
    'CARDPLAY D CJ,DJ,DA,DT,DQ,D9,C7,SA,S9 1 25 0 0 30 DK D7 0 0 ?? 2HA,0D8,1HT',
    f'CARDPLAY G {HAND} 0 0 0 0 0 ?? ?? 1 0 ??', # Hand game, no card played
]

class TestApiInput(unittest.TestCase):
    def assert_invalid(self, line, message):
        with self.assertRaises(InputError) as error:
            check_arguments(line.split(' '))
        self.assertIn(message, str(error.exception))

    def test_valid(self):
        for line in VALID:
            check_arguments(line.split(' '))

    def test_command(self):
        self.assert_invalid('PLAY', 'first argument')
        self.assert_invalid(f'BID {HAND}', 'needs 2 arguments')

    def test_cards(self):
        self.assert_invalid(f'SKAT_OR_HAND_DECL {HAND},CT,ST 0 0 0 18', 'needs 10 cards, got 12')
        self.assert_invalid('BID CJ,CJ,DA,DK,DQ,D7,C9,HA,HT,HK 0', 'more than once')
        self.assert_invalid('BID C1,DJ,DA,DK,DQ,D7,C9,HA,HT,HK 0', '"C1" is not a card')

    def test_numbers(self):
        self.assert_invalid(f'BID {HAND} 3', 'pos has to be one of')
        self.assert_invalid(f'DISCARD_AND_DECL {HAND},CT,ST 0 0 0 19', '19 is not a possible bid')
        self.assert_invalid(f'CARDPLAY G {HAND} 0 100 30 0 0 ?? ?? 1 0 ??', 'only 120 points')

    def test_cardplay(self):
        # The played cards at the position of the open cards
        self.assert_invalid('CARDPLAY D CJ,DJ,DA,DT,DQ,D9,C7,SA,S9 1 25 0 0 30 DK D7 0 0 2HA,0D8,1HT', 'Expected 10 cards')
        self.assert_invalid('CARDPLAY D CJ,DJ,DA,DT,DQ,D8,C7,SA,S9 1 25 0 0 30 DK D7 0 0 ?? 2HA,0D8,1HT', 'more than once')
        self.assert_invalid('CARDPLAY D CJ,DJ,DA,DT,DQ,D9,C7,SA,S9 1 25 0 0 30 ?? ?? 0 0 ?? 2HA,0D8,1HT', 'knows the skat')
        self.assert_invalid('CARDPLAY D CJ,DJ,DA,DT,DQ,D9,C7,SA,S9 1 25 0 0 30 DK D7 0 0 ?? 1HT,0D8,2HA', 'has to be played by player 2')
        self.assert_invalid(f'CARDPLAY DH {HAND} 0 0 0 0 0 ?? ?? 1 0 ??', 'gametype has to be')

    def test_turn(self):
        # Player 2 won the trick with the higher heart, so it is not our turn
        self.assert_invalid('CARDPLAY D CJ,DJ,DA,DT,DQ,D9,C7,SA,S9 1 4 21 0 30 DK D7 0 0 ?? 2HA,0H7,1HT', 'turn of player 2')

if __name__ == '__main__':
    unittest.main()
