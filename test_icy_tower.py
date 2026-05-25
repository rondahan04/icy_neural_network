import unittest

from icy_tower import IcyTower, PLAYER_H


class IcyTowerPortTests(unittest.TestCase):
    def make_game(self):
        game = IcyTower(render=False)
        game.reset(seed=0)
        return game

    def test_scroll_awards_score_with_speed_multiplier(self):
        game = self.make_game()
        game.y = 100.0
        game.velY = -10.0
        game.jumping = True
        game.onGround = False

        _, _, done = game.step(False, False, False)

        self.assertFalse(done)
        self.assertEqual(game.score, 38)

    def test_air_landing_awards_combo_bonus(self):
        game = self.make_game()
        platform = game.platforms[1]
        game.x = platform['x'] + 10.0
        game.y = platform['y'] - PLAYER_H - 1.0
        game.velY = 2.0
        game.jumping = True
        game.onGround = False

        _, _, done = game.step(False, False, False)

        self.assertFalse(done)
        self.assertEqual(game.score, 15)
        self.assertEqual(game.combo, 1)
        self.assertEqual(game.highestFloor, platform['floorNumber'])

    def test_run_does_not_end_after_600_frames(self):
        game = self.make_game()
        game.frame = 599

        _, _, done = game.step(False, False, False)

        self.assertFalse(done)

    def test_platform_starts_falling_after_standing_240_frames(self):
        game = self.make_game()
        platform = game.platforms[0]
        platform['standTimer'] = 239
        game.x = platform['x'] + 10.0
        game.y = platform['y'] - PLAYER_H
        game.velY = 0.0
        game.jumping = False
        game.onGround = True

        _, _, done = game.step(False, False, False)

        self.assertFalse(done)
        self.assertTrue(platform['falling'])
        self.assertEqual(platform['fallVelY'], 0.0)


if __name__ == '__main__':
    unittest.main()
