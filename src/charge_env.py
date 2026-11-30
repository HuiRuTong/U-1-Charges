import numpy as np
import gymnasium as gym
from src.charge_space import Charge_Space
from src.rwd_func import *
from C.conditions import *
from C.charges import *

class Charge_Env(gym.Env):
    def __init__(self, max_charge=5, max_steps=15, rwd_func=None, gae_gamma=1, seed=None):
        self.max_charge = max_charge
        self.max_steps = max_steps
        self._np_random_seed = seed
        self._np_random = np.random.default_rng(seed)

        self.observation_space = Charge_Space(max_charge=5, seed=seed)
        self.action_space = gym.spaces.Dict(
                                {
                                 "choose_particle":gym.spaces.Discrete(6, dtype=np.int32),
                                 "choose_generation":gym.spaces.Discrete(3, dtype=np.int32),
                                 "modify_charge":gym.spaces.Discrete(2, dtype=np.int32),
                                }
                            )   # Mostly just here for convention's sake. Goes unused
        self.charges, self.charges_sum, self.curr_coef, self.prev_coef = self.observation_space.sample()

        self.rwd_func = rwd_func
        self.gae_gamma = gae_gamma
        self.rewards_sum = 0.0
        self.steps = 0
        # OK so basically: in constructing this error, I forgot that the yukawa coef was last
        # Not the cube coef.
        # Not that it matters because I'm 99% sure the former is always 0 anyway
        # Which means I probably misinterpreted that part of the paper
        # Either way the conclusion is that I'm kinda dumb

        # self.min_err = np.sum(np.divide(np.abs(self.curr_coef), np.array([10, 100, 1000])))
        self.min_err = np.sum(np.divide(np.abs(self.curr_coef), np.array([10, 100])))

        self.charge_indices = [ (i, j)
                                for i in range(6)
                                for j in range(3 if i < 2 else 2) ]
        # Here for reference. Unused
        # self.particles = {"q":0, "v":1, "e":2, "u":3, "l":4, "d":5}
        # NEW action space:
        # 0, 1: q_1 -+ 1
        # 2, 3: q_2 -+ 1 etc

    def _upd_charges(self):
        """
            Helper function to modify the 3rd charges of each particle
            and coefficients after a change is made.
        """
        self.charges_sum = get_charges_properties(self.charges)

        for i in range(2, 6): 
            self.charges[i, 2] = self.charges_sum[i] - self.charges[i, 0] - self.charges[i, 1]

        for i, curr in enumerate(self.curr_coef):
            self.prev_coef[i] = curr

        self.curr_coef[0] = anomaly_quadratic(self.charges)
        self.curr_coef[1] = anomaly_cubic(self.charges)
        # self.curr_coef[2] = yukawa(self.charges_sum)

    def _log_charges(self, sort_red_charges, log_file):
        """
            Helper function to record each found charge inside a text file

            log_file :
                File where found charges are stored
        """
        for i in range(6):
            log_file.write(f"  {sort_red_charges[i, 0]: }  {sort_red_charges[i, 1]: }  {sort_red_charges[i, 2]: }")
        log_file.write('\n')

    def _get_sort_red_charges(self):
        sorted_charges = get_sorted_charges(self.charges).flatten("C")

        for charge in sorted_charges:    # Ensures that all solutions start with a + charge which makes checking easier
            if not charge:
                continue
            else:
                if charge < 0:
                    sorted_charges = -sorted_charges
                break

        gcd = np.gcd.reduce(sorted_charges)
        sorted_charges = np.reshape(sorted_charges, (6, 3))
        if gcd != 1:
            return np.floor_divide(sorted_charges, gcd)
        return sorted_charges
    
    def _get_charges_tuple(self, sort_red_charges):
        return (tuple(c for c in sort_red_charges.flatten("C")))

    def get_obs(self):
        return self.charges, self.curr_coef, self.min_err, self.steps

    def get_info(self):
        return f"quadratic coef: {self.curr_coef[0]}\ncubic coef: {self.curr_coef[1]}\n"

    def decode_action(self, action):
        charge_idx, mod = divmod(action.item(), 2)
        return *self.charge_indices[charge_idx], mod

    def step(self, action, found_charges, log_file=None):
        chosen_particle, chosen_gen, chosen_mod = self.decode_action(action)

        self.charges[chosen_particle, chosen_gen] += (-1 if not chosen_mod else 1)
        self._upd_charges()

        # To prevent all 0s from being marked as a duplicate
        # and screwing over everything else
        truncated = False
        terminated = False
        if np.all(self.charges == np.zeros((6,3))):
            reward = 0
        elif np.any(np.abs(self.charges) > self.max_charge):    # Duct tape "fix" for third charges exceeding bounds
            
            
            """
                Penalty for going oob; remember to change this!
            """


            reward = 0
            terminated = True
        else:
            sort_red_charges = self._get_sort_red_charges()

            if self._get_charges_tuple(sort_red_charges) in found_charges:


                """
                    Penalty for duplicate solutions; also remember to change this!
                """

                
                reward = 15
                terminated = True
            else:
                if self.rwd_func == min_err_rwd:        # Don't you just fucking wish Python had pointers?
                    reward, terminated, self.min_err = self.rwd_func(found_charges, self._get_charges_tuple(sort_red_charges),
                                                                     self.curr_coef, self.prev_coef, self.min_err, self.gae_gamma)
                else:  
                    reward, terminated = self.rwd_func(found_charges, self._get_charges_tuple(sort_red_charges),
                                                       self.curr_coef, self.prev_coef, self.min_err, self.gae_gamma)

                if terminated and log_file is not None:
                    self._log_charges(sort_red_charges, log_file)

        self.rewards_sum += reward
        self.steps += 1
        if (self.steps >= self.max_steps):
            truncated = True

        return self.get_obs(), reward, terminated, truncated, self.get_info()

    def reset(self, seed=0):
        super().reset(seed=seed)

        self.charges, self.charges_sum, self.curr_coef, self.prev_coef = self.observation_space.sample()
        self.steps = 0
        # self.min_err = np.sum(np.divide(np.abs(self.curr_coef), np.array([10, 100, 1000])))
        self.min_err = np.sum(np.divide(np.abs(self.curr_coef), np.array([10, 100])))

        return self.get_obs(), self.get_info()