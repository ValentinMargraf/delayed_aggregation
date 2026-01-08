# -*- coding: utf-8 -*-


#from push_utils import b2WorldInterface, make_base, create_body, end_effector, run_simulation
from .push_utils import b2WorldInterface, make_base, create_body, end_effector, run_simulation
import torch
import numpy as np
#from synthetic import tracker

class PushReward:
    def __init__(self, verbose=False):

        # domain of this function
        self.xmin = [-5., -5., -10., -10., 2., 0., -5., -5., -10., -10., 2., 0., -5., -5.]
        self.xmax = [5., 5., 10., 10., 30., 2.*np.pi, 5., 5., 10., 10., 30., 2.*np.pi, 5., 5.]
        self.lb = np.array(self.xmin)
        self.ub = np.array(self.xmax)
        self.dim = 14

        # starting xy locations for the two objects
        self.sxy = (0, 2)
        self.sxy2 = (0, -2)
        # goal xy locations for the two objects
        self.gxy = [4, 3.5]
        self.gxy2 = [-4, 3.5]
        #self.tracker = tracker('RobotPush14'+'/'+method, verbose=verbose)

    @property
    def f_max(self):
        # maximum value of this function
        return  (np.linalg.norm(np.array(self.gxy) - np.array(self.sxy)) \
            + np.linalg.norm(np.array(self.gxy2) - np.array(self.sxy2)))


    @property
    def dx(self):
        # dimension of the input
        return self._dx

    def __call__(self, X: torch.Tensor) -> torch.Tensor:

        # Ensure 2D: (n, 14)
        if X.ndim == 1:
            X = X.unsqueeze(0)

        results = []
        for x in X:
            results.append(self.run_single_sim(x))

        # Stack results into a tensor of shape (n,1)
        return torch.stack(results)

    def run_single_sim(self, argv: torch.Tensor) -> torch.Tensor:
        """
        Run a single simulation using PyTorch only.
        Args:
            argv: Tensor of shape (14,) with input parameters
        Returns:
            Tensor with a single reward value (float64)
        """
        # Ensure argv is float64 tensor
        argv = argv.to(torch.float64)

        # Extract parameters
        rx, ry, xvel, yvel, simu_steps, init_angle = argv[0], argv[1], argv[2], argv[3], int(argv[4] * 10), argv[5]
        rx2, ry2, xvel2, yvel2, simu_steps2, init_angle2 = argv[6], argv[7], argv[8], argv[9], int(argv[10] * 10), argv[
            11]
        rtor, rtor2 = argv[12], argv[13]

        results = []

        for _ in range(3):
            initial_dist = torch.linalg.norm(
                torch.tensor(self.gxy, dtype=torch.float64) - torch.tensor(self.sxy, dtype=torch.float64)) + \
                           torch.linalg.norm(torch.tensor(self.gxy2, dtype=torch.float64) - torch.tensor(self.sxy2,
                                                                                                         dtype=torch.float64))

            # Simulation setup (world, bodies, robots) stays the same, because these are external objects
            world = b2WorldInterface(False)
            oshape, osize, ofriction, odensity, bfriction, hand_shape, hand_size = \
                'circle', 1, 0.01, 0.05, 0.01, 'rectangle', (1, 0.3)

            base = make_base(500, 500, world)
            body = create_body(base, world, 'rectangle', (0.5, 0.5), ofriction, odensity, self.sxy)
            body2 = create_body(base, world, 'circle', 1, ofriction, odensity, self.sxy2)

            robot = end_effector(world, (rx.item(), ry.item()), base, init_angle.item(), hand_shape, hand_size)
            robot2 = end_effector(world, (rx2.item(), ry2.item()), base, init_angle2.item(), hand_shape, hand_size)

            ret1, ret2 = run_simulation(
                world, body, body2, robot, robot2,
                xvel.item(), yvel.item(), xvel2.item(), yvel2.item(),
                rtor.item(), rtor2.item(), simu_steps, simu_steps2
            )

            # Convert ret1 and ret2 to torch tensors for calculation
            ret1 = torch.linalg.norm(
                torch.tensor(self.gxy, dtype=torch.float64) - torch.tensor(ret1, dtype=torch.float64))
            ret2 = torch.linalg.norm(
                torch.tensor(self.gxy2, dtype=torch.float64) - torch.tensor(ret2, dtype=torch.float64))

            results.append(-(initial_dist - ret1 - ret2))

        # Stack results into tensor and take mean
        result = torch.stack(results).mean()

        return result


from ConfigSpace import ConfigurationSpace, Float
from carps.objective_functions.objective_function import ObjectiveFunction
from carps.utils.trials import TrialInfo, TrialValue

class PushRewardObjective(ObjectiveFunction):
    def __init__(self, loggers: list = None, seed: int | None = None, verbose: bool = False):
        super().__init__(loggers=loggers)

        # Domain
        self.xmin = np.array([-5., -5., -10., -10., 2., 0., -5., -5., -10., -10., 2., 0., -5., -5.])
        self.xmax = np.array([5., 5., 10., 10., 30., 2 * np.pi, 5., 5., 10., 10., 30., 2 * np.pi, 5., 5.])
        self.dim = len(self.xmin)
        self.seed = seed
        self.verbose = verbose

        # Starting and goal positions
        self.sxy = (0, 2)
        self.sxy2 = (0, -2)
        self.gxy = [4, 3.5]
        self.gxy2 = [-4, 3.5]

        self._configspace = self._create_config_space()

    def _create_config_space(self) -> ConfigurationSpace:
        return ConfigurationSpace({
            f"x{i}": Float(
                bounds=(float(self.xmin[i]), float(self.xmax[i])),
                default=float((self.xmin[i] + self.xmax[i]) / 2),
                name=f"x{i}"
            )
            for i in range(self.dim)
        }, seed=self.seed)

    @property
    def configspace(self) -> ConfigurationSpace:
        return self._configspace

    @property
    def f_max(self) -> float:
        return np.linalg.norm(np.array(self.gxy) - np.array(self.sxy)) + \
            np.linalg.norm(np.array(self.gxy2) - np.array(self.sxy2))


    def _evaluate(self, trial_info: TrialInfo) -> TrialValue:
        x = np.array([trial_info.config[f"x{i}"] for i in range(self.dim)], dtype=np.float64)

        # Extract parameters
        rx, ry, xvel, yvel, simu_steps, init_angle = x[0], x[1], x[2], x[3], int(x[4] * 10), x[5]
        rx2, ry2, xvel2, yvel2, simu_steps2, init_angle2 = x[6], x[7], x[8], x[9], int(x[10] * 10), x[11]
        rtor, rtor2 = x[12], x[13]

        results = []
        for _ in range(3):
            initial_dist = self.f_max

            world = b2WorldInterface(False)
            oshape, osize, ofriction, odensity, bfriction, hand_shape, hand_size = \
                'circle', 1, 0.01, 0.05, 0.01, 'rectangle', (1, 0.3)

            base = make_base(500, 500, world)
            body = create_body(base, world, 'rectangle', (0.5, 0.5), ofriction, odensity, self.sxy)
            body2 = create_body(base, world, 'circle', 1, ofriction, odensity, self.sxy2)

            robot = end_effector(world, (rx, ry), base, init_angle, hand_shape, hand_size)
            robot2 = end_effector(world, (rx2, ry2), base, init_angle2, hand_shape, hand_size)

            ret1, ret2 = run_simulation(world, body, body2, robot, robot2,
                                        xvel, yvel, xvel2, yvel2, rtor, rtor2, simu_steps, simu_steps2)

            ret1 = np.linalg.norm(np.array(self.gxy) - ret1)
            ret2 = np.linalg.norm(np.array(self.gxy2) - ret2)
            results.append(-(initial_dist - ret1 - ret2))  # negative for minimization

        return TrialValue(float(np.mean(results)))
