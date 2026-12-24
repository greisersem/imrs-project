import unittest
from dataclasses import asdict

import numpy as np
from config import cases, SAMPLE, OFFSET, LIMIT
from maneuvers import ROUTES, schedule
from kinematics import reference
from simulation import build, simulate


class Experiments(unittest.TestCase):
    def test_matrix(self):
        matrix = cases(4.7)
        base = matrix['base'][1]
        self.assertEqual(len(matrix)*len(ROUTES),68)
        for name,(field,cfg) in matrix.items():
            with self.subTest(case=name):
                changed = [k for k,v in asdict(cfg).items() if v != getattr(base,k)]
                self.assertEqual(changed, [] if name=='base' else [field])
                m = build(cfg)
                self.assertAlmostEqual(m.body_mass.sum(),cfg.robot_kg)
                self.assertEqual(m.nbody,6)
                np.testing.assert_allclose(m.geom_friction[:,0],cfg.mu)
                np.testing.assert_allclose(m.geom_solimp[0,:3],[.01,.01,.001])
                np.testing.assert_allclose(m.body('platform').ipos[:2]*(cfg.robot_kg-.6)/cfg.robot_kg,
                                           OFFSET[cfg.com],atol=1e-10)
                np.testing.assert_allclose(m.actuator_forcerange[:,1],LIMIT)
                self.assertAlmostEqual(m.body('platform').pos[2]-.025,cfg.radius)

    def test_targets(self):
        goals = dict(straight=(1,0,0), turn=(0,0,np.pi),
                     arc=(.5,.5,np.pi/2), square=(0,0,2*np.pi))
        for route,goal in goals.items():
            target = reference(schedule(route,.045),.045)
            np.testing.assert_allclose(target[-1,1:],goal,atol=2e-5)
            for radius in (.035,.055):
                ref = reference(schedule(route,radius),radius)
                np.testing.assert_allclose(ref,target,atol=1e-9)

    def test_sensitivity(self):
        from plots import sensitivity
        self.assertAlmostEqual(sensitivity(.8,1,110,100),-.5)
        self.assertIsNone(sensitivity(1,1,110,100))
        self.assertIsNone(sensitivity(.8,1,110,0))

    def test_recording(self):
        cfg = cases(4.7)['base'][1]
        cmd = schedule('turn',cfg.radius)[:501]
        data = simulate(build(cfg),cmd,cfg)
        np.testing.assert_allclose(data[-1,0],500*SAMPLE)
        self.assertGreater(data[-1,9]-data[0,9],0)
        self.assertLessEqual(np.max(abs(data[:,17:21])),LIMIT+1e-9)
        for j in range(4):
            contact = (data[:,29].astype(int) & (1<<j))!=0
            for col in (21+j,25+j):
                np.testing.assert_array_equal(np.isfinite(data[:,col]),contact)

    def test_invalid_mass(self):
        for value in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                cases(value)


if __name__ == '__main__':
    unittest.main()
