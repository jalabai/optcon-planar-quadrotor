#
# OPTCON-RL 2026/2027
# Task 4 - Tracking of the reference curve via nonlinear MPC
#

import time

import numpy as np
import matplotlib.pyplot as plt

import parameters
import dynamics as dyn
import common
import plots
import tracking_LQR
import tracking_MPC
import reference_curve


def run(prm):
  """
    Tracking of the smooth reference curve of Task 2 (reference_curve.smooth_reference) with the
    MPC (Newton's method, horizon prm.mpc_T_pred) from the initial conditions
    perturbed by prm.mpc_perturbation_scales * prm.tracking_x0_perturbation; comparison with the
    LQR of Task 3, which tracks the generated trajectory instead and ignores the input bounds.
    All the errors are measured with respect to the reference curve.

    Saves x_mpc.npy, u_mpc.npy in prm.save_dir: the MPC closed loop from the first perturbation,
    and x_mpc_large.npy, u_mpc_large.npy: the one from the last

    Return
      - dictionary with 'comparison': list of (label, xx, uu), MPC and LQR from the first
        perturbation, and 'runs_mpc', 'runs_lqr': the same for all the perturbations
  """
  TT = int(round(prm.tf / dyn.dt))
  xx_ref, uu_ref = reference_curve.smooth_reference(TT, prm)

  xx_gen, uu_gen = common.load_generated_trajectory(prm)
  if xx_gen.shape != xx_ref.shape:
    raise ValueError(f"the generated trajectory has {xx_gen.shape[1]} samples, the reference curve {xx_ref.shape[1]}: "
                     "run main_task2.py again with the current parameters")

  runs_mpc, runs_lqr = [], []
  for scale in prm.mpc_perturbation_scales:
    x0 = xx_ref[:,0] + scale * prm.tracking_x0_perturbation

    print(f'MPC, perturbation x {scale}: running (about half a minute)...', flush=True)
    start = time.perf_counter()
    xx_mpc, uu_mpc = tracking_MPC.track(dyn, xx_ref, uu_ref, x0, prm)
    elapsed = time.perf_counter() - start
    xx_lqr, uu_lqr = tracking_LQR.track(dyn, xx_gen, uu_gen, x0, prm)

    print(f'  {elapsed:.0f} s, {1e3 * elapsed / TT:.0f} ms per step; '
          f'inputs: MPC [{uu_mpc.min():.3f}, {uu_mpc.max():.3f}], LQR [{uu_lqr.min():.3f}, {uu_lqr.max():.3f}]')

    runs_mpc.append((f'perturbation x {scale}', xx_mpc, uu_mpc))
    runs_lqr.append((f'perturbation x {scale}', xx_lqr, uu_lqr))

  common.save_array(prm, 'x_mpc.npy', runs_mpc[0][1])
  common.save_array(prm, 'u_mpc.npy', runs_mpc[0][2])
  common.save_array(prm, 'x_mpc_large.npy', runs_mpc[-1][1])
  common.save_array(prm, 'u_mpc_large.npy', runs_mpc[-1][2])

  def compare(ii):
    return [(f'MPC, horizon {prm.mpc_T_pred}', *runs_mpc[ii][1:]),
            ('LQR (generated trajectory)', *runs_lqr[ii][1:])]

  comparison, comparison_large = compare(0), compare(-1)
  large = f'perturbation x {prm.mpc_perturbation_scales[-1]}'

  u_min, u_max = getattr(prm, 'mpc_u_min', None), getattr(prm, 'mpc_u_max', None)
  bounds_title = 'MPC: inputs and input bounds' if u_min is not None else 'MPC: inputs (no input bounds set: mpc_u_min = None)'

  figures = {}
  figures['task4_trajectory'] = plots.plot_trajectory(*runs_mpc[0][1:], xx_ref, uu_ref, dyn.dt,
                                                    'MPC tracking', labels=('MPC', 'reference'))
  figures['task4_path'] = plots.plot_path(runs_mpc[-1][1], xx_ref, f'MPC tracking: path, {large}',
                                          labels=('MPC', 'reference'))
  figures['task4_error'] = plots.plot_tracking_error(runs_mpc, xx_ref, dyn.dt, 'MPC: tracking error', target='ref')
  figures['task4_inputs'] = plots.plot_inputs(runs_mpc, dyn.dt, bounds_title, u_min, u_max)
  figures['task4_inputs_large'] = plots.plot_inputs(comparison_large, dyn.dt, f'Inputs of MPC and LQR, {large}', u_min, u_max)
  figures['task4_comparison'] = plots.plot_tracking_error(comparison, xx_ref, dyn.dt,
                                                        'Distance from the reference curve: MPC and LQR',
                                                        target='ref')

  common.finalize(prm, figures)

  return {'comparison': comparison, 'runs_mpc': runs_mpc, 'runs_lqr': runs_lqr}


if __name__ == '__main__':
  run(parameters)
