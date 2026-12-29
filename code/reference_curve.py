#
# OPTCON-RL 2026/2027
# Reference (desired) curves for the planar quadrotor: step (Task 1) and smooth (Task 2)
#
# This file depends on the system. Both curves start and finish at equilibria; the step
# moves between two equilibria, the smooth curve can be any smooth state-input curve
# with that property.
#

import numpy as np
import sympy as sp

import dynamics as dyn


def step_reference(TT, prm):
  """
    Desired state-input curve between the two hovering equilibria of Task 1, with a step at TT/2

    Args
      - TT: number of samples
      - prm: parameters (position_initial, position_final: positions (y, z) of the equilibria)

    Return
      - xx_ref (ns, TT), uu_ref (ni, TT)

    Example
      TT = int(round(prm.tf / dyn.dt))
      xx_ref, uu_ref = reference_curve.step_reference(TT, prm)
  """
  xx_e1, uu_e1 = dyn.hovering_equilibrium(*prm.position_initial)
  xx_e2, uu_e2 = dyn.hovering_equilibrium(*prm.position_final)

  ss = (np.arange(TT) >= TT//2).astype(float)            # profile from 0 to 1: a step at TT/2

  xx_ref = xx_e1[:,None] + (xx_e2 - xx_e1)[:,None] * ss
  uu_ref = uu_e1[:,None] + (uu_e2 - uu_e1)[:,None] * ss  # constant: same input at every hovering equilibrium

  return xx_ref, uu_ref


def smooth_reference(TT, prm):
  """
    Smooth desired state-input curve: the quadrotor hovers at position_initial, flies once along
    an infinity sign centered there (first the right loop, then the left one) and hovers again at
    the same point

      y = y_0 + w/2 sin(alpha(t)),   z = z_0 + h/2 sin(2 alpha(t)),   alpha from 0 to 2 pi

    with w and h its width and height. The infinity sign takes the fraction transition_fraction of the horizon, centered in it. The angle
    alpha follows the ninth-order polynomial with zero derivatives up to the fourth at both ends.

    The roll angle and the thrusts follow from the path (the position is a flat output):

      m y_ddot + f y_dot = - F sin(phi),   m z_ddot + f z_dot + m g = F cos(phi),   F = F1 + F2
      J phi_ddot + f phi_dot = d (F1 - F2)

    phi_ddot contains the fourth derivative of the position: this is why alpha must be so smooth,
    with a fifth-order polynomial phi_dot would jump at the beginning and at the end of the curve.

    The curve satisfies the continuous-time dynamics, but it is not a trajectory of the
    discrete-time system, whose input is constant over each sampling interval.

    Args
      - TT: number of samples
      - prm: parameters (position_initial, infinity_width, infinity_height, transition_fraction)

    Return
      - xx_ref (ns, TT), uu_ref (ni, TT)

    Example
      TT = int(round(prm.tf / dyn.dt))
      xx_ref, uu_ref = reference_curve.smooth_reference(TT, prm)
  """
  time = np.arange(TT) * dyn.dt
  duration = prm.transition_fraction * time[-1]          # duration of the infinity sign
  t_start = (time[-1] - duration) / 2

  # Symbolic curve as a function of the time from the beginning of the infinity sign

  t = sp.symbols('t', real=True)
  ss = t / duration
  alpha = 2 * sp.pi * (126 * ss**5 - 420 * ss**6 + 540 * ss**7 - 315 * ss**8 + 70 * ss**9)

  y_0, z_0 = (float(pp) for pp in prm.position_initial)
  yy = y_0 + prm.infinity_width / 2 * sp.sin(alpha)
  zz = z_0 + prm.infinity_height / 2 * sp.sin(2 * alpha)

  force_y = dyn.mm * yy.diff(t, 2) + dyn.ff * yy.diff(t)
  force_z = dyn.mm * zz.diff(t, 2) + dyn.ff * zz.diff(t) + dyn.mm * dyn.gg

  phi = sp.atan2(- force_y, force_z)
  force = sp.sqrt(force_y**2 + force_z**2)                                # F1 + F2
  difference = (dyn.JJ * phi.diff(t, 2) + dyn.ff * phi.diff(t)) / dyn.dd  # F1 - F2

  curve = [yy, zz, phi, yy.diff(t), zz.diff(t), phi.diff(t), (force + difference) / 2, (force - difference) / 2]
  curve_fn = sp.lambdify(t, curve, modules='numpy', cse=True)

  # Before and after the infinity sign: hovering, i.e., the values of the curve at its ends

  values = np.array(curve_fn(np.clip(time - t_start, 0, duration)))

  xx_ref = values[:dyn.ns]
  uu_ref = values[dyn.ns:]

  return xx_ref, uu_ref
