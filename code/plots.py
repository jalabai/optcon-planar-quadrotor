#
# OPTCON-RL 2026/2027
# Plots required by the project
#

import numpy as np
import matplotlib.pyplot as plt

import cost as cst
import armijo
import armijo_merit
import algo_newton_optcon
import algo_sqp_optcon
import dynamics

BLUE, ORANGE, BLACK = '#257de0', '#f47230', '#191919'
BLUES = ['#84b9f3', '#519ced', '#2370cd', '#0e3d7e']      # light to dark: first to last iterates


def style_axes(ax):
  ax.grid(color='#e6e6e6', lw=0.8)
  ax.set_axisbelow(True)
  ax.spines[['top', 'right']].set_visible(False)


def signal_axes(ns, ni, title):
  """
    Figure with one subplot for each signal, on two columns: the states (by columns: with
    x = [positions, velocities] each position is beside its velocity), then the inputs

    The labels are dynamics.state_labels and dynamics.input_labels, if defined.

    Return
      - fig, list of the ns axes of the states, list of the ni axes of the inputs
  """
  rows_x, rows_u = (ns + 1) // 2, (ni + 1) // 2
  fig, axes = plt.subplots(rows_x + rows_u, 2, sharex=True, squeeze=False, layout='constrained',
                           figsize=(9, 1.9 * (rows_x + rows_u) + 0.6))

  axes_x = [axes[ii % rows_x, ii // rows_x] for ii in range(ns)]
  axes_u = [axes[rows_x + ii // 2, ii % 2] for ii in range(ni)]

  labels_x = getattr(dynamics, 'state_labels', [f'$x_{ii+1}$' for ii in range(ns)])
  labels_u = getattr(dynamics, 'input_labels', [f'$u_{ii+1}$' for ii in range(ni)])

  for ax, label in zip(axes_x + axes_u, list(labels_x) + list(labels_u)):
    ax.set_ylabel(label)
    style_axes(ax)
  for ax in axes.flat:
    if ax not in axes_x + axes_u:
      ax.set_visible(False)
  for ax in axes[-1,:]:
    ax.set_xlabel('time [s]')
  fig.suptitle(title)

  return fig, axes_x, axes_u


def plot_trajectory(xx, uu, xx_ref, uu_ref, dt, title, labels=('optimal', 'desired')):
  """
    States and inputs of a trajectory against a reference curve, one subplot per signal

    Example
      fig = plots.plot_trajectory(xx, uu, xx_ref, uu_ref, dyn.dt, 'Optimal trajectory and desired curve')
      fig = plots.plot_trajectory(xx, uu, xx_gen, uu_gen, dyn.dt, 'LQR tracking', labels=('LQR', 'generated'))
  """
  ns, TT = xx.shape
  time = np.arange(TT) * dt

  fig, axes_x, axes_u = signal_axes(ns, uu.shape[0], title)
  for ax, signal, signal_ref in zip(axes_x + axes_u, [*xx, *uu], [*xx_ref, *uu_ref]):
    ax.plot(time, signal, color=BLUE, lw=2, label=labels[0])
    ax.plot(time, signal_ref, color=BLACK, lw=1.2, ls='--', label=labels[1])
  fig.legend(*axes_x[0].get_legend_handles_labels(), loc='outside lower center', ncols=2, frameon=False)

  return fig


def plot_path(xx, xx_ref, title, labels=('optimal', 'desired')):
  """
    Path in the plane of the first two states (for the quadrotor, the position (y, z))

    Example
      fig = plots.plot_path(xx, xx_ref, 'Optimal path and desired curve')
  """
  names = getattr(dynamics, 'state_labels', ['$x_1$', '$x_2$'])

  fig, ax = plt.subplots(figsize=(5.4, 5.2), layout='constrained')
  ax.plot(xx[0], xx[1], color=BLUE, lw=2, label=labels[0])
  ax.plot(xx_ref[0], xx_ref[1], color=BLACK, lw=1.2, ls='--', label=labels[1])
  ax.plot(*xx[:2,0], ls='none', marker='o', ms=9, color=BLUE, markeredgecolor='white', label='start')
  ax.plot(*xx[:2,-1], ls='none', marker='X', ms=9, color=ORANGE, markeredgecolor='white', label='end')
  ax.set_xlabel(names[0])
  ax.set_ylabel(names[1])
  ax.set_aspect('equal', adjustable='datalim')
  style_axes(ax)
  ax.set_title(title)
  fig.legend(loc='outside lower center', ncols=4, frameon=False)

  return fig


def plot_iterations(log, xx_ref, uu_ref, dt, title, n_show=4):
  """
    Desired curve, a few intermediate iterates and the last one

    Example
      fig = plots.plot_iterations(log, xx_ref, uu_ref, dyn.dt, 'Intermediate trajectories')
  """
  xx_iters, uu_iters = log['xx_iters'], log['uu_iters']
  last = len(xx_iters) - 1
  time = np.arange(xx_ref.shape[1]) * dt

  # The iterates change mostly at the beginning: the first ones are shown, then the last one
  shown = list(range(min(n_show, last)))
  colors = [BLUES[int(round(cc))] for cc in np.linspace(0, len(BLUES) - 1, max(len(shown), 2))]

  fig, axes_x, axes_u = signal_axes(xx_ref.shape[0], uu_ref.shape[0], title)
  for ii, ax in enumerate(axes_x + axes_u):
    iters, ref = (xx_iters, xx_ref) if ii < len(axes_x) else (uu_iters, uu_ref)
    jj = ii if ii < len(axes_x) else ii - len(axes_x)
    for kk, color in zip(shown, colors):
      ax.plot(time, iters[kk][jj], color=color, lw=1.5, label=f'iteration {kk}')
    ax.plot(time, iters[last][jj], color=ORANGE, lw=2, label=f'iteration {last} (last)')
    ax.plot(time, ref[jj], color=BLACK, lw=1.2, ls='--', label='desired')
  fig.legend(*axes_x[0].get_legend_handles_labels(), loc='outside lower center', ncols=len(shown) + 2, frameon=False)

  return fig


def plot_convergence(log, title):
  """
    Norm of the descent direction and cost along the iterations (semi-logarithmic scale),
    plus the constraint violation when available (SQP)

    Example
      fig = plots.plot_convergence(log, "Newton's method")       # log returned by solve
  """
  panels = [('descent_norm', 'norm of the descent direction'), ('cost', 'cost')]
  if 'constraint_norm' in log:
    panels.append(('constraint_norm', 'constraint violation'))

  fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.8), layout='constrained')
  for ax, (key, label) in zip(axes, panels):
    ax.semilogy(np.arange(len(log[key])), log[key], color=BLUE, lw=2, marker='o', ms=6)
    ax.set_xlabel('iteration')
    ax.set_ylabel(label)
    ax.xaxis.get_major_locator().set_params(integer=True)
    style_axes(ax)
  fig.suptitle(f'{title}: convergence')

  return fig


def plot_armijo(dyn, log, kk, xx_ref, uu_ref, prm):
  """
    Armijo descent direction plot at iteration kk of Newton's method

    Example
      # Armijo plot of iteration 0; the returned quantities are the ones given to select_stepsize
      fig, cost_fn, JJ, descent_arm = plots.plot_armijo(dyn, log, 0, xx_ref, uu_ref, prm)
  """
  QQT = cst.terminal_weight(dyn, xx_ref[:,-1], uu_ref[:,-1], prm.QQt, prm.RRt)
  xx, uu = log['xx_iters'][kk], log['uu_iters'][kk]

  KK, sigma, dx, du, descent_arm, JJ = algo_newton_optcon.descent_direction(dyn, xx, uu, xx_ref, uu_ref, prm, QQT)

  def cost_fn(stepsize):
    xx_temp, uu_temp = algo_newton_optcon.closed_loop_update(dyn, xx, uu, KK, sigma, stepsize)
    return cst.trajectory_cost(xx_temp, uu_temp, xx_ref, uu_ref, prm.QQt, prm.RRt, QQT, getattr(prm, 'input_bounds', None))

  armijo.select_stepsize(cost_fn, JJ, descent_arm, prm.armijo_stepsize0, prm.armijo_c, prm.armijo_beta,
                         prm.armijo_max_iters, plot=True)
  fig = plt.gcf()
  fig.axes[0].set_title(f'Armijo, iteration {kk}')

  return fig, cost_fn, JJ, descent_arm


def plot_armijo_merit(dyn, log, kk, xx_ref, uu_ref, prm):
  """
    Armijo descent direction plot of iteration kk of the SQP method: merit function
    along the direction, its tangent at zero and the Armijo line, with the tested stepsizes

    Return
      - fig, merit_fn, M0, DM0: the figure and the quantities given to armijo_merit.select_stepsize

    Example
      fig, merit_fn, M0, DM0 = plots.plot_armijo_merit(dyn, log, 0, xx_ref, uu_ref, prm)   # log of algo_sqp_optcon.solve
  """
  QQT = getattr(prm, 'QQT', None)
  if QQT is None:
    QQT = cst.terminal_weight(dyn, xx_ref[:,-1], uu_ref[:,-1], prm.QQt, prm.RRt)
  xx, uu = log['xx_iters'][kk], log['uu_iters'][kk]

  dx, du, lmbd_qp, ss, M0, DM0, JJ = algo_sqp_optcon.descent_direction(dyn, xx, uu, xx_ref, uu_ref, prm, QQT)
  merit_fn = algo_sqp_optcon.merit_function(dyn, xx, uu, dx, du, xx_ref, uu_ref, prm, QQT, ss)

  armijo_merit.select_stepsize(merit_fn, M0, DM0, prm.armijo_stepsize0, prm.armijo_c, prm.armijo_beta,
                               prm.armijo_max_iters, plot=True)
  fig = plt.gcf()
  fig.axes[0].set_title(f'Armijo on the merit function, iteration {kk}')

  return fig, merit_fn, M0, DM0


def plot_tracking_error(runs, xx_des, dt, title, target='gen'):
  """
    Norm of the tracking error for a list of runs (label, xx, uu), with respect to
    the curve xx_des (ns, TT); target is its name in the label of the axis ('gen', 'ref')

    Example
      runs = [('perturbation x 1.0', xx, uu)]                   # one entry for each initial condition
      fig = plots.plot_tracking_error(runs, xx_gen, dyn.dt, 'LQR: tracking error')
      fig = plots.plot_tracking_error(runs, xx_ref, dyn.dt, 'MPC: tracking error', target='ref')
  """
  # TODO 21: compute fig: figure of the norm of the tracking error xx - xx_des of each run along time, semilog
  raise NotImplementedError("TODO 21: compute fig: figure of the norm of the tracking error xx - xx_des of each run along time, semilog")

  return fig


def plot_inputs(runs, dt, title, u_min=None, u_max=None):
  """
    Inputs of a list of runs (label, xx, uu), one panel for each input, with the box
    constraint u_min <= u <= u_max (dashed lines, region outside the box shaded) if given

    Example
      runs = [('perturbation x 1.0', xx, uu)]                   # e.g., the runs of the MPC
      fig = plots.plot_inputs(runs, dyn.dt, 'MPC: inputs', prm.mpc_u_min, prm.mpc_u_max)
  """
  # TODO 25: compute fig: figure of the inputs of the runs along time, with the box [u_min, u_max] if given
  raise NotImplementedError("TODO 25: compute fig: figure of the inputs of the runs along time, with the box [u_min, u_max] if given")

  return fig
