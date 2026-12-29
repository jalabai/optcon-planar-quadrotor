#
# OPTCON-RL 2026/2027
# Task 5 - Animation of the quadrotor executing Task 4 (MPC tracking)
#

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

import parameters
import dynamics as dyn
import common
import reference_curve
from plots import BLUE, ORANGE, BLACK, style_axes

FPS = 20              # frames per second
SPEED = 1.0           # 1: real time, 0.5: half speed
HOLD = 1.0            # seconds on the last frame
THRUST_SCALE = 0.03   # length of the arrows of the thrusts [m/N]


def load_mpc_trajectory(prm):
  """
    Closed loop of the MPC from the largest perturbation of Task 4 (main_task4.py)
  """
  x_file = os.path.join(prm.save_dir, 'x_mpc_large.npy')
  if not os.path.isfile(x_file):
    raise FileNotFoundError(f"{x_file} not found: run main_task4.py first")
  return np.load(x_file), np.load(os.path.join(prm.save_dir, 'u_mpc_large.npy'))


def body_ends(xx):
  """
    Positions of the two propellers: F1 at +d along the body, F2 at -d (Figure 1 of the assignment)
  """
  axis = dyn.dd * np.array([np.cos(xx[2]), np.sin(xx[2])])
  return np.array([xx[:2] + axis, xx[:2] - axis])


def thrust_vectors(xx, uu):
  """
    Arrows of F1 and F2, orthogonal to the body
  """
  return THRUST_SCALE * uu[:,None] * np.array([- np.sin(xx[2]), np.cos(xx[2])])


def draw_quadrotor(ax, xx, uu, alpha=1.0):
  """
    Body, center of mass and thrusts at the state xx with the input uu

    Return
      - the three artists, updated by the animation
  """
  ends = body_ends(xx)
  body, = ax.plot(ends[:,0], ends[:,1], color=BLACK, lw=5, solid_capstyle='round', alpha=alpha, zorder=4)
  center, = ax.plot(*xx[:2], marker='o', ms=8, color=BLUE, markeredgecolor='white', alpha=alpha, zorder=5)
  arrows = ax.quiver(*ends.T, *thrust_vectors(xx, uu).T, angles='xy', scale_units='xy', scale=1,
                     color=ORANGE, width=0.006, alpha=alpha, zorder=3)
  return body, center, arrows


def path_axes(ax, xx, xx_ref):
  """
    Axes of the plane (y, z), with the reference curve and room for the quadrotor around the path
  """
  ax.plot(xx_ref[0], xx_ref[1], color=BLACK, lw=1.2, ls='--', zorder=2.5, label='reference')
  points = np.hstack([xx[:2], xx_ref[:2]])
  ax.set_xlim(points[0].min() - 0.4, points[0].max() + 0.4)
  ax.set_ylim(points[1].min() - 0.25, points[1].max() + 0.5)
  ax.set_aspect('equal')
  ax.set_xlabel(dyn.state_labels[0])
  ax.set_ylabel(dyn.state_labels[1])
  style_axes(ax)


def create_animation(xx, uu, xx_ref, prm):
  """
    Quadrotor along the path (left) and thrusts with their bounds (right)

    Return
      - fig, animation, number of frames
  """
  TT = xx.shape[1]
  time = np.arange(TT) * dyn.dt

  samples = np.arange(0, TT, max(int(round(SPEED / (FPS * dyn.dt))), 1))
  samples = np.concatenate([samples, np.full(int(HOLD * FPS), TT - 1)])

  fig = plt.figure(figsize=(11, 5), layout='constrained')
  grid = fig.add_gridspec(2, 2, width_ratios=[1.6, 1])
  ax = fig.add_subplot(grid[:,0])
  axes_u = [fig.add_subplot(grid[ii,1]) for ii in range(2)]

  path_axes(ax, xx, xx_ref)
  trail, = ax.plot([], [], color=BLUE, lw=2, label='quadrotor (MPC)')
  body, center, arrows = draw_quadrotor(ax, xx[:,0], uu[:,0])
  ax.legend(loc='upper left', frameon=False, ncols=2)
  clock = ax.text(0.98, 0.03, '', transform=ax.transAxes, ha='right')

  lines, dots = [], []
  for ii, ax_u in enumerate(axes_u):
    if prm.mpc_u_min is not None:
      for bound in (prm.mpc_u_min[ii], prm.mpc_u_max[ii]):
        ax_u.axhline(bound, color=BLACK, lw=1.2, ls='--')
    lines.append(ax_u.plot([], [], color=ORANGE, lw=2)[0])
    dots.append(ax_u.plot([], [], marker='o', ms=7, color=ORANGE, markeredgecolor='white')[0])
    ax_u.set_xlim(0, time[-1])
    ax_u.set_ylim(-1, 16)
    ax_u.set_ylabel(dyn.input_labels[ii])
    style_axes(ax_u)
  axes_u[0].set_title('Thrusts and their bounds (dashed)')
  axes_u[1].set_xlabel('time [s]')
  ax.set_title('Planar quadrotor: MPC tracking from a perturbed initial condition')

  # The layout is computed once: doing it again at every frame would be very slow
  fig.canvas.draw()
  fig.set_layout_engine('none')

  def update(tt):
    trail.set_data(xx[0,:tt+1], xx[1,:tt+1])
    ends = body_ends(xx[:,tt])
    body.set_data(ends[:,0], ends[:,1])
    center.set_data([xx[0,tt]], [xx[1,tt]])
    arrows.set_offsets(ends)
    arrows.set_UVC(*thrust_vectors(xx[:,tt], uu[:,tt]).T)
    clock.set_text(f't = {time[tt]:.1f} s')
    for ii in range(2):
      lines[ii].set_data(time[:tt+1], uu[ii,:tt+1])
      dots[ii].set_data([time[tt]], [uu[ii,tt]])
    return [trail, body, center, arrows, clock, *lines, *dots]

  animation = FuncAnimation(fig, update, frames=samples, interval=1000 / FPS, blit=True, repeat=True)

  return fig, animation, len(samples)


def plot_snapshots(xx, uu, xx_ref, times):
  """
    The quadrotor at a few instants, on the same axes: a still version of the animation for the report
  """
  fig, ax = plt.subplots(figsize=(8.5, 6.2), layout='constrained')
  path_axes(ax, xx, xx_ref)
  ax.plot(xx[0], xx[1], color=BLUE, lw=2, label='quadrotor (MPC)')
  for t_snap in times:
    tt = min(int(round(t_snap / dyn.dt)), xx.shape[1] - 1)
    draw_quadrotor(ax, xx[:,tt], uu[:,tt], alpha=0.75)
    ax.annotate(f'{t_snap:g} s', xx[:2,tt], xytext=(0, -16), textcoords='offset points', ha='center', fontsize=9)
  ax.legend(loc='upper left', frameon=False, ncols=2)
  ax.set_title('MPC tracking: snapshots, with the thrusts')
  return fig


def run(prm):
  """
    Animation of the MPC closed loop of Task 4 from the largest perturbation

    Saves task5_animation.gif and task5_snapshots.pdf in prm.save_dir

    Return
      - dictionary with 'duration': length of the animation in seconds
  """
  xx, uu = load_mpc_trajectory(prm)
  xx_ref, _ = reference_curve.smooth_reference(xx.shape[1], prm)

  fig, animation, n_frames = create_animation(xx, uu, xx_ref, prm)

  gif_file = os.path.join(prm.save_dir, 'task5_animation.gif')
  print(f'Saving {gif_file} ({n_frames} frames, {n_frames / FPS:.0f} s)...', flush=True)
  animation.save(gif_file, writer=PillowWriter(fps=FPS), dpi=80)

  figures = {'task5_snapshots': plot_snapshots(xx, uu, xx_ref, [0, 0.6, 3.4, 4.1, 4.6, 5.0, 5.5, 6.0, 6.6])}
  common.finalize(prm, figures)       # with show_plots, the animation is also played in a window

  return {'duration': n_frames / FPS}


if __name__ == '__main__':
  run(parameters)
