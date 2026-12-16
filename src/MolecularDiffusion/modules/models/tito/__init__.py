"""TITO: structures one time step ahead of a molecular dynamics frame.

Viguera Diez, Schreiner and Olsson, "Transferable generative models bridge
femtosecond to nanosecond time-step molecular dynamics", Science Advances
12(15), 2026, arXiv:2510.07589. Ported from
https://github.com/olsson-group/tito (commit 75f0f91), MIT licence (copyright
notice in ``LICENSE`` here).

The network (:mod:`.velocity`) is a PaiNN-style message-passing stack that
reads the start frame, then predicts the flow-matching velocity of a noisy
future frame given the lag in ps. Its building blocks are
:mod:`.embedding` (scalar encodings, MLP), :mod:`.painn` (message, update and
readout layers) and :mod:`.graph` (typed edges, spatial features). The
module tree keeps upstream's attribute names, so the released weights load
with a prefix rename only. The task is
``MolecularDiffusion.modules.tasks.flow.tito``.
Import submodules directly; nothing is imported here.
"""
