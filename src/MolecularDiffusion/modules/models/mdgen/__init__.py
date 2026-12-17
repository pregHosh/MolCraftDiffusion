"""MDGen: generative models of molecular dynamics trajectories.

Jing, Stärk, Jaakkola and Berger, "Generative Modeling of Molecular Dynamics
Trajectories", NeurIPS 2024, arXiv:2409.17808. Ported from
https://github.com/bjing2016/mdgen (commit 81482a4). Licences are listed in
``LICENSE`` here (MIT, Apache-2.0 for the OpenFold-derived files).

A trajectory window of ``T`` frames of an ``L``-residue peptide is encoded
as one SE(3)-invariant token per (frame, residue): the rigid offset of the
residue's backbone frame from the first key frame (7 numbers) and its 7
torsion angles as (sin, cos) pairs (14 numbers). A flow-matching network
(:mod:`.model`) transports Gaussian tokens to data tokens, conditioned on
key frames (forward simulation, interpolation, upsampling, inpainting) or
generating the sequence as well (design, with Dirichlet flow matching).

Modules:

- :mod:`.tokens` the SE(3)-invariant token encoder and decoder, the
  conditioning masks and the windows of each mode.
- :mod:`.pdb_io` the PDB reader of generation inputs.
- :mod:`.ipa` invariant point attention.
- :mod:`.attention` multi-head attention with a bias key and rotary
  positions, and the permutation that maps the released half-split layout
  to the platform's interleaved one.
- :mod:`.model` the latent network ``LatentMDGenModel``.
- :mod:`.transport` the GVP path, the velocity loss, the Euler and adaptive
  Dormand-Prince samplers.
- :mod:`.dirichlet` Dirichlet flow matching for the design head.

Rotations, rigid transforms, the residue tables and the atoms-to-frames
geometry are shared with the dataset and so live in the data layer
(``data/integrations/mdgen_rigid.py`` and ``mdgen_residues.py``; a data
module may not import ``modules``).

The task is ``MolecularDiffusion.modules.tasks.flow.mdgen``. Import
submodules directly; nothing is imported here.
"""
