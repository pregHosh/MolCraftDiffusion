"""CGFlow autoregressive ODE pose inference and 3DSynthFlow synthesis inference.

Ported from ``tsa87/cgflow`` (commit ``89fe0213``):
``src/cgflow/api/inference.py``, ``src/synthflow/api/api.py``,
and ``src/synthflow/base/algo.py`` (``SyntheticPathSampler3D.sample_inference``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch_geometric.data as gd
from rdkit import Chem

from .model import Integrator, PosePrediction
from .reaction import ligand_tensor_from_rdkit
from .rxnflow_policy import RxnFlowPolicy, load_rxnflow_checkpoint
from .semla import pad_tensors
from .synth_env import (
    MolGraph,
    RxnAction,
    SubsamplingPolicy,
    SynthesisEnv3D,
    SynthesisEnvContext3D,
    extend_tensor,
    remove_dummy,
    thermometer,
)
from .vocab import (
    ConditionBatch,
    LigandBatch,
    LigandTensor,
    PocketBatch,
    PocketEmbedding,
)


@dataclass
class CGFlowStepOutput:
    """Pose-flow output for one molecule after one AR compositional step."""

    mol: Chem.Mol
    xt: torch.Tensor  # [N, 3]
    x1_hat: torch.Tensor  # [N, 3]
    x_equi: torch.Tensor  # [N, 3, d_equi]
    x_inv: torch.Tensor  # [N, d_inv]


class CGFlowInference:
    """Autoregressive ODE sampler wrapping a :class:`PosePrediction` model."""

    def __init__(
        self,
        model: PosePrediction,
        prior_std: float = 3.0,
        max_num_cuts: int = 2,
        t_per_ar_action: float = 0.3,
        max_interp_time: float = 1.0,
    ) -> None:
        self.model = model
        self.prior_std = float(prior_std)
        self.max_ar_steps = int(max_num_cuts) + 1
        self.t_per_ar_action = float(t_per_ar_action)
        self.max_interp_time = float(max_interp_time)
        self.integrator = Integrator(noise_std=0.0)

    def _compute_rel_time(
        self, t: float, gen_times: torch.Tensor
    ) -> torch.Tensor:
        total = torch.clamp(1.0 - gen_times, max=self.max_interp_time)
        return torch.clamp((t - gen_times) / total.clamp(min=1e-6), max=1.0)

    def _compute_end_time(self, gen_times: torch.Tensor) -> torch.Tensor:
        return torch.clamp(gen_times + self.max_interp_time, max=1.0)

    @torch.no_grad()
    def run_step(
        self,
        curr: LigandBatch,
        pocket_embedding: PocketEmbedding,
        gen_steps: torch.Tensor,
        curr_step: int,
        num_inference_steps: int = 50,
    ) -> tuple[LigandBatch, LigandBatch, tuple[torch.Tensor, torch.Tensor]]:
        """Integrate ``curr`` from ``curr_step * t_per_ar_action`` to next step."""
        gen_times = gen_steps.float() * self.t_per_ar_action
        end_times = self._compute_end_time(gen_times)

        curr_t = curr_step * self.t_per_ar_action
        end_t = (
            1.0
            if curr_step >= self.max_ar_steps - 1
            else curr_t + self.t_per_ar_action
        )
        step_size = 1.0 / max(1, int(num_inference_steps))
        n_steps = max(1, round((end_t - curr_t) / step_size))

        predicted: LigandBatch = curr.copy_with(
            coords=torch.zeros_like(curr.coords)
        )  # type: ignore[assignment]
        t = curr_t
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None
        for _ in range(n_steps):
            times = torch.full_like(gen_times, t)
            rel_times = self._compute_rel_time(t, gen_times)
            time_cond = torch.stack([times, rel_times, gen_times], dim=-1)
            cond = ConditionBatch(time_cond, predicted.coords, curr.mask)
            pred_coords, x_equi, x_inv = self.model.decode_with_embedding(
                curr, cond, pocket_embedding=pocket_embedding
            )
            predicted = curr.copy_with(coords=pred_coords)  # type: ignore[assignment]
            curr = self.integrator.step(curr, predicted, t, step_size, end_times)
            hidden = (x_equi, x_inv)
            t += step_size
        assert hidden is not None
        return curr, predicted, hidden

    @torch.no_grad()
    def sample_pose(
        self,
        pocket: PocketBatch,
        ligand: LigandBatch,
        gen_times: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> LigandBatch:
        """Full pose prediction (``t = 0 -> 1``) for a pocket+ligand batch."""
        steps = int(num_steps) if num_steps is not None else int(self.model.T)
        pocket_emb = self.model.encode(pocket)
        bsz, max_len = ligand.atoms.shape
        device = ligand.coords.device
        dtype = ligand.coords.dtype

        if gen_times is None:
            gen_times = torch.zeros((bsz, max_len), device=device, dtype=dtype)
        else:
            gen_times = gen_times.to(device=device, dtype=dtype)

        prior = torch.randn_like(ligand.coords) * self.prior_std
        curr_full: LigandBatch = ligand.copy_with(coords=prior)  # type: ignore[assignment]
        curr = curr_full
        predicted: LigandBatch = curr_full.copy_with(
            coords=torch.zeros_like(curr_full.coords)
        )  # type: ignore[assignment]

        step_size = 1.0 / max(1, steps)
        t = 0.0
        prev_cnt = 0

        for _ in range(steps):
            rel_times = self._compute_rel_time(t, gen_times)
            exp_times = torch.full_like(rel_times, t)
            end_times = self._compute_end_time(gen_times)

            is_gens = (rel_times >= 0) & ligand.mask.bool()
            gen_cnt = int(is_gens.sum().item())
            if gen_cnt != prev_cnt:
                curr = self._mask_ligand_batch(curr_full, is_gens)
                predicted = curr.copy_with(
                    coords=torch.zeros_like(curr.coords)
                )  # type: ignore[assignment]
                prev_cnt = gen_cnt

            _t = pad_tensors([v[m] for v, m in zip(exp_times, is_gens, strict=True)])
            _rt = pad_tensors([v[m] for v, m in zip(rel_times, is_gens, strict=True)])
            _gt = pad_tensors([v[m] for v, m in zip(gen_times, is_gens, strict=True)])
            _et = pad_tensors([v[m] for v, m in zip(end_times, is_gens, strict=True)])

            time_cond = torch.stack([_t, _rt, _gt], dim=-1)
            cond = ConditionBatch(time_cond, predicted.coords, curr.mask)
            pred_coords = self.model.decode(
                curr, cond, pocket_embedding=pocket_emb
            )
            predicted = curr.copy_with(coords=pred_coords)  # type: ignore[assignment]
            curr = self.integrator.step(curr, predicted, t, step_size, end_t=_et)
            curr_full.coords[is_gens] = curr.coords[curr.mask.bool()]
            t += step_size

        return curr_full

    @staticmethod
    def _mask_ligand_batch(
        batch: LigandBatch, masks: torch.Tensor
    ) -> LigandBatch:
        tensors: list[LigandTensor] = []
        for i in range(batch.batch_size):
            m = masks[i]
            tensors.append(
                LigandTensor(
                    atoms=batch.atoms[i][m],
                    charges=batch.charges[i][m],
                    attachments=batch.attachments[i][m],
                    adjacency=batch.adjacency[i][m][:, m],
                    coords=batch.coords[i][m],
                )
            )
        return LigandBatch.from_tensors(tensors)


class SynthFlow3DInference:
    """3DSynthFlow zero-shot pocket-conditional molecule + route generator."""

    def __init__(
        self,
        pose_model: PosePrediction,
        gfn_ckpt_path: str | Path,
        env_dir: str | Path,
        prior_std: float = 3.0,
        max_num_cuts: int = 2,
        t_per_ar_action: float = 0.3,
        max_interp_time: float = 1.0,
        subsampling_ratio: float = 0.1,
        min_sampling: int = 100,
        max_len: int = 3,
        max_nodes: int = 40,
        use_predicted_pose: bool = True,
        temperature: tuple[float, float] = (16.0, 64.0),
        temp_upper_bound: float = 64.0,
        seed: int = 42,
    ) -> None:
        self.device = next(pose_model.parameters()).device
        self.pose_infer = CGFlowInference(
            pose_model,
            prior_std=prior_std,
            max_num_cuts=max_num_cuts,
            t_per_ar_action=t_per_ar_action,
            max_interp_time=max_interp_time,
        )
        self.env = SynthesisEnv3D(env_dir)
        self.policy, meta = load_rxnflow_checkpoint(
            gfn_ckpt_path,
            protocol_names=[p.name for p in self.env.protocols],
            device=self.device,
        )
        d_inv_lig = pose_model.ligand_dec.d_inv
        d_inv_poc = pose_model.pocket_enc.d_inv
        target_atom_feat = meta["x_dim"] - d_inv_lig - d_inv_poc
        self.ctx = SynthesisEnvContext3D(
            self.env,
            num_cond_dim=meta["num_cond_dim"],
            ligand_fm_dim=d_inv_lig,
            pocket_fm_dim=d_inv_poc,
            target_ligand_atom_feat=target_atom_feat,
        )
        self.subsampler = SubsamplingPolicy(
            self.env,
            sampling_ratio=subsampling_ratio,
            min_sampling=min_sampling,
            device=self.device,
            seed=seed,
        )
        self.max_len = int(max_len)
        self.max_nodes = int(max_nodes)
        self.use_predicted_pose = bool(use_predicted_pose)
        self.temperature = (float(temperature[0]), float(temperature[1]))
        self.temp_upper_bound = float(temp_upper_bound)

    @staticmethod
    def _update_mol_cache(mol: Chem.Mol, step: int) -> None:
        if mol.GetNumConformers() == 0:
            mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()))
        coords = mol.GetConformer().GetPositions()
        for aidx in range(mol.GetNumAtoms()):
            atom = mol.GetAtomWithIdx(aidx)
            pos = coords[aidx]
            if (pos == 0.0).all():
                atom.SetIntProp("gen_order", step)
            elif not atom.HasProp("gen_order"):
                atom.SetIntProp("gen_order", max(0, step - 1))
        for aidx in range(mol.GetNumAtoms()):
            atom = mol.GetAtomWithIdx(aidx)
            gord = atom.GetIntProp("gen_order")
            is_dummy = atom.GetSymbol() == "*"
            for neigh in atom.GetNeighbors():
                if is_dummy:
                    neigh.SetBoolProp("is_attachment", True)
                if neigh.GetSymbol() == "*":
                    atom.SetBoolProp("is_attachment", True)
                if neigh.GetIntProp("gen_order") != gord:
                    atom.SetBoolProp("is_attachment", True)
                    neigh.SetBoolProp("is_attachment", True)

    @staticmethod
    def _update_coords(obj: Chem.Mol, prev_coords: np.ndarray) -> np.ndarray:
        out = np.zeros((obj.GetNumAtoms(), 3), dtype=np.float64)
        for atom in obj.GetAtoms():
            if atom.HasProp("react_atom_idx"):
                prev_idx = atom.GetIntProp("react_atom_idx")
                if 0 <= prev_idx < len(prev_coords):
                    out[atom.GetIdx()] = prev_coords[prev_idx]
        return out

    @staticmethod
    def _is_terminate(mol: Chem.Mol) -> bool:
        return all(a.GetSymbol() != "*" for a in mol.GetAtoms())

    def _run_cgflow_batch(
        self,
        graphs: list[MolGraph],
        pocket_emb: PocketEmbedding,
        center: torch.Tensor,
        state_coords: dict[int, np.ndarray],
        traj_idx: int,
        num_steps: int,
    ) -> None:
        if not graphs:
            return
        mols: list[Chem.Mol] = []
        for g in graphs:
            idx = int(g.graph["sample_idx"])
            obj = g.mol
            if traj_idx > 0 and idx in state_coords:
                if g.graph.get("updated", False):
                    state_coords[idx] = self._update_coords(
                        obj, state_coords[idx]
                    )
                obj.GetConformer().SetPositions(state_coords[idx])
            self._update_mol_cache(obj, traj_idx)
            mols.append(obj)

        masked_pairs = [remove_dummy(m) for m in mols]
        masked_mols = [p[0] for p in masked_pairs]
        dummy_masks = [p[1] for p in masked_pairs]

        lig_tensors: list[LigandTensor] = []
        gen_orders: list[torch.Tensor] = []
        center_cpu = center.float().cpu().view(1, 3)
        for m in masked_mols:
            att = torch.tensor(
                [a.HasProp("is_attachment") for a in m.GetAtoms()],
                dtype=torch.bool,
            )
            lt = ligand_tensor_from_rdkit(m, attachments=att)
            # New atoms have zero coords -> initialize from Gaussian prior.
            is_new = (lt.coords == 0.0).all(dim=-1, keepdim=True)
            shifted = lt.coords - center_cpu
            prior = torch.randn_like(shifted) * self.pose_infer.prior_std
            lt = lt.copy_with(coords=torch.where(is_new, prior, shifted))  # type: ignore[assignment]
            lig_tensors.append(lt)
            gen_orders.append(
                torch.tensor(
                    [a.GetIntProp("gen_order") for a in m.GetAtoms()],
                    dtype=torch.int64,
                )
            )

        lig_batch: LigandBatch = LigandBatch.from_tensors(lig_tensors).to(
            self.device
        )  # type: ignore[assignment]
        gen_steps = pad_tensors(gen_orders).to(self.device)
        bsz = lig_batch.batch_size
        exp_pocket: PocketEmbedding = pocket_emb.expand_batch(bsz)  # type: ignore[assignment]
        curr_b, pred_b, (x_equis, x_invs) = self.pose_infer.run_step(
            lig_batch, exp_pocket, gen_steps, traj_idx, num_steps
        )

        for i, g in enumerate(graphs):
            idx = int(g.graph["sample_idx"])
            valid_mask = dummy_masks[i]
            n_val = sum(valid_mask)
            xt = curr_b.coords[i, :n_val].cpu().float() + center_cpu
            x1 = pred_b.coords[i, :n_val].cpu().float() + center_cpu
            xt_ext = extend_tensor(xt, valid_mask)
            x1_ext = extend_tensor(x1, valid_mask)
            x_inv = extend_tensor(
                x_invs[i, :n_val].cpu().float(), valid_mask
            )
            x_equi = extend_tensor(
                x_equis[i, :n_val].cpu().float(), valid_mask
            )

            pose_to_set = x1_ext if self.use_predicted_pose else xt_ext
            g.mol.GetConformer().SetPositions(pose_to_set.double().numpy())
            g.graph["x_inv"] = x_inv.numpy()
            g.graph["x_equi"] = x_equi.numpy()
            g.graph["updated"] = False
            g.is_setup = False
            state_coords[idx] = xt_ext.double().numpy()

    @torch.no_grad()
    def sample_for_pocket(
        self,
        pocket: PocketBatch,
        n: int,
        center: torch.Tensor | None = None,
        num_steps: int = 100,
    ) -> tuple[list[Chem.Mol], list[str]]:
        """Generate ``n`` synthesizable 3D ligands + JSON routes for 1 pocket."""
        self.device = next(self.pose_infer.model.parameters()).device
        self.policy.to(self.device).eval()

        center_t = (
            center.float().cpu()
            if center is not None
            else torch.zeros(3, dtype=torch.float32)
        )
        # Encode the single pocket once.
        pocket_1 = PocketBatch.from_tensors([pocket[0]]).to(self.device)
        pocket_emb = self.pose_infer.model.encode(pocket_1)  # type: ignore[arg-type]
        self.ctx.set_pocket_embedding(
            pocket_emb.inv[0], pocket_emb.coords[0], center_t
        )

        # Sample inverse-temperature conditioning beta ~ U(low, high).
        lo, hi = self.temperature
        betas = torch.empty((n,), device=self.device).uniform_(lo, hi)
        cond_info = thermometer(
            betas,
            n_bins=self.ctx.num_cond_dim,
            vmin=0.0,
            vmax=self.temp_upper_bound,
        )

        graphs = [self.env.new() for _ in range(n)]
        routes: list[list[dict[str, Any]]] = [[] for _ in range(n)]
        done = [False] * n
        valid = [True] * n
        state_coords: dict[int, np.ndarray] = {}

        traj_idx = 0
        while traj_idx < self.max_len:
            active_idxs = [i for i in range(n) if not done[i]]
            if not active_idxs:
                break
            is_last = traj_idx == (self.max_len - 1)
            for i in active_idxs:
                graphs[i].graph.update(
                    {"is_last_step": is_last, "sample_idx": i}
                )
            data_list = [self.ctx.graph_to_data(graphs[i]) for i in active_idxs]
            batch_g = gd.Batch.from_data_list(data_list, follow_batch=["x"]).to(
                self.device
            )
            subspace = self.subsampler.sample()
            cond_active = cond_info[active_idxs]
            fwd_cat = self.policy.forward_categorical(
                batch_g, cond_active, subspace, self.ctx
            )
            aidxs = fwd_cat.sample()
            actions: list[RxnAction] = [
                self.ctx.action_index_to_rxn_action(a) for a in aidxs
            ]

            for i, act in zip(active_idxs, actions, strict=True):
                routes[i].append(
                    {
                        "step": traj_idx,
                        "protocol": act.protocol,
                        "block_type": act.block_type,
                        "block": act.block,
                    }
                )
                try:
                    graphs[i] = g = self.env.step(graphs[i], act)
                    if g.mol is None or g.mol.GetNumHeavyAtoms() > self.max_nodes:
                        raise AssertionError("invalid or oversized mol")
                except Exception:  # noqa: BLE001
                    done[i] = True
                    valid[i] = False
                    continue
                if self._is_terminate(g.mol):
                    done[i] = True

            valid_graphs = [
                graphs[i]
                for i in range(n)
                if valid[i] and graphs[i].mol.GetNumAtoms() > 0
            ]
            self._run_cgflow_batch(
                valid_graphs,
                pocket_emb,
                center_t,
                state_coords,
                traj_idx,
                num_steps,
            )
            traj_idx += 1

        # Continue pose flow until t = 1.0 for trajectories that finished early.
        while traj_idx < self.max_len:
            valid_graphs = [
                graphs[i]
                for i in range(n)
                if valid[i] and graphs[i].mol.GetNumAtoms() > 0
            ]
            self._run_cgflow_batch(
                valid_graphs,
                pocket_emb,
                center_t,
                state_coords,
                traj_idx,
                num_steps,
            )
            traj_idx += 1

        out_mols: list[Chem.Mol] = []
        out_routes: list[str] = []
        for i in range(n):
            mol = graphs[i].mol
            if mol is None or mol.GetNumAtoms() == 0:
                mol = Chem.MolFromSmiles("C")
                conf = Chem.Conformer(1)
                conf.SetAtomPosition(0, center_t.tolist())
                mol.AddConformer(conf)
            else:
                # Strip any residual dummy atoms if a trajectory ended early.
                if any(a.GetSymbol() == "*" for a in mol.GetAtoms()):
                    rw, _ = remove_dummy(mol)
                    mol = rw.GetMol()
                    try:
                        Chem.SanitizeMol(mol)
                    except Exception:  # noqa: BLE001
                        pass
            route_json = json.dumps(routes[i])
            mol.SetProp("synthesis_route", route_json)
            out_mols.append(mol)
            out_routes.append(route_json)
        return out_mols, out_routes
