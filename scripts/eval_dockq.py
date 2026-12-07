"""Exact CAPRI / DockQ evaluation for DB5.5 protein-protein complexes.

Implements Basu & Wallner (2016) / Mirabello & Wallner (2024) DockQ using only
``gemmi``, ``numpy``, and ``scipy`` (no ``numpy<2`` dependency conflicts in
Google Colab or modern PyTorch environments).

Metrics computed for receptor vs. ligand docking interface:
  - ``Fnat``:  fraction of native inter-chain heavy-atom contacts (<= 5.0 A) recovered
  - ``Fnonnat``: fraction of predicted inter-chain contacts not present in native
  - ``iRMSD``: interface backbone (N, CA, C, O) RMSD over residues within 10.0 A
               of the partner in the native structure
  - ``LRMSD``: ligand backbone (N, CA, C, O) RMSD after optimal Kabsch alignment
               of the receptor backbone
  - ``DockQ``: (Fnat + 1/(1 + (iRMSD/1.5)^2) + 1/(1 + (LRMSD/8.5)^2)) / 3
  - ``CAPRI``: High (>=0.80), Medium (>=0.49), Acceptable (>=0.23), Incorrect (<0.23)

Handles multi-chain receptors/ligands (e.g. antibody Fab heavy+light chains vs.
antigen) and tests permutations of identical chains within receptor/ligand sides
to ensure symmetry-aware scoring.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial.distance import cdist

BACKBONE_ATOMS = ("N", "CA", "C", "O")
CONTACT_CUTOFF = 5.0  # Angstrom (heavy-atom Fnat cutoff)
INTERFACE_CUTOFF = 10.0  # Angstrom (heavy-atom iRMSD residue selection cutoff)


@dataclass
class DockQResult:
    case: str
    model_path: str
    native_path: str
    rec_chains: str
    lig_chains: str
    dockq: float
    fnat: float
    fnonnat: float
    irmsd: float
    lrmsd: float
    capri: str
    n_native_contacts: int
    n_model_contacts: int
    n_interface_residues: int
    n_aligned_rec_atoms: int
    n_aligned_lig_atoms: int
    chain_mapping: dict[str, str]


def capri_class(dockq: float) -> str:
    if dockq >= 0.80:
        return "High"
    if dockq >= 0.49:
        return "Medium"
    if dockq >= 0.23:
        return "Acceptable"
    return "Incorrect"


def _kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute optimal rotation R (3x3) and translation t (3,) so mobile @ R.T + t ≈ target."""
    c_mob = mobile.mean(axis=0)
    c_tgt = target.mean(axis=0)
    P = mobile - c_mob
    Q = target - c_tgt
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    t = c_tgt - c_mob @ R.T
    return R, t


def _rmsd(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def _extract_chain_residues(model: gemmi.Model, chain_name: str) -> list[tuple[str, dict[str, np.ndarray], np.ndarray]]:
    """Extract polymer residues for one chain.

    Returns list of ``(one_letter, backbone_atoms_dict, heavy_atom_coords[K, 3])``.
    """
    chain = model.find_chain(chain_name)
    if chain is None:
        return []
    polymer = chain.get_polymer()
    residues = list(polymer.first_conformer()) if len(polymer) > 0 else list(chain.first_conformer())
    out: list[tuple[str, dict[str, np.ndarray], np.ndarray]] = []
    for res in residues:
        if res.is_water():
            continue
        info = gemmi.find_tabulated_residue(res.name)
        if len(polymer) == 0 and (info is None or not info.is_amino_acid()):
            continue
        aa = info.one_letter_code.upper() if info and info.one_letter_code.strip() else "X"
        bb: dict[str, np.ndarray] = {}
        heavy: list[list[float]] = []
        for atom in res:
            if atom.is_hydrogen():
                continue
            pos = [atom.pos.x, atom.pos.y, atom.pos.z]
            heavy.append(pos)
            if atom.name in BACKBONE_ATOMS and atom.name not in bb:
                bb[atom.name] = np.array(pos, dtype=np.float64)
        if heavy:
            out.append((aa, bb, np.array(heavy, dtype=np.float64)))
    return out


def _align_residues(
    native_res: list[tuple[str, dict[str, np.ndarray], np.ndarray]],
    model_res: list[tuple[str, dict[str, np.ndarray], np.ndarray]],
) -> list[tuple[int, int]]:
    """Globally align native and model residue sequences; return matched (nat_idx, mod_idx) pairs."""
    seq_nat = [r[0] for r in native_res]
    seq_mod = [r[0] for r in model_res]
    al = gemmi.align_string_sequences(seq_nat, seq_mod, [])
    g_nat = al.add_gaps("".join(seq_nat), 1)
    g_mod = al.add_gaps("".join(seq_mod), 2)
    pairs: list[tuple[int, int]] = []
    ni = 0
    mi = 0
    for c_nat, c_mod in zip(g_nat, g_mod, strict=True):
        if c_nat != "-" and c_mod != "-":
            pairs.append((ni, mi))
        if c_nat != "-":
            ni += 1
        if c_mod != "-":
            mi += 1
    return pairs


def _residue_min_dist_matrix(
    rec_res: list[tuple[str, dict[str, np.ndarray], np.ndarray]],
    lig_res: list[tuple[str, dict[str, np.ndarray], np.ndarray]],
) -> np.ndarray:
    """Pairwise minimum heavy-atom distance matrix [N_rec, N_lig]."""
    if not rec_res or not lig_res:
        return np.empty((len(rec_res), len(lig_res)), dtype=np.float64)

    # Fast bounding-sphere prefilter using residue centroids + radii
    rec_coords = [r[2] for r in rec_res]
    lig_coords = [r[2] for r in lig_res]
    rec_cent = np.array([c.mean(axis=0) for c in rec_coords])
    lig_cent = np.array([c.mean(axis=0) for c in lig_coords])
    rec_rad = np.array([np.linalg.norm(c - m, axis=1).max() for c, m in zip(rec_coords, rec_cent, strict=True)])
    lig_rad = np.array([np.linalg.norm(c - m, axis=1).max() for c, m in zip(lig_coords, lig_cent, strict=True)])

    cent_d = cdist(rec_cent, lig_cent)
    lower_bound = cent_d - rec_rad[:, None] - lig_rad[None, :]
    dmat = np.full((len(rec_res), len(lig_res)), np.inf, dtype=np.float64)

    cand_i, cand_j = np.where(lower_bound <= INTERFACE_CUTOFF + 0.5)
    for i, j in zip(cand_i.tolist(), cand_j.tolist(), strict=True):
        dmat[i, j] = float(cdist(rec_coords[i], lig_coords[j]).min())
    return dmat


def _score_chain_mapping(
    nat_chains: dict[str, list[tuple[str, dict[str, np.ndarray], np.ndarray]]],
    mod_chains: dict[str, list[tuple[str, dict[str, np.ndarray], np.ndarray]]],
    rec_map: list[tuple[str, str]],
    lig_map: list[tuple[str, str]],
) -> tuple[float, float, float, float, float, int, int, int, int, int]:
    """Compute (dockq, fnat, fnonnat, irmsd, lrmsd, n_nat_c, n_mod_c, n_iface_res, n_rec_bb, n_lig_bb)."""
    # Build flat native residue lists and map (side, nat_flat_idx) -> model residue
    nat_rec_all: list[tuple[str, dict[str, np.ndarray], np.ndarray]] = []
    nat_to_mod_rec: dict[int, tuple[str, dict[str, np.ndarray], np.ndarray]] = {}
    rec_mod_bb: list[np.ndarray] = []
    rec_nat_bb: list[np.ndarray] = []

    for nc, mc in rec_map:
        nres = nat_chains[nc]
        mres = mod_chains[mc]
        offset = len(nat_rec_all)
        nat_rec_all.extend(nres)
        for ni, mi in _align_residues(nres, mres):
            nat_to_mod_rec[offset + ni] = mres[mi]
            for atom in BACKBONE_ATOMS:
                if atom in nres[ni][1] and atom in mres[mi][1]:
                    rec_nat_bb.append(nres[ni][1][atom])
                    rec_mod_bb.append(mres[mi][1][atom])

    nat_lig_all: list[tuple[str, dict[str, np.ndarray], np.ndarray]] = []
    nat_to_mod_lig: dict[int, tuple[str, dict[str, np.ndarray], np.ndarray]] = {}
    lig_mod_bb: list[np.ndarray] = []
    lig_nat_bb: list[np.ndarray] = []

    for nc, mc in lig_map:
        nres = nat_chains[nc]
        mres = mod_chains[mc]
        offset = len(nat_lig_all)
        nat_lig_all.extend(nres)
        for ni, mi in _align_residues(nres, mres):
            nat_to_mod_lig[offset + ni] = mres[mi]
            for atom in BACKBONE_ATOMS:
                if atom in nres[ni][1] and atom in mres[mi][1]:
                    lig_nat_bb.append(nres[ni][1][atom])
                    lig_mod_bb.append(mres[mi][1][atom])

    if len(rec_nat_bb) < 3 or len(lig_nat_bb) < 3:
        return 0.0, 0.0, 1.0, 99.9, 99.9, 0, 0, 0, len(rec_nat_bb), len(lig_nat_bb)

    # Native inter-chain distance matrix
    nat_dmat = _residue_min_dist_matrix(nat_rec_all, nat_lig_all)
    nat_ci, nat_cj = np.where(nat_dmat <= CONTACT_CUTOFF)
    nat_contacts = set(zip(nat_ci.tolist(), nat_cj.tolist(), strict=True))
    n_nat_contacts = len(nat_contacts)

    # Model inter-chain distance matrix over aligned residues
    aligned_rec_ids = sorted(nat_to_mod_rec)
    aligned_lig_ids = sorted(nat_to_mod_lig)
    mod_rec_list = [nat_to_mod_rec[i] for i in aligned_rec_ids]
    mod_lig_list = [nat_to_mod_lig[j] for j in aligned_lig_ids]
    mod_dmat = _residue_min_dist_matrix(mod_rec_list, mod_lig_list)
    mod_ci, mod_cj = np.where(mod_dmat <= CONTACT_CUTOFF)
    mod_contacts = {
        (aligned_rec_ids[i], aligned_lig_ids[j]) for i, j in zip(mod_ci.tolist(), mod_cj.tolist(), strict=True)
    }
    n_mod_contacts = len(mod_contacts)

    if n_nat_contacts > 0:
        fnat = len(nat_contacts & mod_contacts) / n_nat_contacts
    else:
        fnat = 0.0
    if n_mod_contacts > 0:
        fnonnat = len(mod_contacts - nat_contacts) / n_mod_contacts
    else:
        fnonnat = 0.0

    # Interface residues (native heavy-atom distance <= 10.0 A)
    iface_i, iface_j = np.where(nat_dmat <= INTERFACE_CUTOFF)
    iface_rec = sorted(set(iface_i.tolist()))
    iface_lig = sorted(set(iface_j.tolist()))

    iface_nat_bb: list[np.ndarray] = []
    iface_mod_bb: list[np.ndarray] = []
    for ri in iface_rec:
        if ri in nat_to_mod_rec:
            n_bb = nat_rec_all[ri][1]
            m_bb = nat_to_mod_rec[ri][1]
            for atom in BACKBONE_ATOMS:
                if atom in n_bb and atom in m_bb:
                    iface_nat_bb.append(n_bb[atom])
                    iface_mod_bb.append(m_bb[atom])
    for lj in iface_lig:
        if lj in nat_to_mod_lig:
            n_bb = nat_lig_all[lj][1]
            m_bb = nat_to_mod_lig[lj][1]
            for atom in BACKBONE_ATOMS:
                if atom in n_bb and atom in m_bb:
                    iface_nat_bb.append(n_bb[atom])
                    iface_mod_bb.append(m_bb[atom])

    if len(iface_nat_bb) >= 3:
        in_arr = np.asarray(iface_nat_bb)
        im_arr = np.asarray(iface_mod_bb)
        R_i, t_i = _kabsch(im_arr, in_arr)
        irmsd = _rmsd(im_arr @ R_i.T + t_i, in_arr)
    else:
        irmsd = 99.9

    # LRMSD: align receptor backbone, measure ligand backbone RMSD
    rn_arr = np.asarray(rec_nat_bb)
    rm_arr = np.asarray(rec_mod_bb)
    ln_arr = np.asarray(lig_nat_bb)
    lm_arr = np.asarray(lig_mod_bb)
    R_r, t_r = _kabsch(rm_arr, rn_arr)
    lrmsd = _rmsd(lm_arr @ R_r.T + t_r, ln_arr)

    scaled_i = 1.0 / (1.0 + (irmsd / 1.5) ** 2)
    scaled_l = 1.0 / (1.0 + (lrmsd / 8.5) ** 2)
    dockq = (fnat + scaled_i + scaled_l) / 3.0

    return (
        float(dockq),
        float(fnat),
        float(fnonnat),
        float(irmsd),
        float(lrmsd),
        n_nat_contacts,
        n_mod_contacts,
        len(iface_rec) + len(iface_lig),
        len(rec_nat_bb),
        len(lig_nat_bb),
    )


def _side_permutations(
    chains: list[str],
    seqs: dict[str, str],
    max_perms: int = 24,
) -> list[list[tuple[str, str]]]:
    """Generate candidate (native_chain, model_chain) pairings permitting swaps of identical-sequence chains."""
    # Group chains by exact sequence
    groups: dict[str, list[str]] = {}
    for c in chains:
        groups.setdefault(seqs[c], []).append(c)

    group_perms: list[list[list[tuple[str, str]]]] = []
    for members in groups.values():
        if len(members) == 1:
            group_perms.append([[(members[0], members[0])]])
        else:
            perms = list(itertools.permutations(members))[:max_perms]
            group_perms.append([list(zip(members, p, strict=True)) for p in perms])

    out: list[list[tuple[str, str]]] = []
    for combo in itertools.product(*group_perms):
        flat = [pair for part in combo for pair in part]
        out.append(flat)
        if len(out) >= max_perms:
            break
    return out


def evaluate_dockq(
    model_path: str | Path,
    native_path: str | Path,
    rec_chains: list[str],
    lig_chains: list[str],
    *,
    case: str = "",
) -> DockQResult:
    """Evaluate a predicted complex against its DB5.5 ground-truth PDB."""
    st_mod = gemmi.read_structure(str(model_path))
    st_nat = gemmi.read_structure(str(native_path))
    st_mod.setup_entities()
    st_nat.setup_entities()
    m_mod = st_mod[0]
    m_nat = st_nat[0]

    all_chains = list(rec_chains) + list(lig_chains)
    nat_chains = {c: _extract_chain_residues(m_nat, c) for c in all_chains}
    mod_chains = {c: _extract_chain_residues(m_mod, c) for c in all_chains}
    nat_seqs = {c: "".join(r[0] for r in nat_chains[c]) for c in all_chains}

    rec_candidates = _side_permutations(rec_chains, nat_seqs)
    lig_candidates = _side_permutations(lig_chains, nat_seqs)

    best_tuple = None
    best_mapping: dict[str, str] = {}
    for rm in rec_candidates:
        for lm in lig_candidates:
            res = _score_chain_mapping(nat_chains, mod_chains, rm, lm)
            if best_tuple is None or res[0] > best_tuple[0]:
                best_tuple = res
                best_mapping = {nc: mc for nc, mc in rm + lm}

    assert best_tuple is not None
    dockq, fnat, fnonnat, irmsd, lrmsd, n_nat_c, n_mod_c, n_iface, n_rbb, n_lbb = best_tuple
    return DockQResult(
        case=case or Path(native_path).stem,
        model_path=str(model_path),
        native_path=str(native_path),
        rec_chains="".join(rec_chains),
        lig_chains="".join(lig_chains),
        dockq=round(dockq, 4),
        fnat=round(fnat, 4),
        fnonnat=round(fnonnat, 4),
        irmsd=round(irmsd, 3),
        lrmsd=round(lrmsd, 3),
        capri=capri_class(dockq),
        n_native_contacts=n_nat_c,
        n_model_contacts=n_mod_c,
        n_interface_residues=n_iface,
        n_aligned_rec_atoms=n_rbb,
        n_aligned_lig_atoms=n_lbb,
        chain_mapping=best_mapping,
    )


def superpose_model_onto_native(
    model_path: str | Path,
    native_path: str | Path,
    rec_chains: list[str],
    lig_chains: list[str],
    out_pdb_path: str | Path,
    chain_mapping: dict[str, str] | None = None,
) -> Path:
    """Superpose predicted model onto native receptor backbone and write an aligned PDB for 3D viewing."""
    st_mod = gemmi.read_structure(str(model_path))
    st_nat = gemmi.read_structure(str(native_path))
    st_mod.setup_entities()
    st_nat.setup_entities()
    m_mod = st_mod[0]
    m_nat = st_nat[0]

    mapping = chain_mapping or {c: c for c in rec_chains + lig_chains}
    nat_pts: list[np.ndarray] = []
    mod_pts: list[np.ndarray] = []
    for nc in rec_chains:
        mc = mapping.get(nc, nc)
        nres = _extract_chain_residues(m_nat, nc)
        mres = _extract_chain_residues(m_mod, mc)
        for ni, mi in _align_residues(nres, mres):
            if "CA" in nres[ni][1] and "CA" in mres[mi][1]:
                nat_pts.append(nres[ni][1]["CA"])
                mod_pts.append(mres[mi][1]["CA"])

    if len(nat_pts) >= 3:
        R, t = _kabsch(np.asarray(mod_pts), np.asarray(nat_pts))
        tr = gemmi.Transform(gemmi.Mat33(R.tolist()), gemmi.Vec3(*t.tolist()))
        m_mod.transform_pos_and_adp(tr)

    out_path = Path(out_pdb_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    st_mod.write_pdb(str(out_path))
    return out_path


def lookup_rec_lig_chains(targets_csv: str | Path, case: str) -> tuple[list[str], list[str]]:
    """Look up receptor and ligand model_chain IDs from ``targets.csv``."""
    case = case.strip().upper()
    with open(targets_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row["case"].strip().upper() == case:
                return list(row["rec_model_chains"]), list(row["lig_model_chains"])
    raise KeyError(f"Case {case!r} not found in {targets_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DeepFold3 DB5.5 prediction with DockQ/CAPRI.")
    parser.add_argument("--model", required=True, type=Path, help="Predicted structure (.cif or .pdb)")
    parser.add_argument("--native", required=True, type=Path, help="Ground-truth PDB (gt.pdb)")
    parser.add_argument("--rec-chains", default=None, help="Receptor chain IDs (e.g. AB)")
    parser.add_argument("--lig-chains", default=None, help="Ligand chain IDs (e.g. C)")
    parser.add_argument("--targets-csv", default=None, type=Path, help="DB5.5 targets.csv for auto chain lookup")
    parser.add_argument("--case", default="", help="DB5.5 case ID (e.g. 1AHW)")
    parser.add_argument("--json-out", default=None, type=Path, help="Optional JSON output path")
    parser.add_argument("--aligned-pdb", default=None, type=Path, help="Optional superposed model PDB output")
    args = parser.parse_args()

    if args.rec_chains and args.lig_chains:
        rec = list(args.rec_chains)
        lig = list(args.lig_chains)
    elif args.targets_csv and args.case:
        rec, lig = lookup_rec_lig_chains(args.targets_csv, args.case)
    else:
        raise SystemExit("Provide either --rec-chains & --lig-chains, or --targets-csv & --case.")

    result = evaluate_dockq(args.model, args.native, rec, lig, case=args.case)
    print(
        f"[{result.case}] DockQ={result.dockq:.4f} ({result.capri}) | "
        f"Fnat={result.fnat:.3f}, iRMSD={result.irmsd:.2f} A, LRMSD={result.lrmsd:.2f} A"
    )
    if args.aligned_pdb:
        superpose_model_onto_native(args.model, args.native, rec, lig, args.aligned_pdb, result.chain_mapping)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(asdict(result), indent=2) + "\n")


if __name__ == "__main__":
    main()
