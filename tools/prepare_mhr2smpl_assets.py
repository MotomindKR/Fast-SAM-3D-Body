"""Prepare the public MHR surface map used by the learned pose converter."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh


def prepare_mapping(mhr_repository: Path, output: Path) -> None:
    assets = mhr_repository / "tools/mhr_smpl_conversion/assets"
    mapping_path = assets / "mhr2smpl_mapping.npz"
    face_mask_path = assets / "mhr_face_mask.ply"
    if not mapping_path.is_file() or not face_mask_path.is_file():
        raise FileNotFoundError(
            "Expected the public MHR conversion assets under "
            f"{assets}. Clone https://github.com/facebookresearch/MHR first."
        )

    mapping = np.load(mapping_path)
    mesh = trimesh.load(face_mask_path, process=False)
    triangle_ids = mapping["triangle_ids"].astype(np.int64)
    barycentric = mapping["baryc_coords"].astype(np.float32)
    mhr_vert_ids = np.asarray(mesh.faces[triangle_ids], dtype=np.int64)
    if mhr_vert_ids.shape != (6890, 3) or barycentric.shape != (6890, 3):
        raise ValueError("Unexpected MHR-to-SMPL mapping dimensions")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        triangle_ids=triangle_ids,
        baryc_coords=barycentric,
        mhr_vert_ids=mhr_vert_ids,
    )
    print(f"Prepared {output}")


def main() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mhr_repository", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=repository_root / "mhr2smpl/data/mhr2smpl_mapping.npz",
    )
    args = parser.parse_args()
    prepare_mapping(args.mhr_repository.expanduser().resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
