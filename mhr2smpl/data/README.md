# Runtime conversion assets

`mhr2smpl_mapping.npz` is derived from the Apache-2.0-licensed surface mapping
and MHR face topology published in
[`facebookresearch/MHR`](https://github.com/facebookresearch/MHR). Recreate it
with:

```bash
python tools/prepare_mhr2smpl_assets.py /path/to/MHR
```

The service also expects `SMPLX_NEUTRAL.npz` in this directory by default.
Download that licensed neutral model from the official SMPL-X site and copy or
symlink it here. The model file is deliberately ignored by Git and is never
sent over gRPC.
