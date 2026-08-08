{
  description = "Nix shell for a uv-managed Fast SAM 3D Body environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    { nixpkgs, flake-utils, ... }:
    flake-utils.lib.eachSystem [ "x86_64-linux" ] (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
        cuda = pkgs.cudaPackages_12_8;
        cudaToolkit = pkgs.symlinkJoin {
          name = "cuda-toolkit-12.8-minimal";
          paths = [
            cuda.cccl
            cuda.cuda_cudart
            cuda.cuda_nvcc
          ];
        };
        compiler = pkgs.gcc13;
        runtimeLibraries = [
          pkgs.stdenv.cc.cc.lib
          pkgs.glib
          pkgs.libGL
          pkgs.libglvnd
          pkgs.libx11
          pkgs.libxext
          pkgs.libxrender
          cuda.cuda_cudart
        ];
      in
      {
        devShells.default = pkgs.mkShell {
          packages = [
            pkgs.cmake
            pkgs.ffmpeg-headless
            pkgs.git
            pkgs.ninja
            pkgs.pkg-config
            pkgs.uv
            compiler
            cuda.cccl
            cuda.cuda_cudart
            cuda.cuda_nvcc
          ];

          UV_PROJECT_ENVIRONMENT = ".venv";
          CUDA_HOME = "${cudaToolkit}";
          CC = "${compiler}/bin/gcc";
          CXX = "${compiler}/bin/g++";
          MAX_JOBS = "2";

          shellHook = ''
            export UV_CACHE_DIR="''${XDG_CACHE_HOME:-$HOME/.cache}/uv"
            export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"
            export PYOPENGL_PLATFORM=egl
            export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath runtimeLibraries}:''${LD_LIBRARY_PATH:-}"

            if [ -d /run/opengl-driver/lib ]; then
              export LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH"
            fi

            uv python install 3.11
            if [ "''${FAST_SAM_SKIP_SYNC:-0}" = "1" ]; then
              :
            elif [ -f uv.lock ]; then
              # Install PyTorch's CUDA wheels first so their matching headers
              # are available while Detectron2 compiles its custom CUDA ops.
              if [ ! -f "$PWD/.venv/lib/python3.11/site-packages/nvidia/cusparse/include/cusparse.h" ]; then
                uv sync --frozen --no-install-package detectron2
              fi

              for include_dir in "$PWD"/.venv/lib/python3.11/site-packages/nvidia/*/include; do
                if [ -d "$include_dir" ]; then
                  export CPATH="$include_dir''${CPATH:+:$CPATH}"
                fi
              done

              uv sync --frozen
            else
              echo "uv.lock is missing; run: uv lock" >&2
            fi

            if [ -f .venv/bin/activate ]; then
              source .venv/bin/activate
            fi
          '';
        };
      }
    );
}
