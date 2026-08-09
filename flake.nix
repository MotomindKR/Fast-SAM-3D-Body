{
  description = "Nix shells for Fast SAM 3D Body inference and client environments";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    { nixpkgs, flake-utils, ... }:
    flake-utils.lib.eachSystem
      [
        "x86_64-linux"
        "aarch64-darwin"
      ]
      (
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            config.allowUnfree = true;
          };
          lib = pkgs.lib;
          gst = pkgs.gst_all_1;
          gstPlugins = [
            # The package's default output is `bin`; coreelements lives in `out`.
            gst.gstreamer.out
            gst.gst-plugins-base
            gst.gst-plugins-good
            gst.gst-plugins-bad
            gst.gst-plugins-ugly
            gst.gst-libav
          ];
          gstPluginPath = lib.makeSearchPath "lib/gstreamer-1.0" gstPlugins;
          gstTypelibPath = lib.makeSearchPath "lib/girepository-1.0" ([ pkgs.glib ] ++ gstPlugins);

          # PyGObject must share an interpreter with its native GStreamer
          # bindings. The remaining client-only packages are binary wheels in
          # .client-venv, avoiding nixpkgs' source-built full Qt/WebEngine stack.
          clientPython = pkgs.python311.withPackages (pythonPackages: [
            pythonPackages.pygobject3
          ]);
          clientLauncher = pkgs.writeShellScriptBin "fastsam3dbody-client" ''
            if [ -z "''${FASTSAM3DBODY_SOURCE_ROOT:-}" ]; then
              echo "fastsam3dbody-client must be run inside the Nix client shell" >&2
              exit 1
            fi
            client_python="$FASTSAM3DBODY_SOURCE_ROOT/.client-venv/bin/python"
            if [ ! -x "$client_python" ]; then
              echo "The client environment is missing; re-enter nix develop .#client" >&2
              exit 1
            fi
            export PYTHONPATH="$FASTSAM3DBODY_SOURCE_ROOT''${PYTHONPATH:+:$PYTHONPATH}"
            exec "$client_python" -m fastsam_client "$@"
          '';
          clientShell = pkgs.mkShell {
            packages = [
              clientPython
              clientLauncher
              pkgs.ffmpeg-headless
              pkgs.uv
              gst.gstreamer
              gst.gst-plugins-base
              gst.gst-plugins-good
              gst.gst-plugins-bad
              gst.gst-plugins-ugly
              gst.gst-libav
            ];

            shellHook = ''
              export FASTSAM3DBODY_SOURCE_ROOT="$PWD"
              export PYTHONPATH="$FASTSAM3DBODY_SOURCE_ROOT''${PYTHONPATH:+:$PYTHONPATH}"
              export GST_PLUGIN_SYSTEM_PATH_1_0="${gstPluginPath}''${GST_PLUGIN_SYSTEM_PATH_1_0:+:$GST_PLUGIN_SYSTEM_PATH_1_0}"
              export GI_TYPELIB_PATH="${gstTypelibPath}''${GI_TYPELIB_PATH:+:$GI_TYPELIB_PATH}"
              ${lib.optionalString pkgs.stdenv.isDarwin ''
                # The external plugin scanner can deadlock while loading
                # AVFoundation plugins on macOS; scan once in-process instead.
                export GST_REGISTRY_FORK=no
              ''}

              export UV_CACHE_DIR="''${XDG_CACHE_HOME:-$HOME/.cache}/uv"
              client_python="$FASTSAM3DBODY_SOURCE_ROOT/.client-venv/bin/python"
              if [ ! -x "$client_python" ]; then
                uv venv \
                  --python ${clientPython}/bin/python \
                  --system-site-packages \
                  "$FASTSAM3DBODY_SOURCE_ROOT/.client-venv"
              fi
              uv pip sync \
                --python "$client_python" \
                "$FASTSAM3DBODY_SOURCE_ROOT/client-requirements.lock"
            '';
          };

          # CUDA packages only exist on the supported inference platform. Nix
          # evaluates this binding lazily, so macOS only evaluates clientShell.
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
          gstPython = pkgs.python311.withPackages (pythonPackages: [
            pythonPackages.pygobject3
          ]);
          gstPythonSitePackages = "${gstPython}/${pkgs.python311.sitePackages}";
          runtimeLibraries = [
            pkgs.stdenv.cc.cc.lib
            pkgs.glib
            pkgs.libGL
            pkgs.libglvnd
            pkgs.libx11
            pkgs.libxext
            pkgs.libxrender
            # System libraries loaded by PySide6's bundled Wayland/XCB plugins.
            # Listing both backends keeps the client portable across Linux
            # desktop sessions without building Qt in the uv environment.
            pkgs.dbus
            pkgs.fontconfig
            pkgs.freetype
            pkgs.libxcb
            pkgs.libxcb-util
            pkgs.libxcb-cursor
            pkgs.libxcb-image
            pkgs.libxcb-keysyms
            pkgs.libxcb-render-util
            pkgs.libxcb-wm
            pkgs.libxkbcommon
            pkgs.wayland
            pkgs.zlib
            pkgs.zstd
            cuda.cuda_cudart
          ];
          inferenceShell = pkgs.mkShell {
            packages = [
              pkgs.cmake
              pkgs.ffmpeg-headless
              pkgs.git
              pkgs.ninja
              pkgs.pkg-config
              pkgs.uv
              gst.gstreamer
              gst.gst-plugins-base
              gst.gst-plugins-good
              gst.gst-plugins-bad
              gst.gst-plugins-ugly
              gst.gst-libav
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
              export LD_LIBRARY_PATH="${lib.makeLibraryPath runtimeLibraries}:''${LD_LIBRARY_PATH:-}"
              export PYTHONPATH="${gstPythonSitePackages}''${PYTHONPATH:+:$PYTHONPATH}"
              export GST_PLUGIN_SYSTEM_PATH_1_0="${gstPluginPath}''${GST_PLUGIN_SYSTEM_PATH_1_0:+:$GST_PLUGIN_SYSTEM_PATH_1_0}"
              export GI_TYPELIB_PATH="${gstTypelibPath}''${GI_TYPELIB_PATH:+:$GI_TYPELIB_PATH}"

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
        in
        {
          devShells = {
            client = clientShell;
            # Preserve the existing Linux behavior while making the natural
            # default on macOS the only environment that is supported there.
            default = if pkgs.stdenv.isLinux then inferenceShell else clientShell;
          }
          // lib.optionalAttrs pkgs.stdenv.isLinux {
            inference = inferenceShell;
          };
        }
      );
}
