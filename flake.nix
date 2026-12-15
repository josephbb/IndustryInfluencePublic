{
  description = "Reproducible environment for the Industry Influence paper (synthetic data)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        python = pkgs.python312;
        uvPython = "${python}/bin/python3.12";
        texlive = pkgs.texlive.combined.scheme-full;
        texPath = pkgs.lib.makeBinPath [ texlive ];

        mkApp = name: recipe: {
          type = "app";
          program = "${pkgs.writeShellApplication {
            name = "iasimple-${name}";
            runtimeInputs = with pkgs; [ python uv just texlive stdenv.cc zlib ];
            text = ''
              set -euo pipefail
              if [ ! -f "$PWD/pyproject.toml" ]; then
                echo "Error: run from the IASimple repository root." >&2
                exit 1
              fi
              export UV_PYTHON="${uvPython}"
              export UV_PROJECT="$PWD"
              export PATH="$PWD/.venv/bin:$PATH"
              export IASIMPLE_USE_REAL="0"
              export LD_LIBRARY_PATH="${pkgs.zlib.out}/lib:${pkgs.stdenv.cc.cc.lib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              export PATH="${texPath}:$PATH"
              echo "IASimple pipeline (synthetic test data)"
              ./scripts/install-deps.sh
              just ${recipe}
            '';
          }}/bin/iasimple-${name}";
        };
      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = with pkgs; [
            python
            uv
            just
            texlive
            stdenv.cc
            zlib
          ];
          shellHook = ''
            export PATH="${texPath}:$PATH"
            export UV_PYTHON="${uvPython}"
            export UV_PROJECT="$PWD"
            export PATH="$PWD/.venv/bin:$PATH"
            export IASIMPLE_USE_REAL="0"
            if [ -n "''${LD_LIBRARY_PATH:-}" ]; then
              export LD_LIBRARY_PATH="${pkgs.zlib.out}/lib:${pkgs.stdenv.cc.cc.lib}/lib:''${LD_LIBRARY_PATH}"
            else
              export LD_LIBRARY_PATH="${pkgs.zlib.out}/lib:${pkgs.stdenv.cc.cc.lib}/lib"
            fi
            if [ ! -d .venv ] || ! .venv/bin/python -c "import ipykernel" 2>/dev/null; then
              ./scripts/install-deps.sh
            fi
          '';
        };

        apps = {
          run = mkApp "run" "run";
          latex = mkApp "latex" "latex-it";
          all = mkApp "all" "everything";
          default = mkApp "default" "everything";
        };
      });
}
