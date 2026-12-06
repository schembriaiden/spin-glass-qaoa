{
  description = "CPU development environment for spin-glass QAOA";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      python = pkgs.python314;
      runtimeDependencies = ps: with ps; [ matplotlib numpy pylatexenc qiskit scipy ];
      package = python.pkgs.buildPythonApplication {
        pname = "spin-glass-qaoa";
        version = "0.1.0";
        pyproject = true;
        src = pkgs.lib.fileset.toSource {
          root = ./.;
          fileset = pkgs.lib.fileset.unions [ ./pyproject.toml ./README.md ./src ./tests ];
        };
        build-system = [ python.pkgs.hatchling ];
        dependencies = runtimeDependencies python.pkgs;
        nativeCheckInputs = [ python.pkgs.pytestCheckHook ];
        pythonImportsCheck = [ "spin_glass_qaoa" ];
      };
    in
    {
      packages.${system}.default = package;
      devShells.${system}.default = pkgs.mkShellNoCC {
        packages = [ (python.withPackages (ps: runtimeDependencies ps ++ [ ps.pytest ])) pkgs.ruff ];
      };
    };
}
