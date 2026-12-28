{
  pkgs,
  lib,
  config,
  inputs,
  ...
}: let
  unstablePkgs = import inputs.nixpkgs-unstable {system = pkgs.stdenv.system;};
  uv_run = "${unstablePkgs.uv}/bin/uv run --active";
  alej_run = "${pkgs.alejandra}/bin/alejandra";
  tombi_run = "${pkgs.tombi}/bin/tombi";
  cog_run = "${pkgs.cocogitto}/bin/cog";
in {
  # override these in your devenv.local.nix as needed
  languages.vhdl = {
    enable = lib.mkDefault true;
  };
  languages.verilog.enable = true;

  packages = [
    pkgs.git-cliff
    pkgs.pikchr
    pkgs.jujutsu
    pkgs.graphviz
    pkgs.tombi
    pkgs.cocogitto
    pkgs.secretspec
    pkgs.alejandra # nix formatter
    pkgs.zlib # needed as dependency cocotb/ghdl under circumstances
    pkgs.iverilog
    pkgs.plantuml
    pkgs.plantuml-server
    pkgs.jetty_12
    unstablePkgs.ty
  ];

  languages.c.enable = true;
  languages.nix.enable = true;
  cachix.pull = ["nixpkgs-python"];
  languages.python = {
    enable = true;
    package = pkgs.python312;
    uv.enable = true;
    uv.package = unstablePkgs.uv;
  };
  processes = {
    serve_docs.exec = "serve_docs";
    plantuml_server.exec = "plantuml_server";
  };

  env = {
    JETTY_HOME = "${pkgs.jetty_12}";
    PLANTUML_SERVER_HOME = "${pkgs.plantuml-server}";
  };

  scripts = {
    plantuml_server.exec = ''
      java \
        -jar ${pkgs.jetty_12}/start.jar \
          --module=deploy,http,jsp \
          jetty.home=${pkgs.jetty_12} \
          jetty.base=${pkgs.plantuml-server} \
          jetty.http.host="127.0.0.1" \
          jetty.http.port="8081"
    '';
    serve_docs = {
      exec = "${uv_run} zensical serve --config-file zensical.toml";
    };
    run_simulation_tests = {
      exec = ''${uv_run} --all-packages python -m pytest -m "(simulation or slow or ghdl) and not hardware"  -n auto'';
    };
    run_hw_tests = {
      exec = ''${uv_run} --all-packages python -m pytest -m hardware "$@"'';
      description = ''        Run hw tests depending on the experiment framework. This uses a different import mode to resolve
                      import issues. IMPORTANT: this is only temporary and will be solved more naturally in the future'';
    };
    # The API of the elasticAI.env6-mini (folder wheels) needs Python 3.13, so these tests have an own environment
    run_all_hardware_tests = {
      exec = ''
        unset VIRTUAL_ENV PYTHONPATH
        export UV_PROJECT_ENVIRONMENT="${config.devenv.state}/venv-hardware"
        ${unstablePkgs.uv}/bin/uv run --all-packages --group hardware --python ${pkgs.python313}/bin/python3.13 \
          python -m pytest -m hardware "$@"
      '';
      description = "Run the hardware tests on the elasticAI.env6-mini, a path or -k selects single tests";
    };
    run_all_fast_checks = {
      exec = ''devenv tasks run check:local --mode before'';
    };
    fix_all = {
      exec = ''
        ${uv_run} ruff format
        ${uv_run} ruff check --fix

        ${alej_run} --exclude ./.devenv --exclude ./.devenv.flake.nix .
        ${tombi_run} format
      '';
    };
  };

  tasks = {
    "check:slow-tests" = {
      showOutput = true;
      exec = "${uv_run} --all-packages python -m pytest -m '(simulation or slow or ghdl) and not (hardware)' -n logical --dist loadgroup --codesign-first --durations=25";
      before = ["check:tests"];
    };

    "check:fast-tests" = {
      showOutput = true;
      exec = ''
        ${uv_run} --all-packages coverage run
        ${uv_run} coverage xml
      '';
      before = ["check:tests"];
    };

    "check:types" = {
      exec = ''
        ${uv_run} mypy -p elasticai.creator
        ${uv_run} ty check --config-file ty_config_for_ci.toml
      '';
      before = ["check:code-lint"];
    };

    "check:python-lint" = {
      exec = "${uv_run} ruff check";
      before = ["check:code-lint"];
    };

    "check:commit-lint" = {
      exec = ''
        if [ -n "$CI" ]; then
          ${cog_run} check ..$GITHUB_SOURCE_REF
        else
          ${cog_run} check main..
        fi
      '';
    };

    "check:nix-lint" = {
      exec = "${alej_run} --exclude ./.devenv --exclude ./.devenv.flake.nix -c .";
      before = ["check:code-lint"];
    };

    "check:toml-formatting" = {
      exec = "${tombi_run} format --check";
    };

    "check:formatting" = {
      exec = "${uv_run} ruff format --check";
      before = ["check:code-lint"];
    };

    "check:architecture" = {
      exec = "${uv_run} --all-packages tach check-external";
      before = ["check:code-lint"];
    };

    "package:build" = {
      exec = "${unstablePkgs.uv}/bin/uv build";
    };

    "docs:build" = {
      exec = ''
        ${uv_run} zensical build --config-file zensical.toml
        touch build/docs/.nojekyll  # prevent github from trying to build the docs
      '';
    };

    "docs:clean" = {
      exec = ''
        rm -rf build/docs/*
      '';
    };

    "check:code-lint" = {
      after = [
        "check:nix-lint"
        "check:architecture"
        "check:python-lint"
        "check:types"
        "check:toml-formatting"
      ];
    };

    "check:tests" = {
      after = [
        "check:slow-tests"
        "check:fast-tests"
      ];
    };

    "check:local" = {
      after = [
        "check:commit-lint"
        "check:fast-tests"
        "check:code-lint"
      ];
    };
  };
}
