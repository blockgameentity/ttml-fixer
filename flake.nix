{
  description = "TTML fixer: backend image build and NixOS service, plus limusic built with the TTML lyrics integration";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  outputs = { self, nixpkgs }: let
    systems = [ "x86_64-linux" ];
    each = nixpkgs.lib.genAttrs systems;
  in {
    # Built from backend/Dockerfile with Podman, not a Nix derivation: `uv sync`
    # fetches PyTorch and friends over the network, so the result is neither
    # sandboxed nor reproducible. Only files the Dockerfile copies enter the
    # build context; secrets, state, tests and models never reach the daemon.
    apps = each (system: let
      pkgs = nixpkgs.legacyPackages.${system};
      context = pkgs.lib.fileset.toSource {
        root = ./backend;
        fileset = pkgs.lib.fileset.intersection
          (pkgs.lib.fileset.difference
            (pkgs.lib.fileset.unions [
              ./backend/Dockerfile
              ./backend/pyproject.toml
              ./backend/uv.lock
              ./backend/src
            ])
            (pkgs.lib.fileset.unions [
              # Local test/install leftovers, absent in a clean checkout.
              (pkgs.lib.fileset.maybeMissing ./backend/src/ttml_fixer.egg-info)
              (pkgs.lib.fileset.maybeMissing ./backend/src/ttml_fixer/__pycache__)
            ]))
          (pkgs.lib.fileset.fileFilter (file: !(file.hasExt "pyc")) ./backend);
      };
      build = pkgs.writeShellApplication {
        name = "build-ttml-fixer-image";
        runtimeInputs = [ pkgs.podman ];
        text = ''
          exec podman build -t "''${1:-localhost/ttml-fixer:latest}" ${context}
        '';
      };
    in { default = { type = "app"; program = "${build}/bin/build-ttml-fixer-image"; }; });

    # limusic (Tauri YouTube Music player) with the TTML Fixer integration.
    # Built from source: pinned upstream rev + our overlay/hooks (see
    # limusic-ttml-sync/). Hashes live in limusic-ttml-sync/nix/hashes.json.
    packages = each (system: let
      pkgs = nixpkgs.legacyPackages.${system};
      limusic = pkgs.callPackage ./limusic-ttml-sync/nix/package.nix { };
    in {
      limusic-ttml = limusic;
      # The integration tool (pull/apply/verify) and the patched source tree,
      # for inspection: nix build .#limusic-ttml-src && ls result
      limusic-ttml-sync = limusic.syncTool;
      limusic-ttml-src = limusic.patchedSrc;
    });

    # Cheap, compile-free drift check: fails if any hook anchor no longer
    # matches the pinned upstream revision.
    checks = each (system: {
      limusic-ttml-patch = self.packages.${system}.limusic-ttml-src;
    });

    overlays.limusic = final: _prev: {
      limusic-ttml = final.callPackage ./limusic-ttml-sync/nix/package.nix { };
    };

    nixosModules.limusic = { config, lib, pkgs, ... }: let
      cfg = config.programs.limusic;
    in {
      options.programs.limusic = {
        enable = lib.mkEnableOption "limusic, the YouTube Music player, built with the TTML Fixer word-level lyrics integration";
        package = lib.mkOption {
          type = lib.types.package;
          default = self.packages.${pkgs.stdenv.hostPlatform.system}.limusic-ttml;
          defaultText = lib.literalExpression "inputs.ttml.packages.\${system}.limusic-ttml";
          description = ''
            The limusic build to install. The default is built from the revision
            pinned in limusic-ttml-sync/patches/manifest.json with the
            integration applied. Point the app's TTML Fixer backend URL at your
            services.ttmlFixer deployment in Settings (default http://127.0.0.1:8000).
          '';
        };
      };
      config = lib.mkIf cfg.enable {
        environment.systemPackages = [ cfg.package ];
      };
    };

    nixosModules.default = { config, lib, ... }: let
      cfg = config.services.ttmlFixer;
      inherit (lib) optional optionalAttrs mkForce;
      # The image's USER is 10001:10001; bind mounts must match it.
      uid = "10001";
      gid = "10001";

      commonEnv = {
        TTML_FIXER_PROFILE = cfg.profile;
        TTML_FIXER_EXECUTION_MODE = "worker";
        TTML_FIXER_STATE_DIR = "/var/lib/ttml-fixer/state";
        TTML_FIXER_DB_PATH = "/var/lib/ttml-fixer/state/jobs.sqlite3";
        TTML_FIXER_SPOOL_DIR = "/var/lib/ttml-fixer/state/spool";
        TTML_FIXER_API_TOKEN_DB = "/var/lib/ttml-fixer/state/api-tokens.sqlite3";
        TTML_FIXER_RESULT_CACHE_DIR = "/var/cache/ttml-fixer/results";
        HF_HOME = "/var/cache/ttml-fixer/models/huggingface";
        TORCH_HOME = "/var/cache/ttml-fixer/models/torch";
        XDG_CACHE_HOME = "/var/cache/ttml-fixer/models";
        DENO_DIR = "/var/cache/ttml-fixer/models/deno";
        TTML_FIXER_AUTO_DOWNLOAD = lib.boolToString cfg.autoDownload;
        TTML_FIXER_PRELOAD_MODELS = lib.boolToString cfg.preloadModels;
      } // optionalAttrs (cfg.trustedProxyCidrs != [ ]) {
        # Only the local reverse proxy may set X-Forwarded-For.
        TTML_FIXER_TRUSTED_PROXY_CIDRS = lib.concatStringsSep "," cfg.trustedProxyCidrs;
      } // cfg.extraEnvironment;

      stateVolumes = [ "${cfg.stateDir}:/var/lib/ttml-fixer" ];
      resultVolumes = [ "${cfg.cacheDir}/results:/var/cache/ttml-fixer/results" ];
      modelVolumes = [ "${cfg.cacheDir}/models:/var/cache/ttml-fixer/models" ];
      base = {
        image = cfg.image;
        environmentFiles = optional (cfg.environmentFile != null) cfg.environmentFile;
        autoStart = true;
        extraOptions = [ "--init" ] ++ cfg.extraOptions;
      };
    in {
      options.services.ttmlFixer = {
        enable = lib.mkEnableOption "TTML lyric-sync service (API + worker)";
        image = lib.mkOption {
          type = lib.types.str;
          description = "Published image digest, or a locally loaded rootful Podman image.";
        };
        bindAddress = lib.mkOption {
          type = lib.types.str;
          default = "127.0.0.1";
          description = "Host address for the API. Keep loopback behind the TLS reverse proxy.";
        };
        port = lib.mkOption {
          type = lib.types.port;
          default = 8000;
        };
        environmentFile = lib.mkOption {
          type = lib.types.nullOr lib.types.path;
          default = "/var/lib/secrets/ttml.env";
          description = ''
            Backend .env: TTML_FIXER_PUBLIC_INSTANCE, TTML_FIXER_CORS_ORIGINS, model
            tuning. Keep it out of the Nix store; tokens live in the token DB.
          '';
        };
        cookieFile = lib.mkOption {
          type = lib.types.nullOr lib.types.path;
          default = null;
          description = ''
            Optional Netscape cookie export, mounted read-only into the WORKER only
            (matching docker-compose.cookies.yml). Requires TTML_FIXER_ENABLE_DOWNLOAD.
          '';
        };
        stateDir = lib.mkOption {
          type = lib.types.str;
          default = "/var/lib/ttml-fixer";
          description = "Durable SQLite job store, spool and API token database.";
        };
        cacheDir = lib.mkOption {
          type = lib.types.str;
          default = "/var/cache/ttml-fixer";
          description = "Parent of the results and models caches.";
        };
        profile = lib.mkOption {
          type = lib.types.str;
          default = "homelab-cpu";
        };
        trustedProxyCidrs = lib.mkOption {
          type = lib.types.listOf lib.types.str;
          default = [ "127.0.0.1/32" ];
          description = "Directly connected reverse proxy peers; never 0.0.0.0/0.";
        };
        autoDownload = lib.mkOption {
          type = lib.types.bool;
          default = true;
        };
        preloadModels = lib.mkOption {
          type = lib.types.bool;
          default = false;
        };
        apiMemoryMax = lib.mkOption {
          type = lib.types.str;
          default = "1G";
        };
        workerMemoryMax = lib.mkOption {
          type = lib.types.str;
          default = "24G";
        };
        apiCpuQuota = lib.mkOption {
          type = lib.types.str;
          default = "100%";
        };
        workerCpuQuota = lib.mkOption {
          type = lib.types.str;
          default = "800%";
        };
        extraEnvironment = lib.mkOption {
          type = lib.types.attrsOf lib.types.str;
          default = { };
        };
        extraOptions = lib.mkOption {
          type = lib.types.listOf lib.types.str;
          default = [ ];
          description = "Extra podman run flags (e.g. a GPU device).";
        };
      };

      config = lib.mkIf cfg.enable {
        virtualisation.podman.enable = true;
        virtualisation.oci-containers.backend = lib.mkDefault "podman";

        systemd.tmpfiles.rules = [
          "d ${cfg.stateDir} 0750 ${uid} ${gid} -"
          "d ${cfg.cacheDir} 0750 ${uid} ${gid} -"
          "d ${cfg.cacheDir}/results 0750 ${uid} ${gid} -"
          "d ${cfg.cacheDir}/models 0750 ${uid} ${gid} -"
        ];

        virtualisation.oci-containers.containers.ttml-fixer-api = base // {
          cmd = [ "uvicorn" "ttml_fixer.main:app" "--host" "0.0.0.0" "--port" "8000" ];
          ports = [ "${cfg.bindAddress}:${toString cfg.port}:8000" ];
          environment = commonEnv;
          volumes = stateVolumes ++ resultVolumes;
        };

        virtualisation.oci-containers.containers.ttml-fixer-worker = base // {
          cmd = [ "python" "-m" "ttml_fixer.worker" ];
          environment = commonEnv // optionalAttrs (cfg.cookieFile != null) {
            TTML_FIXER_YTDLP_COOKIE_FILE = "/run/secrets/youtube-cookies.txt";
          };
          volumes = stateVolumes ++ resultVolumes ++ modelVolumes
            ++ optional (cfg.cookieFile != null)
              "${toString cfg.cookieFile}:/run/secrets/youtube-cookies.txt:ro";
        };

        # Compose's stop_grace_period is 45s; the module default is 120s.
        systemd.services."podman-ttml-fixer-api".serviceConfig = {
          TimeoutStopSec = mkForce 45;
          MemoryMax = cfg.apiMemoryMax;
          CPUQuota = cfg.apiCpuQuota;
        };
        systemd.services."podman-ttml-fixer-worker".serviceConfig = {
          TimeoutStopSec = mkForce 45;
          MemoryMax = cfg.workerMemoryMax;
          CPUQuota = cfg.workerCpuQuota;
        };
        # The worker owns model downloads; it must not start before its cache
        # directories exist (tmpfiles runs before multi-user.target).
        systemd.services."podman-ttml-fixer-worker".after = [ "systemd-tmpfiles-setup.service" ];
        systemd.services."podman-ttml-fixer-api".after = [ "systemd-tmpfiles-setup.service" ];
      };
    };
  };
}
