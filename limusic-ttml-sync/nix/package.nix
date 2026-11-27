# limusic with the TTML Fixer integration, built from source.
#
# The integration is NOT a second fork: the pinned upstream revision in
# patches/manifest.json is fetched, and the very same Go tool that powers
# `go run ./cmd/limusic-ttml-sync apply` copies the overlay and applies the
# anchor-checked hooks inside a derivation. If upstream ever moves an anchor
# the pinned revision is not affected (it is a fixed rev); when the pin is
# bumped and an anchor drifted, THIS derivation fails to build with the drift
# report, exactly like the CLI does.
#
# Bumping the pin: edit `pin` in patches/manifest.json and `version` in
# nix/hashes.json, set src/cargo/pnpm there to dummies (sha256-AAAA…=) and
# build; Nix reports each correct hash in turn. Also keep rustyV8Version (and
# its hash) equal to the `v8` version in the patched Cargo.lock.
{
  lib,
  stdenv,
  rustPlatform,
  fetchFromGitHub,
  fetchurl,
  fetchPnpmDeps,
  buildGoModule,
  runCommand,

  cargo-tauri,
  jq,
  moreutils,
  nodejs,
  pkg-config,
  pnpm_10,
  pnpmConfigHook,
  wrapGAppsHook3,

  glib-networking,
  gtk3,
  libayatana-appindicator,
  librsvg,
  dbus,
  mpv-unwrapped,
  openssl,
  sqlite,
  webkitgtk_4_1,
}:

let
  # Only what the integration tool and its overlay need. Never the backend,
  # credentials, state, or the (gitignored) limusic-src checkout.
  syncSrc = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../go.mod
      ../cmd
      ../internal
      ../overlay
      ../patches
    ];
  };

  manifest = builtins.fromJSON (builtins.readFile ../patches/manifest.json);
  hashes = builtins.fromJSON (builtins.readFile ./hashes.json);

  syncTool = buildGoModule {
    pname = "limusic-ttml-sync";
    version = "0-unstable";
    src = syncSrc;
    vendorHash = null; # standard library only
    subPackages = [ "cmd/limusic-ttml-sync" ];
    env.CGO_ENABLED = "0";
    meta.mainProgram = "limusic-ttml-sync";
  };

  upstream = fetchFromGitHub {
    owner = "SimoHypers";
    repo = "limusic";
    rev = manifest.pin;
    hash = hashes.src;
  };

  # The `v8` crate (limusic's YouTube player-cipher runtime) downloads a prebuilt
  # static library in build.rs, which the sandbox forbids. Hand it the archive.
  # The version must match `v8` in Cargo.lock (hashes.json: rustyV8Version).
  rustyV8 = fetchurl {
    url = "https://github.com/denoland/rusty_v8/releases/download/v${hashes.rustyV8Version}/librusty_v8_release_x86_64-unknown-linux-gnu.a.gz";
    hash = hashes.rustyV8;
  };

  # lindera-ipadic (Japanese romanization) downloads the MeCab IPADIC tarball in
  # build.rs and has no override; we patch the vendored copy to take it from here.
  linderaIpadic = fetchurl {
    url = "https://github.com/lindera-morphology/mecab-ipadic/archive/refs/tags/2.7.0-20070801.tar.gz";
    hash = hashes.linderaIpadic;
  };

  # Upstream + overlay + hooks (and the Cargo.lock entries the new crate needs).
  patchedSrc =
    runCommand "limusic-ttml-src-${hashes.version}"
      {
        nativeBuildInputs = [ syncTool ];
      }
      ''
        cp -r ${upstream} "$out"
        chmod -R u+w "$out"
        # Run from the tool's own tree: the manifest and overlay are tool-relative.
        cd ${syncSrc}
        limusic-ttml-sync apply -dir "$out" -report "$TMPDIR/apply-report.json"
        # Applying twice must be a no-op (idempotent hooks).
        limusic-ttml-sync apply -dir "$out" -report "$TMPDIR/apply-report-2.json"
      '';
in
rustPlatform.buildRustPackage (finalAttrs: {
  pname = "limusic-ttml";
  inherit (hashes) version;

  src = patchedSrc;

  # The pnpm project is ui/ and its lockfile is untouched by the overlay, so
  # the (network) fetch is keyed on pristine upstream, not on the patched tree.
  pnpmDeps = fetchPnpmDeps {
    inherit (finalAttrs) pname version;
    src = upstream;
    sourceRoot = "${upstream.name}/ui";
    pnpm = pnpm_10;
    fetcherVersion = 3;
    hash = hashes.pnpm;
  };
  pnpmRoot = "ui";

  cargoHash = hashes.cargo;

  # The workspace root holds Cargo.lock; the app (and tauri.conf.json) is src-tauri.
  buildAndTestSubdir = "src-tauri";

  env.RUSTY_V8_ARCHIVE = rustyV8;
  env.LINDERA_IPADIC_ARCHIVE = linderaIpadic;

  postPatch = ''
    # Nix builds the frontend itself (preBuild); and an unsigned build cannot
    # produce updater artifacts. Non-AppImage Linux builds already count as
    # package-managed upstream, so no in-app self-update is offered.
    jq '.build.beforeBuildCommand = "" | .bundle.createUpdaterArtifacts = false' \
      src-tauri/tauri.conf.json | sponge src-tauri/tauri.conf.json

    # Offline dictionary: copy the pre-fetched tarball instead of downloading it.
    # (Vendored files are checksummed; drop the per-file checksums of that crate.)
    for d in "$cargoDepsCopy"/*/lindera-ipadic-[0-9]*; do
      substituteInPlace "$d/build.rs" --replace-fail \
        'if !source_path_for_build.exists() {' \
        'if let Some(p) = env::var_os("LINDERA_IPADIC_ARCHIVE") { std::fs::copy(p, &source_path_for_build)?; }
        if !source_path_for_build.exists() {'
      sed -i 's/"files":{[^}]*}/"files":{}/' "$d/.cargo-checksum.json"
    done
  '';

  # The tray library is dlopen()ed at runtime, so linking cannot find it.
  preFixup = ''
    gappsWrapperArgs+=(--prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath [ libayatana-appindicator ]})
  '';

  preBuild = ''
    (cd ui && pnpm build)
  '';

  nativeBuildInputs = [
    cargo-tauri.hook
    jq
    moreutils
    nodejs
    pkg-config
    pnpmConfigHook
    pnpm_10
    wrapGAppsHook3
  ];

  buildInputs = [
    dbus
    glib-networking
    gtk3
    libayatana-appindicator
    librsvg
    mpv-unwrapped
    openssl
    sqlite
    webkitgtk_4_1
  ];

  # `cargo test` for the whole Tauri workspace needs a display and network
  # fixtures; the integration crate's tests run in `checks` and in the CLI's
  # `verify`.
  doCheck = false;

  passthru = {
    inherit upstream patchedSrc syncTool;
  };

  meta = {
    description = "Limusic (YouTube Music player) with the TTML Fixer word-level lyrics integration";
    homepage = "https://github.com/SimoHypers/limusic";
    license = lib.licenses.gpl3Plus;
    mainProgram = "limusic-app";
    platforms = [ "x86_64-linux" ];
  };
})
