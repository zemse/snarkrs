# Release pipeline. .github/workflows/release.yml and npm.yml only call these targets, so a
# release built here and one built in CI run the same commands with the same settings.
#
# Versions and publishing belong to release-plz (release-plz.toml, .github/workflows/
# release-plz.yml): it opens a release PR bumping the crates that changed, and merging it
# publishes them and tags a new snarkrs version, which builds the binaries and npm packages.
#
# The pieces, each runnable alone:
#
#   make release-build TARGET=...   build and package the snarkrs binary for one target
#   make release-matrix             the CI build matrix, as JSON
#   make check-tag TAG=v0.2.0       fail unless the tag matches the snarkrs crate's version
#   make publish-dry-run            package and verify every crate, upload nothing
#   make github-release TAG=...     create the GitHub release from target/dist
#   make npm-native TARGET=...      build the Node addon for one target into its npm package
#   make npm-pack                   npm pack `@snarkrs/native` and every platform package with an
#                                   addon, at the snarkrs crate's version
#
# GNU Make 3.81 is what macOS ships, so nothing here needs a newer one.

SHELL := bash

# The one toolchain every release binary is built with. A different rustc is a different
# binary, so this is pinned rather than read from whatever `stable` is on the day.
RUST_TOOLCHAIN ?= 1.100.1
CARGO := cargo +$(RUST_TOOLCHAIN)
PYTHON ?= python3

# Every target gets the same features. `metal` compiles to nothing off macOS and `cuda`
# dlopens its libraries only when `--backend cuda` is picked, so neither costs a machine
# without the hardware anything but binary size. `wgpu` and `witness-wasm` are the package
# defaults.
FEATURES := metal,cuda

# Target, then the GitHub runner that builds it natively. Linux builds on 22.04 so the
# binary needs glibc 2.35, not the newer one a later image would link against.
RELEASE_TARGETS := \
	aarch64-apple-darwin:macos-26 \
	x86_64-unknown-linux-gnu:ubuntu-22.04 \
	aarch64-unknown-linux-gnu:ubuntu-22.04-arm \
	x86_64-pc-windows-msvc:windows-2025-vs2026

DIST := target/dist
# A target dir of its own: the remapping flags below differ from a normal build's, and
# sharing target/ would rebuild everything each time you switched between the two.
BUILD_DIR := target/release-build
EXE := $(if $(findstring windows,$(TARGET)),.exe,)
ARCHIVE := snarkrs-$(TARGET)
CARGO_HOME ?= $(HOME)/.cargo

# The commit time, not the build time, for every timestamp that ends up in the archive.
SOURCE_DATE_EPOCH := $(shell git log -1 --format=%ct)
export SOURCE_DATE_EPOCH

# Checkout and registry paths are machine specific, so they are rewritten to fixed ones
# rather than baked into panic messages. With the rust-src component installed, rustc points
# std's paths at the local copy instead of /rustc/<commit>, so that is mapped back too, or a
# build here and one on a minimal CI toolchain would differ. `=` rather than `:=` because the
# toolchain may not be installed until the recipe runs.
RELEASE_RUSTFLAGS = --remap-path-prefix=$(CURDIR)=/snarkrs --remap-path-prefix=$(CARGO_HOME)=/cargo \
	--remap-path-prefix=$$(rustc +$(RUST_TOOLCHAIN) --print sysroot)/lib/rustlib/src/rust=/rustc/$$(rustc +$(RUST_TOOLCHAIN) -vV | sed -n 's/^commit-hash: //p')

# x86_64 builds get bmi2 and adx, which the x86_64 baseline lacks (x86-64-v3 adds bmi2, not
# adx). bmi2 lets LLVM use mulx in the field multiply; adx is what ark-ff's assembly multiply
# needs, though BN254 does not reach it yet (crates/field/Cargo.toml). The floor is Broadwell
# or Zen, and `main` checks CPUID and refuses to start on an older CPU rather than dying on
# an illegal instruction. aarch64 gets nothing extra.
TARGET_RUSTFLAGS = $(if $(findstring x86_64,$(TARGET)), -C target-feature=+adx$(comma)+bmi2)

# The snarkrs crate's version, as a shell command. Inline rather than a recursive $(MAKE), whose
# "Entering directory" lines Make 3.81 prints even under -s. Plain `cargo`, because reading
# a manifest needs no particular toolchain and the CI plan job never installs the pinned one.
VERSION_CMD := cargo metadata --format-version 1 --no-deps --offline | $(PYTHON) -c 'import json,sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"] == "snarkrs"))'
comma := ,

.PHONY: version rust-toolchain release-build release-matrix check-tag publish-dry-run github-release npm-native npm-pack lint test deny

version:
	@$(VERSION_CMD)

rust-toolchain:
	@echo $(RUST_TOOLCHAIN)

release-matrix:
	@echo '{"include":[$(subst } {,}$(comma){,$(foreach t,$(RELEASE_TARGETS),{"target":"$(word 1,$(subst :, ,$(t)))"$(comma)"runner":"$(word 2,$(subst :, ,$(t)))"}))]}'

check-tag:
	@test -n "$(TAG)" || { echo "usage: make check-tag TAG=vX.Y.Z"; exit 2; }
	@v=$$($(VERSION_CMD)); test "$(TAG)" = "v$$v" || { echo "tag $(TAG) does not match snarkrs version $$v"; exit 1; }

release-build:
	@test -n "$(TARGET)" || { echo "usage: make release-build TARGET=<triple>"; exit 2; }
	rustup toolchain install $(RUST_TOOLCHAIN) --profile minimal --target $(TARGET) --no-self-update
	RUSTFLAGS="$(RELEASE_RUSTFLAGS)$(TARGET_RUSTFLAGS)" CARGO_TARGET_DIR=$(BUILD_DIR) \
		$(CARGO) build --release --locked -p snarkrs --bin snarkrs --target $(TARGET) --features $(FEATURES)
	mkdir -p $(DIST)
	$(PYTHON) -c "$$PACKAGE_PY" $(DIST)/$(ARCHIVE).tar.xz $(ARCHIVE) \
		$(BUILD_DIR)/$(TARGET)/release/snarkrs$(EXE) LICENSE-MIT LICENSE-APACHE README.md
	@cat $(DIST)/$(ARCHIVE).tar.xz.sha256

# Packs the binary as snarkrs-<target>/snarkrs inside snarkrs-<target>.tar.xz, the layout
# cargo-binstall looks for without any configuration. Owners, modes and mtimes are fixed so
# the same binary always gives the same archive; macOS tar cannot do that, Python can.
define PACKAGE_PY
import hashlib, os, sys, tarfile
out, root, binary, *docs = sys.argv[1:]
epoch = int(os.environ["SOURCE_DATE_EPOCH"])
def entry(name, mode, size=0, kind=tarfile.REGTYPE):
    ti = tarfile.TarInfo(f"{root}/{name}" if name else root)
    ti.type, ti.mode, ti.size, ti.mtime = kind, mode, size, epoch
    return ti
with tarfile.open(out, "w:xz", format=tarfile.USTAR_FORMAT) as tar:
    tar.addfile(entry("", 0o755, kind=tarfile.DIRTYPE))
    for path, mode in [(binary, 0o755)] + [(d, 0o644) for d in docs]:
        with open(path, "rb") as f:
            tar.addfile(entry(os.path.basename(path), mode, os.path.getsize(path)), f)
digest = hashlib.sha256(open(out, "rb").read()).hexdigest()
open(out + ".sha256", "w", newline="\n").write(f"{digest}  {os.path.basename(out)}\n")
endef
export PACKAGE_PY

publish-dry-run:
	$(CARGO) publish --workspace --locked --dry-run

# An archive already on the release is an error, never replaced: a published binary and its
# checksum change only by deleting them on GitHub by hand.
github-release:
	@test -n "$(TAG)" || { echo "usage: make github-release TAG=vX.Y.Z"; exit 2; }
	@if gh release view $(TAG) >/dev/null 2>&1; then \
		gh release upload $(TAG) $(DIST)/*.tar.xz $(DIST)/*.sha256; \
	else \
		gh release create $(TAG) $(DIST)/*.tar.xz $(DIST)/*.sha256 --verify-tag --title $(TAG) --generate-notes; \
	fi

# The npm packages (npm/scripts/npm.py): the addon is the release binary's build, same
# toolchain, flags and features, as a cdylib that `runCli` runs the command line from.
NPM_DIST := target/npm

npm-native:
	@test -n "$(TARGET)" || { echo "usage: make npm-native TARGET=<triple>"; exit 2; }
	rustup toolchain install $(RUST_TOOLCHAIN) --profile minimal --target $(TARGET) --no-self-update
	RUSTFLAGS="$(RELEASE_RUSTFLAGS)$(TARGET_RUSTFLAGS)" CARGO_TARGET_DIR=$(BUILD_DIR) \
		$(CARGO) build --release --locked -p snarkrs-node --target $(TARGET) --features $(FEATURES)
	$(PYTHON) npm/scripts/npm.py native $(TARGET) $(BUILD_DIR)/$(TARGET)/release

npm-pack:
	$(PYTHON) npm/scripts/npm.py pack $(NPM_DIST)

# The CI gate, .github/workflows/ci.yml. Warnings are errors on the pinned toolchain only, so
# a new clippy lint lands with a deliberate toolchain bump rather than a red build.
#
#   make lint                       clippy on every target, native and wasm32, no warnings
#   make test                       every crate's unit tests, no warnings
#   make deny                       no RustSec advisory against a crate in Cargo.lock (deny.toml)
WORKSPACE_FEATURES := $(subst $(comma),$(comma)snarkrs/,snarkrs/$(FEATURES))
WASM_CRATES := snarkrs-ceremony snarkrs-field snarkrs-formats snarkrs-gpu-layout snarkrs-groth16 snarkrs-msm snarkrs-ntt snarkrs-wgpu snarkrs-web snarkrs-web-ceremony
CI_LOG := target/ci.log
NO_WARNINGS = 2>&1 | tee $(CI_LOG) && ! grep '^warning' $(CI_LOG)

lint:
	rustup toolchain install $(RUST_TOOLCHAIN) --profile minimal --component clippy --target wasm32-unknown-unknown --no-self-update
	@mkdir -p target
	set -o pipefail; $(CARGO) clippy --locked --workspace --all-targets --features $(WORKSPACE_FEATURES) -- -D warnings $(NO_WARNINGS)
	set -o pipefail; $(CARGO) clippy --locked --target wasm32-unknown-unknown $(addprefix -p ,$(WASM_CRATES)) -- -D warnings $(NO_WARNINGS)

# Unit tests only: most integration tests fail on purpose without bench/artifacts, which CI
# does not generate. Release because debug field arithmetic is too slow to test with, but
# without fat LTO, which buys a test binary nothing and costs minutes per binary. The two
# integration tests need no artifacts, and hold what locks and zeroes a contribution's secrets.
test:
	rustup toolchain install $(RUST_TOOLCHAIN) --profile minimal --no-self-update
	@mkdir -p target
	set -o pipefail; RUSTFLAGS="-D warnings" CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
		$(CARGO) test --locked --release --no-fail-fast --workspace --lib --features $(WORKSPACE_FEATURES) $(NO_WARNINGS)
	set -o pipefail; RUSTFLAGS="-D warnings" CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
		$(CARGO) test --locked --release --no-fail-fast -p snarkrs-ceremony -p snarkrs \
		--test secret_memory --test contribute_cli $(NO_WARNINGS)

# cargo-deny is no rustup component: CI installs a pinned release of it, a laptop uses
# whatever `cargo install cargo-deny` put on PATH.
deny:
	cargo deny --locked check advisories
