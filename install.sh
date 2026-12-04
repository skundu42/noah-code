#!/bin/sh

set -eu

INSTALLER_VERSION="4.1.0"
UV_INSTALL_URL="${UV_INSTALL_URL:-https://astral.sh/uv/install.sh}"
NOAH_CODE_PYTHON="${NOAH_CODE_PYTHON:-3.12}"
NOAH_CODE_UV="${NOAH_CODE_UV:-}"
NOAH_CODE_VERSION="${NOAH_CODE_VERSION:-}"
NOAH_CODE_PACKAGE="${NOAH_CODE_PACKAGE:-}"

if [ -n "${NOAH_CODE_EXTRAS+x}" ]; then
    extras_explicit=1
    requested_extras="$NOAH_CODE_EXTRAS"
else
    extras_explicit=0
    requested_extras=""
fi

temporary_dir=""

say() {
    printf '%s\n' "$*"
}

fail() {
    printf 'noah-code installer: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Noah Code installer

Usage:
  install.sh [OPTIONS]

Options:
  --version [VERSION]  Show installer version, or install a specific noah-code version
  --uninstall          Stop any running Noah daemon and uninstall noah-code
  -h, --help           Show this help message and exit

Environment overrides:
  NOAH_CODE_PYTHON     Python version to request via uv (default: 3.12)
  NOAH_CODE_EXTRAS     Comma-separated extras (default: mcp,tracing; tracing on Intel macOS)
  NOAH_CODE_VERSION    Pin a specific noah-code version to install
  NOAH_CODE_UV         Explicit path to the uv executable
  NOAH_CODE_PACKAGE    Override the full package spec passed to uv tool install
  UV_INSTALL_URL       Override the uv bootstrap installer URL
EOF
}

cleanup() {
    if [ -n "${temporary_dir:-}" ]; then
        rm -rf "$temporary_dir"
    fi
}

download() {
    dl_url="$1"
    dl_dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 -LsSf "$dl_url" -o "$dl_dest"
    elif command -v wget >/dev/null 2>&1; then
        wget --https-only --secure-protocol=TLSv1_2 -O "$dl_dest" "$dl_url"
    else
        fail "curl or wget is required to download the installer"
    fi
}

find_uv() {
    if [ -n "${NOAH_CODE_UV:-}" ] && [ -x "$NOAH_CODE_UV" ]; then
        printf '%s\n' "$NOAH_CODE_UV"
        return 0
    fi
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return 0
    fi
    if [ -n "${UV_INSTALL_DIR:-}" ] && [ -x "${UV_INSTALL_DIR%/}/uv" ]; then
        printf '%s\n' "${UV_INSTALL_DIR%/}/uv"
        return 0
    fi
    if [ -n "${XDG_BIN_HOME:-}" ] && [ -x "${XDG_BIN_HOME%/}/uv" ]; then
        printf '%s\n' "${XDG_BIN_HOME%/}/uv"
        return 0
    fi
    if [ -n "${HOME:-}" ]; then
        for uv_candidate in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
            if [ -x "$uv_candidate" ]; then
                printf '%s\n' "$uv_candidate"
                return 0
            fi
        done
    fi
    if [ -n "${HOMEBREW_PREFIX:-}" ] && [ -x "${HOMEBREW_PREFIX%/}/bin/uv" ]; then
        printf '%s\n' "${HOMEBREW_PREFIX%/}/bin/uv"
        return 0
    fi
    for uv_candidate in "/opt/homebrew/bin/uv" "/usr/local/bin/uv"; do
        if [ -x "$uv_candidate" ]; then
            printf '%s\n' "$uv_candidate"
            return 0
        fi
    done
    return 1
}

path_contains() {
    path_target="${1%/}"
    case ":${PATH:-}:" in
        *":${path_target}:"*|*":${path_target}/:"*) return 0 ;;
        *) return 1 ;;
    esac
}

action="install"
while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        -V)
            say "noah-code installer ${INSTALLER_VERSION}"
            exit 0
            ;;
        --version)
            if [ "$#" -ge 2 ]; then
                case "$2" in
                    -*)
                        say "noah-code installer ${INSTALLER_VERSION}"
                        exit 0
                        ;;
                    *)
                        NOAH_CODE_VERSION="$2"
                        shift 2
                        continue
                        ;;
                esac
            fi
            say "noah-code installer ${INSTALLER_VERSION}"
            exit 0
            ;;
        --version=*)
            NOAH_CODE_VERSION="${1#--version=}"
            if [ -z "$NOAH_CODE_VERSION" ]; then
                fail "--version= requires a version value (e.g. --version=3.0.0)"
            fi
            shift
            ;;
        --uninstall)
            action="uninstall"
            shift
            ;;
        --)
            shift
            break
            ;;
        *)
            fail "unknown option: $1 (run with --help for usage)"
            ;;
    esac
done

if [ "$#" -gt 0 ]; then
    fail "unexpected argument: $1 (run with --help for usage)"
fi

if [ -n "$NOAH_CODE_UV" ] && [ ! -x "$NOAH_CODE_UV" ]; then
    fail "NOAH_CODE_UV is not executable: $NOAH_CODE_UV"
fi

if [ "$action" = "uninstall" ]; then
    uv_path="$(find_uv)" || fail "uv was not found; if installed via pipx or pip, run 'pipx uninstall noah-code' or 'pip uninstall noah-code'"
    bin_dir="$("$uv_path" tool dir --bin 2>/dev/null < /dev/null || true)"
    if [ -z "$bin_dir" ]; then
        bin_dir="${UV_TOOL_BIN_DIR:-${XDG_BIN_HOME:-${HOME:-}/.local/bin}}"
    fi
    bin_dir="${bin_dir%/}"
    if [ -n "$bin_dir" ] && [ -x "$bin_dir/noah" ]; then
        "$bin_dir/noah" daemon stop >/dev/null 2>&1 < /dev/null || true
    fi
    say "Uninstalling noah-code using $uv_path..."
    "$uv_path" tool uninstall noah-code < /dev/null
    say "Noah Code has been uninstalled."
    exit 0
fi

os_name="$(uname -s 2>/dev/null || true)"
arch_name="$(uname -m 2>/dev/null || true)"

case "$os_name" in
    Darwin|Linux) ;;
    *) fail "only macOS and Linux are currently supported (detected: ${os_name:-unknown})" ;;
esac

case "$arch_name" in
    arm64|aarch64|x86_64|amd64) ;;
    *) fail "unsupported CPU architecture: ${arch_name:-unknown}" ;;
esac

trap cleanup EXIT
trap 'cleanup; exit 129' HUP
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

if uv_path="$(find_uv)"; then
    say "Using uv at $uv_path"
else
    temporary_dir="$(mktemp -d 2>/dev/null || mktemp -d -t noah-code)"
    say "Installing the self-contained uv package manager..."
    download "$UV_INSTALL_URL" "$temporary_dir/uv-installer.sh"
    sh "$temporary_dir/uv-installer.sh" < /dev/null
    uv_path="$(find_uv)" || fail "uv installed but could not be located; set NOAH_CODE_UV=/path/to/uv and retry"
fi

if [ -n "$NOAH_CODE_PACKAGE" ]; then
    package="$NOAH_CODE_PACKAGE"
else
    if [ "$extras_explicit" -eq 0 ]; then
        case "${os_name}:${arch_name}" in
            Darwin:x86_64|Darwin:amd64)
                resolved_extras="tracing"
                say "Note: Intel macOS (x86_64) detected; omitting 'mcp' extra (no prebuilt cryptography wheel). Set NOAH_CODE_EXTRAS=mcp,tracing to override."
                ;;
            *)
                resolved_extras="mcp,tracing"
                ;;
        esac
    else
        resolved_extras="$requested_extras"
    fi

    if [ -n "$resolved_extras" ] && [ "$resolved_extras" != "none" ]; then
        package="noah-code[${resolved_extras}]"
    else
        package="noah-code"
    fi
fi

if [ -n "$NOAH_CODE_VERSION" ]; then
    package="${package}==${NOAH_CODE_VERSION}"
fi

say "Installing $package (Python $NOAH_CODE_PYTHON)..."
if ! "$uv_path" tool install \
    --python-preference managed \
    --python "$NOAH_CODE_PYTHON" \
    --upgrade \
    --no-build \
    "$package" < /dev/null
then
    printf '\n' >&2
    printf 'noah-code installer: installation failed.\n' >&2
    printf 'Troubleshooting:\n' >&2
    printf '  - Retry without optional extras: curl -LsSf https://raw.githubusercontent.com/skundu42/noah-code/main/install.sh | NOAH_CODE_EXTRAS="" sh\n' >&2
    printf '  - Try Python 3.13:               curl -LsSf https://raw.githubusercontent.com/skundu42/noah-code/main/install.sh | NOAH_CODE_PYTHON=3.13 sh\n' >&2
    printf '  - Allow source builds manually:  "%s" tool install --python-preference managed --python "%s" --upgrade "%s"\n' "$uv_path" "$NOAH_CODE_PYTHON" "$package" >&2
    exit 1
fi

bin_dir="$("$uv_path" tool dir --bin 2>/dev/null < /dev/null || true)"
if [ -z "$bin_dir" ]; then
    bin_dir="${UV_TOOL_BIN_DIR:-${XDG_BIN_HOME:-${HOME:-}/.local/bin}}"
fi
bin_dir="${bin_dir%/}"
noah_bin="${bin_dir}/noah"

if [ -x "$noah_bin" ]; then
    "$noah_bin" daemon restart --if-running >/dev/null 2>&1 < /dev/null || true
    if installed_version="$("$noah_bin" --version < /dev/null 2>&1)"; then
        say "Verified: $installed_version"
    else
        fail "installed $noah_bin but '$noah_bin --version' failed: $installed_version"
    fi
fi

say ""
if [ -n "$bin_dir" ] && path_contains "$bin_dir"; then
    say "Noah Code is installed. Ready now — run: noah"
else
    "$uv_path" tool update-shell >/dev/null 2>&1 < /dev/null || true
    say "Noah Code is installed. Add $bin_dir to your PATH for this shell:"
    say ""
    say "  export PATH=\"$bin_dir:\$PATH\""
    say ""
    say "Then run: noah  (or open a new terminal)"
fi

if ! command -v rg >/dev/null 2>&1; then
    say ""
    say "Tip: install ripgrep (rg) for faster repository search (e.g. 'brew install ripgrep' or 'apt install ripgrep')."
fi

say ""
say "Next: run 'noah doctor' to verify setup, 'noah update' to upgrade, or re-run with '--uninstall' to remove."
