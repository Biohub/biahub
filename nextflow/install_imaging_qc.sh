#!/usr/bin/env bash
#
# Build the imaging-qc environment for the commit nextflow/imaging-qc.pin pins,
# and print the directory to put on PATH:
#
#     export PATH="$(nextflow/install_imaging_qc.sh):${PATH}"
#
# The environment is imaging-qc-pipeline's OWN uv.lock synced at the pinned
# commit, in a venv of its own — not biahub's .venv. So `uv sync` of biahub
# never prunes it, and its dependency pins never meet biahub's. The directory
# printed holds ONLY an `imaging-qc` link: putting it first on PATH adds that
# one command and shadows no `python` or `biahub`. The link resolves to the
# venv's own script, whose shebang names the venv's interpreter, so the CLI
# runs in its environment with no activation.
#
# Layout, under ${IMAGING_QC_HOME:-<biahub>/.imaging-qc}/<rev12>/:
#     src/      the checkout at the pinned commit
#     venv/     imaging-qc's environment
#     bin/      the `imaging-qc` link this script prints
#     REV       the full commit, written LAST: present means the install completed.
#               check_environment() reads it (as bin/../REV) to verify the pin.
#     VERSION   what the commit's package reports, for logs only
#
# Idempotent: an existing complete install of the pinned commit is reused in
# well under a second, so launch scripts can call this on every relaunch. Each
# commit gets its own directory, so moving the pin never disturbs an
# environment a live run is using. IMAGING_QC_HOME must be on storage the
# compute nodes see (the biahub checkout on Bruno is).
#
# Needs read access to the private imaging-qc-pipeline repo over HTTPS — see
# the reconstruct-with-nextflow skill, §1a-bis (`gh auth login`, then
# `gh auth setup-git`).
#
# Exits non-zero, with the cause on stderr and nothing on stdout, on any failure.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source-path=SCRIPTDIR source=imaging-qc.pin
source "${here}/imaging-qc.pin"
: "${IMAGING_QC_REPO:?not set in imaging-qc.pin}"
: "${IMAGING_QC_REV:?not set in imaging-qc.pin}"

log() { echo "install_imaging_qc: $*" >&2; }
die() { log "ERROR: $*"; exit 1; }

[[ "${IMAGING_QC_REV}" =~ ^[0-9a-f]{40}$ ]] \
    || die "IMAGING_QC_REV in imaging-qc.pin must be a full 40-character commit SHA, got '${IMAGING_QC_REV}'"

rev12="${IMAGING_QC_REV:0:12}"
qc_home="${IMAGING_QC_HOME:-$(dirname "${here}")/.imaging-qc}"
env_dir="${qc_home}/${rev12}"
bin_dir="${env_dir}/bin"
marker="${env_dir}/REV"

if [[ "$(cat "${marker}" 2>/dev/null)" == "${IMAGING_QC_REV}" && -x "${bin_dir}/imaging-qc" ]]; then
    log "imaging-qc $(cat "${env_dir}/VERSION" 2>/dev/null || echo '?') @ ${rev12} already installed at ${env_dir}"
    echo "${bin_dir}"
    exit 0
fi

# Two launches building the same pin at once would interleave writes into one
# venv. mkdir is atomic on Lustre and NFS, where flock is not dependable.
mkdir -p "${qc_home}"
lock="${env_dir}.lock"
mkdir "${lock}" 2>/dev/null \
    || die "${lock} exists: another install of this pin is running, or one was killed. Remove it if no install is running, then retry."
# On any exit, release the lock; on a failed one, also drop the half-built
# directory (no marker), so a failure leaves nothing behind.
trap '[[ -f "${marker}" ]] || rm -rf "${env_dir}"; rm -rf "${lock}"' EXIT

# No marker: whatever is here is a failed or interrupted install. Start clean.
rm -rf "${env_dir}"
mkdir -p "${env_dir}/src"

# Fetch the commit itself, released or not: GitHub serves any reachable commit
# by SHA, so no tag (and no full clone) is needed.
log "fetching ${IMAGING_QC_REPO} @ ${IMAGING_QC_REV}"
git -C "${env_dir}/src" init --quiet
git -C "${env_dir}/src" fetch --quiet --depth 1 "${IMAGING_QC_REPO}" "${IMAGING_QC_REV}" \
    || die "could not fetch commit ${IMAGING_QC_REV} from ${IMAGING_QC_REPO}. It is a private repo: check 'gh auth status', run 'gh auth setup-git', and confirm your account can read it. If you can, check that the commit exists (a force-pushed branch can drop it)."
git -C "${env_dir}/src" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
got_rev="$(git -C "${env_dir}/src" rev-parse HEAD)"
[[ "${got_rev}" == "${IMAGING_QC_REV}" ]] || die "fetched ${got_rev}, expected ${IMAGING_QC_REV}"

# --frozen: install exactly imaging-qc's lockfile, never re-resolve it.
# --no-editable: a real install, so the venv does not depend on src/ staying put.
# `interactive` brings plotly, which the report step needs unless it runs with
# --qc_report_static. VIRTUAL_ENV is dropped so an activated biahub venv is not
# mistaken for the target.
log "syncing imaging-qc's uv.lock into ${env_dir}/venv"
env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT="${env_dir}/venv" \
    uv sync --quiet --project "${env_dir}/src" --frozen --no-editable --extra interactive \
    || die "uv sync of imaging-qc-pipeline failed"

mkdir -p "${bin_dir}"
ln -sfn ../venv/bin/imaging-qc "${bin_dir}/imaging-qc"
"${bin_dir}/imaging-qc" --help >/dev/null || die "the installed imaging-qc does not run"

"${env_dir}/venv/bin/python" -c \
    'import importlib.metadata as m; print(m.version("imaging_qc_pipeline"))' > "${env_dir}/VERSION"
printf '%s\n' "${IMAGING_QC_REV}" > "${marker}"
log "installed imaging-qc $(cat "${env_dir}/VERSION") @ ${rev12} at ${env_dir}"
echo "${bin_dir}"
