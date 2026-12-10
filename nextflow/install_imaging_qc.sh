#!/usr/bin/env bash
#
# Build the imaging-qc environment that nextflow/imaging-qc.pin pins, and print
# the directory to put on PATH:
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
# Idempotent: an existing complete install of the pinned commit is reused in
# well under a second, so launch scripts can call this on every relaunch.
#
# Installs under ${IMAGING_QC_HOME:-<biahub>/.imaging-qc}/<version>-<rev12>/,
# which must be on storage the compute nodes see (the biahub checkout on Bruno
# is). Each pin gets its own directory, so moving the pin never disturbs an
# environment a live run is using.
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
: "${IMAGING_QC_VERSION:?not set in imaging-qc.pin}"
: "${IMAGING_QC_REV:?not set in imaging-qc.pin}"

log() { echo "install_imaging_qc: $*" >&2; }
die() { log "ERROR: $*"; exit 1; }

qc_home="${IMAGING_QC_HOME:-$(dirname "${here}")/.imaging-qc}"
env_dir="${qc_home}/${IMAGING_QC_VERSION}-${IMAGING_QC_REV:0:12}"
bin_dir="${env_dir}/bin"
marker="${env_dir}/REV" # written LAST: its presence means the install completed

if [[ "$(cat "${marker}" 2>/dev/null)" == "${IMAGING_QC_REV}" && -x "${bin_dir}/imaging-qc" ]]; then
    log "imaging-qc ${IMAGING_QC_VERSION} (${IMAGING_QC_REV:0:12}) already installed at ${env_dir}"
    echo "${bin_dir}"
    exit 0
fi

# Two launches building the same pin at once would interleave writes into one
# venv. mkdir is atomic on Lustre and NFS, where flock is not dependable.
mkdir -p "${qc_home}"
lock="${env_dir}.lock"
mkdir "${lock}" 2>/dev/null \
    || die "${lock} exists: another install of this pin is running, or one was killed. Remove it if no install is running, then retry."
trap 'rm -rf "${lock}"' EXIT

# No marker: whatever is here is a failed or interrupted install. Start clean.
rm -rf "${env_dir}"
mkdir -p "${env_dir}"

log "cloning ${IMAGING_QC_REPO} at v${IMAGING_QC_VERSION}"
git clone --quiet --depth 1 --branch "v${IMAGING_QC_VERSION}" \
    -c advice.detachedHead=false "${IMAGING_QC_REPO}" "${env_dir}/src" \
    || die "could not clone ${IMAGING_QC_REPO} at tag v${IMAGING_QC_VERSION}. It is a private repo: check 'gh auth status', run 'gh auth setup-git', and confirm your account can read it."

# The tag is how we fetch; the commit is what we pin. A tag that was moved
# would otherwise change the code silently under the same version number.
got_rev="$(git -C "${env_dir}/src" rev-parse HEAD)"
[[ "${got_rev}" == "${IMAGING_QC_REV}" ]] \
    || die "tag v${IMAGING_QC_VERSION} is ${got_rev}, but imaging-qc.pin pins ${IMAGING_QC_REV}. The tag moved, or the pin is wrong; do not run QC until they agree."

# --frozen: install exactly imaging-qc's lockfile, never re-resolve it.
# --no-editable: a real install, so the venv does not depend on src/ staying put.
# `interactive` brings plotly, which the report step needs unless it runs with
# --qc_report_static. VIRTUAL_ENV is dropped so an activated biahub venv is not
# mistaken for the target.
log "syncing imaging-qc's uv.lock into ${env_dir}/venv"
env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT="${env_dir}/venv" \
    uv sync --quiet --project "${env_dir}/src" --frozen --no-editable --extra interactive \
    || die "uv sync of imaging-qc-pipeline failed"

got_version="$("${env_dir}/venv/bin/python" -c \
    'import importlib.metadata as m; print(m.version("imaging_qc_pipeline"))')"
[[ "${got_version}" == "${IMAGING_QC_VERSION}" ]] \
    || die "installed imaging_qc_pipeline is ${got_version}, expected ${IMAGING_QC_VERSION}"

mkdir -p "${bin_dir}"
ln -sfn ../venv/bin/imaging-qc "${bin_dir}/imaging-qc"
"${bin_dir}/imaging-qc" --help >/dev/null || die "the installed imaging-qc does not run"

printf '%s\n' "${IMAGING_QC_REV}" > "${marker}"
log "installed imaging-qc ${IMAGING_QC_VERSION} (${IMAGING_QC_REV:0:12}) at ${env_dir}"
echo "${bin_dir}"
