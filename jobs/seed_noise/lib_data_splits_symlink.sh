#!/bin/bash
# lib_data_splits_symlink.sh -- ensure_data_splits_symlink(), shared between
# jobs/seed_noise/submit_seed_noise_fold0.sh and
# tests/test_submit_seed_noise_fold0.py (sourced by both, so the test
# exercises the exact same code the chain script runs -- not a copy).
#
# train_byol.py resolves its own SPLITS_DIR from --output-dir (4 levels up,
# see MEMORY.md), NOT from a job script's separate SPLITS_ROOT var (that one
# only feeds --labelled-pool-restrict-file, a path under the ORIGINAL
# outputs/(inductive/)data_splits tree). So with --output-dir pointing under
# a SEED_NOISE_ROOT, --pool-exclude-name resolution needs
# ${SEED_NOISE_ROOT}/data_splits to exist too -- a symlink to the single real
# outputs/data_splits tree (same target outputs/inductive/data_splits
# already uses), so every seed replicate reads the identical fold-0 splits.
#
# Idempotent (an already-correct symlink is a no-op); a non-symlink already
# at that path is a hard error rather than silently leaving/clobbering it --
# see outputs/logs/seed_noise 2026-12-18 incident notes: an empty
# placeholder directory there made --pool-exclude-name resolution fail
# silently (train_byol.py's own "not found" error only surfaced inside the
# job's .err log, not as a job failure, because the job script had no
# post-hoc checkpoint check at the time -- since fixed separately), and a
# second, non-empty-but-redundant directory (train_byol.py's own fallback
# re-derivation of the same KFold split, confirmed byte-identical) sat in
# the transductive pipeline's equivalent path for the same underlying
# reason -- never a symlink, so `${root}/data_splits` meant something
# different for each pipeline until this function made it uniform.
ensure_data_splits_symlink() {
    local root="$1" link link_target
    link="${root}/data_splits"
    link_target="../../data_splits"
    if [ -L "${link}" ]; then
        return 0
    fi
    if [ -e "${link}" ]; then
        echo "ERROR: ${link} exists and is not a symlink -- refusing to touch it." >&2
        return 1
    fi
    mkdir -p "${root}"
    ln -s "${link_target}" "${link}"
    echo "Created symlink: ${link} -> ${link_target}"
}
