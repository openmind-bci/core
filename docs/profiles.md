# User profiles

A profile lets a returning user skip most of the calibration. It is managed by
`openmind_core.profiles.ProfileStore` and the `openmind-core profile` command.

## What is stored

| File | Content |
|---|---|
| `profile.json` | pseudonymized id, creation/update dates, channels, sampling rate, model name, free notes |
| `reference.npz` | reference covariance matrix, channel labels, optional resting band power |
| `scores.jsonl` | progression scores, one JSON object per line |
| `weights/` | weights of the personal model (never in Git) |

EEG data are health data (GDPR). Nothing else is stored: no name, no raw
recording.

`openmind-core online --profile P01 --model NAME` records the model name in
`profile.json` and, for a model trained on aligned epochs, saves the reference
estimated during its warm-up in `reference.npz` (unless `--no-save-reference`).
The next session loads it when its channels equal the model's and skips the
warm-up.

## Where

Profiles live in `$OPENMIND_DATA_DIR/profiles/<user>/` (default
`~/openmind-data/profiles/`), outside every repository. The store refuses a root
located inside a Git working tree. Directories are created with mode `0700` where
the OS supports it. Encryption at rest is optional (next section).

## Encryption at rest (optional)

```bash
pip install 'openmind-core[encryption]'
export OPENMIND_PROFILE_KEY=$(openmind-core profile new-key)   # keep the key elsewhere
openmind-core profile create P01
```

With a key (the environment variable, or `ProfileStore(key=...)`), `profile.json`,
`reference.npz` and every line of `scores.jsonl` are written as Fernet tokens
(AES-128-CBC with HMAC-SHA256, from the `cryptography` package). Reading is
transparent. Files written in clear before the key was set are still read, and
are encrypted the next time they are written.

Without the key an encrypted profile cannot be read: the commands stop with an
error naming `OPENMIND_PROFILE_KEY`. The key is never printed or logged (apart
from `profile new-key`, whose job is to print a new one). **Losing the key means
losing the profile.** Keep it in a password manager or the OS keyring, not in
the data directory.

**Threat model.** This protects a profile on a copied, lost or backed-up disk.
It does not protect a running session: the key sits in the process environment
and decrypted data in memory. `weights/` (personal model weights) is *not*
encrypted, and neither are file names, sizes or dates.

## Pseudonymization

Users are identified by ids such as `P01`, `P02` (`^P[0-9]{2,}$`, the same pattern
as the protocol). Names are refused. Keep the mapping between ids and people
outside the project.

## Deletion (right to erasure)

```bash
openmind-core profile delete P01          # asks for confirmation
openmind-core profile delete P01 --yes
```

This removes the whole `<user>/` directory (metadata, reference, scores, weights)
and prints the number of files erased. Models registered under
`OPENMIND_DATA_DIR/models/` are not touched: do not register personal weights
there.

## Command line

```bash
openmind-core profile create P01 --model base --srate 250 --channels C3,Cz,C4
openmind-core profile list
openmind-core profile show P01
openmind-core profile show P01 --json
```

`--json` prints one JSON object instead of aligned text: the profile fields (`user`,
`created`, `updated`, `model`, `srate`, `channels`, `jaw_min_peak_db`, `notes`), the
reference channels (`reference`, or `null` without a reference), the number of scores
(`scores`) and the last score (`last_score`, or `null`). It never contains the reference
covariance or the encryption key.

Errors are printed as `error: ...` with exit code 1.
