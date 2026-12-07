# Data and model versioning

[← Back to README](../README.md)

> Part of the project documentation, moved out of the README to keep it short. Cross-references such as "see ... above" may point to another page in `docs/`.

## Data & artifact versioning (DVC)

Section 4: "version the data and artifacts with DVC, so any result can be
traced back to its source." Two things are DVC-tracked: `models/final_model.pkl`
(95MB, the trained model) and `data/raw/` (~124MB, the 9 raw Olist CSVs
Notebooks 01-06 actually started from) — `encoder.pkl`/`scaler.pkl`/`imputer.pkl`
are ~1KB each and `feature_list.json` is plain text, all four committed to
git directly like any other source file. DVC exists to keep a large binary
out of git's own history while still giving it a content-hashed, verifiable
pointer; running it on files this small would add overhead (a `.dvc` file,
a cache entry, a gitignore line) with no actual benefit — git already
handles a few KB fine.

**Raw data was added after the fact, not during the original Section 4
pass** — worth saying plainly rather than rewriting history: the initial
setup below only ever `dvc add`-ed the model, and the 9 raw CSVs sat
outside the repo (and outside any versioning) until this was caught and
fixed. Same remote, same mechanism, added as its own `dvc add data/raw` +
`dvc push` on top of the already-initialized repo — the two-file addition
this README ships alongside is just `data/raw.dvc` (the pointer: one md5 +
size per file inside `data/raw/`) and `data/.gitignore`, both DVC-generated,
never hand-written. If you're setting this repo up for the first time from
this point forward, both `models/final_model.pkl` and `data/raw/` are
already `.dvc`-tracked in git history — a plain `dvc pull` (see "Fresh
clone" below) restores both, no special-casing needed for the raw data
having joined later.

### Shared remote: Backblaze B2 (since Dec 2026)

The remote used to be a local folder (`C:\dvc_storage\olist_model`, see the
original setup below). That made every result traceable — but only on one
machine: no CI runner and no other clone could ever `dvc pull`, which is why
CI used to run on a placeholder model. It now lives in a private Backblaze B2
bucket, reached through B2's S3-compatible API:

| Setting | Value |
|---|---|
| Remote name | `b2` (the default — `[core] remote = b2` in `.dvc/config`) |
| URL | `s3://salehmsa-olist-dvc/olist` |
| Endpoint / region | `https://s3.eu-central-003.backblazeb2.com` / `eu-central-003` |
| Bucket access | Private, encrypted at rest (SSE-B2) |
| DVC plugin | `pip install "dvc[s3]==3.67.1"` (pinned to the project's DVC version) |

Only the location is committed. Credentials never are — they go in
`.dvc/config.local`, which DVC's own `.dvc/.gitignore` keeps out of git.
Access follows least privilege, one application key per consumer, each
scoped to this one bucket:

| Key | Used by | Access | Stored in |
|---|---|---|---|
| read/write | the maintainer's machine (`dvc push`) | Read and Write | `.dvc/config.local` |
| read-only | GitHub Actions (`dvc pull`) | Read Only | repository secrets `B2_KEY_ID` / `B2_APPLICATION_KEY` |

A leaked CI key can read the model but can never overwrite or delete it.

**Verified, not just configured:** after `dvc push -r b2` (11 files: the
model, the 9 raw CSVs, and the `data/raw` directory manifest), a brand-new
`git clone` into an empty folder — no local cache, no access to the old
folder remote — ran `dvc pull`, got `11 files fetched`, `dvc status` clean,
`models/final_model.pkl` at 95.3MB, all 9 CSVs, and a SHA-256 of the pulled
model identical to the original.

### Original setup and day-to-day commands

**First-time setup** (already done once for this repo — skip to "Fresh
clone" below unless you're re-doing this from scratch). Kept as the
original record: the `local_remote` folder added here was replaced by the
`b2` remote in Dec 2026 (`dvc remote add -d b2 s3://salehmsa-olist-dvc/olist`
plus the endpoint/region above, then `dvc remote remove local_remote`):

```bash
git init

dvc init
dvc config cache.type hardlink,symlink,copy   # cache and working copy share
                                                # disk blocks instead of a
                                                # second physical copy - see
                                                # "why hardlink" below
dvc remote add -d local_remote C:\dvc_storage\olist_model   # outside the
                                                               # project folder
                                                               # on purpose -
                                                               # a "remote"
                                                               # that lived
                                                               # inside the
                                                               # repo it's
                                                               # backing up
                                                               # wouldn't be
                                                               # much of a
                                                               # backup

dvc add models/final_model.pkl

git add .
git commit -m "Initial commit: Task 3 inference service (DVC-tracked model)"

dvc push
```

**Order matters here, and it's easy to get backwards:** `dvc add` must run
*before* the first `git add .` / `git commit` — not after. `dvc add`
writes `models/final_model.pkl.dvc` (a small text pointer: md5 hash + size
+ path) and auto-adds `/final_model.pkl` to `models/.gitignore` *before*
git ever looks at the directory, so the one `git add .` above correctly
picks up the pointer and skips the 95MB binary. Commit first and run
`dvc add` second instead, and git has already captured the raw file into
its own history — DVC then refuses with `output 'models/final_model.pkl'
is already tracked by SCM (e.g. Git)`, and even a `git rm --cached` fix
afterward leaves that 95MB sitting in git's history from the first commit.
If this happens: `Remove-Item -Recurse -Force .git` (safe pre-push — this
only discards *local, unpushed* git history, not `.dvc`, which is already
configured correctly and doesn't need to be redone), `git init` again,
then resume from `dvc add` above. `dvc push` copies the real 95MB into
the remote folder — the one genuine extra copy on disk a real backup
requires (see the size discussion above); everything before it (the
working copy vs. DVC's local cache) costs nothing extra thanks to the
hardlink config.

**Fresh clone** (a new machine, or `models/final_model.pkl` / `data/raw/`
missing after `git clone` — expected, since both are gitignored and
DVC-managed now). The bucket is private, so give DVC a B2 application key
first — `--local` writes it to `.dvc/config.local`, never to git:

```bash
pip install "dvc[s3]==3.67.1"
dvc remote modify --local b2 access_key_id <keyID>
dvc remote modify --local b2 secret_access_key <applicationKey>
dvc pull
```

One command restores both, byte-identical (verified via the md5 in each
`.dvc` pointer) — `models/final_model.pkl` is required before `python -m
src.training.log_model` (needs the file to log) or `docker compose up
--build` (the Dockerfile `COPY`s the current directory into the image — an
image built without the real file first pulled would ship without a model
at all); `data/raw/` is not needed for either of those — nothing under
`src/` or `app/` reads it — it exists so Notebooks 01-06 stay reproducible
from a fresh clone, not so the service can start.

**Why hardlink, and why it can matter on Windows specifically:** DVC's
default cache mode is a plain copy — fine on Linux/Mac, but doubles disk
usage for every large file (once in `models/`, once in `.dvc/cache`).
`cache.type hardlink,symlink,copy` tries hardlink first (same file, two
names, zero extra space — NTFS supports this), falls back to symlink, and
only actually copies if neither works. Verified end to end before shipping
this: tracked the file, pushed it, then deleted both the working copy
*and* the local cache to simulate a lost machine, and `dvc pull` restored
it with an identical md5 — the round trip is real, not just configured.
