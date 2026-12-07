# CI/CD

[← Back to README](../README.md)

> Part of the project documentation, moved out of the README to keep it short. Cross-references such as "see ... above" may point to another page in `docs/`.

## CI/CD (Section 9)

Section 9's task text: a pipeline that runs on every push (lint, format
check, test); builds and pushes the image only if all of that passes;
pre-commit hooks so the same checks run locally too; a failed test has to
actually stop the pipeline, not just get logged and ignored.
`.github/workflows/ci.yml` and `.pre-commit-config.yaml` implement all four.

### The pipeline

Two jobs, gated so the second can never start before the first fully
passes:

| Job | Runs on | Steps | When |
|---|---|---|---|
| `test` | every push and PR against `main` | ruff → `black --check` → `dvc pull` the real model → pytest (149 tests) | always |
| `build-and-push` | `needs: test` | `dvc pull` the real model → refuse to build if it isn't the real one → build the API image, push to GHCR as `:latest` and `:<commit sha>` | only a real push to `main`, never a PR |

"A failed test must stop the pipeline" is true here for free, not through
extra config: GitHub Actions stops a job at its first failing step by
default (no `continue-on-error` anywhere in the file), and
`build-and-push` declares `needs: test` — so it simply never starts if
`test` didn't finish green. Nothing reaches the registry off a broken
commit. `build-and-push` is further restricted to
`if: github.event_name == 'push' && github.ref == 'refs/heads/main'`: a
pull request still runs the full `test` job (so lint/format/test results
show up on the PR itself), it just never touches the registry — a PR from
a fork couldn't authenticate to push images anyway, and untrusted branches
shouldn't publish images regardless.

### Where the image ends up

`ghcr.io/salehmsa/olist-delay-prediction-mlops` — GitHub Container
Registry, authenticated with the repo's own built-in `GITHUB_TOKEN` (no new
secret needed for the registry itself). The only stored secrets in this
workflow are the read-only B2 key used to pull the model — see below.
The image name is lowercased in its own step because `github.repository`
evaluates to `Salehmsa/olist-delay-prediction-mlops` — capital S included —
and GHCR, like every OCI registry, rejects uppercase in image names.

### Where CI gets the model

Until Dec 2026 both jobs ran on a placeholder: the DVC remote was a local
folder no GitHub runner could reach, so CI copied a schema-correct dummy
over `models/final_model.pkl`, and the image published to GHCR answered
with that dummy. That gap is closed — CI now pulls the **real** model from
the shared B2 remote ("Shared remote: Backblaze B2" above):

- **Credentials:** the read-only key from repository secrets, exposed to
  DVC as the standard `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`
  variables that `dvc-s3` reads. GitHub masks them in logs.
- **Only what's needed:** `dvc pull models/final_model.pkl.dvc`.
  No test reads `data/raw/`, and `.dockerignore` keeps it out of the image,
  so the ~124MB of raw CSVs is never downloaded in CI.
- **Downloaded once, not every run:** `.dvc/cache` is kept with
  `actions/cache`, keyed on the hash of `models/final_model.pkl.dvc`. B2 is
  only hit when the model actually changes — in the first run, `test`
  fetched from B2 and `build-and-push` restored the same file from the
  cache with no second download.
- **No silent placeholder in a published image:** before building,
  `build-and-push` checks that `models/final_model.pkl` matches the md5
  recorded in `models/final_model.pkl.dvc` and is not the CI dummy, and
  fails otherwise. (It first used a size check; that stopped working when
  the real model became a ~1.5KB logistic regression.)

**Fork pull requests** are the one exception, by GitHub's design: secrets
are never passed to workflows triggered from a fork. There, and only there,
the `test` job falls back to `tests/fixtures/ci_dummy_model.pkl` (generated
by `tests/fixtures/generate_ci_dummy_model.py`) and logs a warning. That is
still a meaningful test: everything under `tests/model/` and
`tests/integration/` asserts *structural* contracts — binary classifier,
one prediction/probability per row, probability in `[0, 1]`,
deterministic, handles missing fields — never a specific real-model
prediction (see the docstring at the top of `tests/model/test_predict.py`).
`build-and-push` never runs on a pull request, so the fallback can never
reach the registry.

### Pre-commit hooks

The same checks the `test` job runs — file hygiene (trailing whitespace,
EOF newlines, valid YAML, a 500KB large-file guard, merge-conflict markers),
ruff `--fix`, black — but locally, before a commit is even made. One-time
setup:

```bash
pre-commit install
```

After that every `git commit` runs the hooks automatically; a failing hook
blocks the commit (ruff/black may auto-fix files in place — `git add` the
result and commit again). To run everything on demand without committing:

```bash
pre-commit run --all-files
```

The large-file guard isn't a generic default left at whatever it ships
with — it's set at 500KB on purpose, as the automated version of the exact
mistake Section 4 already hit once in this project (a large binary staged
with plain `git add` before `dvc add` got to it — see "Data & artifact
versioning" above). 500KB comfortably covers every file this repo commits
to git directly (the encoder/scaler/imputer, `feature_list.json`, the
~26KB CI dummy model), while the real 95MB `models/final_model.pkl` should
never be stageable at all once DVC owns it.

### Pushing this for the first time

```bash
git add .github/workflows/ci.yml .pre-commit-config.yaml tests/fixtures/
git commit -m "Add CI/CD pipeline (Section 9)"
git push
```

Then open the repo's **Actions** tab on GitHub: `test` should go green
first, `build-and-push` right after it (only for a push to `main`, not a
PR), and the new image should then show up under **Packages** (the repo's
sidebar, or your GitHub profile's Packages tab).
