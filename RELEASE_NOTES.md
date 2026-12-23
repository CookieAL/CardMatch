# CardMatch v2.2 — Release & Deployment Readiness Notes

## Summary of Release

- **Algorithm & Locked Model Integrity:** CardMatch v2.2 (`unified_candA_12bit`: Franchise $K=5$ `699d` `110110011111`, Identity $K=1$ `287d` `010001100000`, `illumination_mode="none"`) is completely unchanged. All 46 Python modules in `tcg/` match the canonical Drive `project/tcg/` and `tcg_colab_source.zip` byte-for-byte, and all 12 checksum-protected modules plus all locked v2.2 / AT-13 artifacts remain untouched.
- **Deployment & Portability Improvements (Notebook & Documentation Only):**
  - `TCG_KNN_GA_Colab.ipynb` (all 26 cell IDs and execution order preserved):
    - Added automatic runtime workspace discovery (`WORKSPACE_DIR`, `/content/tcg-runtime`, `MyDrive/CardMatch_v2_2_Runtime`, `MyDrive/TCG_KNN_GA`, or any `MyDrive` shortcut containing `artifacts/current` + `locked_config_v2_2_sga.json`).
    - Added optional fallback extraction (`RUNTIME_ARCHIVE_URL` / `/content/CardMatch_v2_2_Runtime.zip`) and automatic GitHub code fallback (`https://github.com/CookieAL/CardMatch.git`).
    - Enforced strict **read-only safety** on shared Google Drive folders in `DEMO_ONLY` mode (removed unconditional `HOME_DIR.mkdir(...)` and unconditional `sync_source_zip(...)` write at the end of `tcg-21`; routed optional `PERSIST_UPLOAD_DIAGNOSTICS` to writable local `/content/tcg-work/demo_outputs`).
    - Added required-file validation, OpenCV `4.14.0` compatibility check, `DEMO_ONLY` accidental-Kaggle-download prevention (`tcg-05`), and optional-artifact guards (`tcg-13`, `nF-LIHHcgt1Y`, `tcg-9c-code`).
    - Cleaned public notebook outputs and updated `colab.provenance` metadata to `https://github.com/CookieAL/CardMatch/blob/main/TCG_KNN_GA_Colab.ipynb`.
  - Updated `README.md` with **Open in Colab** link, clear code-vs-runtime separation, external user setup & fallback options, and complete locked v2.2 findings.
  - Added concise Indonesian user guide (`docs/USER_GUIDE_ID.md`), synchronized all 6 isolated CPU unit test files (`tests/`, 39 passing tests), fixed broken relative links in `docs/03` & `docs/11`, and added the two clean analytical AT-13 Matplotlib figures (`artifacts/v2_2_sga/user_photos/figures/at13_*.png`).
- **Clean External Runtime Package (`CardMatch_v2_2_Runtime`):** (https://drive.google.com/drive/folders/1ySWRVhrnq0CcCbt9RM3KyAvWjZySIwBS?usp=sharing)
  - Staged separately from the development workspace (`48` verified files, `548.77 MiB` — 91.4% smaller than the 6.23 GiB development workspace).
  - Excludes `raw_cache/` (5.75 GiB), raw private photographs (`queries/`), third-party reference PDFs (`references/`), development backups (`backups/`), and internal development notes.
- **Licensing & Third-Party IP Notice:**
  - No new software license has been assigned; review licensing requirements with the project owners before granting broad redistribution permissions.
  - Raw datasets and third-party trading card artwork remain the intellectual property of their respective copyright/trademark holders.

## Verified Evidence & Package Hashes (SHA-256)

### Locked CardMatch v2.2 Experimental Evidence (Unchanged Byte-for-Byte)
- `artifacts/v2_2_sga/locked_config_v2_2_sga.json`: `5c0b99c238a20493833a1bfb618b8cacf12981b3ff155181192d75cd77c14daf`
- `artifacts/v2_2_sga/master_results_v2_2_sga.json`: `26ffb3e8b1450708b00558377eb3992c1f3b2beaa270fa2212079d9d0df830ad`
- `artifacts/v2_2_sga/sga_teaching_traces.json`: `8d57749c7a5ad9d070d5aa8fcc0abf88772817ebdea6e44d7fa69fd8dcd8df97`
- `user_photo_summary_val.json` *(Drive/Runtime)*: `48a33cad480d67624ff211d02bb669935c34c936da2d3d4ab553458328111686`
- `user_photo_summary_test.json` *(Drive/Runtime)*: `2a410a8f0a3743f08bd220e6743b837324c88501926898c87e2db0756fbb6299`

### Current Source Archive & Deployment Notebook Hashes
- `tcg_colab_source.zip` (46 modules): `214416fac66f615e04e6607a596b0e62e0ec26657be686cb76314f1d6da1bf66`
- `TCG_KNN_GA_Colab.ipynb` (public GitHub output-cleared copy): `be5ed428d49151f35ff44b4babe1f9861762a3586c11599ec2389b9d2553c060`
- `TCG_KNN_GA_Colab.ipynb` (Drive executed copy): `1f1d39a6533573a0bf25c2b8be613bddcc0f1c760bd211d8890452bbf8423dfd`
- Baseline v2.2 snapshot (`source ZIP`): `0750471b9fe77e6d00684512d5d8ec4558aca0e7b940676ac058c5e10868c049`
- Baseline v2.2 snapshot (`original notebook`): `a52ce55841ca88b966ec6aa186cda9310fedee9aeda550979ee0e4f09fb5ad0a`
