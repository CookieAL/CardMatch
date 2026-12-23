# CardMatch v2.2 — Release & Deployment Readiness Notes

## Summary of Release

- **Algorithm & Locked Model Integrity:** CardMatch v2.2 (`unified_candA_12bit`: Franchise $K=5$ `699d` `110110011111`, Identity $K=1$ `287d` `010001100000`, `illumination_mode="none"`) is completely unchanged. All 12 checksum-protected Python modules and all locked v2.2 / AT-13 artifacts remain untouched byte-for-byte.
- **Deployment Portability & Post-Deployment Cleanup (Presentation, Diagnostics, and Documentation Only):**
  - `tcg/colab_demo_v2_1.py` & `tcg/colab_demo_sga.py` *(non-protected presentation modules)*:
    - Added optional model display labels so CardMatch v2.2 demo panels, console summaries, and localization comparison plots display `KNN-Only (v2.2)` and `SGA-KNN (v2.2)` while preserving historical `v2.1` default labels and internal compatibility identifiers.
    - Updated the user-facing `unknown_identity` banner from `ID: UNCATALOGUED / UNKNOWN` to `ID: UNKNOWN / NOT ACCEPTED` (`Franchise Retained, Identity Unknown`) without changing `identity_status`, thresholds, or decision logic.
  - `TCG_KNN_GA_Colab.ipynb` (all 26 cell IDs and execution order preserved):
    - Automatic runtime workspace discovery (`WORKSPACE_DIR`, `/content/tcg-runtime`, `MyDrive/TCG_KNN_GA`, `MyDrive/CardMatch_v2_2_Runtime`, `MyDrive` / `MyDrive/Colab Notebooks` shortcuts), optional `RUNTIME_ARCHIVE_URL` extraction, and GitHub code fallback (`https://github.com/CookieAL/CardMatch.git`).
    - Replaced POSIX `writable=True` output in `tcg-03` with explicit `WRITE POLICY` (`READ-ONLY`) and `STORAGE LAYER` (`Google Drive FUSE`) diagnostics without destructive write probes, keeping all optional demo saves in local `/content/tcg-work/demo_outputs`.
    - Standardized English section headings, clarified `unknown_identity`, documented the verified Yu-Gi-Oh! single-artwork-per-passcode limitation (`identity_level = "card"`), and clarified static image format support (`.jpg`, `.png`, `.webp`).
    - Cleared saved outputs and updated `colab.provenance` metadata to `https://github.com/CookieAL/CardMatch/blob/main/TCG_KNN_GA_Colab.ipynb`.
  - Updated `README.md` (preserving manual edits) and `docs/USER_GUIDE_ID.md`, synchronized all 46 `tcg/` modules into the runtime archive `CardMatch_v2_2_Runtime/tcg_colab_source.zip`, and verified all 39 isolated CPU unit tests.
- **Clean External Runtime Package (`CardMatch_v2_2_Runtime`):** (https://drive.google.com/drive/folders/1ySWRVhrnq0CcCbt9RM3KyAvWjZySIwBS?usp=sharing)
  - Staged separately from the development workspace (`48` core files + manifest & guides = `51` files, `~549 MiB`, or `522.58 MiB` as fallback ZIP).
  - Excludes `raw_cache/` (5.75 GiB), raw private photographs (`queries/`), third-party reference PDFs (`references/`), development backups (`backups/`), and internal development notes.
- **Licensing & Third-Party IP Notice:**
  - No new software license has been assigned. Review licensing requirements with the project owners before granting broad redistribution permissions.
  - Raw datasets and third-party trading card artwork remain the intellectual property of their respective copyright and trademark holders.

## Verified Evidence & Package Hashes (SHA-256)

### Locked CardMatch v2.2 Experimental Evidence (Unchanged Byte-for-Byte)
- `artifacts/v2_2_sga/locked_config_v2_2_sga.json`: `5c0b99c238a20493833a1bfb618b8cacf12981b3ff155181192d75cd77c14daf`
- `artifacts/v2_2_sga/master_results_v2_2_sga.json`: `26ffb3e8b1450708b00558377eb3992c1f3b2beaa270fa2212079d9d0df830ad`
- `artifacts/v2_2_sga/sga_teaching_traces.json`: `8d57749c7a5ad9d070d5aa8fcc0abf88772817ebdea6e44d7fa69fd8dcd8df97`
- `user_photo_summary_val.json` *(Drive/Runtime)*: `48a33cad480d67624ff211d02bb669935c34c936da2d3d4ab553458328111686`
- `user_photo_summary_test.json` *(Drive/Runtime)*: `2a410a8f0a3743f08bd220e6743b837324c88501926898c87e2db0756fbb6299`

### Current Synchronized Runtime Source & Deployment Package Hashes
- `tcg/colab_demo_v2_1.py` *(cosmetic presentation update, non-protected)*: `5b7f7313150d403dda2b5e5051c5b5deae723ea1667a00f479caef0c4b0c4438`
- `tcg/colab_demo_sga.py` *(cosmetic presentation update, non-protected)*: `376f5857ce9fdb86c4fb0719c738fc31b701a2a7bf51a7dfafac2dc0f35b3f41`
- `CardMatch_v2_2_Runtime/tcg_colab_source.zip` *(46 synchronized modules)*: `c22c7cb0d55ccc4fde9b51a166ab07ced2c715f9cb613bcb4682025f4a2131cc`
- `CardMatch_v2_2_Runtime.zip` *(fallback archive, 51 files)*: `19dfc9dd0880977680e4f62412e6c75b1ea33881b1df6f100771b1a70e9f826c`
- `TCG_KNN_GA_Colab.ipynb` *(public GitHub output-cleared copy)*: `b3d4663a20c4f688afa92830ca2ea694982ae4d69af527b784540e42c06013a5`
- `TCG_KNN_GA_Colab.ipynb` *(Drive executed copy)*: `85948471d5463ab09b312bfd232af1dc8d7cb1435e03b39d021e105145117180`
- Baseline v2.2 snapshot (`source ZIP`): `0750471b9fe77e6d00684512d5d8ec4558aca0e7b940676ac058c5e10868c049`
- Baseline v2.2 snapshot (`original notebook`): `a52ce55841ca88b966ec6aa186cda9310fedee9aeda550979ee0e4f09fb5ad0a`
