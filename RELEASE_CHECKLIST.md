# Release Checklist

1. Create public GitHub repository:
   `DSRP-post-quarantine-reference-promotion`
2. Upload all files from this package.
3. Verify README rendering and CITATION.cff.
4. Create GitHub release tag: `v1.0.0`.
5. Connect repository to Zenodo.
6. Archive GitHub release in Zenodo.
7. Copy assigned Zenodo DOI into:
   - README.md
   - CITATION.cff
   - docs/ZENODO_METADATA.md
   - manuscript Data Availability statement
8. Recompute MANIFEST_SHA256.csv after DOI edits.
9. Create final `v1.0.1` release only if DOI metadata edits require another archive.
