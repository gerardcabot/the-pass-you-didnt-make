# When / where extension: pre-registration and result

- `GATE_when_where_v3.md`: the pre-registered gate, with its dated amendments (4d, 4e, 4f), as approved before the verdict.
- `design_lcb.md`: the design it refers to.
- `verdict.md`: the single verdict run of 2026-12-13 (WHEN and WHERE: NO-GO).
- `gate_4e_report.md`: which commit computed each batch, and how often the known geometric limit was hit.

## Commit hashes

Before publication, metadata lines added by a local tool were removed from four commit messages. This changed the hashes
of those commits and of their descendants, not their content, authors or dates: the git tree of each pair is the same.
The gate and the report keep the original hashes, because the approved text is not edited.

| Hash in the gate and report | Hash in this repository | Tree (same for both) | Role |
|---|---|---|---|
| a048ba9 | eaab8b0 | 563bcc4 | frozen scoring commit after 4f |
| 411b5fb | 4c48877 | 652408a | approved verdict commit |

Commits e817612 and 606c239 keep their hashes.
