# Datasheet repository

Every hardware parameter the engine uses traces to a document. This folder holds
those documents and what was read from them; `configs/hardware/` holds the values
the engine loads.

| Folder | Contents |
|---|---|
| `raw/` | The manufacturer PDFs as published. Not committed when a licence forbids redistribution; then the file name and download link go in `extracted/`. |
| `extracted/` | One Markdown file per part: the table or line a value was read from, the document revision, and the page. |

## Provenance in `configs/hardware/`

Each parameter in a profile YAML carries `value` (SI units, named in the key),
`source_kind`, `source_reference` and an optional `note` with the datasheet's own
units or a caveat.

| `source_kind` | Meaning |
|---|---|
| `datasheet` | Read from the manufacturer's datasheet, product specification or brief. |
| `secondary_source` | A distributor or third-party transcription; the primary could not be consulted. |
| `specification` | A benchmark from the SwarmOS v3.0 master specification, used where no manufacturer publishes one. |
| `derived` | Computed from cited figures; the note or reference gives the arithmetic. |
| `design_choice` | A decision of this engine, not a property of the part. |
| `unverified` | No traceable source. Assembly raises `ERR_PARAMETER_SOURCE_UNVERIFIED`. |

Profiles with `profile_role: default` must pass assembly with no override; a test
enforces it. `profile_role: comparison` profiles may hold `unverified` values the
operator must supply (the Tattu pack's internal resistance, for example).
