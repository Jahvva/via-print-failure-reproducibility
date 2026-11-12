# Data and model-artifact licence: scope and third-party rights

The publisher's selected licence for contributors' rights in original non-code
artifacts is Creative Commons Attribution 4.0 International (CC BY 4.0):

https://creativecommons.org/licenses/by/4.0/

This covers original contributions to results, trained weights, figures,
metadata and documentation in `data/`, `results/`, `models/`, `figures/`,
`verification/`, and the associated manifests and cards, **only to the extent
that the contributors hold the rights being licensed**. It does not grant,
replace or certify third-party rights. This clarification preserves the
publisher's selected licence; it does not assert that all upstream-derived
content is cleared for unrestricted reuse.

Under CC BY 4.0, covered material may be shared and adapted with appropriate
credit, a link to the licence and an indication of changes. Use the approved
creator details in `CITATION.cff` once completed; its TBD entries are not final
attribution metadata. The repository URL and version identify the artifact.

## Scope and exclusions

- Original software (`*.py` and original `runtime/` contributions) uses the
  root MIT `LICENSE`; copied third-party code retains its upstream notices.
- Non-code trained weights in `models/` use the publisher's CC BY 4.0
  declaration for rights held by the contributors. Scientific limitations in
  `MODEL_CARD.md` are not additional CC BY licence restrictions.
- LithoBench raw target/mask/resist/print images are not redistributed.
  Their exclusion does not automatically settle rights in derived layout
  geometry or other upstream-derived content.
- LithoBench's official supplement explicitly supports research use. An
  explicit upstream statement covering redistribution or relicensing of the
  separately downloaded data and derived layout geometry was not located in
  the reviewed sources. The owner reported no additional authorization record.
  The code repository's MIT notice and this project's CC BY 4.0 choice do not
  by themselves establish that missing grant.
- Public availability is not a representation that all third-party rights
  have been cleared. Precise evidence and the unresolved scope are recorded
  in `licenses/PERMISSION_EVIDENCE.md` and `licenses/LICENSE_STATUS.md`.

No model, input, prediction, statistic or figure is changed by this clarification.
