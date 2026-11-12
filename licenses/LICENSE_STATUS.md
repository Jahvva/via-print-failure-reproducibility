# Licence and permission status

The repository is public. Version 1.0.0-rc2 updates metadata and permission
evidence for the unchanged v1.0.0-rc1 scientific payload. Public access,
a project licence declaration, research-use permission and third-party
redistribution rights are separate facts.

## Project declarations already selected

- Original project software: MIT, in the root `LICENSE`.
- Contributors' rights in original non-code artifacts, results, weights and
  documentation: CC BY 4.0, within `LICENSE-DATA.md`'s scope and exclusions.
- Copied third-party material retains its original notices and terms. Neither
  project declaration grants rights the contributors do not hold.
- Creator names remain pending. No archive DOI or comprehensive upstream-data
  clearance is claimed.

## Upstream evidence

| Material | Verified record | What is established |
|---|---|---|
| GNN_HSD encoder | MIT at `9ba3802773c37d3d6cb905f7fae5d5baaeb55def`; `GNN_HSD-MIT.txt` | Software licence and notice retained |
| LithoBench code | MIT at `9c74e82218e377eaf6d02d113fc1ce6e36c92aa6`; `LithoBench-code-MIT.txt` | Software licence and notice retained |
| OpenILT code | MIT at `dabb97c6ca3dfd159362e48273c436444c77353b`; `OpenILT-code-MIT.txt` | Software licence and notice retained |
| LithoBench research use | Official NeurIPS 2023 supplement, Section F | Explicit support for use in research |
| Downloaded data and derived layout geometry | README, paper/supplement and local provenance reviewed | Explicit redistribution/relicensing grant not located; scope remains unconfirmed |

The owner reported no additional authorization record for this review. The
last item is an evidence gap, not a finding that upstream forbids
redistribution. The project's CC BY 4.0 declaration is not evidence that
LithoBench assigned that licence to the downloaded data or their derivatives.
See [PERMISSION_EVIDENCE.md](PERMISSION_EVIDENCE.md) for precise sources and
the remaining confirmation route.

## Exclusions and provenance

The approximately 14.7-GB raw target/mask/resist/print archive is not bundled.
Unrelated OpenHSDBench data and reserved LithoSim metadata are not data sources
for this study. The public scheduler audit contains the path-only substitution
in `../SANITIZATION.md`; that note is not an anonymization claim.

Historical plans remain provenance. Their earlier wording, including
`Equalcompute,not equalepochs`, does not override the manuscript: only the
specified optimizer-update budgets were matched; equal FLOPs/runtime were not
established. The historical LAST policy is not this repository's model interface.
