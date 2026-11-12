# Permission evidence and remaining scope

Review completed 2026-11-13 (Asia/Shanghai). This records evidence available for
the repository, not a new grant from an upstream rights holder. The owner
reported no additional upstream data-licence or rights-holder authorization record for this
review. Creator information remains pending separately.

## Evidence matrix

| Component | Primary evidence | Supported conclusion | Boundary |
|---|---|---|---|
| Original project software | Root `LICENSE` | Publisher selected MIT for its software contributions | Does not grant upstream data rights |
| Original non-code contributions and weights | Root `LICENSE-DATA.md` | Publisher selected CC BY 4.0 for rights held by contributors | Does not license rights the contributors do not hold |
| GNN_HSD encoder | [Retained LICENSE](https://github.com/kangliu-lab-hust/GNN_HSD/blob/9ba3802773c37d3d6cb905f7fae5d5baaeb55def/LICENSE); `GNN_HSD-MIT.txt` | MIT; Copyright 2026 GNN-HSD Authors; notice retained | Does not establish LithoBench data permission |
| LithoBench software | [Retained LICENSE](https://github.com/shelljane/lithobench/blob/9c74e82218e377eaf6d02d113fc1ce6e36c92aa6/LICENSE); `LithoBench-code-MIT.txt` | MIT; Copyright 2023 Su Zheng; notice retained | Reviewed record does not expressly connect this licence to all separately downloaded data |
| OpenILT software | [Retained LICENSE](https://github.com/OpenOPC/OpenILT/blob/dabb97c6ca3dfd159362e48273c436444c77353b/LICENSE); `OpenILT-code-MIT.txt` | MIT; Copyright 2023 Stanley Zheng; notice retained | Does not license another provider's benchmark archive |
| LithoBench research use | [Official NeurIPS 2023 supplement](https://proceedings.neurips.cc/paper_files/paper/2023/file/604b9fa9e1c16284e6517d923cf9ff20-Supplemental-Datasets_and_Benchmarks.pdf), Section F, PDF page 6 | Explicit research-use statement | Not an explicit grant to redistribute/relicense all raw or derived data as CC BY 4.0 |
| Download provenance | [Retained README](https://github.com/shelljane/lithobench/blob/9c74e82218e377eaf6d02d113fc1ce6e36c92aa6/README.md), dataset-download section | Identifies upstream Google Drive source | Availability is not a separate licence grant |
| ViaSet origin | [Official NeurIPS 2023 paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/604b9fa9e1c16284e6517d923cf9ff20-Paper-Datasets_and_Benchmarks.pdf), Section 3.1.2 | AES/GCD layouts generated using OpenROAD | Provenance does not settle downloaded archive redistribution terms |

The official supplement states: "users can be free to use LithoBench in their
research." Research use therefore has explicit upstream support. The reviewed
sources did not supply an equally explicit statement about redistribution or
relicensing of the downloaded data and derived layout geometry. This is **an
unresolved evidence gap**, not a finding that upstream prohibits redistribution.

## Archive identity and local evidence

- Upstream Drive file ID: `1MzYiRRxi8Eu2L6WHCfZ1DtRnjVNOl4vu`, recorded in
  the retained README; this is an acquisition source, not a DOI.
- Original archive: 14,696,141,190 bytes; locally recorded SHA-256
  `ec5286d996612b846e102b943ab7d3130c3f17f2e6092f0cc6e3dc87ed3e2a4b`.
  No publisher-issued checksum was located. This is local integrity evidence,
  not independent upstream authentication. The archive itself is excluded.
- The archived member inventory contains 945,666 records; SHA-256
  `3e7b65ba01d4cc18582f2c8619dd7a15813e0bcd2dac510d370f35270837cd6f`.
  A read-only scan for basenames containing licence/license, COPYING,
  copyright, NOTICE, README or terms found no matches. The raw archive was
  not reopened or decompressed. Filename absence does not prove that no
  permission exists elsewhere.
- Existing licence copies were checked against retained upstream revisions.
  LithoBench and OpenILT matched byte for byte; the GNN_HSD copy differed only
  in line endings. The upstream notice files remain unchanged.

## Remaining confirmation route

The unresolved question is whether the downloaded LithoBench assets and their
derived layout geometry may be redistributed, and under which terms. An
applicable upstream data-licence document or written clarification from the
appropriate rights holder could resolve that scope. Record its source, date,
covered assets and conditions when available, then update all scope documents
consistently. No upstream contact or new permission was obtained by preparing
this file.

Until then, retain the distinction: research use has documented support;
upstream-derived redistribution/relicensing remains unconfirmed. Neither a
project-selected licence nor public GitHub availability converts that uncertainty
into an upstream grant. No scientific assets were deleted or recomputed in this
metadata revision.
