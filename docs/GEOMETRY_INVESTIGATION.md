# Viewer2D geometry investigation

The Viewer2D **Geometry check** is a slice-scoped engineering investigation. It
keeps the checked area, evidence, coverage state, findings, and validity
together. It does not claim that a checked slice proves the whole 3D model.

## Workflow

1. Choose whether every point in the area must belong to a cell. A cell with
   void material still counts as coverage.
2. Select **Check area**. The viewer chooses the supported analysis route.
3. Read the finding headline together with the permanently visible plane,
   U/V bounds, and whether gaps were assessed. Read the exported verdict and
   category coverage before interpreting an absence of findings as a clean check.
4. Select a Gap, Overlap, or Transition row. The corresponding retained
   evidence is selected on the plot and involved cells and surfaces are listed
   when the backend supplied them. Selection keeps the current framing;
   **Show on plot** explicitly reframes the view around the finding.
5. Pause or resume at native page boundaries. Completed evidence is retained.
6. Use **Export investigation** for a Markdown report, JSON evidence, and an
   annotated PNG. A historical check exports Markdown and JSON only; Aleathor
   will not render newer geometry and label it as an old image.

Gap means that no cell owns a verified location inside an explicitly required
coverage area. Overlap means that multiple cells own a verified location.
Established transition families are browsing groups, not a claim that their
samples form one connected physical defect. Native records can be grouped into
connected findings when retained classified geometry supports a joining path
that crosses no retained error boundary. Matching cell IDs or proximity alone
do not establish connectivity. Grouping is conservative and may leave related
records separate when geometry or drawing detail is missing.

## Verdict contract

The retained snapshot derives a verdict from evidence and category-specific
coverage. Its fields and exported report distinguish these cases:

| Snapshot headline / fields | Meaning |
| --- | --- |
| Problems found; `fully_checked=true` | Confirmed evidence exists and the requested categories were completely classified. |
| Problems found; `fully_checked=false` | Confirmed evidence exists, but unchecked or unresolved scope remains. |
| Check incomplete | No confirmed evidence exists, but an absence claim is not justified. |
| No gaps or overlaps found in the checked area | Both requested categories were completely classified. |
| No overlaps found in the checked area; `gaps_assessed=false` | The overlap-only scope completed; no gap claim is made. |
| Conflicting results · review required | A source clean claim contradicts retained evidence or completeness. |

Historical validity is stored separately from this verdict. The viewer header
currently shows **Not checked**, **Checking selected area…**, **Historical
result · the geometry has changed**, **Problems found**, or **No geometry
errors found**. It does not display the snapshot's incomplete or conflict
headline, or distinguish fully checked from partly checked problems. In
particular, **No geometry errors found** can appear for unresolved or incomplete
work and is not a certification that the selected area is clear. The scope
line states when gaps were not assessed. Markdown exports include the snapshot
headline, category coverage, and incomplete-work limitations; JSON retains
the verdict fields and reasons.

The result list's **All** filter excludes unresolved evidence, and the current
UI filters are All, Gaps, Overlaps, and Transitions. Unresolved records remain
in the snapshot and source reports, but there is no selectable **Needs review**
filter in the current UI. The default overlay also excludes unresolved boxes.

Point evidence proves a problem at that point. Boundary evidence applies only
over its retained interval or arc. Native classified regions can also provide
verified area polygons. A focus rectangle is not itself a verified defect
polygon. Confirmed error boundaries are drawn as red dotted lines; native
gap and overlap regions and point witnesses retain their category colors.

## Current capability and routing matrix

| Concern | Current behavior | Product consequence |
| --- | --- | --- |
| Coordinate planes | Native and established diagnostic routes accept X, Y, and Z slices. | Captured world coordinate and U/V bounds are retained. |
| Oblique planes | Both APIs accept an origin, normal, and up vector. | Export records the full plane basis. |
| Planar and curved boundaries | Native evidence retains line intervals and analytic circle/arc records where supported. | Curves are tessellated only for drawing; the verdict uses the native record. |
| Boolean cell regions | Evaluated through model ownership queries. | Findings report observed ownership; they do not prescribe a Boolean repair. |
| Required cell coverage | A native paged query is used for the explicit rectangle. | The snapshot requires finished, classified work with no unresolved or failed pages before reporting complete coverage; the simplified UI header does not expose this distinction. |
| Overlap-only checking | Routed through the established coverage/transition workflow. | The scope line says gaps were not assessed; the snapshot and exports make no gap absence claim. |
| Filled universes and repeated placements | Existing occurrence-aware transition evidence is preserved when available. Native records retain only the ownership identity supplied by the backend. | Missing placement identity remains unknown; equal cell IDs alone do not prove one finding. |
| Native point witnesses | Gap and overlap witnesses are confirmed evidence unless marked `boundary_only`. The viewer enables filtering of boundary-only overlaps. | Retained witness-only problems block a clean snapshot verdict. |
| Native classified regions | Area records retain polygon vertices where supplied, with rectangular bounds as a fallback. | Confirmed areas can be drawn and their supporting points and boundaries selected together. |
| Native connectivity grouping | Compatible records are joined through classified page cores without crossing retained error boundaries. Grouping is skipped when presentation is incomplete or evidence exceeds 2048 records. | Disconnected overlaps with the same cell IDs remain separate; grouping is not an exhaustive reconstruction of defect regions. |
| Unresolved numerical work | Retained as unresolved evidence and incomplete coverage, but excluded from the default finding list and overlay. | Zero confirmed findings cannot become a clean snapshot verdict, although the simplified UI can still say no errors were found. |
| Pagination | Native pages are independently published and retryable within the current process. | Pause/resume retains finished pages. A saved workspace is inspectable but cannot restore a process-local native query handle. |
| Responsiveness | One native page is worker-scheduled and publication returns through the document dispatcher. The current native `run_page` binding deliberately retains the Python GIL while using its borrowed model. | The running state can publish before work starts and the UI remains serviceable between bounded calls, but Python-backed browser callbacks may wait during a page. Pause takes effect after that call returns. |
| Geometry edits | Retained checks become historical and live continuation is invalidated. | Historical evidence remains inspectable and exportable without recreating an old image from new geometry. |
| Drawing retention limits | Compact counts can preserve the verdict when detailed drawing records are omitted. | JSON retains `detail_available`; Markdown discloses reduced detail separately from proof completeness. |
| Whole-model certification | Not provided. | The viewer scope and exports identify the slice plane and rectangle. |

The default route is an orchestration policy, not a statement that all backend
methods have identical semantics. Evidence is combined only inside one captured
check and is normalized conservatively.

## Saved and exported data

Workspace schema `aleathor.geometry-investigation-workspace.v3` retains native
reports, established diagnostic reports, selection, review annotations, and
the captured configuration, linked checks, and follow-up history. Large
diagnostic raster arrays are omitted. Loading reconstructs the shared verdict;
running or pausing operations load as paused retained evidence. A saved native
query cannot resume because its handle belongs to the original process.

Workspace loading accepts v1, v2, and v3. A check is treated as current only
when its full saved source-file identity matches the loaded model and it was
not already stale. That identity includes the SHA-256 hash, source format,
native cell and surface counts, and geometry revision. Otherwise it loads as
historical evidence. Matching names or native cell counts alone do not prove
compatibility.

The export JSON schema is `aleathor.geometry-investigation-export.v1`. It
contains the normalized immutable snapshot and the retained source check. The
Markdown report is intended for engineering review; JSON remains the provenance
record.

## Implementation references

- [Evidence normalization and verdicts](../src/aleathor/viewer/investigation_evidence.py)
- [Native connectivity grouping](../src/aleathor/viewer/investigation_regions.py)
- [Headlines, result catalog, and drawing data](../src/aleathor/viewer/panel/presentation.py)
- [Routing, native scheduling, workspace loading, and export](../src/aleathor/viewer/panel/session.py)
- [Native page binding and GIL behavior](../csrc/libalea/bindings/python/src/_bind_geo_validator.c)
- [Evidence and presentation regression tests](../tests/test_investigation_evidence.py)
