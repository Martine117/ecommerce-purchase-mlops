# Dataset and reproducibility

## Source

Sakar, C. and Kastro, Y. (2018), Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository, dataset 468. The data is licensed under Creative Commons Attribution 4.0 International. [UCI dataset and license](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) · [DOI](https://doi.org/10.24432/C5F88Q)

The source snapshot is the official ZIP's `online_shoppers_intention.csv`. Preparation requires CSV SHA-256 `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`. The target `Revenue` records whether the session ended in a purchase.

## Prediction point and feature contract

Score at session arrival, after device, acquisition and visitor context are available and before page interaction or checkout. The pipeline consumes these seven columns using the UCI encodings.

| Columns | Input type |
| --- | --- |
| `Month`, `VisitorType` | Strings using UCI categories |
| `OperatingSystems`, `Browser`, `Region`, `TrafficType` | Integer category codes |
| `Weekend` | Boolean |

The six page count and duration columns reflect activity accumulated across the recorded session. The snapshot cannot reconstruct their values at arrival. `BounceRates` and `ExitRates` are analytics aggregates without point-in-time provenance. `PageValues` incorporates transaction-derived values. `SpecialDay` follows a retailer-specific calendar and business rule that the released data does not specify sufficiently to reproduce at inference. Those ten fields are validated in the source and excluded from model inputs. `Revenue` is used only as the label and `row_id` is used only for provenance and split checks.

The arrival-time contract assumes that the serving system can map device, region, acquisition and visitor signals to compatible category codes. The CSV has no event stream or session timestamps for a forward-in-time split, so these results estimate generalization to withheld arrival profiles within the same UCI snapshot.

## Dataset releases

The preparation command validates the full schema, CSV shape, typed fields, missing values, numeric bounds and boolean labels. It hashes the canonical full source rows with SHA-256 to obtain order-independent IDs and collapses identical full rows. The source lacks session identifiers, so this treats indistinguishable records conservatively. Rows with different labels keep distinct IDs.

The split uses seed `468`. Stratified group folds keep identical seven-feature profiles in a single partition, with one fold for validation, one for test and three for the V2 training pool. Group sizes can make fold sizes differ. V1 uses a stratified two-thirds sample of V2. V2 simulates the arrival of additional labeled training rows from the static source. The releases share the same validation and held-out test files. V1 is an unchanged strict subset of V2. Preparation checks for row-ID and input-profile overlap between V2,