# Phase 2.1 — Accuracy Correction Check

- UCI HAR labels use the canonical IDs 0–5: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING. All cached UCI HAR labels are in range and marked for the `uci_har` task.
- Existing participant split is unchanged: 19 train / 5 validation / 6 test participants. The six held-out subjects contain 2,075 windows with class counts 324, 315, 283, 370, 388, 395, matching the Phase A test manifest and report.
- PAMAP2 uses its own 18-class head and BIDSleep uses the native five-class sleep head. No cross-dataset label remapping was found in the cache.
- The 48.10% UCI HAR accuracy of the distilled student is not an apples-to-apples reproduction of the original Phase A CNN (79.52%): the student uses the 10-channel masked 256-point representation with per-window magnitude normalization; the Phase A CNN uses its separate 12-channel standardized input.
- No confirmed label, split, or preprocessing implementation defect was found. Following the one-pass experiment limit, no additional training or tuning was run.
- Selected existing checkpoint: `phase-a/student/checkpoints/slip_multitask_distilled.pt` (139,774 parameters, 567,215 bytes); selected by the existing validation-loss checkpointing. Test metrics were not used to select it.

Phase 2.1 complete. Remaining quality limitation: student UCI HAR accuracy is substantially below the distinct Phase A CNN baseline, and PAMAP2 activity accuracy is weak; the tasks and input pipelines differ, so these values do not establish a mapping defect.
