import json
import re
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WATCH = ROOT / "virtual-watch"


class IntegrationContractTests(unittest.TestCase):
    def test_integrated_pipeline_uses_fixed_storage_and_locked_schema_codes(self):
        pipeline = (WATCH / "firmware/src/wearable_pipeline.h").read_text()
        self.assertIn("using AccRing = Series<3, 1001>", pipeline)
        self.assertIn("using EcgRing = Series<1, 1751>", pipeline)
        self.assertIn("kValid = 0, kClipped, kDegraded, kDropped, kSensorOff, kUnavailable", pipeline)
        self.assertIn("constexpr size_t kContextSlots = 1", pipeline)
        self.assertNotRegex(pipeline, r"\b(vector|new)\b")
        self.assertIn("queue_saturated", pipeline)
        self.assertIn("context_overflow", pipeline)

    def test_renode_replay_covers_pipeline_contract(self):
        robot = (WATCH / "renode/integration.robot").read_text()
        for expected in ("REPLAY_RESET.OK", "EVENT_RECORD id.EVT_00001", "samples_acc.351",
                         "MOCK_TX status.RETRY", "MOCK_TX status.DELIVERED", "queue_saturated.1",
                         "rejected.1 quality_corrected.0", "barometer_overwrite.4", "Repeated replay is deterministic",
                         "cnn_masked.[1-9][0-9]*", "Modality DSP triggers honor quality and slope thresholds",
                         "Should Be Equal", "MAIN_STACK"):
            self.assertIn(expected, robot)
        self.assertIn("TENSOR_ARENA", robot)
        self.assertIn("VECTOR_RESULT", robot)

    def test_resource_report_does_not_double_count_pipeline_rings(self):
        source = (WATCH / "scripts/write_memory_report.py").read_text()
        self.assertIn("total_static_ram_includes_pipeline", source)
        self.assertIn("firmware_plus_always_on_buffer_bytes\": None", source)

    def test_status_documents_step_8_results_and_next_milestone(self):
        status = (ROOT / "STATUS.md").read_text(encoding="utf-8")
        readme = (WATCH / "README.md").read_text(encoding="utf-8")
        for document in (status, readme):
            self.assertIn("Final Student 1 A/B/C and two-component validation", document)
        self.assertIn("## 8. Full Wearable Pipeline Integration", status)

    def test_model_header_is_the_exported_phase_a_artifact(self):
        header = (ROOT / "phase-a/student/model_int8.h").read_text(encoding="ascii")
        model = (ROOT / "phase-a/student/model_int8.tflite").read_bytes()
        literal_bytes = bytes(int(value, 16) for value in re.findall(r"0x([0-9a-fA-F]{2})", header))
        self.assertEqual(literal_bytes, model)
        self.assertIn(f"g_model_int8_len = {len(model)}", header)

    def test_app_preserves_recorded_int8_io_contract(self):
        report = json.loads((ROOT / "phase-a/artifacts/quantization_report.json").read_text())
        source = (WATCH / "firmware/src/main.cpp").read_text()
        self.assertEqual(report["input"]["shape"], [1, 100, 12])
        self.assertEqual(report["input"]["dtype"], "int8")
        self.assertEqual(report["input"]["zero_point"], -4)
        self.assertEqual(report["output"]["shape"], [1, 6])
        self.assertEqual(report["output"]["dtype"], "int8")
        self.assertEqual(report["output"]["zero_point"], -128)
        self.assertIn("kInputScale = 0.06036198f", source)
        self.assertIn("kOutputScale = 0.00390625f", source)

    def test_dependencies_are_content_pinned(self):
        lock = (WATCH / "dependencies.lock.yml").read_text()
        self.assertRegex(lock, r"zephyr:\n(?:.*\n)*?  revision: [0-9a-f]{40}")
        self.assertRegex(lock, r"tflite_micro:\n(?:.*\n)*?  revision: [0-9a-f]{40}")
        self.assertRegex(lock, r"cmsis_nn:\n(?:.*\n)*?  revision: [0-9a-f]{40}")
        self.assertIn("@sha256:", (WATCH / "docker-compose.yml").read_text())

    def test_linked_firmware_artifacts_exist_and_fit(self):
        build = WATCH / "firmware/build/zephyr"
        elf, hex_file = build / "zephyr.elf", build / "zephyr.hex"
        if not elf.exists() or not hex_file.exists():
            self.skipTest("Zephyr build artifacts have not been generated")
        report = json.loads((WATCH / "firmware/build/memory_report.json").read_text())
        self.assertTrue(report["within_static_memory_limits"])

    def test_exported_held_out_vectors_cover_all_classes(self):
        archive = WATCH / "testdata/uci_har_test_int8.npz"
        header = WATCH / "firmware/generated/uci_har_test_vectors.h"
        if not archive.exists() or not header.exists():
            self.skipTest("Run export_test_vectors.py before vector tests")
        with np.load(archive) as vectors:
            self.assertEqual(vectors["inputs"].shape, (2075, 100, 12))
            self.assertEqual(vectors["inputs"].dtype, np.int8)
            self.assertEqual(vectors["python_outputs"].shape, (2075, 6))
            self.assertEqual(set(vectors["labels"][vectors["selected_indices"]].tolist()), set(range(6)))
        self.assertIn("kTestVectorCount = 6", header.read_text(encoding="utf-8"))

    def test_python_firmware_vector_parity_report(self):
        report_path = WATCH / "testdata/parity_report.json"
        if not report_path.exists():
            self.skipTest("Run Renode integration and evaluate_parity.py first")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertTrue(report["all_six_classes_represented"])
        self.assertEqual(report["exact_output_agreement"]["count"], report["exact_output_agreement"]["total"])
        self.assertEqual(report["predicted_class_agreement"]["count"], report["predicted_class_agreement"]["total"])

    def test_integrated_runtime_report_accounts_for_firmware_buffers(self):
        report_path = WATCH / "firmware/build/memory_report.json"
        if not report_path.exists():
            self.skipTest("Build and Renode integration have not completed")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        pipeline = report.get("integrated_pipeline", {})
        if pipeline.get("sensor_ring_bytes") is None:
            self.skipTest("Renode pipeline sizing has not been merged into the memory report")
        self.assertTrue(pipeline.get("fixed_memory_in_linker_ram"))
        self.assertGreater(pipeline.get("sensor_ring_bytes", 0), 0)
        self.assertGreater(pipeline.get("event_context_bytes", 0), 0)
        self.assertLessEqual(pipeline.get("static_ram_headroom_after_link_bytes", -1), 256 * 1024)
        projection = pipeline["full_20s_all_modality_history_projection"]
        self.assertFalse(projection["fits_with_current_firmware_and_arena"])
        self.assertGreater(projection["bytes_over_limit"], 0)
        budget = report["ram_budget"]
        self.assertEqual(budget["linker_ram_used_bytes"], 228800)
        self.assertEqual(budget["other_linker_ram_bytes"], 5888)
        self.assertEqual(budget["remaining_sram_bytes"], 33344)


if __name__ == "__main__":
    unittest.main()
