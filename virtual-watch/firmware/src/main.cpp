#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <zephyr/device.h>
#include <zephyr/devicetree.h>
#include <zephyr/drivers/uart.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

#include "model_int8.h"
#include "uci_har_test_vectors.h"
#include "wearable_pipeline.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

constexpr size_t kTensorArenaBytes = 64 * 1024;
constexpr float kInputScale = 0.06036198f;
constexpr int kInputZeroPoint = -4;
constexpr float kOutputScale = 0.00390625f;
constexpr int kOutputZeroPoint = -128;
alignas(16) uint8_t tensor_arena[kTensorArenaBytes];
wearable::Pipeline pipeline;
size_t min_stack_unused = SIZE_MAX;
uint32_t parity_vector_mask = 0;
bool sensor_batch_active = false;
uint32_t sensor_batch_accepted = 0;
uint32_t sensor_batch_rejected = 0;

bool dimensions_match(const TfLiteTensor *tensor, const int *expected, int count) {
  if (tensor == nullptr || tensor->dims == nullptr || tensor->dims->size != count) return false;
  for (int i = 0; i < count; ++i) if (tensor->dims->data[i] != expected[i]) return false;
  return true;
}

bool run_inference(const int8_t *input, int8_t *output, void *user) {
  auto *interpreter = static_cast<tflite::MicroInterpreter *>(user);
  TfLiteTensor *input_tensor = interpreter->input(0);
  TfLiteTensor *output_tensor = interpreter->output(0);
  std::memcpy(input_tensor->data.int8, input, 1200);
  if (interpreter->Invoke() != kTfLiteOk) return false;
  std::memcpy(output, output_tensor->data.int8, 6);
  return true;
}

void run_int8_parity_vector(tflite::MicroInterpreter *interpreter, int vector) {
  if (vector < 0 || vector >= kTestVectorCount) {
    printk("PARITY_STATUS=FAIL reason=vector_index index=%d\n", vector);
    return;
  }
  TfLiteTensor *input = interpreter->input(0);
  TfLiteTensor *output = interpreter->output(0);
  std::memcpy(input->data.int8, kUciHarTestVectors[vector], kTestVectorBytes);
  const uint32_t before = k_cycle_get_32();
  if (interpreter->Invoke() != kTfLiteOk) {
    printk("PARITY_STATUS=FAIL index=%d\n", vector);
    return;
  }
  const uint32_t elapsed = k_cycle_get_32() - before;
  int predicted = 0;
  for (int i = 1; i < 6; ++i) if (output->data.int8[i] > output->data.int8[predicted]) predicted = i;
  printk("VECTOR_RESULT index=%d test_index=%d true_class=%d output=", vector,
         kUciHarTestIndices[vector], kUciHarTestLabels[vector]);
  for (int i = 0; i < 6; ++i) printk("%s%d", i ? "," : "", output->data.int8[i]);
  printk(" predicted=%d timer_ticks=%u latency_us=%u\n", predicted, elapsed,
         static_cast<unsigned>((static_cast<uint64_t>(elapsed) * 1000000u) / CONFIG_SYS_CLOCK_HW_CYCLES_PER_SEC));
  printk("VECTOR_STATUS index=%d status=OK\n", vector);
  parity_vector_mask |= 1u << vector;
  if (parity_vector_mask == ((1u << kTestVectorCount) - 1u))
    printk("PARITY_STATUS=OK count=%d\n", kTestVectorCount);
}

void print_status() {
  size_t unused = 0;
  if (k_thread_stack_space_get(k_current_get(), &unused) == 0 && unused < min_stack_unused)
    min_stack_unused = unused;
  const wearable::Counters &c = pipeline.counters();
  printk("PIPELINE_STATUS accepted=%u rejected=%u quality_corrected=%u gaps=%u candidates=%u events=%u merged=%u suppressed=%u queue_depth=%u queue_saturated=%u context_overflow=%u cnn=%u cnn_masked=%u cnn_insufficient=%u inference_fail=%u retries=%u delivered=%u acc_buffer_used=%u acc_buffer_capacity=1001 gyro_buffer_used=%u gyro_buffer_capacity=1001 ppg_buffer_used=%u ppg_buffer_capacity=1001 acc_overwrite=%u gyro_overwrite=%u ppg_overwrite=%u barometer_overwrite=%u sensor_ring_bytes=%u event_context_bytes=%u pipeline_object_bytes=%u event_record_bytes=%u event_pending=%u\n",
         c.records_accepted, c.records_rejected, c.quality_corrected, c.timestamp_gaps,
         c.dsp_candidates, c.events_created, c.events_merged, c.events_suppressed,
         pipeline.queue_occupied() ? 1 : 0, c.queue_saturated, c.context_overflow,
         c.cnn_invocations, c.cnn_windows_masked, c.cnn_windows_insufficient,
         c.inference_failures, c.tx_retries, c.tx_delivered,
         pipeline.buffered(wearable::kAccelerometer), pipeline.buffered(wearable::kGyroscope),
         pipeline.buffered(wearable::kPpg),
         pipeline.overwritten(wearable::kAccelerometer), pipeline.overwritten(wearable::kGyroscope),
         pipeline.overwritten(wearable::kPpg), pipeline.overwritten(wearable::kBarometer),
         static_cast<unsigned>(pipeline.arena_agnostic_sensor_bytes()),
         static_cast<unsigned>(pipeline.event_context_bytes()), static_cast<unsigned>(sizeof(pipeline)),
         static_cast<unsigned>(sizeof(wearable::EventRecord)),
         pipeline.event_pending() ? 1 : 0);
  if (min_stack_unused != SIZE_MAX)
    printk("MAIN_STACK size=%u minimum_unused=%u estimated_peak_used=%u\n",
           static_cast<unsigned>(CONFIG_MAIN_STACK_SIZE), static_cast<unsigned>(min_stack_unused),
           static_cast<unsigned>(CONFIG_MAIN_STACK_SIZE - min_stack_unused));
  if (pipeline.queue_occupied()) {
    const wearable::EventRecord &e = pipeline.queued_event();
    printk("EVENT_RECORD id=%s trigger_ts=%llu start=%llu end=%llu trigger_mask=%u trigger_reason=%s modality=%u activity_class=%u confidence_q8=%u severity=%u feature=%.3f threshold=%.3f context_slot=%u retained_bytes=%u retries=%u delivery=%u quality_valid=%u quality_clipped=%u quality_degraded=%u quality_dropped=%u quality_sensor_off=%u quality_unavailable=%u samples_acc=%u samples_gyro=%u samples_ppg=%u samples_ecg=%u samples_eda=%u samples_temp=%u samples_baro=%u samples_light=%u samples_gps=%u\n",
           e.event_id, static_cast<unsigned long long>(e.trigger_timestamp_us),
           static_cast<unsigned long long>(e.start_us), static_cast<unsigned long long>(e.end_us),
           e.trigger_mask, e.trigger_reason, e.primary_modality, e.activity_class, e.activity_confidence_q8,
           e.severity, e.feature_value, e.feature_threshold, e.context_slot, e.retained_bytes, e.retry_count,
           e.delivery, e.quality_counts[0], e.quality_counts[1], e.quality_counts[2],
           e.quality_counts[3], e.quality_counts[4], e.quality_counts[5],
           e.samples_per_modality[0], e.samples_per_modality[1], e.samples_per_modality[2],
           e.samples_per_modality[3], e.samples_per_modality[4], e.samples_per_modality[5],
           e.samples_per_modality[6], e.samples_per_modality[7], e.samples_per_modality[8]);
  }
}

void process_command(char *line, tflite::MicroInterpreter *interpreter) {
  if (std::strcmp(line, "STATUS") == 0) { print_status(); return; }
  if (std::strcmp(line, "RESET") == 0) { pipeline.reset(); printk("REPLAY_RESET=OK\n"); return; }
  if (std::strcmp(line, "BATCH_BEGIN") == 0) {
    sensor_batch_active = true;
    sensor_batch_accepted = sensor_batch_rejected = 0;
    return;
  }
  if (std::strcmp(line, "BATCH_END") == 0) {
    sensor_batch_active = false;
    printk("BATCH_ACK accepted=%u rejected=%u\n", sensor_batch_accepted, sensor_batch_rejected);
    return;
  }
  if (line[0] == 'V' && line[1] == ',') {
    int vector = -1;
    if (std::sscanf(line, "V,%d", &vector) != 1) { printk("PARITY_STATUS=FAIL reason=command\n"); return; }
    run_int8_parity_vector(interpreter, vector);
    return;
  }
  if (std::strcmp(line, "TX,FAIL") == 0 || std::strcmp(line, "TX,OK") == 0) {
    const bool success = std::strcmp(line, "TX,OK") == 0;
    const bool accepted = pipeline.transmit(success);
    printk("MOCK_TX status=%s accepted=%u\n", success ? "DELIVERED" : "RETRY", accepted ? 1 : 0);
    return;
  }
  if (line[0] == 'C' && line[1] == ',') {
    const uint64_t ts = std::strtoull(line + 2, nullptr, 10);
    pipeline.advance(ts);
    printk("CLOCK_ADVANCED timestamp=%llu\n", static_cast<unsigned long long>(ts));
    return;
  }
  if (line[0] != 'S' || line[1] != ',') { printk("REPLAY_COMMAND_ERROR=unknown\n"); return; }
  unsigned modality = 0, q[4] = {5, 5, 5, 5};
  unsigned long long timestamp = 0;
  float v[4] = {0, 0, 0, 0};
  char *token = std::strtok(line + 2, ",");
  char *end = nullptr;
  bool parsed = token != nullptr;
  if (parsed) { modality = static_cast<unsigned>(std::strtoul(token, &end, 10)); parsed = end != token && *end == '\0'; }
  token = std::strtok(nullptr, ",");
  if (parsed && token) { timestamp = std::strtoull(token, &end, 10); parsed = end != token && *end == '\0'; } else parsed = false;
  for (size_t i = 0; i < 4; ++i) {
    token = std::strtok(nullptr, ",");
    if (!parsed || !token) { parsed = false; break; }
    q[i] = static_cast<unsigned>(std::strtoul(token, &end, 10));
    parsed = end != token && *end == '\0';
  }
  for (size_t i = 0; i < 4; ++i) {
    token = std::strtok(nullptr, ",");
    if (!parsed || !token) { parsed = false; break; }
    v[i] = std::strtof(token, &end);
    parsed = end != token && *end == '\0';
  }
  if (!parsed || std::strtok(nullptr, ",") != nullptr) {
    printk("SENSOR_REJECT reason=malformed fields=10 modality=%u raw=%s\n", modality, line);
    if (sensor_batch_active) ++sensor_batch_rejected;
    else printk("SENSOR_ACK accepted=0\n");
    return;
  }
  static constexpr uint8_t channel_counts[wearable::kModalityCount] = {3, 3, 4, 1, 1, 1, 1, 1, 4};
  if (modality >= wearable::kModalityCount) {
    printk("SENSOR_REJECT reason=malformed modality=%u\n", modality);
    if (sensor_batch_active) ++sensor_batch_rejected;
    else printk("SENSOR_ACK accepted=0\n");
    return;
  }
  wearable::SensorRecord record{};
  record.modality = static_cast<wearable::Modality>(modality);
  record.timestamp_us = timestamp;
  record.channels = channel_counts[modality];
  for (size_t i = 0; i < 4; ++i) { record.values[i] = v[i]; record.quality[i] = static_cast<uint8_t>(q[i]); }
  const uint32_t rejected_before = pipeline.counters().records_rejected;
  const uint32_t events_before = pipeline.counters().events_created;
  const bool accepted = pipeline.ingest(record, run_inference, interpreter);
  if (!accepted) printk("SENSOR_REJECT reason=record_validation modality=%u timestamp=%llu\n", modality, timestamp);
  if (sensor_batch_active) {
    if (accepted) ++sensor_batch_accepted;
    else ++sensor_batch_rejected;
  } else {
    printk("SENSOR_ACK accepted=%u\n", accepted ? 1 : 0);
  }
  if (pipeline.counters().events_created > events_before && pipeline.queue_occupied())
    printk("EVENT_CREATED id=%s\n", pipeline.queued_event().event_id);
  (void)rejected_before;
}

}  // namespace

int main() {
  printk("VIRTUAL_WATCH_BOOT=OK\n");
  // Give the host-side UART test a boot handshake before the inference burst.
  k_msleep(200);
  const tflite::Model *model = tflite::GetModel(g_model_int8);
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    printk("INFERENCE_STATUS=FAIL reason=model_schema\n"); return 1;
  }
  tflite::MicroMutableOpResolver<7> resolver;
  if (resolver.AddExpandDims() != kTfLiteOk || resolver.AddConv2D() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk || resolver.AddMaxPool2D() != kTfLiteOk ||
      resolver.AddMean() != kTfLiteOk || resolver.AddFullyConnected() != kTfLiteOk ||
      resolver.AddSoftmax() != kTfLiteOk) {
    printk("INFERENCE_STATUS=FAIL reason=operator_registration\n"); return 1;
  }
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, sizeof(tensor_arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printk("INFERENCE_STATUS=FAIL reason=tensor_allocation\n"); return 1;
  }
  TfLiteTensor *input = interpreter.input(0);
  TfLiteTensor *output = interpreter.output(0);
  constexpr int input_dims[] = {1, 100, 12};
  constexpr int output_dims[] = {1, 6};
  if (input == nullptr || output == nullptr || input->type != kTfLiteInt8 || output->type != kTfLiteInt8 ||
      !dimensions_match(input, input_dims, 3) || !dimensions_match(output, output_dims, 2) ||
      std::fabs(input->params.scale - kInputScale) > 1e-7f || input->params.zero_point != kInputZeroPoint ||
      std::fabs(output->params.scale - kOutputScale) > 1e-7f || output->params.zero_point != kOutputZeroPoint) {
    printk("INFERENCE_STATUS=FAIL reason=tensor_contract\n"); return 1;
  }
  printk("INPUT_QUANT scale=%d/%d zero_point=%d\n", static_cast<int>(input->params.scale * 100000000.0f), 100000000, input->params.zero_point);
  printk("OUTPUT_QUANT scale=%d/%d zero_point=%d\n", static_cast<int>(output->params.scale * 100000000.0f), 100000000, output->params.zero_point);
  printk("TENSOR_ARENA used_bytes=%u capacity_bytes=%u\n", static_cast<unsigned>(interpreter.arena_used_bytes()), static_cast<unsigned>(sizeof(tensor_arena)));
  printk("PROFILE_CLOCK source=k_cycle_get_32 timer_hz=%u timing_scope=Invoke_only\n", static_cast<unsigned>(CONFIG_SYS_CLOCK_HW_CYCLES_PER_SEC));
  std::memset(input->data.int8, 0, kTestVectorBytes);
  if (interpreter.Invoke() != kTfLiteOk) { printk("INFERENCE_STATUS=FAIL reason=smoke_invoke\n"); return 1; }
  printk("INFERENCE_STATUS=OK\n");

  const struct device *uart = DEVICE_DT_GET(DT_CHOSEN(zephyr_console));
  if (!device_is_ready(uart)) { printk("REPLAY_STATUS=FAIL reason=uart_not_ready\n"); return 1; }
  printk("PIPELINE_READY protocol=S,<modality 0-8>,<timestamp_us>,<q0..q3>,<v0..v3>; terminate sensor/C records with semicolon; STATUS; TX,FAIL|OK; V,<index>\n");
  char line[160];
  size_t used = 0;
  bool overlong = false;
  while (true) {
    unsigned char byte = 0;
    if (uart_poll_in(uart, &byte) != 0) {
      k_msleep(1);
      continue;
    }
    // TerminalTester writes wait for UART echo; byte echo provides flow control.
    // Byte echo provides UART back-pressure for both individual records and
    // deterministic host batches, preventing loss in the emulated RX FIFO.
    uart_poll_out(uart, byte);
    if (byte == ';') {
      line[used] = '\0';
      if (overlong) printk("REPLAY_COMMAND_ERROR=overlong\n");
      else if (used) process_command(line, &interpreter);
      used = 0;
      overlong = false;
      continue;
    }
    if (byte == '\r') continue;
    if (byte != '\n') {
      if (used + 1 < sizeof(line)) line[used++] = static_cast<char>(byte);
      else overlong = true;
      if (!overlong && (std::strcmp(line, "RESET") == 0 || std::strcmp(line, "STATUS") == 0 ||
          std::strcmp(line, "TX,OK") == 0 || std::strcmp(line, "TX,FAIL") == 0 ||
          (used == 3 && line[0] == 'V' && line[1] == ','))) {
        process_command(line, &interpreter);
        used = 0;
      }
      continue;
    }
    line[used] = '\0';
    if (overlong) printk("REPLAY_COMMAND_ERROR=overlong\n");
    else if (used) process_command(line, &interpreter);
    used = 0; overlong = false;
  }
  return 0;
}
