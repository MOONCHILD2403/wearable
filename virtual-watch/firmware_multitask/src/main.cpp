#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>

#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

#include "student_model_int8.h"
#include "multitask_test_vectors.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

constexpr size_t kTensorArenaBytes = 128 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaBytes];

bool dimensions(const TfLiteTensor *tensor, const int *expected, int count) {
  if (tensor == nullptr || tensor->dims == nullptr || tensor->dims->size != count) return false;
  for (int i = 0; i < count; ++i) if (tensor->dims->data[i] != expected[i]) return false;
  return true;
}

bool quantization(const TfLiteTensor *tensor, float scale, int zero_point) {
  return tensor != nullptr && tensor->params.zero_point == zero_point &&
         std::fabs(tensor->params.scale - scale) <= 1.0e-6f;
}

struct VectorSummary {
  int exact_count = 0;
  int task_exact_count = 0;
  int prediction_count = 0;
  int max_hr_delta = 0;
  uint32_t min_ticks = UINT32_MAX;
  uint32_t max_ticks = 0;
  uint64_t total_ticks = 0;
  uint32_t exact_mismatch_mask = 0;
  uint32_t prediction_mismatch_mask = 0;
};

bool run_vector(tflite::MicroInterpreter &interpreter, int index, VectorSummary &summary) {
  for (int i = 0; i < 2; ++i) {
    TfLiteTensor *input = interpreter.input(i);
    if (input == nullptr || input->type != kTfLiteInt8 || input->bytes != kStudentInputBytes) return false;
    std::memcpy(input->data.int8, kStudentInputs[index][i], kStudentInputBytes);
  }
  const uint32_t before = k_cycle_get_32();
  if (interpreter.Invoke() != kTfLiteOk) return false;
  const uint32_t ticks = k_cycle_get_32() - before;
  summary.min_ticks = ticks < summary.min_ticks ? ticks : summary.min_ticks;
  summary.max_ticks = ticks > summary.max_ticks ? ticks : summary.max_ticks;
  summary.total_ticks += ticks;
  const int8_t *uci = nullptr, *pamap = nullptr, *sleep = nullptr, *hr = nullptr;
  for (size_t i = 0; i < interpreter.outputs_size(); ++i) {
    TfLiteTensor *output = interpreter.output(i);
    if (output == nullptr || output->type != kTfLiteInt8 || output->dims == nullptr || output->dims->size != 2) return false;
    if (output->dims->data[0] != 1) return false;
    switch (output->dims->data[1]) {
      case 6:
        if (!quantization(output, 0.1684880853f, -1)) return false;
        uci = output->data.int8; break;
      case 18:
        if (!quantization(output, 0.1953796148f, 0)) return false;
        pamap = output->data.int8; break;
      case 5:
        if (!quantization(output, 0.0972146168f, 0)) return false;
        sleep = output->data.int8; break;
      case 1:
        if (!quantization(output, 1.0698684454f, 0)) return false;
        hr = output->data.int8; break;
      default: return false;
    }
  }
  if (uci == nullptr || pamap == nullptr || sleep == nullptr || hr == nullptr) return false;
  const bool exact_uci = std::memcmp(uci, kExpected_uci_har[index], 6) == 0;
  const bool exact_pamap = std::memcmp(pamap, kExpected_pamap2[index], 18) == 0;
  const bool exact_sleep = std::memcmp(sleep, kExpected_sleep[index], 5) == 0;
  const bool exact_hr = std::memcmp(hr, kExpected_heart_rate[index], 1) == 0;
  const bool exact = exact_uci && exact_pamap && exact_sleep && exact_hr;
  if (exact) ++summary.exact_count;
  else summary.exact_mismatch_mask |= (1u << index);
  int uci_prediction = 0, pamap_prediction = 0, sleep_prediction = 0;
  int uci_python = 0, pamap_python = 0, sleep_python = 0;
  for (int i = 1; i < 6; ++i) if (uci[i] > uci[uci_prediction]) uci_prediction = i;
  for (int i = 1; i < 18; ++i) if (pamap[i] > pamap[pamap_prediction]) pamap_prediction = i;
  for (int i = 1; i < 5; ++i) if (sleep[i] > sleep[sleep_prediction]) sleep_prediction = i;
  for (int i = 1; i < 6; ++i) if (kExpected_uci_har[index][i] > kExpected_uci_har[index][uci_python]) uci_python = i;
  for (int i = 1; i < 18; ++i) if (kExpected_pamap2[index][i] > kExpected_pamap2[index][pamap_python]) pamap_python = i;
  for (int i = 1; i < 5; ++i) if (kExpected_sleep[index][i] > kExpected_sleep[index][sleep_python]) sleep_python = i;
  const int hr_delta = std::abs(static_cast<int>(hr[0]) - static_cast<int>(kExpected_heart_rate[index][0]));
  bool prediction_match = false;
  bool task_exact = false;
  if (std::strcmp(kStudentVectorTask[index], "uci_har") == 0) {
    prediction_match = uci_prediction == uci_python;
    task_exact = exact_uci;
  } else if (std::strcmp(kStudentVectorTask[index], "pamap2") == 0) {
    prediction_match = pamap_prediction == pamap_python;
    task_exact = exact_pamap;
  } else if (std::strcmp(kStudentVectorTask[index], "sleep") == 0) {
    prediction_match = sleep_prediction == sleep_python;
    task_exact = exact_sleep;
  } else if (std::strcmp(kStudentVectorTask[index], "heart_rate") == 0) {
    prediction_match = hr_delta <= 2;
    task_exact = exact_hr;
  }
  if (task_exact) ++summary.task_exact_count;
  if (prediction_match) ++summary.prediction_count;
  else summary.prediction_mismatch_mask |= (1u << index);
  if (!prediction_match) {
    printk("PREDICTION_MISMATCH index=%d task=%s label=%s uci=%d/%d pamap=%d/%d sleep=%d/%d hr=%d/%d\n",
           index, kStudentVectorTask[index], kStudentVectorLabel[index], uci_prediction, uci_python,
           pamap_prediction, pamap_python, sleep_prediction, sleep_python, static_cast<int>(hr[0]),
           static_cast<int>(kExpected_heart_rate[index][0]));
    printk("PREDICTION_MISMATCH_UCI actual=");
    for (int i = 0; i < 6; ++i) printk("%d%s", static_cast<int>(uci[i]), i == 5 ? "" : ",");
    printk(" expected=");
    for (int i = 0; i < 6; ++i) printk("%d%s", static_cast<int>(kExpected_uci_har[index][i]), i == 5 ? "\n" : ",");
  }
  summary.max_hr_delta = hr_delta > summary.max_hr_delta ? hr_delta : summary.max_hr_delta;
  return prediction_match;
}

}  // namespace

int main() {
  printk("MULTITASK_WATCH_BOOT=OK\n");
  const tflite::Model *model = tflite::GetModel(g_student_multitask_int8);
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    printk("MULTITASK_STATUS=FAIL reason=model_schema\n"); return 1;
  }
  tflite::MicroMutableOpResolver<19> resolver;
  if (resolver.AddAdd() != kTfLiteOk || resolver.AddConcatenation() != kTfLiteOk ||
      resolver.AddConv2D() != kTfLiteOk || resolver.AddDequantize() != kTfLiteOk ||
      resolver.AddExpandDims() != kTfLiteOk || resolver.AddFullyConnected() != kTfLiteOk ||
      resolver.AddLogistic() != kTfLiteOk || resolver.AddMean() != kTfLiteOk ||
      resolver.AddMul() != kTfLiteOk || resolver.AddPack() != kTfLiteOk ||
      resolver.AddPad() != kTfLiteOk || resolver.AddQuantize() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk || resolver.AddRsqrt() != kTfLiteOk ||
      resolver.AddShape() != kTfLiteOk || resolver.AddSquaredDifference() != kTfLiteOk ||
      resolver.AddStridedSlice() != kTfLiteOk || resolver.AddSub() != kTfLiteOk ||
      resolver.AddTranspose() != kTfLiteOk) {
    printk("MULTITASK_STATUS=FAIL reason=operator_registration\n"); return 1;
  }
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, sizeof(tensor_arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printk("MULTITASK_STATUS=FAIL reason=tensor_allocation\n"); return 1;
  }
  constexpr int input_dims[] = {1, 10, 256};
  constexpr float input_scales[] = {0.003921568859f, 0.177512258291f};
  constexpr int input_zero_points[] = {-128, -31};
  for (int i = 0; i < 2; ++i) {
    if (!dimensions(interpreter.input(i), input_dims, 3) || interpreter.input(i)->type != kTfLiteInt8 ||
        !quantization(interpreter.input(i), input_scales[i], input_zero_points[i])) {
      printk("MULTITASK_STATUS=FAIL reason=input_contract index=%d\n", i); return 1;
    }
  }
  if (interpreter.outputs_size() != 4) {
    printk("MULTITASK_STATUS=FAIL reason=output_count count=%d\n", interpreter.outputs_size()); return 1;
  }
  printk("MULTITASK_TENSORS inputs=2 outputs=4 input_shape=1,10,256 types=int8 quantization=validated\n");
  printk("TENSOR_ARENA used_bytes=%u capacity_bytes=%u\n",
         static_cast<unsigned>(interpreter.arena_used_bytes()), static_cast<unsigned>(sizeof(tensor_arena)));
  VectorSummary summary;
  for (int i = 0; i < kStudentVectorCount; ++i) run_vector(interpreter, i, summary);
  printk("VECTOR_SUMMARY count=%d all_head_exact=%d task_head_exact=%d prediction=%d exact_mismatch_mask=0x%08x prediction_mismatch_mask=0x%08x max_hr_delta=%d ticks_min=%u ticks_mean=%u ticks_max=%u\n",
         kStudentVectorCount, summary.exact_count, summary.task_exact_count, summary.prediction_count,
         summary.exact_mismatch_mask, summary.prediction_mismatch_mask,
         summary.max_hr_delta, summary.min_ticks,
         static_cast<unsigned>(summary.total_ticks / kStudentVectorCount), summary.max_ticks);
  printk("PARITY_STATUS=%s count=%d matches=%d\n",
         summary.prediction_count == kStudentVectorCount ? "OK" : "PARTIAL",
         kStudentVectorCount, summary.prediction_count);
  size_t unused = 0;
  if (k_thread_stack_space_get(k_current_get(), &unused) == 0)
    printk("MAIN_STACK configured=%u minimum_unused=%u peak_used=%u\n",
           static_cast<unsigned>(CONFIG_MAIN_STACK_SIZE), static_cast<unsigned>(unused),
           static_cast<unsigned>(CONFIG_MAIN_STACK_SIZE - unused));
  printk("MULTITASK_STATUS=OK\n");
  return 0;
}
