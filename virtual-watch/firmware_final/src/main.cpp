#include <cstdint>
#include <cmath>
#include <cstring>

#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

#include "model_int8.h"
#include "final_test_vectors.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {
constexpr size_t kArenaBytes = 96 * 1024;
alignas(16) uint8_t tensor_arena[kArenaBytes];
bool dims(const TfLiteTensor *t, const int *expected, int n) {
  if (t == nullptr || t->dims == nullptr || t->dims->size != n) return false;
  for (int i = 0; i < n; ++i) if (t->dims->data[i] != expected[i]) return false;
  return true;
}
bool qparams(const TfLiteTensor *t, float scale, int zp) {
  return t != nullptr && t->type == kTfLiteInt8 && t->params.zero_point == zp &&
         std::fabs(t->params.scale - scale) < 1.0e-6f;
}
enum class Route { kSend, kRetain, kDefer };
Route route(bool dsp_candidate, float valid_fraction, float confidence_margin,
            uint8_t buffered, uint8_t capacity, bool retry) {
  if (!dsp_candidate) return Route::kRetain;
  if (valid_fraction < 0.25f || confidence_margin < 0.04f) return Route::kDefer;
  if (retry || buffered >= capacity) return Route::kSend;
  return Route::kSend;
}
const char *route_name(Route r) {
  return r == Route::kSend ? "SEND" : r == Route::kDefer ? "DEFER" : "RETAIN";
}
struct Summary { int exact = 0; int task_prediction_agree = 0; int max_hr_lsb = 0; uint64_t ticks = 0; uint32_t min_ticks = UINT32_MAX; uint32_t max_ticks = 0; };
bool invoke_vector(tflite::MicroInterpreter &it, int index, Summary &sum) {
  for (size_t i = 0; i < it.inputs_size(); ++i) {
    TfLiteTensor *in = it.input(i);
    if (in == nullptr || in->type != kTfLiteInt8 || in->bytes != kFinalInputBytes ||
        !dims(in, kStudent1InputShape, 3)) return false;
    if (std::fabs(in->params.scale - kStudent1SignalScale) < 1.0e-6f)
      std::memcpy(in->data.int8, kFinalSignal[index], kFinalInputBytes);
    else if (std::fabs(in->params.scale - kStudent1ValidScale) < 1.0e-6f)
      std::memcpy(in->data.int8, kFinalValid[index], kFinalInputBytes);
    else return false;
  }
  uint32_t before = k_cycle_get_32();
  if (it.Invoke() != kTfLiteOk) return false;
  uint32_t elapsed = k_cycle_get_32() - before;
  sum.ticks += elapsed; if (elapsed < sum.min_ticks) sum.min_ticks = elapsed; if (elapsed > sum.max_ticks) sum.max_ticks = elapsed;
  const int widths[] = {6,18,5,1,16,10};
  const float scales[] = {kStudent1ActivityUciHarScale,kStudent1ActivityPamap2Scale,kStudent1SleepScale,kStudent1HeartRateScale,kStudent1LatentScale,kStudent1QualityScale};
  const int zps[] = {kStudent1ActivityUciHarZeroPoint,kStudent1ActivityPamap2ZeroPoint,kStudent1SleepZeroPoint,kStudent1HeartRateZeroPoint,kStudent1LatentZeroPoint,kStudent1QualityZeroPoint};
  const int8_t *out[6] = {};
  if (it.outputs_size() != 6) return false;
  for (size_t j = 0; j < it.outputs_size(); ++j) {
    TfLiteTensor *t = it.output(j); if (t == nullptr || t->dims == nullptr || t->dims->size != 2 || t->dims->data[0] != 1) return false;
    int width = t->dims->data[1], slot = -1;
    for (int k = 0; k < 6; ++k) if (widths[k] == width) slot = k;
    if (slot < 0 || t->bytes != static_cast<size_t>(width) || !qparams(t, scales[slot], zps[slot])) return false;
    out[slot] = t->data.int8;
  }
  const int8_t *expected[] = {kExpected_uci[index],kExpected_pamap[index],kExpected_sleep[index],kExpected_hr[index],kExpected_latent[index],kExpected_quality[index]};
  bool exact = true;
  for (int k = 0; k < 6; ++k) if (std::memcmp(out[k], expected[k], widths[k]) != 0) exact = false;
  if (exact) ++sum.exact;
  bool agree = true; int active = -1;
  if (std::strcmp(kFinalTask[index], "uci_har") == 0 || std::strcmp(kFinalTask[index], "missing_mask") == 0) active = 0;
  else if (std::strcmp(kFinalTask[index], "pamap2") == 0) active = 1;
  else if (std::strcmp(kFinalTask[index], "sleep") == 0) active = 2;
  else if (std::strcmp(kFinalTask[index], "heart_rate") == 0) active = 3;
  if (active >= 0 && active < 3) {
    int qpred = 0, fppred = 0; for (int i = 1; i < widths[active]; ++i) { if (out[active][i] > out[active][qpred]) qpred = i; if (expected[active][i] > expected[active][fppred]) fppred = i; }
    agree = qpred == fppred;
  } else if (active == 3) { int delta = std::abs(static_cast<int>(out[3][0]) - static_cast<int>(expected[3][0])); if (delta > sum.max_hr_lsb) sum.max_hr_lsb = delta; agree = delta <= 1; }
  if (agree) ++sum.task_prediction_agree;
  return true;
}
}  // namespace

int main() {
  printk("FINAL_WATCH_BOOT=OK\n");
  const tflite::Model *model = tflite::GetModel(g_student1_int8_model);
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) { printk("FINAL_STATUS=FAIL reason=model_schema\n"); return 1; }
  tflite::MicroMutableOpResolver<18> resolver;
  if (resolver.AddAdd()!=kTfLiteOk || resolver.AddBatchToSpaceNd()!=kTfLiteOk || resolver.AddConcatenation()!=kTfLiteOk ||
      resolver.AddConv2D()!=kTfLiteOk || resolver.AddExpandDims()!=kTfLiteOk || resolver.AddFullyConnected()!=kTfLiteOk ||
      resolver.AddMean()!=kTfLiteOk || resolver.AddMul()!=kTfLiteOk || resolver.AddPack()!=kTfLiteOk || resolver.AddPad()!=kTfLiteOk ||
      resolver.AddReshape()!=kTfLiteOk || resolver.AddRsqrt()!=kTfLiteOk || resolver.AddShape()!=kTfLiteOk ||
      resolver.AddSpaceToBatchNd()!=kTfLiteOk || resolver.AddSquaredDifference()!=kTfLiteOk || resolver.AddStridedSlice()!=kTfLiteOk ||
      resolver.AddSub()!=kTfLiteOk || resolver.AddTranspose()!=kTfLiteOk) { printk("FINAL_STATUS=FAIL reason=operator_registration\n"); return 1; }
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, sizeof(tensor_arena));
  if (interpreter.AllocateTensors()!=kTfLiteOk) { printk("FINAL_STATUS=FAIL reason=arena\n"); return 1; }
  const int shape[]={1,10,256};
  if (interpreter.inputs_size()!=2 || interpreter.outputs_size()!=6) { printk("FINAL_STATUS=FAIL reason=tensor_count\n"); return 1; }
  for(size_t i=0;i<interpreter.inputs_size();++i){const TfLiteTensor *t=interpreter.input(i);if(!dims(t,shape,3)||t->type!=kTfLiteInt8) {printk("FINAL_STATUS=FAIL reason=input_shape\n");return 1;}
    bool sig=qparams(t,kStudent1SignalScale,kStudent1SignalZeroPoint),val=qparams(t,kStudent1ValidScale,kStudent1ValidZeroPoint);if(!sig&&!val){printk("FINAL_STATUS=FAIL reason=input_quant\n");return 1;}}
  printk("FINAL_TENSORS input=2 output=6 type=int8 shape=1,10,256 quantization=validated\n");
  printk("TENSOR_ARENA used_bytes=%u capacity_bytes=%u\n",static_cast<unsigned>(interpreter.arena_used_bytes()),static_cast<unsigned>(sizeof(tensor_arena)));
  Summary summary;
  for(int i=0;i<kFinalVectorCount;++i) if(!invoke_vector(interpreter,i,summary)){printk("FINAL_STATUS=FAIL reason=inference_vector index=%d\n",i);return 1;}
  printk("FINAL_PARITY vectors=%d exact_all_outputs=%d task_prediction_agreement=%d hr_max_lsb=%d ticks_min=%u ticks_mean=%u ticks_max=%u cycles_per_second=%u\n",kFinalVectorCount,summary.exact,summary.task_prediction_agree,summary.max_hr_lsb,summary.min_ticks,static_cast<unsigned>(summary.ticks/kFinalVectorCount),summary.max_ticks,sys_clock_hw_cycles_per_sec());
  const Route a=route(false,1.0f,1.0f,0,8,false),b=route(true,0.1f,0.9f,0,8,false),c=route(true,0.9f,0.9f,8,8,false);
  printk("STUDENT2_POLICY no_candidate=%s poor_quality=%s saturated_queue=%s\n",route_name(a),route_name(b),route_name(c));
  size_t unused=0;if(k_thread_stack_space_get(k_current_get(),&unused)==0)printk("MAIN_STACK configured=%u minimum_unused=%u peak_used=%u\n",static_cast<unsigned>(CONFIG_MAIN_STACK_SIZE),static_cast<unsigned>(unused),static_cast<unsigned>(CONFIG_MAIN_STACK_SIZE-unused));
  printk("FINAL_STATUS=OK\n");return 0;
}
