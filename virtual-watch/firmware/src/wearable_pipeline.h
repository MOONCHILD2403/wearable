#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace wearable {

// Numeric IDs and quality values mirror phase-a/config/sensor_schema.yaml.
enum Modality : uint8_t {
  kAccelerometer = 0, kGyroscope, kPpg, kEcg, kEda, kTemperature,
  kBarometer, kAmbientLight, kGps, kModalityCount
};
enum Quality : uint8_t {
  kValid = 0, kClipped, kDegraded, kDropped, kSensorOff, kUnavailable,
  kQualityCount
};

constexpr uint64_t kUsPerSecond = 1000000;
constexpr uint64_t kImuPeriodUs = 20000;
constexpr size_t kContextSlots = 1;

struct SensorRecord {
  Modality modality;
  uint64_t timestamp_us;
  uint8_t channels;
  float values[4];
  uint8_t quality[4];
};

template <size_t Channels, size_t Capacity>
struct Series {
  uint64_t timestamps[Capacity]{};
  float values[Capacity * Channels]{};
  uint8_t quality[Capacity * Channels]{};
  uint16_t count = 0;
  uint16_t next = 0;
  uint32_t total_appended = 0;
  uint32_t overwritten = 0;

  size_t oldest_index() const { return (next + Capacity - count) % Capacity; }
  size_t physical(size_t logical) const { return (oldest_index() + logical) % Capacity; }

  bool append(const SensorRecord &record) {
    if (record.channels != Channels || record.timestamp_us == 0 ||
        (count != 0 && record.timestamp_us <= timestamps[physical(count - 1)])) {
      return false;
    }
    const size_t dst = next;
    timestamps[dst] = record.timestamp_us;
    for (size_t c = 0; c < Channels; ++c) {
      values[dst * Channels + c] = record.values[c];
      quality[dst * Channels + c] = record.quality[c];
    }
    if (count == Capacity) {
      ++overwritten;
    } else {
      ++count;
    }
    ++total_appended;
    next = static_cast<uint16_t>((next + 1) % Capacity);
    return true;
  }

  bool get(size_t logical, uint64_t *ts, const float **data, const uint8_t **mask) const {
    if (logical >= count) return false;
    const size_t i = physical(logical);
    *ts = timestamps[i];
    *data = &values[i * Channels];
    *mask = &quality[i * Channels];
    return true;
  }

  bool find(uint64_t ts, const float **data, const uint8_t **mask) const {
    for (size_t i = 0; i < count; ++i) {
      const size_t p = physical(i);
      if (timestamps[p] == ts) {
        *data = &values[p * Channels];
        *mask = &quality[p * Channels];
        return true;
      }
    }
    return false;
  }

  template <size_t DestCapacity>
  void copy_range(uint64_t start_us, uint64_t end_us,
                  Series<Channels, DestCapacity> *dest) const {
    dest->count = dest->next = 0;
    dest->total_appended = dest->overwritten = 0;
    for (size_t i = 0; i < count; ++i) {
      const size_t p = physical(i);
      if (timestamps[p] < start_us || timestamps[p] > end_us) continue;
      SensorRecord r{};
      r.timestamp_us = timestamps[p];
      r.channels = Channels;
      for (size_t c = 0; c < Channels; ++c) {
        r.values[c] = values[p * Channels + c];
        r.quality[c] = quality[p * Channels + c];
      }
      dest->append(r);
    }
  }
};

// At 50 Hz, 20s needs 1001 points including both endpoints. On-demand ECG/GPS
// use only a 7s staging history. Event snapshots hold a single 7s context.
using AccRing = Series<3, 1001>;
using GyroRing = Series<3, 1001>;
using PpgRing = Series<4, 1001>;
using EdaRing = Series<1, 81>;
using SlowRing = Series<1, 21>;
using EcgRing = Series<1, 1751>;
using GpsRing = Series<4, 8>;
using AccContext = Series<3, 351>;
using GyroContext = Series<3, 351>;
using PpgContext = Series<4, 351>;
using EdaContext = Series<1, 29>;
using SlowContext = Series<1, 8>;
using EcgContext = Series<1, 1751>;
using GpsContext = Series<4, 8>;

struct EventContext {
  AccContext accelerometer;
  GyroContext gyroscope;
  PpgContext ppg;
  EcgContext ecg;
  EdaContext eda;
  SlowContext temperature;
  SlowContext barometer;
  SlowContext ambient_light;
  GpsContext gps;
  uint64_t start_us = 0;
  uint64_t end_us = 0;
  uint32_t quality_counts[kQualityCount]{};
};

enum Trigger : uint8_t {
  kAccelPeak = 0, kMotionVariance, kGyroPeak, kPpgQuality, kEdaSlope,
  kTriggerCount
};
enum DeliveryState : uint8_t { kEmpty = 0, kQueued, kRetry, kDelivered };

struct EventRecord {
  char event_id[16]{};
  uint64_t trigger_timestamp_us = 0;
  uint64_t start_us = 0;
  uint64_t end_us = 0;
  uint32_t trigger_mask = 0;
  uint8_t primary_trigger = 0;
  uint8_t primary_modality = 0;
  uint8_t activity_class = 255;
  uint8_t activity_confidence_q8 = 0;
  uint8_t context_slot = 0;
  char trigger_reason[32]{};
  uint8_t severity = 0;  // 0 INFO, 1 WARNING; no clinical interpretation.
  float feature_value = 0;
  float feature_threshold = 0;
  uint16_t samples_per_modality[kModalityCount]{};
  uint32_t quality_counts[kQualityCount]{};
  uint32_t retained_bytes = 0;
  uint8_t priority = 0;
  uint8_t retry_count = 0;
  DeliveryState delivery = kEmpty;
};

struct Counters {
  uint32_t records_accepted = 0;
  uint32_t records_rejected = 0;
  uint32_t quality_corrected = 0;
  uint32_t timestamp_gaps = 0;
  uint32_t dsp_candidates = 0;
  uint32_t events_created = 0;
  uint32_t events_merged = 0;
  uint32_t events_suppressed = 0;
  uint32_t queue_saturated = 0;
  uint32_t context_overflow = 0;
  uint32_t cnn_windows_insufficient = 0;
  uint32_t cnn_windows_masked = 0;
  uint32_t cnn_invocations = 0;
  uint32_t inference_failures = 0;
  uint32_t tx_attempts = 0;
  uint32_t tx_retries = 0;
  uint32_t tx_delivered = 0;
};

using InferenceFunction = bool (*)(const int8_t *input, int8_t *output, void *user);

class Pipeline {
 public:
  bool ingest(SensorRecord record, InferenceFunction inference, void *user) {
    if (!validate_and_correct(&record)) {
      ++counters_.records_rejected;
      return false;
    }
    bool accepted = false;
    switch (record.modality) {
      case kAccelerometer: accepted = append(&accelerometer_, record, 20000); break;
      case kGyroscope: accepted = append(&gyroscope_, record, 20000); break;
      case kPpg: accepted = append(&ppg_, record, 20000); break;
      case kEcg: accepted = append(&ecg_, record, 4000); break;
      case kEda: accepted = append(&eda_, record, 250000); break;
      case kTemperature: accepted = append(&temperature_, record, 1000000); break;
      case kBarometer: accepted = append(&barometer_, record, 1000000); break;
      case kAmbientLight: accepted = append(&ambient_light_, record, 1000000); break;
      case kGps: accepted = append(&gps_, record, 1000000); break;
      default: break;
    }
    if (!accepted) {
      ++counters_.records_rejected;
      return false;
    }
    ++counters_.records_accepted;
    if (record.timestamp_us > watermark_us_) watermark_us_ = record.timestamp_us;
    evaluate_sample(record);
    if (record.modality == kAccelerometer) maybe_infer(inference, user);
    advance(watermark_us_);
    return true;
  }

  void advance(uint64_t timestamp_us) {
    if (timestamp_us > watermark_us_) watermark_us_ = timestamp_us;
    // Wait past the post-event boundary so all modalities at the boundary
    // timestamp can be ingested before the context snapshot is finalized.
    if (!candidate_pending_ || watermark_us_ <= candidate_.timestamp_us + 2 * kUsPerSecond) return;
    finalize_candidate();
  }

  void set_activity(uint8_t activity_class, uint8_t confidence_q7, uint64_t timestamp_us) {
    activity_valid_ = activity_class < 6;
    activity_class_ = activity_class;
    activity_confidence_q7_ = confidence_q7;
    activity_timestamp_us_ = timestamp_us;
  }

  void reset() {
    reset_series(&accelerometer_); reset_series(&gyroscope_); reset_series(&ppg_);
    reset_series(&ecg_); reset_series(&eda_); reset_series(&temperature_);
    reset_series(&barometer_); reset_series(&ambient_light_); reset_series(&gps_);
    reset_context(&context_);
    counters_ = Counters{};
    queue_ = EventRecord{};
    queue_occupied_ = false;
    candidate_pending_ = false;
    last_event_timestamp_us_ = 0;
    watermark_us_ = 0;
    activity_valid_ = false;
    activity_class_ = 255;
    activity_timestamp_us_ = 0;
    accel_baseline_variance_ = -1.0f;
    last_window_total_ = 0;
    last_ppg_check_us_ = 0;
  }

  bool transmit(bool success) {
    if (!queue_occupied_ || (queue_.delivery != kQueued && queue_.delivery != kRetry)) return false;
    ++counters_.tx_attempts;
    if (!success) {
      ++queue_.retry_count;
      queue_.delivery = kRetry;
      ++counters_.tx_retries;
      return true;
    }
    queue_.delivery = kDelivered;
    ++counters_.tx_delivered;
    queue_occupied_ = false;
    context_in_use_ = false;
    queue_ = EventRecord{};
    return true;
  }

  const Counters &counters() const { return counters_; }
  const EventRecord &queued_event() const { return queue_; }
  bool queue_occupied() const { return queue_occupied_; }
  bool event_pending() const { return candidate_pending_; }
  const EventContext &event_context() const { return context_; }
  size_t arena_agnostic_sensor_bytes() const {
    return sizeof(accelerometer_) + sizeof(gyroscope_) + sizeof(ppg_) + sizeof(eda_) +
           sizeof(temperature_) + sizeof(barometer_) + sizeof(ambient_light_) +
           sizeof(ecg_) + sizeof(gps_);
  }
  size_t event_context_bytes() const { return sizeof(context_); }
  uint32_t overwritten(Modality modality) const {
    switch (modality) {
      case kAccelerometer: return accelerometer_.overwritten;
      case kGyroscope: return gyroscope_.overwritten;
      case kPpg: return ppg_.overwritten;
      case kEcg: return ecg_.overwritten;
      case kEda: return eda_.overwritten;
      case kTemperature: return temperature_.overwritten;
      case kBarometer: return barometer_.overwritten;
      case kAmbientLight: return ambient_light_.overwritten;
      case kGps: return gps_.overwritten;
      default: return 0;
    }
  }
  uint16_t buffered(Modality modality) const {
    switch (modality) {
      case kAccelerometer: return accelerometer_.count;
      case kGyroscope: return gyroscope_.count;
      case kPpg: return ppg_.count;
      case kEcg: return ecg_.count;
      case kEda: return eda_.count;
      case kTemperature: return temperature_.count;
      case kBarometer: return barometer_.count;
      case kAmbientLight: return ambient_light_.count;
      case kGps: return gps_.count;
      default: return 0;
    }
  }

 private:
  template <typename S> static void reset_series(S *series) { series->count = series->next = 0; series->total_appended = series->overwritten = 0; }
  static void reset_context(EventContext *c) {
    reset_series(&c->accelerometer); reset_series(&c->gyroscope); reset_series(&c->ppg);
    reset_series(&c->ecg); reset_series(&c->eda); reset_series(&c->temperature);
    reset_series(&c->barometer); reset_series(&c->ambient_light); reset_series(&c->gps);
    c->start_us = c->end_us = 0;
    std::memset(c->quality_counts, 0, sizeof(c->quality_counts));
  }

  bool validate_and_correct(SensorRecord *r) {
    static constexpr uint8_t channels[kModalityCount] = {3, 3, 4, 1, 1, 1, 1, 1, 4};
    if (r->modality >= kModalityCount || r->channels != channels[r->modality] || !r->timestamp_us) return false;
    for (size_t i = 0; i < r->channels; ++i) {
      if (r->quality[i] >= kQualityCount || !std::isfinite(r->values[i])) return false;
      float low = 0.0f, high = 0.0f;
      switch (r->modality) {
        case kAccelerometer: low = -16; high = 16; break;
        case kGyroscope: low = -2000; high = 2000; break;
        case kPpg: low = 0; high = 262143; break;
        case kEcg: low = -5; high = 5; break;
        case kEda: low = 0.01f; high = 100; break;
        case kTemperature: low = 20; high = 45; break;
        case kBarometer: low = 300; high = 1100; break;
        case kAmbientLight: low = 0; high = 100000; break;
        case kGps:
          low = (i == 0 ? -90.0f : (i == 1 ? -180.0f : (i == 2 ? -500.0f : 0.0f)));
          high = (i == 0 ? 90.0f : (i == 1 ? 180.0f : (i == 2 ? 9000.0f : 100.0f)));
          break;
        default: return false;
      }
      if (r->quality[i] == kValid && (r->values[i] < low || r->values[i] > high)) {
        r->quality[i] = kClipped;
        ++counters_.quality_corrected;
      }
    }
    return true;
  }

  template <typename S> bool append(S *series, const SensorRecord &r, uint64_t nominal) {
    if (series->count) {
      const uint64_t latest = series->timestamps[series->physical(series->count - 1)];
      if (r.timestamp_us > latest && r.timestamp_us - latest > nominal * 115 / 100) ++counters_.timestamp_gaps;
    }
    return series->append(r);
  }

  void candidate(Trigger trigger, Modality modality, uint64_t timestamp, float value, float threshold, uint8_t severity) {
    ++counters_.dsp_candidates;
    if (last_event_timestamp_us_ && timestamp >= last_event_timestamp_us_ && timestamp - last_event_timestamp_us_ < 2 * kUsPerSecond) {
      if (queue_occupied_) queue_.trigger_mask |= (1u << trigger);
      if (candidate_pending_) candidate_.trigger_mask |= (1u << trigger);
      ++counters_.events_suppressed;
      ++counters_.events_merged;
      return;
    }
    if (candidate_pending_) {
      if (timestamp >= candidate_.timestamp_us && timestamp - candidate_.timestamp_us < 2 * kUsPerSecond) {
        candidate_.trigger_mask |= (1u << trigger);
        ++counters_.events_merged;
        return;
      }
      ++counters_.events_suppressed;
      return;
    }
    candidate_ = Candidate{timestamp, value, threshold, trigger, modality, severity, (1u << trigger)};
    candidate_pending_ = true;
  }

  void evaluate_sample(const SensorRecord &r) {
    if (r.modality == kAccelerometer && all_valid(r.quality, 3)) {
      const float mag = std::sqrt(r.values[0] * r.values[0] + r.values[1] * r.values[1] + r.values[2] * r.values[2]);
      if (mag >= 2.5f) candidate(kAccelPeak, kAccelerometer, r.timestamp_us, mag, 2.5f, 1);
    } else if (r.modality == kGyroscope && all_valid(r.quality, 3)) {
      const float mag = std::sqrt(r.values[0] * r.values[0] + r.values[1] * r.values[1] + r.values[2] * r.values[2]);
      if (mag >= 250.0f) candidate(kGyroPeak, kGyroscope, r.timestamp_us, mag, 250.0f, 1);
    } else if (r.modality == kPpg && watermark_us_ >= last_ppg_check_us_ + 2 * kUsPerSecond) {
      last_ppg_check_us_ = watermark_us_;
      uint32_t all = 0, unreliable = 0;
      for (size_t n = 0; n < ppg_.count; ++n) {
        uint64_t ts; const float *v; const uint8_t *q;
        ppg_.get(n, &ts, &v, &q);
        if (ts + 2 * kUsPerSecond < watermark_us_) continue;
        for (size_t c = 0; c < 4; ++c) { ++all; if (q[c] == kClipped || q[c] == kDegraded || q[c] == kDropped) ++unreliable; }
      }
      if (all && static_cast<float>(unreliable) / all >= 0.20f)
        candidate(kPpgQuality, kPpg, r.timestamp_us, static_cast<float>(unreliable) / all, 0.20f, 1);
    } else if (r.modality == kEda && r.quality[0] == kValid && eda_.count >= 2) {
      uint64_t t0 = 0, t1 = 0; const float *v0 = nullptr, *v1 = nullptr; const uint8_t *q0 = nullptr, *q1 = nullptr;
      for (size_t i = 0; i < eda_.count; ++i) {
        uint64_t ts; const float *v; const uint8_t *q; eda_.get(i, &ts, &v, &q);
        if (ts + 2 * kUsPerSecond < r.timestamp_us || q[0] != kValid) continue;
        if (!t0) { t0 = ts; v0 = v; q0 = q; }
        t1 = ts; v1 = v; q1 = q;
      }
      (void)q0; (void)q1;
      if (v0 && v1 && t1 > t0) {
        const float slope = (v1[0] - v0[0]) * 1000000.0f / static_cast<float>(t1 - t0);
        if (slope >= 0.5f) candidate(kEdaSlope, kEda, r.timestamp_us, slope, 0.5f, 0);
      }
    }
  }

  static bool all_valid(const uint8_t *quality, size_t count) {
    for (size_t i = 0; i < count; ++i) if (quality[i] != kValid) return false;
    return true;
  }

  void maybe_infer(InferenceFunction inference, void *user) {
    if (accelerometer_.count < 100) { ++counters_.cnn_windows_insufficient; return; }
    if (accelerometer_.total_appended - last_window_total_ < 50) return;
    last_window_total_ = accelerometer_.total_appended;
    if (inference == nullptr) return;
    alignas(16) int8_t input[1200];
    int8_t output[6]{};
    const size_t first = accelerometer_.count - 100;
    bool masked = false;
    float magnitude_sum = 0.0f, magnitude_square_sum = 0.0f;
    float magnitudes[100]{};
    for (size_t row = 0; row < 100; ++row) {
      uint64_t ts = 0; const float *acc = nullptr; const uint8_t *aq = nullptr;
      if (!accelerometer_.get(first + row, &ts, &acc, &aq)) return;
      const bool contiguous = row == 0 || ts - accelerometer_.timestamps[accelerometer_.physical(first + row - 1)] == kImuPeriodUs;
      const float *gyro = nullptr; const uint8_t *gq = nullptr;
      const bool has_gyro = gyroscope_.find(ts, &gyro, &gq);
      for (size_t c = 0; c < 3; ++c) {
        const bool av = contiguous && aq[c] == kValid;
        const bool gv = contiguous && has_gyro && gq[c] == kValid;
        if (!av || !gv) masked = true;
        input[row * 12 + c] = quantize(av ? (acc[c] - kNormMean[c]) / kNormScale[c] : 0.0f);
        input[row * 12 + 3 + c] = quantize(gv ? (gyro[c] - kNormMean[3 + c]) / kNormScale[3 + c] : 0.0f);
        input[row * 12 + 6 + c] = quantize(av ? 1.0f : 0.0f);
        input[row * 12 + 9 + c] = quantize(gv ? 1.0f : 0.0f);
      }
      if (contiguous && all_valid(aq, 3)) {
        const float m = std::sqrt(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
        magnitudes[row] = m; magnitude_sum += m; magnitude_square_sum += m * m;
      } else {
        masked = true;
      }
    }
    if (masked) ++counters_.cnn_windows_masked;
    if (!inference(input, output, user)) { ++counters_.inference_failures; return; }
    ++counters_.cnn_invocations;
    int predicted = 0;
    for (int i = 1; i < 6; ++i) if (output[i] > output[predicted]) predicted = i;
    const uint64_t ts = accelerometer_.timestamps[accelerometer_.physical(accelerometer_.count - 1)];
    set_activity(static_cast<uint8_t>(predicted), static_cast<uint8_t>(output[predicted] + 128), ts);
    size_t valid_rows = 0;
    for (size_t i = 0; i < 100; ++i) if (magnitudes[i] != 0) ++valid_rows;
    if (valid_rows >= 5) {
      const float mean = magnitude_sum / valid_rows;
      const float variance = magnitude_square_sum / valid_rows - mean * mean;
      if (accel_baseline_variance_ < 0) accel_baseline_variance_ = variance;
      else {
        const float threshold = fmaxf(0.15f, accel_baseline_variance_ * 2.5f);
        if (variance < threshold) accel_baseline_variance_ = 0.9f * accel_baseline_variance_ + 0.1f * variance;
        else candidate(kMotionVariance, kAccelerometer, ts, variance, threshold, 0);
      }
    }
  }

  static int8_t quantize(float value) {
    const float q = std::nearbyint(value / 0.06036198139190674f - 4.0f);
    return static_cast<int8_t>(q < -128 ? -128 : (q > 127 ? 127 : q));
  }
  static constexpr float kNormMean[6] = {0.8021920323f, 0.0389024802f, 0.1069763228f,
                                         0.0671734586f, -0.1196685210f, 0.0235113446f};
  static constexpr float kNormScale[6] = {0.4164705575f, 0.4161971807f, 0.3260478675f,
                                          23.4825630188f, 22.0375251770f, 15.0415058136f};

  struct Candidate {
    uint64_t timestamp_us = 0;
    float value = 0;
    float threshold = 0;
    Trigger trigger = kAccelPeak;
    Modality modality = kAccelerometer;
    uint8_t severity = 0;
    uint32_t trigger_mask = 0;
  };

  void finalize_candidate() {
    candidate_pending_ = false;
    if (queue_occupied_ || context_in_use_) {
      ++counters_.queue_saturated;
      ++counters_.context_overflow;
      return;
    }
    const uint64_t start = candidate_.timestamp_us > 5 * kUsPerSecond ? candidate_.timestamp_us - 5 * kUsPerSecond : 0;
    const uint64_t end = candidate_.timestamp_us + 2 * kUsPerSecond;
    reset_context(&context_);
    context_.start_us = start; context_.end_us = end;
    accelerometer_.copy_range(start, end, &context_.accelerometer);
    gyroscope_.copy_range(start, end, &context_.gyroscope);
    ppg_.copy_range(start, end, &context_.ppg);
    ecg_.copy_range(start, end, &context_.ecg);
    eda_.copy_range(start, end, &context_.eda);
    temperature_.copy_range(start, end, &context_.temperature);
    barometer_.copy_range(start, end, &context_.barometer);
    ambient_light_.copy_range(start, end, &context_.ambient_light);
    gps_.copy_range(start, end, &context_.gps);
    summarize_quality(context_);
    queue_ = EventRecord{};
    const unsigned id = ++counters_.events_created;
    std::snprintf(queue_.event_id, sizeof(queue_.event_id), "EVT_%05u", id);
    queue_.trigger_timestamp_us = candidate_.timestamp_us;
    queue_.start_us = start; queue_.end_us = end;
    queue_.trigger_mask = candidate_.trigger_mask;
    queue_.primary_trigger = candidate_.trigger;
    queue_.primary_modality = candidate_.modality;
    std::snprintf(queue_.trigger_reason, sizeof(queue_.trigger_reason), "%s", trigger_name(candidate_.trigger));
    queue_.severity = candidate_.severity;
    queue_.priority = candidate_.severity;
    queue_.feature_value = candidate_.value;
    queue_.feature_threshold = candidate_.threshold;
    queue_.activity_class = 255;
    if (activity_valid_ && (activity_timestamp_us_ > candidate_.timestamp_us ?
        activity_timestamp_us_ - candidate_.timestamp_us : candidate_.timestamp_us - activity_timestamp_us_) <= 2 * kUsPerSecond) {
      queue_.activity_class = activity_class_;
      queue_.activity_confidence_q8 = activity_confidence_q7_;
    }
    queue_.delivery = kQueued;
    queue_.retained_bytes = sizeof(context_);
    add_sample_counts(&queue_);
    queue_occupied_ = true;
    context_in_use_ = true;
    last_event_timestamp_us_ = candidate_.timestamp_us;
  }

  static void summarize_quality(EventContext &c) {
    count_quality(c.accelerometer, 3, c.quality_counts);
    count_quality(c.gyroscope, 3, c.quality_counts);
    count_quality(c.ppg, 4, c.quality_counts);
    count_quality(c.ecg, 1, c.quality_counts);
    count_quality(c.eda, 1, c.quality_counts);
    count_quality(c.temperature, 1, c.quality_counts);
    count_quality(c.barometer, 1, c.quality_counts);
    count_quality(c.ambient_light, 1, c.quality_counts);
    count_quality(c.gps, 4, c.quality_counts);
  }
  template <typename S> static void count_quality(const S &s, size_t channels, uint32_t *counts) {
    for (size_t i = 0; i < s.count; ++i) {
      uint64_t ts; const float *v; const uint8_t *q; s.get(i, &ts, &v, &q); (void)ts; (void)v;
      for (size_t c = 0; c < channels; ++c) if (q[c] < kQualityCount) ++counts[q[c]];
    }
  }
  void add_sample_counts(EventRecord *r) const {
    r->samples_per_modality[kAccelerometer] = context_.accelerometer.count;
    r->samples_per_modality[kGyroscope] = context_.gyroscope.count;
    r->samples_per_modality[kPpg] = context_.ppg.count;
    r->samples_per_modality[kEcg] = context_.ecg.count;
    r->samples_per_modality[kEda] = context_.eda.count;
    r->samples_per_modality[kTemperature] = context_.temperature.count;
    r->samples_per_modality[kBarometer] = context_.barometer.count;
    r->samples_per_modality[kAmbientLight] = context_.ambient_light.count;
    r->samples_per_modality[kGps] = context_.gps.count;
    std::memcpy(r->quality_counts, context_.quality_counts, sizeof(r->quality_counts));
  }
  static const char *trigger_name(Trigger trigger) {
    static constexpr const char *names[kTriggerCount] = {
        "accel_magnitude_peak", "motion_variance", "gyro_magnitude_peak",
        "ppg_quality_degraded", "eda_change_slope"};
    return names[trigger < kTriggerCount ? trigger : 0];
  }

  AccRing accelerometer_{};
  GyroRing gyroscope_{};
  PpgRing ppg_{};
  EcgRing ecg_{};
  EdaRing eda_{};
  SlowRing temperature_{};
  SlowRing barometer_{};
  SlowRing ambient_light_{};
  GpsRing gps_{};
  EventContext context_{};
  EventRecord queue_{};
  Counters counters_{};
  Candidate candidate_{};
  bool queue_occupied_ = false;
  bool context_in_use_ = false;
  bool candidate_pending_ = false;
  bool activity_valid_ = false;
  uint8_t activity_class_ = 255;
  uint8_t activity_confidence_q7_ = 0;
  uint64_t activity_timestamp_us_ = 0;
  uint64_t watermark_us_ = 0;
  uint64_t last_event_timestamp_us_ = 0;
  uint64_t last_ppg_check_us_ = 0;
  uint32_t last_window_total_ = 0;
  float accel_baseline_variance_ = -1.0f;
};

}  // namespace wearable
