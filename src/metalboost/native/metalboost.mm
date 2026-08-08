#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace {

thread_local std::string g_error;

void set_error(const std::string &message) { g_error = message; }

const char *kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant uint kInactive = 0xffffffffu;
constant uint kMissing = 0xffffu;

kernel void quantize_features(
    const device float *values [[buffer(0)]],
    const device float *thresholds [[buffer(1)]],
    const device uint *threshold_offsets [[buffer(2)]],
    device ushort *bins [[buffer(3)]],
    constant uint &n_rows [[buffer(4)]],
    constant uint &n_features [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = n_rows * n_features;
    if (gid >= total) return;
    float value = values[gid];
    if (isnan(value)) {
        bins[gid] = ushort(kMissing);
        return;
    }
    uint feature = gid % n_features;
    uint low = threshold_offsets[feature];
    uint high = threshold_offsets[feature + 1u];
    uint begin = low;
    while (low < high) {
        uint middle = low + (high - low) / 2u;
        if (value < thresholds[middle]) high = middle;
        else low = middle + 1u;
    }
    bins[gid] = ushort(low - begin);
}

inline void atomic_add_float(device atomic_uint *address, float value) {
    uint expected = atomic_load_explicit(address, memory_order_relaxed);
    while (true) {
        float current = as_type<float>(expected);
        uint desired = as_type<uint>(current + value);
        if (atomic_compare_exchange_weak_explicit(
                address, &expected, desired,
                memory_order_relaxed, memory_order_relaxed)) {
            return;
        }
    }
}

kernel void reset_nodes(
    device uint *node_ids [[buffer(0)]],
    const device uchar *row_mask [[buffer(1)]],
    constant uint &n_rows [[buffer(2)]],
    constant uint &has_mask [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= n_rows) return;
    node_ids[gid] = (!has_mask || row_mask[gid]) ? 0u : kInactive;
}

kernel void build_histograms(
    const device ushort *bins [[buffer(0)]],
    const device float *gradients [[buffer(1)]],
    const device float *hessians [[buffer(2)]],
    const device uint *node_ids [[buffer(3)]],
    const device uint *features [[buffer(4)]],
    device atomic_uint *hist_gradients [[buffer(5)]],
    device atomic_uint *hist_hessians [[buffer(6)]],
    device atomic_uint *hist_counts [[buffer(7)]],
    constant uint &n_rows [[buffer(8)]],
    constant uint &n_features [[buffer(9)]],
    constant uint &n_active_features [[buffer(10)]],
    constant uint &n_nodes [[buffer(11)]],
    constant uint &max_bins [[buffer(12)]],
    const device uint *node_map [[buffer(13)]],
    constant uint &use_node_map [[buffer(14)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = n_rows * n_active_features;
    if (gid >= total) return;
    uint row = gid / n_active_features;
    uint active_feature = gid - row * n_active_features;
    uint node = node_ids[row];
    if (node == kInactive || node >= n_nodes) return;
    node = use_node_map ? node_map[node] : node;
    if (node == kInactive) return;
    uint feature = features[active_feature];
    uint bin = uint(bins[row * n_features + feature]);
    if (bin == kMissing || bin >= max_bins) return;
    uint index = (node * n_active_features + active_feature) * max_bins + bin;
    atomic_add_float(hist_gradients + index, gradients[row]);
    atomic_add_float(hist_hessians + index, hessians[row]);
    atomic_fetch_add_explicit(hist_counts + index, 1u, memory_order_relaxed);
}

inline float threshold_gradient(float gradient, float alpha) {
    return sign(gradient) * max(abs(gradient) - alpha, 0.0f);
}

inline float split_score(float gradient, float hessian, float lambda, float alpha) {
    float value = threshold_gradient(gradient, alpha);
    return value * value / (hessian + lambda);
}

kernel void best_split_per_feature(
    const device atomic_uint *atomic_hist_gradients [[buffer(0)]],
    const device atomic_uint *atomic_hist_hessians [[buffer(1)]],
    const device atomic_uint *hist_counts [[buffer(2)]],
    const device float *node_gradients [[buffer(3)]],
    const device float *node_hessians [[buffer(4)]],
    const device uint *node_counts [[buffer(5)]],
    device float *best_gains [[buffer(6)]],
    device float *best_left_gradients [[buffer(7)]],
    device float *best_left_hessians [[buffer(8)]],
    device uint *best_left_counts [[buffer(9)]],
    device uint *best_bins [[buffer(10)]],
    device uint *best_defaults [[buffer(11)]],
    constant uint &n_active_features [[buffer(12)]],
    constant uint &n_nodes [[buffer(13)]],
    constant uint &max_bins [[buffer(14)]],
    constant float &lambda [[buffer(15)]],
    constant float &alpha [[buffer(16)]],
    constant float &min_child_weight [[buffer(17)]],
    uint gid [[thread_position_in_grid]]) {
    uint total_features = n_nodes * n_active_features;
    if (gid >= total_features) return;
    uint node = gid / n_active_features;
    uint histogram_begin = gid * max_bins;
    const device uint *hist_gradient_bits =
        reinterpret_cast<const device uint *>(atomic_hist_gradients);
    const device uint *hist_hessian_bits =
        reinterpret_cast<const device uint *>(atomic_hist_hessians);
    float binned_gradient = 0.0f;
    float binned_hessian = 0.0f;
    uint binned_count = 0u;
    for (uint bin = 0u; bin < max_bins; ++bin) {
        binned_gradient += as_type<float>(hist_gradient_bits[histogram_begin + bin]);
        binned_hessian += as_type<float>(hist_hessian_bits[histogram_begin + bin]);
        binned_count += atomic_load_explicit(hist_counts + histogram_begin + bin, memory_order_relaxed);
    }
    float total_gradient = node_gradients[node];
    float total_hessian = node_hessians[node];
    uint total_count = node_counts[node];
    float missing_gradient = total_gradient - binned_gradient;
    float missing_hessian = total_hessian - binned_hessian;
    uint missing_count = total_count - min(total_count, binned_count);
    float parent_score = split_score(total_gradient, total_hessian, lambda, alpha);
    float prefix_gradient = 0.0f;
    float prefix_hessian = 0.0f;
    uint prefix_count = 0u;
    float best_gain = -INFINITY;
    float selected_gradient = 0.0f;
    float selected_hessian = 0.0f;
    uint selected_count = 0u;
    uint selected_bin = 0u;
    uint selected_default = 0u;
    for (uint bin = 0u; bin + 1u < max_bins; ++bin) {
        prefix_gradient += as_type<float>(hist_gradient_bits[histogram_begin + bin]);
        prefix_hessian += as_type<float>(hist_hessian_bits[histogram_begin + bin]);
        prefix_count += atomic_load_explicit(hist_counts + histogram_begin + bin, memory_order_relaxed);
        for (uint use_missing_left = 0u; use_missing_left < 2u; ++use_missing_left) {
            float left_gradient = prefix_gradient + (use_missing_left ? missing_gradient : 0.0f);
            float left_hessian = prefix_hessian + (use_missing_left ? missing_hessian : 0.0f);
            uint left_count = prefix_count + (use_missing_left ? missing_count : 0u);
            float right_gradient = total_gradient - left_gradient;
            float right_hessian = total_hessian - left_hessian;
            uint right_count = total_count - min(total_count, left_count);
            if (left_count == 0u || right_count == 0u ||
                left_hessian < min_child_weight || right_hessian < min_child_weight) continue;
            float gain = 0.5f * (
                split_score(left_gradient, left_hessian, lambda, alpha) +
                split_score(right_gradient, right_hessian, lambda, alpha) - parent_score);
            if (gain > best_gain) {
                best_gain = gain;
                selected_gradient = left_gradient;
                selected_hessian = left_hessian;
                selected_count = left_count;
                selected_bin = bin;
                selected_default = use_missing_left;
            }
        }
    }
    best_gains[gid] = best_gain;
    best_left_gradients[gid] = selected_gradient;
    best_left_hessians[gid] = selected_hessian;
    best_left_counts[gid] = selected_count;
    best_bins[gid] = selected_bin;
    best_defaults[gid] = selected_default;
}

kernel void best_split_per_node(
    const device uint *features [[buffer(0)]],
    const device float *feature_gains [[buffer(1)]],
    const device float *feature_left_gradients [[buffer(2)]],
    const device float *feature_left_hessians [[buffer(3)]],
    const device uint *feature_left_counts [[buffer(4)]],
    const device uint *feature_bins [[buffer(5)]],
    const device uint *feature_defaults [[buffer(6)]],
    device uint *out_features [[buffer(7)]],
    device float *out_gains [[buffer(8)]],
    device float *out_left_gradients [[buffer(9)]],
    device float *out_left_hessians [[buffer(10)]],
    device uint *out_left_counts [[buffer(11)]],
    device uint *out_bins [[buffer(12)]],
    device uint *out_defaults [[buffer(13)]],
    device uint *out_valid [[buffer(14)]],
    constant uint &n_active_features [[buffer(15)]],
    constant uint &n_nodes [[buffer(16)]],
    constant float &gamma [[buffer(17)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= n_nodes) return;
    uint begin = gid * n_active_features;
    uint selected = begin;
    float best_gain = feature_gains[begin];
    for (uint feature = 1u; feature < n_active_features; ++feature) {
        uint candidate = begin + feature;
        float gain = feature_gains[candidate];
        if (gain > best_gain) {
            best_gain = gain;
            selected = candidate;
        }
    }
    uint active_feature = selected - begin;
    out_features[gid] = features[active_feature];
    out_gains[gid] = best_gain;
    out_left_gradients[gid] = feature_left_gradients[selected];
    out_left_hessians[gid] = feature_left_hessians[selected];
    out_left_counts[gid] = feature_left_counts[selected];
    out_bins[gid] = feature_bins[selected];
    out_defaults[gid] = feature_defaults[selected];
    out_valid[gid] = isfinite(best_gain) && best_gain > gamma ? 1u : 0u;
}

kernel void subtract_sibling_histograms(
    const device uint *parent_gradient_bits [[buffer(0)]],
    const device uint *parent_hessian_bits [[buffer(1)]],
    const device uint *parent_counts [[buffer(2)]],
    device uint *child_gradient_bits [[buffer(3)]],
    device uint *child_hessian_bits [[buffer(4)]],
    device uint *child_counts [[buffer(5)]],
    const device uint *parent_ids [[buffer(6)]],
    const device uchar *built_child [[buffer(7)]],
    constant uint &n_nodes [[buffer(8)]],
    constant uint &n_active_features [[buffer(9)]],
    constant uint &max_bins [[buffer(10)]],
    uint gid [[thread_position_in_grid]]) {
    uint histogram_width = n_active_features * max_bins;
    uint total = n_nodes * histogram_width;
    if (gid >= total) return;
    uint child = gid / histogram_width;
    if (built_child[child]) return;
    uint within = gid - child * histogram_width;
    uint sibling = child ^ 1u;
    uint parent_index = parent_ids[child] * histogram_width + within;
    uint sibling_index = sibling * histogram_width + within;
    float parent_gradient = as_type<float>(parent_gradient_bits[parent_index]);
    float sibling_gradient = as_type<float>(child_gradient_bits[sibling_index]);
    float parent_hessian = as_type<float>(parent_hessian_bits[parent_index]);
    float sibling_hessian = as_type<float>(child_hessian_bits[sibling_index]);
    child_gradient_bits[gid] = as_type<uint>(parent_gradient - sibling_gradient);
    child_hessian_bits[gid] = as_type<uint>(parent_hessian - sibling_hessian);
    child_counts[gid] = parent_counts[parent_index] - child_counts[sibling_index];
}

kernel void apply_splits(
    const device ushort *bins [[buffer(0)]],
    device uint *node_ids [[buffer(1)]],
    const device uint *split_features [[buffer(2)]],
    const device ushort *split_bins [[buffer(3)]],
    const device uchar *default_left [[buffer(4)]],
    const device int *left_ids [[buffer(5)]],
    const device int *right_ids [[buffer(6)]],
    constant uint &n_rows [[buffer(7)]],
    constant uint &n_features [[buffer(8)]],
    constant uint &n_nodes [[buffer(9)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= n_rows) return;
    uint node = node_ids[gid];
    if (node == kInactive || node >= n_nodes) return;
    int left = left_ids[node];
    if (left < 0) {
        node_ids[gid] = kInactive;
        return;
    }
    uint feature = split_features[node];
    uint bin = uint(bins[gid * n_features + feature]);
    bool go_left = bin == kMissing ? bool(default_left[node]) : bin <= uint(split_bins[node]);
    node_ids[gid] = go_left ? uint(left) : uint(right_ids[node]);
}

kernel void predict_tree(
    const device ushort *bins [[buffer(0)]],
    const device uint *split_features [[buffer(1)]],
    const device ushort *split_bins [[buffer(2)]],
    const device int *left_children [[buffer(3)]],
    const device int *right_children [[buffer(4)]],
    const device uint *flags [[buffer(5)]],
    const device float *leaf_values [[buffer(6)]],
    device float *output [[buffer(7)]],
    constant uint &n_rows [[buffer(8)]],
    constant uint &n_features [[buffer(9)]],
    constant uint &n_nodes [[buffer(10)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= n_rows) return;
    uint node = 0u;
    for (uint depth = 0u; depth < 128u; ++depth) {
        if (node >= n_nodes || (flags[node] & 1u)) break;
        uint feature = split_features[node];
        uint bin = uint(bins[gid * n_features + feature]);
        bool go_left = bin == kMissing ? bool(flags[node] & 2u) : bin <= uint(split_bins[node]);
        node = uint(go_left ? left_children[node] : right_children[node]);
    }
    output[gid] = node < n_nodes ? leaf_values[node] : 0.0f;
}

kernel void predict_ensemble(
    const device ushort *bins [[buffer(0)]],
    const device uint *tree_offsets [[buffer(1)]],
    const device uint *split_features [[buffer(2)]],
    const device ushort *split_bins [[buffer(3)]],
    const device int *left_children [[buffer(4)]],
    const device int *right_children [[buffer(5)]],
    const device uint *flags [[buffer(6)]],
    const device float *leaf_values [[buffer(7)]],
    device float *output [[buffer(8)]],
    constant uint &n_rows [[buffer(9)]],
    constant uint &n_features [[buffer(10)]],
    constant uint &n_trees [[buffer(11)]],
    constant float &base_score [[buffer(12)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= n_rows) return;
    float prediction = base_score;
    for (uint tree = 0u; tree < n_trees; ++tree) {
        uint begin = tree_offsets[tree];
        uint end = tree_offsets[tree + 1u];
        uint node = begin;
        for (uint depth = 0u; depth < 128u; ++depth) {
            if (node >= end || (flags[node] & 1u)) break;
            uint feature = split_features[node];
            uint bin = uint(bins[gid * n_features + feature]);
            bool go_left = bin == kMissing ? bool(flags[node] & 2u) : bin <= uint(split_bins[node]);
            node = uint(go_left ? left_children[node] : right_children[node]);
        }
        if (node < end) prediction += leaf_values[node];
    }
    output[gid] = prediction;
}
)METAL";

struct MBContext {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> quantize_pipeline;
    id<MTLComputePipelineState> reset_pipeline;
    id<MTLComputePipelineState> histogram_pipeline;
    id<MTLComputePipelineState> feature_split_pipeline;
    id<MTLComputePipelineState> node_split_pipeline;
    id<MTLComputePipelineState> subtraction_pipeline;
    id<MTLComputePipelineState> split_pipeline;
    id<MTLComputePipelineState> tree_predict_pipeline;
    id<MTLComputePipelineState> ensemble_predict_pipeline;
};

struct MBDataset {
    MBContext *context;
    uint32_t n_rows;
    uint32_t n_features;
    uint32_t max_bins;
    id<MTLBuffer> bins;
    id<MTLBuffer> gradients;
    id<MTLBuffer> hessians;
    id<MTLBuffer> node_ids;
    id<MTLBuffer> row_mask;
    id<MTLBuffer> histogram_gradients;
    id<MTLBuffer> histogram_hessians;
    id<MTLBuffer> histogram_counts;
    id<MTLBuffer> candidate_gains;
    id<MTLBuffer> candidate_left_gradients;
    id<MTLBuffer> candidate_left_hessians;
    id<MTLBuffer> candidate_left_counts;
    id<MTLBuffer> candidate_bins;
    id<MTLBuffer> candidate_defaults;
    id<MTLBuffer> output;
    size_t histogram_capacity = 0;
    size_t candidate_capacity = 0;
    uint32_t histogram_n_nodes = 0;
    uint32_t histogram_n_features = 0;
};

id<MTLComputePipelineState> make_pipeline(
    id<MTLDevice> device, id<MTLLibrary> library, NSString *name, NSError **error) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) {
        if (error) {
            *error = [NSError errorWithDomain:@"MetalBoost" code:1
                                     userInfo:@{NSLocalizedDescriptionKey:
                                         [NSString stringWithFormat:@"missing Metal kernel %@", name]}];
        }
        return nil;
    }
    return [device newComputePipelineStateWithFunction:function error:error];
}

bool command_succeeded(id<MTLCommandBuffer> command) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status == MTLCommandBufferStatusCompleted) return true;
    NSString *message = command.error.localizedDescription ?: @"unknown Metal command failure";
    set_error(message.UTF8String);
    return false;
}

void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
              size_t count) {
    if (count == 0) return;
    NSUInteger width = std::min<NSUInteger>(pipeline.maxTotalThreadsPerThreadgroup, 256u);
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

id<MTLBuffer> buffer_with_bytes(id<MTLDevice> device, const void *bytes, size_t length) {
    if (length == 0) length = 1;
    return [device newBufferWithBytes:bytes length:length options:MTLResourceStorageModeShared];
}

id<MTLBuffer> empty_buffer(id<MTLDevice> device, size_t length) {
    if (length == 0) length = 1;
    return [device newBufferWithLength:length options:MTLResourceStorageModeShared];
}

bool ensure_histogram_capacity(MBDataset *dataset, size_t entries) {
    if (entries <= dataset->histogram_capacity) return true;
    if (entries > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        set_error("histogram allocation overflow");
        return false;
    }
    size_t bytes = entries * sizeof(uint32_t);
    id<MTLDevice> device = dataset->context->device;
    dataset->histogram_gradients = empty_buffer(device, bytes);
    dataset->histogram_hessians = empty_buffer(device, bytes);
    dataset->histogram_counts = empty_buffer(device, bytes);
    if (!dataset->histogram_gradients || !dataset->histogram_hessians ||
        !dataset->histogram_counts) {
        set_error("Metal could not allocate histogram buffers");
        return false;
    }
    dataset->histogram_capacity = entries;
    return true;
}

bool ensure_candidate_capacity(MBDataset *dataset, size_t entries) {
    if (entries <= dataset->candidate_capacity) return true;
    size_t bytes = entries * sizeof(uint32_t);
    id<MTLDevice> device = dataset->context->device;
    dataset->candidate_gains = empty_buffer(device, bytes);
    dataset->candidate_left_gradients = empty_buffer(device, bytes);
    dataset->candidate_left_hessians = empty_buffer(device, bytes);
    dataset->candidate_left_counts = empty_buffer(device, bytes);
    dataset->candidate_bins = empty_buffer(device, bytes);
    dataset->candidate_defaults = empty_buffer(device, bytes);
    if (!dataset->candidate_gains || !dataset->candidate_left_gradients ||
        !dataset->candidate_left_hessians || !dataset->candidate_left_counts ||
        !dataset->candidate_bins || !dataset->candidate_defaults) {
        set_error("Metal could not allocate split candidate buffers");
        return false;
    }
    dataset->candidate_capacity = entries;
    return true;
}

bool ensure_output(MBDataset *dataset) {
    size_t bytes = size_t(dataset->n_rows) * sizeof(float);
    if (dataset->output && dataset->output.length >= bytes) return true;
    dataset->output = empty_buffer(dataset->context->device, bytes);
    if (!dataset->output) {
        set_error("Metal could not allocate prediction output");
        return false;
    }
    return true;
}

}  // namespace

extern "C" {

const char *mb_last_error() { return g_error.c_str(); }

void *mb_context_create() {
    @autoreleasepool {
        g_error.clear();
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            set_error("no Metal device is available");
            return nullptr;
        }
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        id<MTLLibrary> library = [device
            newLibraryWithSource:[NSString stringWithUTF8String:kMetalSource]
                         options:options error:&error];
        if (!library) {
            set_error(error.localizedDescription.UTF8String ?: "Metal shader compilation failed");
            return nullptr;
        }
        MBContext *context = new (std::nothrow) MBContext();
        if (!context) {
            set_error("failed to allocate Metal context");
            return nullptr;
        }
        context->device = device;
        context->queue = [device newCommandQueue];
        context->quantize_pipeline = make_pipeline(device, library, @"quantize_features", &error);
        context->reset_pipeline = make_pipeline(device, library, @"reset_nodes", &error);
        context->histogram_pipeline = make_pipeline(device, library, @"build_histograms", &error);
        context->feature_split_pipeline = make_pipeline(device, library, @"best_split_per_feature", &error);
        context->node_split_pipeline = make_pipeline(device, library, @"best_split_per_node", &error);
        context->subtraction_pipeline = make_pipeline(device, library, @"subtract_sibling_histograms", &error);
        context->split_pipeline = make_pipeline(device, library, @"apply_splits", &error);
        context->tree_predict_pipeline = make_pipeline(device, library, @"predict_tree", &error);
        context->ensemble_predict_pipeline = make_pipeline(device, library, @"predict_ensemble", &error);
        if (!context->queue || !context->quantize_pipeline || !context->reset_pipeline ||
            !context->histogram_pipeline ||
            !context->feature_split_pipeline || !context->node_split_pipeline ||
            !context->subtraction_pipeline ||
            !context->split_pipeline || !context->tree_predict_pipeline ||
            !context->ensemble_predict_pipeline) {
            set_error(error.localizedDescription.UTF8String ?: "failed to create Metal pipelines");
            delete context;
            return nullptr;
        }
        return context;
    }
}

void mb_context_destroy(void *raw_context) {
    delete static_cast<MBContext *>(raw_context);
}

const char *mb_context_device_name(void *raw_context) {
    MBContext *context = static_cast<MBContext *>(raw_context);
    return context ? context->device.name.UTF8String : "";
}

void *mb_dataset_create(void *raw_context, const uint16_t *bins,
                        uint32_t n_rows, uint32_t n_features, uint32_t max_bins) {
    @autoreleasepool {
        g_error.clear();
        MBContext *context = static_cast<MBContext *>(raw_context);
        if (!context || !bins || n_rows == 0 || n_features == 0 ||
            max_bins < 2 || max_bins >= 65535) {
            set_error("invalid Metal dataset arguments");
            return nullptr;
        }
        size_t entries = size_t(n_rows) * size_t(n_features);
        if (entries > std::numeric_limits<uint32_t>::max() ||
            entries > std::numeric_limits<size_t>::max() / sizeof(uint16_t)) {
            set_error("dataset is too large for 32-bit Metal grid indexing");
            return nullptr;
        }
        MBDataset *dataset = new (std::nothrow) MBDataset();
        if (!dataset) {
            set_error("failed to allocate Metal dataset");
            return nullptr;
        }
        dataset->context = context;
        dataset->n_rows = n_rows;
        dataset->n_features = n_features;
        dataset->max_bins = max_bins;
        id<MTLDevice> device = context->device;
        dataset->bins = buffer_with_bytes(device, bins, entries * sizeof(uint16_t));
        dataset->gradients = empty_buffer(device, size_t(n_rows) * sizeof(float));
        dataset->hessians = empty_buffer(device, size_t(n_rows) * sizeof(float));
        dataset->node_ids = empty_buffer(device, size_t(n_rows) * sizeof(uint32_t));
        dataset->row_mask = empty_buffer(device, size_t(n_rows));
        if (!dataset->bins || !dataset->gradients || !dataset->hessians ||
            !dataset->node_ids || !dataset->row_mask) {
            set_error("Metal could not allocate dataset buffers");
            delete dataset;
            return nullptr;
        }
        return dataset;
    }
}

void *mb_dataset_create_from_float(
    void *raw_context, const float *values, uint32_t n_rows, uint32_t n_features,
    uint32_t max_bins, const float *thresholds, uint32_t threshold_count,
    const uint32_t *threshold_offsets) {
    @autoreleasepool {
        g_error.clear();
        MBContext *context = static_cast<MBContext *>(raw_context);
        if (!context || !values || !threshold_offsets || n_rows == 0 || n_features == 0 ||
            max_bins < 2 || max_bins >= 65535 || (threshold_count && !thresholds)) {
            set_error("invalid float Metal dataset arguments");
            return nullptr;
        }
        size_t entries = size_t(n_rows) * size_t(n_features);
        if (entries > std::numeric_limits<uint32_t>::max()) {
            set_error("dataset is too large for 32-bit Metal grid indexing");
            return nullptr;
        }
        MBDataset *dataset = new (std::nothrow) MBDataset();
        if (!dataset) {
            set_error("failed to allocate Metal dataset");
            return nullptr;
        }
        dataset->context = context;
        dataset->n_rows = n_rows;
        dataset->n_features = n_features;
        dataset->max_bins = max_bins;
        id<MTLDevice> device = context->device;
        id<MTLBuffer> value_buffer = buffer_with_bytes(
            device, values, entries * sizeof(float));
        id<MTLBuffer> threshold_buffer = threshold_count
            ? buffer_with_bytes(device, thresholds, size_t(threshold_count) * sizeof(float))
            : empty_buffer(device, sizeof(float));
        id<MTLBuffer> offset_buffer = buffer_with_bytes(
            device, threshold_offsets, size_t(n_features + 1) * sizeof(uint32_t));
        dataset->bins = empty_buffer(device, entries * sizeof(uint16_t));
        dataset->gradients = empty_buffer(device, size_t(n_rows) * sizeof(float));
        dataset->hessians = empty_buffer(device, size_t(n_rows) * sizeof(float));
        dataset->node_ids = empty_buffer(device, size_t(n_rows) * sizeof(uint32_t));
        dataset->row_mask = empty_buffer(device, size_t(n_rows));
        if (!value_buffer || !threshold_buffer || !offset_buffer || !dataset->bins ||
            !dataset->gradients || !dataset->hessians || !dataset->node_ids ||
            !dataset->row_mask) {
            set_error("Metal could not allocate float dataset buffers");
            delete dataset;
            return nullptr;
        }
        id<MTLCommandBuffer> command = [context->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:context->quantize_pipeline];
        [encoder setBuffer:value_buffer offset:0 atIndex:0];
        [encoder setBuffer:threshold_buffer offset:0 atIndex:1];
        [encoder setBuffer:offset_buffer offset:0 atIndex:2];
        [encoder setBuffer:dataset->bins offset:0 atIndex:3];
        [encoder setBytes:&n_rows length:4 atIndex:4];
        [encoder setBytes:&n_features length:4 atIndex:5];
        dispatch(encoder, context->quantize_pipeline, entries);
        [encoder endEncoding];
        if (!command_succeeded(command)) {
            delete dataset;
            return nullptr;
        }
        return dataset;
    }
}

void mb_dataset_destroy(void *raw_dataset) {
    delete static_cast<MBDataset *>(raw_dataset);
}

int mb_dataset_set_gradients(void *raw_dataset, const float *gradients,
                             const float *hessians) {
    MBDataset *dataset = static_cast<MBDataset *>(raw_dataset);
    if (!dataset || !gradients || !hessians) {
        set_error("invalid gradient arguments");
        return 0;
    }
    size_t bytes = size_t(dataset->n_rows) * sizeof(float);
    std::memcpy(dataset->gradients.contents, gradients, bytes);
    std::memcpy(dataset->hessians.contents, hessians, bytes);
    return 1;
}

int mb_dataset_reset_nodes(void *raw_dataset, const uint8_t *row_mask) {
    @autoreleasepool {
        MBDataset *dataset = static_cast<MBDataset *>(raw_dataset);
        if (!dataset) {
            set_error("invalid dataset");
            return 0;
        }
        uint32_t has_mask = row_mask ? 1u : 0u;
        if (row_mask) std::memcpy(dataset->row_mask.contents, row_mask, dataset->n_rows);
        id<MTLCommandBuffer> command = [dataset->context->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:dataset->context->reset_pipeline];
        [encoder setBuffer:dataset->node_ids offset:0 atIndex:0];
        [encoder setBuffer:dataset->row_mask offset:0 atIndex:1];
        [encoder setBytes:&dataset->n_rows length:sizeof(uint32_t) atIndex:2];
        [encoder setBytes:&has_mask length:sizeof(uint32_t) atIndex:3];
        dispatch(encoder, dataset->context->reset_pipeline, dataset->n_rows);
        [encoder endEncoding];
        return command_succeeded(command) ? 1 : 0;
    }
}

int mb_dataset_build_histogram(void *raw_dataset, const uint32_t *features,
                               uint32_t n_active_features, uint32_t n_nodes,
                               float *out_gradients, float *out_hessians,
                               uint32_t *out_counts) {
    @autoreleasepool {
        MBDataset *dataset = static_cast<MBDataset *>(raw_dataset);
        if (!dataset || !features || !out_gradients || !out_hessians || !out_counts ||
            n_active_features == 0 || n_nodes == 0) {
            set_error("invalid histogram arguments");
            return 0;
        }
        size_t entries = size_t(n_nodes) * size_t(n_active_features) * dataset->max_bins;
        if (entries > std::numeric_limits<uint32_t>::max() ||
            size_t(dataset->n_rows) * n_active_features > std::numeric_limits<uint32_t>::max()) {
            set_error("histogram is too large for 32-bit Metal grid indexing");
            return 0;
        }
        if (!ensure_histogram_capacity(dataset, entries)) return 0;
        id<MTLDevice> device = dataset->context->device;
        id<MTLBuffer> feature_buffer = buffer_with_bytes(
            device, features, size_t(n_active_features) * sizeof(uint32_t));
        if (!feature_buffer) {
            set_error("Metal could not allocate feature index buffer");
            return 0;
        }
        size_t bytes = entries * sizeof(uint32_t);
        id<MTLCommandBuffer> command = [dataset->context->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        [blit fillBuffer:dataset->histogram_gradients range:NSMakeRange(0, bytes) value:0];
        [blit fillBuffer:dataset->histogram_hessians range:NSMakeRange(0, bytes) value:0];
        [blit fillBuffer:dataset->histogram_counts range:NSMakeRange(0, bytes) value:0];
        [blit endEncoding];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:dataset->context->histogram_pipeline];
        [encoder setBuffer:dataset->bins offset:0 atIndex:0];
        [encoder setBuffer:dataset->gradients offset:0 atIndex:1];
        [encoder setBuffer:dataset->hessians offset:0 atIndex:2];
        [encoder setBuffer:dataset->node_ids offset:0 atIndex:3];
        [encoder setBuffer:feature_buffer offset:0 atIndex:4];
        [encoder setBuffer:dataset->histogram_gradients offset:0 atIndex:5];
        [encoder setBuffer:dataset->histogram_hessians offset:0 atIndex:6];
        [encoder setBuffer:dataset->histogram_counts offset:0 atIndex:7];
        [encoder setBytes:&dataset->n_rows length:sizeof(uint32_t) atIndex:8];
        [encoder setBytes:&dataset->n_features length:sizeof(uint32_t) atIndex:9];
        [encoder setBytes:&n_active_features length:sizeof(uint32_t) atIndex:10];
        [encoder setBytes:&n_nodes length:sizeof(uint32_t) atIndex:11];
        [encoder setBytes:&dataset->max_bins length:sizeof(uint32_t) atIndex:12];
        uint32_t use_node_map = 0u;
        [encoder setBuffer:feature_buffer offset:0 atIndex:13];
        [encoder setBytes:&use_node_map length:sizeof(uint32_t) atIndex:14];
        size_t work_items = size_t(dataset->n_rows) * n_active_features;
        dispatch(encoder, dataset->context->histogram_pipeline, work_items);
        [encoder endEncoding];
        if (!command_succeeded(command)) return 0;
        std::memcpy(out_gradients, dataset->histogram_gradients.contents, bytes);
        std::memcpy(out_hessians, dataset->histogram_hessians.contents, bytes);
        std::memcpy(out_counts, dataset->histogram_counts.contents, bytes);
        return 1;
    }
}

int mb_dataset_build_best_splits(
    void *raw_dataset, const uint32_t *features, uint32_t n_active_features,
    uint32_t n_nodes, const uint32_t *parent_ids, const uint8_t *build_flags,
    const float *node_gradients, const float *node_hessians,
    const uint32_t *node_counts, float lambda, float alpha,
    float min_child_weight, float gamma, uint32_t *out_features,
    uint32_t *out_bins, uint32_t *out_defaults, float *out_gains,
    float *out_left_gradients, float *out_left_hessians,
    uint32_t *out_left_counts, uint32_t *out_valid) {
    @autoreleasepool {
        MBDataset *dataset = static_cast<MBDataset *>(raw_dataset);
        bool use_subtraction = parent_ids && build_flags;
        if (!dataset || !features || n_active_features == 0 || n_nodes == 0 ||
            bool(parent_ids) != bool(build_flags) ||
            !node_gradients || !node_hessians || !node_counts || !out_features ||
            !out_bins || !out_defaults || !out_gains || !out_left_gradients ||
            !out_left_hessians || !out_left_counts || !out_valid) {
            set_error("invalid best-split arguments");
            return 0;
        }
        size_t histogram_entries =
            size_t(n_nodes) * size_t(n_active_features) * dataset->max_bins;
        size_t candidate_entries = size_t(n_nodes) * n_active_features;
        if (histogram_entries > std::numeric_limits<uint32_t>::max() ||
            size_t(dataset->n_rows) * n_active_features > std::numeric_limits<uint32_t>::max()) {
            set_error("histogram is too large for 32-bit Metal grid indexing");
            return 0;
        }
        if (!ensure_candidate_capacity(dataset, candidate_entries)) return 0;
        id<MTLDevice> device = dataset->context->device;
        size_t histogram_bytes = histogram_entries * sizeof(uint32_t);
        id<MTLBuffer> previous_gradients = dataset->histogram_gradients;
        id<MTLBuffer> previous_hessians = dataset->histogram_hessians;
        id<MTLBuffer> previous_counts = dataset->histogram_counts;
        id<MTLBuffer> working_gradients;
        id<MTLBuffer> working_hessians;
        id<MTLBuffer> working_counts;
        if (use_subtraction) {
            if (!previous_gradients || dataset->histogram_n_features != n_active_features) {
                set_error("histogram subtraction state is unavailable or incompatible");
                return 0;
            }
            for (uint32_t child = 0; child < n_nodes; ++child) {
                if (parent_ids[child] >= dataset->histogram_n_nodes ||
                    (child ^ 1u) >= n_nodes || parent_ids[child] != parent_ids[child ^ 1u]) {
                    set_error("invalid sibling mapping for histogram subtraction");
                    return 0;
                }
            }
            working_gradients = empty_buffer(device, histogram_bytes);
            working_hessians = empty_buffer(device, histogram_bytes);
            working_counts = empty_buffer(device, histogram_bytes);
        } else {
            if (!ensure_histogram_capacity(dataset, histogram_entries)) return 0;
            working_gradients = dataset->histogram_gradients;
            working_hessians = dataset->histogram_hessians;
            working_counts = dataset->histogram_counts;
        }
        if (!working_gradients || !working_hessians || !working_counts) {
            set_error("Metal could not allocate working histogram buffers");
            return 0;
        }
        id<MTLBuffer> feature_buffer = buffer_with_bytes(
            device, features, size_t(n_active_features) * sizeof(uint32_t));
        std::vector<uint32_t> node_map_values(n_nodes);
        for (uint32_t node = 0; node < n_nodes; ++node) {
            node_map_values[node] = !use_subtraction || build_flags[node]
                ? node : std::numeric_limits<uint32_t>::max();
        }
        id<MTLBuffer> node_map_buffer = buffer_with_bytes(
            device, node_map_values.data(), size_t(n_nodes) * sizeof(uint32_t));
        id<MTLBuffer> parent_buffer = use_subtraction
            ? buffer_with_bytes(device, parent_ids, size_t(n_nodes) * sizeof(uint32_t))
            : nil;
        id<MTLBuffer> build_flag_buffer = use_subtraction
            ? buffer_with_bytes(device, build_flags, size_t(n_nodes)) : nil;
        id<MTLBuffer> node_gradient_buffer = buffer_with_bytes(
            device, node_gradients, size_t(n_nodes) * sizeof(float));
        id<MTLBuffer> node_hessian_buffer = buffer_with_bytes(
            device, node_hessians, size_t(n_nodes) * sizeof(float));
        id<MTLBuffer> node_count_buffer = buffer_with_bytes(
            device, node_counts, size_t(n_nodes) * sizeof(uint32_t));
        size_t node_bytes = size_t(n_nodes) * sizeof(uint32_t);
        id<MTLBuffer> result_features = empty_buffer(device, node_bytes);
        id<MTLBuffer> result_bins = empty_buffer(device, node_bytes);
        id<MTLBuffer> result_defaults = empty_buffer(device, node_bytes);
        id<MTLBuffer> result_gains = empty_buffer(device, node_bytes);
        id<MTLBuffer> result_left_gradients = empty_buffer(device, node_bytes);
        id<MTLBuffer> result_left_hessians = empty_buffer(device, node_bytes);
        id<MTLBuffer> result_left_counts = empty_buffer(device, node_bytes);
        id<MTLBuffer> result_valid = empty_buffer(device, node_bytes);
        if (!feature_buffer || !node_map_buffer ||
            (use_subtraction && (!parent_buffer || !build_flag_buffer)) ||
            !node_gradient_buffer || !node_hessian_buffer ||
            !node_count_buffer || !result_features || !result_bins || !result_defaults ||
            !result_gains || !result_left_gradients || !result_left_hessians ||
            !result_left_counts || !result_valid) {
            set_error("Metal could not allocate best-split buffers");
            return 0;
        }
        id<MTLCommandBuffer> command = [dataset->context->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        [blit fillBuffer:working_gradients range:NSMakeRange(0, histogram_bytes) value:0];
        [blit fillBuffer:working_hessians range:NSMakeRange(0, histogram_bytes) value:0];
        [blit fillBuffer:working_counts range:NSMakeRange(0, histogram_bytes) value:0];
        [blit endEncoding];

        id<MTLComputeCommandEncoder> histogram_encoder = [command computeCommandEncoder];
        [histogram_encoder setComputePipelineState:dataset->context->histogram_pipeline];
        [histogram_encoder setBuffer:dataset->bins offset:0 atIndex:0];
        [histogram_encoder setBuffer:dataset->gradients offset:0 atIndex:1];
        [histogram_encoder setBuffer:dataset->hessians offset:0 atIndex:2];
        [histogram_encoder setBuffer:dataset->node_ids offset:0 atIndex:3];
        [histogram_encoder setBuffer:feature_buffer offset:0 atIndex:4];
        [histogram_encoder setBuffer:working_gradients offset:0 atIndex:5];
        [histogram_encoder setBuffer:working_hessians offset:0 atIndex:6];
        [histogram_encoder setBuffer:working_counts offset:0 atIndex:7];
        [histogram_encoder setBytes:&dataset->n_rows length:4 atIndex:8];
        [histogram_encoder setBytes:&dataset->n_features length:4 atIndex:9];
        [histogram_encoder setBytes:&n_active_features length:4 atIndex:10];
        [histogram_encoder setBytes:&n_nodes length:4 atIndex:11];
        [histogram_encoder setBytes:&dataset->max_bins length:4 atIndex:12];
        uint32_t use_node_map = use_subtraction ? 1u : 0u;
        [histogram_encoder setBuffer:node_map_buffer offset:0 atIndex:13];
        [histogram_encoder setBytes:&use_node_map length:4 atIndex:14];
        dispatch(histogram_encoder, dataset->context->histogram_pipeline,
                 size_t(dataset->n_rows) * n_active_features);
        [histogram_encoder endEncoding];

        if (use_subtraction) {
            id<MTLComputeCommandEncoder> subtraction_encoder = [command computeCommandEncoder];
            [subtraction_encoder setComputePipelineState:dataset->context->subtraction_pipeline];
            [subtraction_encoder setBuffer:previous_gradients offset:0 atIndex:0];
            [subtraction_encoder setBuffer:previous_hessians offset:0 atIndex:1];
            [subtraction_encoder setBuffer:previous_counts offset:0 atIndex:2];
            [subtraction_encoder setBuffer:working_gradients offset:0 atIndex:3];
            [subtraction_encoder setBuffer:working_hessians offset:0 atIndex:4];
            [subtraction_encoder setBuffer:working_counts offset:0 atIndex:5];
            [subtraction_encoder setBuffer:parent_buffer offset:0 atIndex:6];
            [subtraction_encoder setBuffer:build_flag_buffer offset:0 atIndex:7];
            [subtraction_encoder setBytes:&n_nodes length:4 atIndex:8];
            [subtraction_encoder setBytes:&n_active_features length:4 atIndex:9];
            [subtraction_encoder setBytes:&dataset->max_bins length:4 atIndex:10];
            dispatch(subtraction_encoder, dataset->context->subtraction_pipeline, histogram_entries);
            [subtraction_encoder endEncoding];
        }

        id<MTLComputeCommandEncoder> feature_encoder = [command computeCommandEncoder];
        [feature_encoder setComputePipelineState:dataset->context->feature_split_pipeline];
        [feature_encoder setBuffer:working_gradients offset:0 atIndex:0];
        [feature_encoder setBuffer:working_hessians offset:0 atIndex:1];
        [feature_encoder setBuffer:working_counts offset:0 atIndex:2];
        [feature_encoder setBuffer:node_gradient_buffer offset:0 atIndex:3];
        [feature_encoder setBuffer:node_hessian_buffer offset:0 atIndex:4];
        [feature_encoder setBuffer:node_count_buffer offset:0 atIndex:5];
        [feature_encoder setBuffer:dataset->candidate_gains offset:0 atIndex:6];
        [feature_encoder setBuffer:dataset->candidate_left_gradients offset:0 atIndex:7];
        [feature_encoder setBuffer:dataset->candidate_left_hessians offset:0 atIndex:8];
        [feature_encoder setBuffer:dataset->candidate_left_counts offset:0 atIndex:9];
        [feature_encoder setBuffer:dataset->candidate_bins offset:0 atIndex:10];
        [feature_encoder setBuffer:dataset->candidate_defaults offset:0 atIndex:11];
        [feature_encoder setBytes:&n_active_features length:4 atIndex:12];
        [feature_encoder setBytes:&n_nodes length:4 atIndex:13];
        [feature_encoder setBytes:&dataset->max_bins length:4 atIndex:14];
        [feature_encoder setBytes:&lambda length:4 atIndex:15];
        [feature_encoder setBytes:&alpha length:4 atIndex:16];
        [feature_encoder setBytes:&min_child_weight length:4 atIndex:17];
        dispatch(feature_encoder, dataset->context->feature_split_pipeline, candidate_entries);
        [feature_encoder endEncoding];

        id<MTLComputeCommandEncoder> node_encoder = [command computeCommandEncoder];
        [node_encoder setComputePipelineState:dataset->context->node_split_pipeline];
        [node_encoder setBuffer:feature_buffer offset:0 atIndex:0];
        [node_encoder setBuffer:dataset->candidate_gains offset:0 atIndex:1];
        [node_encoder setBuffer:dataset->candidate_left_gradients offset:0 atIndex:2];
        [node_encoder setBuffer:dataset->candidate_left_hessians offset:0 atIndex:3];
        [node_encoder setBuffer:dataset->candidate_left_counts offset:0 atIndex:4];
        [node_encoder setBuffer:dataset->candidate_bins offset:0 atIndex:5];
        [node_encoder setBuffer:dataset->candidate_defaults offset:0 atIndex:6];
        [node_encoder setBuffer:result_features offset:0 atIndex:7];
        [node_encoder setBuffer:result_gains offset:0 atIndex:8];
        [node_encoder setBuffer:result_left_gradients offset:0 atIndex:9];
        [node_encoder setBuffer:result_left_hessians offset:0 atIndex:10];
        [node_encoder setBuffer:result_left_counts offset:0 atIndex:11];
        [node_encoder setBuffer:result_bins offset:0 atIndex:12];
        [node_encoder setBuffer:result_defaults offset:0 atIndex:13];
        [node_encoder setBuffer:result_valid offset:0 atIndex:14];
        [node_encoder setBytes:&n_active_features length:4 atIndex:15];
        [node_encoder setBytes:&n_nodes length:4 atIndex:16];
        [node_encoder setBytes:&gamma length:4 atIndex:17];
        dispatch(node_encoder, dataset->context->node_split_pipeline, n_nodes);
        [node_encoder endEncoding];
        if (!command_succeeded(command)) return 0;
        dataset->histogram_gradients = working_gradients;
        dataset->histogram_hessians = working_hessians;
        dataset->histogram_counts = working_counts;
        dataset->histogram_capacity = histogram_entries;
        dataset->histogram_n_nodes = n_nodes;
        dataset->histogram_n_features = n_active_features;
        std::memcpy(out_features, result_features.contents, node_bytes);
        std::memcpy(out_bins, result_bins.contents, node_bytes);
        std::memcpy(out_defaults, result_defaults.contents, node_bytes);
        std::memcpy(out_gains, result_gains.contents, node_bytes);
        std::memcpy(out_left_gradients, result_left_gradients.contents, node_bytes);
        std::memcpy(out_left_hessians, result_left_hessians.contents, node_bytes);
        std::memcpy(out_left_counts, result_left_counts.contents, node_bytes);
        std::memcpy(out_valid, result_valid.contents, node_bytes);
        return 1;
    }
}

int mb_dataset_apply_splits(void *raw_dataset, uint32_t n_nodes,
                            const uint32_t *split_features, const uint16_t *split_bins,
                            const uint8_t *default_left, const int32_t *left_ids,
                            const int32_t *right_ids) {
    @autoreleasepool {
        MBDataset *dataset = static_cast<MBDataset *>(raw_dataset);
        if (!dataset || n_nodes == 0 || !split_features || !split_bins ||
            !default_left || !left_ids || !right_ids) {
            set_error("invalid split arguments");
            return 0;
        }
        id<MTLDevice> device = dataset->context->device;
        id<MTLBuffer> feature_buffer = buffer_with_bytes(device, split_features, size_t(n_nodes) * 4);
        id<MTLBuffer> bin_buffer = buffer_with_bytes(device, split_bins, size_t(n_nodes) * 2);
        id<MTLBuffer> default_buffer = buffer_with_bytes(device, default_left, size_t(n_nodes));
        id<MTLBuffer> left_buffer = buffer_with_bytes(device, left_ids, size_t(n_nodes) * 4);
        id<MTLBuffer> right_buffer = buffer_with_bytes(device, right_ids, size_t(n_nodes) * 4);
        if (!feature_buffer || !bin_buffer || !default_buffer || !left_buffer || !right_buffer) {
            set_error("Metal could not allocate split buffers");
            return 0;
        }
        id<MTLCommandBuffer> command = [dataset->context->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:dataset->context->split_pipeline];
        [encoder setBuffer:dataset->bins offset:0 atIndex:0];
        [encoder setBuffer:dataset->node_ids offset:0 atIndex:1];
        [encoder setBuffer:feature_buffer offset:0 atIndex:2];
        [encoder setBuffer:bin_buffer offset:0 atIndex:3];
        [encoder setBuffer:default_buffer offset:0 atIndex:4];
        [encoder setBuffer:left_buffer offset:0 atIndex:5];
        [encoder setBuffer:right_buffer offset:0 atIndex:6];
        [encoder setBytes:&dataset->n_rows length:sizeof(uint32_t) atIndex:7];
        [encoder setBytes:&dataset->n_features length:sizeof(uint32_t) atIndex:8];
        [encoder setBytes:&n_nodes length:sizeof(uint32_t) atIndex:9];
        dispatch(encoder, dataset->context->split_pipeline, dataset->n_rows);
        [encoder endEncoding];
        return command_succeeded(command) ? 1 : 0;
    }
}

int mb_dataset_predict_tree(void *raw_dataset, uint32_t n_nodes,
                            const uint32_t *split_features, const uint16_t *split_bins,
                            const int32_t *left_children, const int32_t *right_children,
                            const uint32_t *flags, const float *leaf_values, float *output) {
    @autoreleasepool {
        MBDataset *dataset = static_cast<MBDataset *>(raw_dataset);
        if (!dataset || n_nodes == 0 || !split_features || !split_bins || !left_children ||
            !right_children || !flags || !leaf_values || !output || !ensure_output(dataset)) {
            set_error("invalid tree prediction arguments");
            return 0;
        }
        id<MTLDevice> device = dataset->context->device;
        id<MTLBuffer> feature_buffer = buffer_with_bytes(device, split_features, size_t(n_nodes) * 4);
        id<MTLBuffer> bin_buffer = buffer_with_bytes(device, split_bins, size_t(n_nodes) * 2);
        id<MTLBuffer> left_buffer = buffer_with_bytes(device, left_children, size_t(n_nodes) * 4);
        id<MTLBuffer> right_buffer = buffer_with_bytes(device, right_children, size_t(n_nodes) * 4);
        id<MTLBuffer> flag_buffer = buffer_with_bytes(device, flags, size_t(n_nodes) * 4);
        id<MTLBuffer> leaf_buffer = buffer_with_bytes(device, leaf_values, size_t(n_nodes) * 4);
        if (!feature_buffer || !bin_buffer || !left_buffer || !right_buffer ||
            !flag_buffer || !leaf_buffer) {
            set_error("Metal could not allocate tree buffers");
            return 0;
        }
        id<MTLCommandBuffer> command = [dataset->context->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:dataset->context->tree_predict_pipeline];
        [encoder setBuffer:dataset->bins offset:0 atIndex:0];
        [encoder setBuffer:feature_buffer offset:0 atIndex:1];
        [encoder setBuffer:bin_buffer offset:0 atIndex:2];
        [encoder setBuffer:left_buffer offset:0 atIndex:3];
        [encoder setBuffer:right_buffer offset:0 atIndex:4];
        [encoder setBuffer:flag_buffer offset:0 atIndex:5];
        [encoder setBuffer:leaf_buffer offset:0 atIndex:6];
        [encoder setBuffer:dataset->output offset:0 atIndex:7];
        [encoder setBytes:&dataset->n_rows length:sizeof(uint32_t) atIndex:8];
        [encoder setBytes:&dataset->n_features length:sizeof(uint32_t) atIndex:9];
        [encoder setBytes:&n_nodes length:sizeof(uint32_t) atIndex:10];
        dispatch(encoder, dataset->context->tree_predict_pipeline, dataset->n_rows);
        [encoder endEncoding];
        if (!command_succeeded(command)) return 0;
        std::memcpy(output, dataset->output.contents, size_t(dataset->n_rows) * sizeof(float));
        return 1;
    }
}

int mb_dataset_predict_ensemble(
    void *raw_dataset, uint32_t n_trees, uint32_t n_nodes, const uint32_t *tree_offsets,
    const uint32_t *split_features, const uint16_t *split_bins,
    const int32_t *left_children, const int32_t *right_children,
    const uint32_t *flags, const float *leaf_values, float base_score, float *output) {
    @autoreleasepool {
        MBDataset *dataset = static_cast<MBDataset *>(raw_dataset);
        if (!dataset || !tree_offsets || !output || !ensure_output(dataset)) {
            set_error("invalid ensemble prediction arguments");
            return 0;
        }
        if (n_trees == 0) {
            std::fill_n(output, dataset->n_rows, base_score);
            return 1;
        }
        if (n_nodes == 0 || !split_features || !split_bins || !left_children ||
            !right_children || !flags || !leaf_values) {
            set_error("invalid non-empty ensemble buffers");
            return 0;
        }
        id<MTLDevice> device = dataset->context->device;
        id<MTLBuffer> offset_buffer = buffer_with_bytes(device, tree_offsets, size_t(n_trees + 1) * 4);
        id<MTLBuffer> feature_buffer = buffer_with_bytes(device, split_features, size_t(n_nodes) * 4);
        id<MTLBuffer> bin_buffer = buffer_with_bytes(device, split_bins, size_t(n_nodes) * 2);
        id<MTLBuffer> left_buffer = buffer_with_bytes(device, left_children, size_t(n_nodes) * 4);
        id<MTLBuffer> right_buffer = buffer_with_bytes(device, right_children, size_t(n_nodes) * 4);
        id<MTLBuffer> flag_buffer = buffer_with_bytes(device, flags, size_t(n_nodes) * 4);
        id<MTLBuffer> leaf_buffer = buffer_with_bytes(device, leaf_values, size_t(n_nodes) * 4);
        if (!offset_buffer || !feature_buffer || !bin_buffer || !left_buffer ||
            !right_buffer || !flag_buffer || !leaf_buffer) {
            set_error("Metal could not allocate ensemble buffers");
            return 0;
        }
        id<MTLCommandBuffer> command = [dataset->context->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:dataset->context->ensemble_predict_pipeline];
        [encoder setBuffer:dataset->bins offset:0 atIndex:0];
        [encoder setBuffer:offset_buffer offset:0 atIndex:1];
        [encoder setBuffer:feature_buffer offset:0 atIndex:2];
        [encoder setBuffer:bin_buffer offset:0 atIndex:3];
        [encoder setBuffer:left_buffer offset:0 atIndex:4];
        [encoder setBuffer:right_buffer offset:0 atIndex:5];
        [encoder setBuffer:flag_buffer offset:0 atIndex:6];
        [encoder setBuffer:leaf_buffer offset:0 atIndex:7];
        [encoder setBuffer:dataset->output offset:0 atIndex:8];
        [encoder setBytes:&dataset->n_rows length:sizeof(uint32_t) atIndex:9];
        [encoder setBytes:&dataset->n_features length:sizeof(uint32_t) atIndex:10];
        [encoder setBytes:&n_trees length:sizeof(uint32_t) atIndex:11];
        [encoder setBytes:&base_score length:sizeof(float) atIndex:12];
        dispatch(encoder, dataset->context->ensemble_predict_pipeline, dataset->n_rows);
        [encoder endEncoding];
        if (!command_succeeded(command)) return 0;
        std::memcpy(output, dataset->output.contents, size_t(dataset->n_rows) * sizeof(float));
        return 1;
    }
}

}  // extern "C"
