#include "qcar2_object_detection/tensorrt_engine.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace qcar2_object_detection
{

namespace
{

void check_cuda(cudaError_t status, const std::string & op)
{
  if (status != cudaSuccess) {
    throw std::runtime_error(op + " failed: " + cudaGetErrorString(status));
  }
}

}  // namespace

void TensorRTEngine::TrtLogger::log(Severity severity, const char * msg) noexcept
{
  if (severity <= Severity::kWARNING) {
    (void)msg;
  }
}

void TensorRTEngine::RuntimeDeleter::operator()(nvinfer1::IRuntime * ptr) const
{
  if (ptr != nullptr) {
    ptr->destroy();
  }
}

void TensorRTEngine::EngineDeleter::operator()(nvinfer1::ICudaEngine * ptr) const
{
  if (ptr != nullptr) {
    ptr->destroy();
  }
}

void TensorRTEngine::ContextDeleter::operator()(nvinfer1::IExecutionContext * ptr) const
{
  if (ptr != nullptr) {
    ptr->destroy();
  }
}

TensorRTEngine::TensorRTEngine(
  const std::string & engine_path,
  float conf_threshold,
  std::vector<std::string> class_names)
: conf_threshold_(conf_threshold),
  class_names_(std::move(class_names)),
  input_index_(-1),
  output_index_(-1),
  infer_h_(640),
  infer_w_(640),
  d_input_(nullptr),
  d_output_(nullptr)
{
  std::ifstream stream(engine_path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("Failed to open TensorRT engine: " + engine_path);
  }

  const std::vector<std::uint8_t> engine_data(
    std::istreambuf_iterator<char>(stream),
    std::istreambuf_iterator<char>());
  if (engine_data.empty()) {
    throw std::runtime_error("TensorRT engine is empty: " + engine_path);
  }

  runtime_.reset(nvinfer1::createInferRuntime(logger_));
  if (!runtime_) {
    throw std::runtime_error("Failed to create TensorRT runtime");
  }

  engine_.reset(
    runtime_->deserializeCudaEngine(
      engine_data.data(),
      engine_data.size()));
  if (!engine_) {
    throw std::runtime_error("Failed to deserialize TensorRT engine: " + engine_path);
  }

  context_.reset(engine_->createExecutionContext());
  if (!context_) {
    throw std::runtime_error("Failed to create TensorRT execution context");
  }

  for (int i = 0; i < engine_->getNbBindings(); ++i) {
    if (engine_->bindingIsInput(i)) {
      input_index_ = i;
    } else {
      output_index_ = i;
    }
  }

  if (input_index_ < 0 || output_index_ < 0) {
    throw std::runtime_error("Failed to identify TensorRT input/output bindings");
  }

  const auto opt_dims = engine_->getProfileDimensions(
    input_index_, 0, nvinfer1::OptProfileSelector::kOPT);
  if (opt_dims.nbDims == 4) {
    infer_h_ = opt_dims.d[2];
    infer_w_ = opt_dims.d[3];
  }

  const auto max_dims = engine_->getProfileDimensions(
    input_index_, 0, nvinfer1::OptProfileSelector::kMAX);
  check_cuda(
    cudaMalloc(&d_input_, volume(max_dims) * sizeof(float)),
    "cudaMalloc(input)");

  if (!context_->setBindingDimensions(input_index_, max_dims)) {
    throw std::runtime_error("Failed to set max TensorRT input dimensions");
  }
  const auto output_dims = context_->getBindingDimensions(output_index_);
  check_cuda(
    cudaMalloc(&d_output_, volume(output_dims) * sizeof(float)),
    "cudaMalloc(output)");
}

TensorRTEngine::~TensorRTEngine()
{
  if (d_input_ != nullptr) {
    cudaFree(d_input_);
  }
  if (d_output_ != nullptr) {
    cudaFree(d_output_);
  }
}

cv::Mat TensorRTEngine::preprocess(const cv::Mat & bgr_image) const
{
  cv::Mat resized;
  cv::resize(bgr_image, resized, cv::Size(infer_w_, infer_h_));
  cv::Mat rgb;
  cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
  rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

  std::vector<cv::Mat> channels;
  cv::split(rgb, channels);
  cv::Mat input(1, 3 * infer_h_ * infer_w_, CV_32F);
  float * data = input.ptr<float>();
  const int plane_size = infer_h_ * infer_w_;
  for (int c = 0; c < 3; ++c) {
    std::memcpy(
      data + c * plane_size,
      channels[static_cast<std::size_t>(c)].ptr<float>(),
      static_cast<std::size_t>(plane_size) * sizeof(float));
  }
  return input;
}

std::vector<Detection> TensorRTEngine::infer(const cv::Mat & bgr_image)
{
  const int orig_h = bgr_image.rows;
  const int orig_w = bgr_image.cols;
  cv::Mat input = preprocess(bgr_image);

  const nvinfer1::Dims4 dims(1, 3, infer_h_, infer_w_);
  if (!context_->setBindingDimensions(input_index_, dims)) {
    throw std::runtime_error("Failed to set TensorRT inference dimensions");
  }

  check_cuda(
    cudaMemcpy(
      d_input_,
      input.ptr<float>(),
      static_cast<std::size_t>(input.total()) * sizeof(float),
      cudaMemcpyHostToDevice),
    "cudaMemcpy(input)");

  std::vector<void *> bindings(static_cast<std::size_t>(engine_->getNbBindings()), nullptr);
  bindings[static_cast<std::size_t>(input_index_)] = d_input_;
  bindings[static_cast<std::size_t>(output_index_)] = d_output_;
  if (!context_->executeV2(bindings.data())) {
    throw std::runtime_error("TensorRT executeV2 failed");
  }

  const auto output_dims = context_->getBindingDimensions(output_index_);
  std::vector<float> output(volume(output_dims), 0.0F);
  check_cuda(
    cudaMemcpy(
      output.data(),
      d_output_,
      output.size() * sizeof(float),
      cudaMemcpyDeviceToHost),
    "cudaMemcpy(output)");

  return parse_output(output, output_dims, orig_w, orig_h);
}

std::vector<Detection> TensorRTEngine::parse_output(
  const std::vector<float> & output,
  const nvinfer1::Dims & output_dims,
  int orig_w,
  int orig_h) const
{
  int num_dets = 0;
  int stride = 0;

  if (output_dims.nbDims == 3) {
    num_dets = output_dims.d[1];
    stride = output_dims.d[2];
  } else if (output_dims.nbDims == 2) {
    num_dets = output_dims.d[0];
    stride = output_dims.d[1];
  } else {
    return {};
  }

  if (stride < 6 || num_dets <= 0) {
    return {};
  }

  const float scale_x = static_cast<float>(orig_w) / static_cast<float>(infer_w_);
  const float scale_y = static_cast<float>(orig_h) / static_cast<float>(infer_h_);

  std::vector<Detection> detections;
  detections.reserve(static_cast<std::size_t>(num_dets));

  for (int i = 0; i < num_dets; ++i) {
    const std::size_t offset = static_cast<std::size_t>(i) * static_cast<std::size_t>(stride);
    const float conf = output[offset + 4];
    if (conf < conf_threshold_) {
      continue;
    }

    Detection det{};
    det.cx = output[offset + 0] * scale_x;
    det.cy = output[offset + 1] * scale_y;
    det.w = output[offset + 2] * scale_x;
    det.h = output[offset + 3] * scale_y;
    det.confidence = conf;
    det.class_id = static_cast<int>(output[offset + 5]);
    detections.push_back(det);
  }

  return detections;
}

std::string TensorRTEngine::get_class_name(int class_id) const
{
  if (class_id >= 0 && static_cast<std::size_t>(class_id) < class_names_.size()) {
    return class_names_[static_cast<std::size_t>(class_id)];
  }
  return std::to_string(class_id);
}

std::size_t TensorRTEngine::volume(const nvinfer1::Dims & dims) const
{
  std::size_t size = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    size *= static_cast<std::size_t>(std::max(dims.d[i], 1));
  }
  return size;
}

}  // namespace qcar2_object_detection
