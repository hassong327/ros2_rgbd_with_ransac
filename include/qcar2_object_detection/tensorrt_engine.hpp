#pragma once

#include <NvInfer.h>
#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

namespace qcar2_object_detection
{

struct Detection
{
  int class_id;
  float confidence;
  float cx;
  float cy;
  float w;
  float h;
};

class TensorRTEngine
{
public:
  TensorRTEngine(
    const std::string & engine_path,
    float conf_threshold,
    std::vector<std::string> class_names);

  ~TensorRTEngine();

  std::vector<Detection> infer(const cv::Mat & bgr_image);
  std::string get_class_name(int class_id) const;

private:
  class TrtLogger : public nvinfer1::ILogger
  {
  public:
    void log(Severity severity, const char * msg) noexcept override;
  };

  struct RuntimeDeleter
  {
    void operator()(nvinfer1::IRuntime * ptr) const;
  };

  struct EngineDeleter
  {
    void operator()(nvinfer1::ICudaEngine * ptr) const;
  };

  struct ContextDeleter
  {
    void operator()(nvinfer1::IExecutionContext * ptr) const;
  };

  cv::Mat preprocess(const cv::Mat & bgr_image) const;
  std::vector<Detection> parse_output(
    const std::vector<float> & output,
    const nvinfer1::Dims & output_dims,
    int orig_w,
    int orig_h) const;
  std::size_t volume(const nvinfer1::Dims & dims) const;

  float conf_threshold_;
  std::vector<std::string> class_names_;
  TrtLogger logger_;

  std::unique_ptr<nvinfer1::IRuntime, RuntimeDeleter> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine, EngineDeleter> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext, ContextDeleter> context_;

  int input_index_;
  int output_index_;
  int infer_h_;
  int infer_w_;

  void * d_input_;
  void * d_output_;
};

}  // namespace qcar2_object_detection
