#include <iostream>
#include <string>
#include <opencv2/opencv.hpp>

// Include the appropriate DPU / Vitis AI headers for your platform
// #include "dpu.h"          // example – adjust to your SDK
// #include "dputils.h"      // example – adjust to your SDK

using namespace std;
using namespace cv;

// Declarations for functions and symbols used here.
// Make sure these match your actual project headers.
extern const char* YOLOKERNEL;
extern const char* INPUTNODE;

void set_input_image(DPUTask* task, const Mat& img, const char* input_node);
void deal(DPUTask* task, Mat& img, int width, int height);

int main(const int argc, const char** argv)
{
    // Basic argument check
    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <image_path>" << endl;
        return 1;
    }

    // Open the DPU and create a task
    dpuOpen();
    DPUKernel* kernel = dpuLoadKernel(YOLOKERNEL);
    DPUTask* task = dpuCreateTask(kernel, 0);

    int sh = dpuGetInputTensorHeight(task, INPUTNODE);
    int sw = dpuGetInputTensorWidth(task, INPUTNODE);

    // Obtain the image based on the console input
    string name(argv[1]);
    Mat img = imread(name);

    if (img.empty()) {
        cerr << "Failed to load image: " << name << endl;
        dpuDestroyTask(task);
        dpuDestroyKernel(kernel);
        dpuClose();
        return 1;
    }

    // Pre-processing of the image
    set_input_image(task, img, INPUTNODE);

    // Input the image to the Neural Network
    dpuRunTask(task);

    // Draw bounding boxes and classes on the image
    deal(task, img, sw, sh);

    // Show the resulting image on a window
    imshow("yolo-v3", img);
    waitKey(0);

    // Close DPU and free resources
    dpuDestroyTask(task);
    dpuDestroyKernel(kernel);
    dpuClose();

    return 0;
}
