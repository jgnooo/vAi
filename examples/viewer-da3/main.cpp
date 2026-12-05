/*=============================================================================
  Written by   jroot@vaistrata.com
  Task         Depth Anything 3 — shows a view beside its depth map, or every
               view's points as one cloud to turn around, in a window.
               Usage: viewer-da3 [variant] [image | folder ...] [--focal <pixels>]
                                 [--mode 2d|3d] [--snapshot <png>]
  Assets       data/images/dog.jpg (when no image is given)
                 ships with the repo
=============================================================================*/

#include "models/experimental/da3/net.h"
#include "models/experimental/da3/bytedance-weights.h"
#include "models/experimental/da3/processing.h"
#include "gui.h"
#include "render.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "vai/utils/stb_image_write.h"

using namespace vai;
namespace da3 = model::experimental::da3;


// The net takes more, but the cloud is drawn on the CPU and slows down with every image.
constexpr size_t maxImages = 5;

enum class Mode { Depth, Cloud };

struct Options
{
    da3::ModelConfig modelCfg = da3::ModelConfig::base();
    std::vector<std::string> imagePaths;
    float focal = 0.0f;   // pixels of the source images; 0: not given
    Mode mode = Mode::Depth;
    std::string snapshot;
};

// A variant names a folder under data/ckpts/da3/bytedance/ and picks its config with it.
constexpr da3::ModelConfig variants[] = {
    da3::ModelConfig::small(),
    da3::ModelConfig::base(),
    da3::ModelConfig::monoLarge(),
    da3::ModelConfig::metricLarge(),
};

// The model of this name, if there is one.
std::optional<da3::ModelConfig> variantNamed(const std::string& name)
{
    for (const da3::ModelConfig& variant : variants)
        if (name == variant.variant)
            return variant;
    return std::nullopt;
}

// The image files of the inputs: a file as it is, a folder as its images in name order.
std::vector<std::string> collectImages(const std::vector<std::string>& inputs)
{
    std::vector<std::string> paths;
    for (const std::string& input : inputs)
    {
        if (!std::filesystem::is_directory(input))
        {
            paths.push_back(input);
            continue;
        }

        std::vector<std::string> inFolder;
        for (const auto& entry : std::filesystem::directory_iterator(input))
        {
            std::string extension = entry.path().extension().string();
            std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) {
                return char(std::tolower(c));
            });
            if (entry.is_regular_file() &&
                (extension == ".jpg" || extension == ".jpeg" || extension == ".png" || extension == ".bmp"))
                inFolder.push_back(entry.path().string());
        }
        std::sort(inFolder.begin(), inFolder.end());
        paths.insert(paths.end(), inFolder.begin(), inFolder.end());
    }
    if (paths.empty())
        throw std::runtime_error("no image to show");
    return paths;
}

Options parseOptions(int argc, char** argv)
{
    Options options;
    std::vector<std::string> inputs;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument(arg + " needs a value");
            return argv[++i];
        };

        if (arg == "--focal")
            options.focal = std::stof(value());
        else if (arg == "--mode")
        {
            const std::string mode = value();
            if (mode != "2d" && mode != "3d")
                throw std::invalid_argument("--mode is 2d or 3d");
            options.mode = mode == "3d" ? Mode::Cloud : Mode::Depth;
        }
        else if (arg == "--snapshot")
            options.snapshot = value();
        else if (arg.starts_with("--"))
            throw std::invalid_argument("unknown option " + arg);
        else
            inputs.push_back(arg);
    }

    // A variant comes before the images.
    if (!inputs.empty())
    {
        if (const auto variant = variantNamed(inputs.front()))
        {
            options.modelCfg = *variant;
            inputs.erase(inputs.begin());
        }
    }
    if (inputs.empty())
        inputs.push_back(VAI_DATA_DIR "/images/dog.jpg");
    options.imagePaths = collectImages(inputs);

    if (options.imagePaths.size() > maxImages)
        throw std::invalid_argument(std::format("at most {} images, not {}", maxImages, options.imagePaths.size()));
    return options;
}

struct InputImage
{
    da3::Image image;            // at the processing size
    da3::ImageSize sourceSize;   // of the file, the size --focal is in pixels of
};

std::vector<InputImage> loadImages(const Options& options)
{
    std::vector<InputImage> images;
    images.reserve(options.imagePaths.size());
    for (const std::string& path : options.imagePaths)
    {
        const da3::Image source = da3::loadImage(path);
        images.push_back({
            .image = da3::resizeForModel(source, options.modelCfg.patchSize),
            .sourceSize = source.size(),
        });
        if (images.back().image.size() != images.front().image.size())
            throw std::runtime_error("every image must process to one size; " + path + " does not match the first");
    }
    printf("%zu image(s) at %ux%u\n", images.size(), images.front().image.width, images.front().image.height);
    return images;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Session - the net and the views it estimated, in one pass
/////////////////////////////////////////////////////////////////////////////////////////
class Session
{
public:
    explicit Session(const Options& options)
    : options_(options)
    , images_(loadImages(options))
    , net_({ .wDefaultDtype = Dtype::Fp16, .oDefaultDtype = Dtype::Fp16 }, options.modelCfg,
           { .imageHeight = imageSize().height, .imageWidth = imageSize().width })
    {
        printf("Loading weights...\n");
        loadWeights<"bytedance">(net_);
        infer();
    }

    std::span<const viewer::View> views() const { return views_; }
    uint32_t referenceView() const { return referenceView_; }
    const da3::ModelConfig& model() const { return net_.modelCfg; }
    da3::ImageSize imageSize() const { return images_.front().image.size(); }

private:
    void infer()
    {
        const uint32_t S = uint32_t(images_.size());
        const da3::ImageSize size = imageSize();
        const size_t plane = size_t(size.width) * size.height;

        Tensor inImages({ S, 3, size.height, size.width }, Dtype::Fp16);
        std::vector<float> pixels;
        pixels.reserve(inImages.numElements());
        for (const InputImage& input : images_)
        {
            const std::vector<float> chw = da3::standardize(input.image);
            pixels.insert(pixels.end(), chw.begin(), chw.end());
        }
        inImages.setFloats(std::move(pixels));

        Tensor depth, pose, refView, sky;
        TensorRefDict outputs = { { "depth", &depth } };
        if (model().hasAnyView())
        {
            outputs["pose"] = &pose;
            outputs["refView"] = &refView;
        }
        else
            outputs["sky"] = &sky;

        net_({ { "inImages", inImages } }, outputs);

        if (model().hasAnyView())
        {
            const uint32_t* roles = refView.getData<uint32_t>();
            referenceView_ = uint32_t(std::find(roles, roles + S, 0u) - roles);
        }

        // The monocular checkpoints fill the sky over every view together.
        std::vector<float> depths(depth.getData<float>(), depth.getData<float>() + S * plane);
        std::vector<float> skies;
        if (!model().hasAnyView())
        {
            skies.assign(sky.getData<float>(), sky.getData<float>() + S * plane);
            da3::fillSky(depths, skies);
        }

        views_.resize(S);
        for (uint32_t s = 0; s < S; ++s)
        {
            const auto& [image, sourceSize] = images_[s];
            viewer::View& view = views_[s];
            view.image = &image;
            view.depth.assign(depths.begin() + s * plane, depths.begin() + (s + 1) * plane);

            if (model().hasAnyView())
            {
                const float* viewPose = pose.getData<float>() + size_t(s) * da3::group::CameraDecoder::poseDim;
                view.camera = da3::decodePose(viewPose, size);
            }
            else
            {
                // Without a predicted camera, one with a 60 degree horizontal field of view.
                float focal = 0.866f * float(size.width);
                if (model().metric && options_.focal > 0.0f)
                {
                    // The focal length follows the image to its processed size.
                    const float scale =
                        0.5f *
                        (float(size.width) / float(sourceSize.width) + float(size.height) / float(sourceSize.height));
                    focal = options_.focal * scale;
                    da3::scaleToMeters(view.depth, focal);
                }
                view.camera = viewer::assumedCamera(size, focal);

                view.sky.resize(plane);
                for (size_t i = 0; i < plane; ++i)
                    view.sky[i] = skies[s * plane + i] >= 0.3f;
            }

            view.depthColors = viewer::colorizeDepth(view.depth);
        }
    }

    const Options& options_;
    std::vector<InputImage> images_;
    da3::Net net_;

    std::vector<viewer::View> views_;
    uint32_t referenceView_ = 0;   // the view the net picked; stays 0 for the monocular checkpoints
};


/////////////////////////////////////////////////////////////////////////////////////////
// Scene - how a Session's views are shown, and the frame that shows them
/////////////////////////////////////////////////////////////////////////////////////////

// A frame for two pictures of this size side by side, scaled to fit 1600x900.
viewer::Frame makeFrame(da3::ImageSize size)
{
    const float scale = std::min(1600.0f / float(2 * size.width), 900.0f / float(size.height));
    return viewer::Frame(
        2 * uint32_t(std::lround(float(size.width) * scale)), uint32_t(std::lround(float(size.height) * scale)));
}

class Scene
{
public:
    Scene(const Options& options, const Session& session)
    : session_(session)
    , frame_(makeFrame(session.imageSize()))
    , mode_(options.mode)
    {
        measure();
        resetCamera();
    }

    const viewer::Frame& frame() const { return frame_; }
    bool showsCloud() const { return mode_ == Mode::Cloud; }

    // Draws the frame again if what it shows has changed.
    const viewer::Frame& render()
    {
        if (!stale_)
            return frame_;
        stale_ = false;

        if (mode_ == Mode::Depth)
        {
            viewer::drawSideBySide(frame_, session_.views()[selected_]);
            return frame_;
        }

        const std::span<const viewer::View> shown = cloudViews();
        if (cloudStale_)
        {
            cloud_ = viewer::buildCloud(shown);
            cloudStale_ = false;
        }
        viewer::drawCloud(frame_, depths_, cloud_, camera_);
        viewer::drawCameras(frame_, depths_, shown, session_.referenceView(), camera_, cameraSize * sceneDepth_);
        return frame_;
    }

    void toggleMode()
    {
        mode_ = mode_ == Mode::Depth ? Mode::Cloud : Mode::Depth;
        stale_ = true;
    }

    // Shows the next (1) or previous (-1) view.
    void step(int direction)
    {
        const uint32_t count = uint32_t(session_.views().size());
        if (count == 1)
            return;
        selected_ = (selected_ + count + uint32_t(direction)) % count;
        if (!session_.model().hasAnyView())
        {
            // The cloud is another view's now, with depths of its own.
            cloudStale_ = true;
            measure();
            resetCamera();
        }
        stale_ = true;
    }

    void resetCamera()
    {
        const auto radians = [](float degrees) { return degrees * std::numbers::pi_v<float> / 180.0f; };

        // startView()'s own camera, turned off its axis and moved back to show the
        // scene's depth and cameras.
        camera_ = {
            .target = { 0.0f, 0.0f, sceneDepth_ },
            .distance = sceneDepth_,
            .yaw = radians(15.0f),
            .pitch = radians(8.0f),
            .fovY = 2.0f * std::atan(float(session_.imageSize().height) / (2.0f * startView().camera.fy)),
        };
        camera_.zoom(-5.0f);
        stale_ = true;
    }

    void orbit(float dx, float dy)
    {
        camera_.orbit(dx, dy);
        stale_ = true;
    }

    void pan(float dx, float dy)
    {
        camera_.pan(dx, dy, frame_.height);
        stale_ = true;
    }

    void zoom(float steps)
    {
        camera_.zoom(steps);
        stale_ = true;
    }

    std::string title() const
    {
        const da3::ImageSize size = session_.imageSize();
        return std::format(
            "Depth Anything 3 {} | {}x{} | view {}/{} | {}",
            session_.model().variant,
            size.width,
            size.height,
            selected_ + 1,
            session_.views().size(),
            mode_ == Mode::Cloud ? "cloud" : "depth");
    }

private:
    static constexpr float cameraSize = 0.12f;   // drawCameras()'s size, over sceneDepth_

    void measure()
    {
        const viewer::View& view = startView();
        std::vector<float> depths;
        depths.reserve(view.depth.size());
        for (size_t i = 0; i < view.depth.size(); ++i)
            if (view.hasPoint(i))
                depths.push_back(view.depth[i]);
        sceneDepth_ = depths.empty() ? 1.0f : da3::quantile(std::move(depths), 0.5f);
    }

    // The views in the cloud. The monocular checkpoints' views share no world, so one.
    std::span<const viewer::View> cloudViews() const
    {
        return session_.model().hasAnyView() ? session_.views() : session_.views().subspan(selected_, 1);
    }

    // The view the cloud's camera starts from: the reference view, or a monocular
    // checkpoint's one view.
    const viewer::View& startView() const { return cloudViews()[session_.referenceView()]; }

    const Session& session_;
    viewer::Frame frame_;
    std::vector<float> depths_;   // frame_'s depth buffer

    Mode mode_;
    uint32_t selected_ = 0;   // the view on screen
    bool stale_ = true;       // frame_ has to be drawn again

    viewer::OrbitCamera camera_;
    viewer::Cloud cloud_;
    bool cloudStale_ = true;
    float sceneDepth_ = 1.0f;   // the median depth of startView()'s points
};

void writeSnapshot(const std::string& path, const viewer::Frame& frame)
{
    const std::vector<uint8_t> rgb = frame.rgb();
    // NOLINTNEXTLINE(clang-analyzer-security.ArrayBound): reported inside stb, not in this call
    if (!stbi_write_png(path.c_str(), int(frame.width), int(frame.height), 3, rgb.data(), int(frame.width * 3)))
        throw std::runtime_error("cannot write " + path);
    printf("%s (%ux%u)\n", path.c_str(), frame.width, frame.height);
}


int main(int argc, char** argv)
{
    try
    {
        const Options options = parseOptions(argc, argv);

        if (!options.snapshot.empty())
        {
            Session session(options);
            Scene scene(options, session);
            writeSnapshot(options.snapshot, scene.render());
            return 0;
        }

#ifdef EVA_ENABLE_WINDOW
        // The net and the window share one device, so it has to be able to present.
        eva::Device device = viewer::windowDevice();
        initVAIEngine(device);

        Session session(options);
        Scene scene(options, session);
        viewer::runWindow(device, scene);
#else
        throw std::runtime_error(
            "built without a window: configure with -DEVA_ENABLE_WINDOW=ON, "
            "or draw to a file with --snapshot <png>");
#endif
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "viewer-da3: %s\n", e.what());
        return 1;
    }

    return 0;
}
