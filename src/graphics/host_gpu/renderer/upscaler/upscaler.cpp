#include "graphics/host_gpu/renderer/upscaler/upscaler.h"

#include "graphics/host_gpu/renderer/upscaler/fsr.h"
#include "graphics/host_gpu/renderer/upscaler/streamlineFrames.h"

namespace Libs::Graphics::Upscaler {
namespace {

class DlssFeature final: public Feature {
public:
	explicit DlssFeature(Dlss::Feature* feature): m_feature(feature) {}
	~DlssFeature() override { Dlss::ReleaseFeature(m_feature); }

	bool Evaluate(vk::CommandBuffer command, const Pssr::Request& request, Dlss::Inputs& inputs,
	              bool reset) override {
		return Dlss::Evaluate(command, m_feature, request, inputs, reset);
	}

private:
	Dlss::Feature* m_feature;
};

class FsrFeature final: public Feature {
public:
	explicit FsrFeature(Fsr::Context* context): m_context(context) {}
	~FsrFeature() override { Fsr::ReleaseContext(m_context); }

	bool Evaluate(vk::CommandBuffer command, const Pssr::Request& request, Dlss::Inputs& inputs,
	              bool reset) override {
		return Fsr::Evaluate(command, m_context, request, inputs, reset);
	}

private:
	Fsr::Context* m_context;
};

// Streamline keeps the history itself and makes a new one when the mode or the size changes.
class StreamlineFeature final: public Feature {
public:
	explicit StreamlineFeature(const Dlss::Creation& creation): m_creation(creation) {}

	bool Evaluate(vk::CommandBuffer command, const Pssr::Request& request, Dlss::Inputs& inputs,
	              bool /*reset*/) override {
		return Streamline::Upscale(command, GetStreamlineFrames()->Current(), m_creation, request, inputs);
	}

private:
	Dlss::Creation m_creation;
};

} // namespace

bool Enabled() {
	return Dlss::Capabilities() != nullptr || Streamline::Upscales() || Fsr::Enabled();
}

void MemoryBarrier(vk::CommandBuffer command) {
	const vk::MemoryBarrier2 barrier {.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	                                  .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
	                                  .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	                                  .dstAccessMask = vk::AccessFlagBits2::eMemoryRead |
	                                                   vk::AccessFlagBits2::eMemoryWrite};
	command.pipelineBarrier2(
	    vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
}

std::optional<Dlss::Creation> Choose(const Pssr::Request& request, const Dlss::Inputs& inputs) {
	return Fsr::Enabled()          ? Fsr::Choose(request, inputs)
	       : Streamline::Upscales() ? Streamline::Choose(request, inputs)
	                                : Dlss::Choose(*Dlss::Capabilities(), request, inputs);
}

std::unique_ptr<Feature> Create(vk::CommandBuffer command, const Dlss::Creation& creation) {
	if (Fsr::Enabled()) {
		auto* context = Fsr::CreateContext(creation);
		return context != nullptr ? std::make_unique<FsrFeature>(context) : nullptr;
	}
	if (Streamline::Upscales()) {
		return std::make_unique<StreamlineFeature>(creation);
	}
	auto* feature = Dlss::CreateFeature(command, creation);
	return feature != nullptr ? std::make_unique<DlssFeature>(feature) : nullptr;
}

} // namespace Libs::Graphics::Upscaler
