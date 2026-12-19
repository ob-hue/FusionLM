#include "vulkan_backend.h"
#include "shaders_generated.h"
#include <vulkan/vulkan.h>
#include <android/log.h>
#include <cmath>
#include <cstring>
#include <algorithm>

#define VK_TAG "FusionLMVK"
#define VK_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, VK_TAG, __VA_ARGS__)

namespace {
template <typename T> struct PcRms { int32_t n; float eps; int32_t p0, p1; };
struct PcMatvec { int32_t n, k, flags, wtype; };
struct PcElem { int32_t n, p0, p1, p2; };
struct PcRope { int32_t pos, nHeads, nKvHeads, headDim; float theta; int32_t doQ, doK, ropeLayout; };
struct PcKv { int32_t pos, nKv, headDim, ctx; };
struct PcAttn { int32_t nHeads, nKvHeads, headDim, pos, ctx; float scale; int32_t p0, p1; };
struct PcEmbed { int32_t token, k, wtype, pad; };

VkBuffer vkb(const void* p) { return (VkBuffer)(uintptr_t)p; }
VkDeviceMemory vkm(const void* p) { return (VkDeviceMemory)(uintptr_t)p; }
VkDescriptorSet vkd(const void* p) { return (VkDescriptorSet)(uintptr_t)p; }
VkDescriptorSetLayout vkdsl(const void* p) { return (VkDescriptorSetLayout)(uintptr_t)p; }
VkPipelineLayout vkpl(const void* p) { return (VkPipelineLayout)(uintptr_t)p; }
VkPipeline vkpipe(const void* p) { return (VkPipeline)(uintptr_t)p; }
void* asPtr(uint64_t h) { return (void*)(uintptr_t)h; }
uint32_t shaderWType(uint32_t ggmlType) { return ggmlType == GGML_TYPE_Q4_0 ? 1u : 2u; }

bool deviceUsable(VkPhysicalDevice pd, uint32_t* computeFamily) {
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
    bool comp = false;
    uint32_t cf = 0;
    for (uint32_t i = 0; i < qn; ++i) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { comp = true; cf = i; break; }
    }
    if (!comp) return false;
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    bool hostVis = false;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) hostVis = true;
    }
    if (!hostVis) return false;
    if (computeFamily) *computeFamily = cf;
    return true;
}

bool pickDevice(VkInstance inst, VkPhysicalDevice& out, uint32_t& outFamily, std::string& name, std::string& error) {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    if (n == 0) { error = "未发现 Vulkan GPU"; return false; }
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(inst, &n, devs.data());
    int bestScore = -1;
    VkPhysicalDevice best = VK_NULL_HANDLE;
    uint32_t bestFamily = 0;
    std::string bestName;
    for (auto pd : devs) {
        uint32_t cf = 0;
        if (!deviceUsable(pd, &cf)) continue;
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd, &p);
        int score = 1;
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 30;
        else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 20;
        else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 10;
        else if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) score = 12;
        if (score > bestScore) {
            bestScore = score; best = pd; bestFamily = cf; bestName = p.deviceName;
        }
    }
    if (!best) { error = "Vulkan 设备不支持计算队列或缺少 HOST_COHERENT 内存"; return false; }
    out = best; outFamily = bestFamily; name = bestName;
    return true;
}
}

VulkanBackend::~VulkanBackend() {
    if (device) {
        VkDevice dev = (VkDevice)device;
        vkDeviceWaitIdle(dev);
        for (auto& b : trackedBuffers) {
            vkDestroyBuffer(dev, vkb(b.first), nullptr);
            vkFreeMemory(dev, vkm(b.second), nullptr);
        }
        trackedBuffers.clear();
        if (descPool) vkDestroyDescriptorPool(dev, (VkDescriptorPool)descPool, nullptr);
        auto destroyPipe = [&](Pipe& p) {
            if (p.pipeline) vkDestroyPipeline(dev, vkpipe(p.pipeline), nullptr);
            if (p.layout) vkDestroyPipelineLayout(dev, vkpl(p.layout), nullptr);
            if (p.dsl) vkDestroyDescriptorSetLayout(dev, vkdsl(p.dsl), nullptr);
            p = Pipe();
        };
        destroyPipe(pRms); destroyPipe(pMatvec); destroyPipe(pAdd); destroyPipe(pSilu);
        destroyPipe(pRope); destroyPipe(pKv); destroyPipe(pAttn); destroyPipe(pEmbed);
        if (cmdPool) vkDestroyCommandPool(dev, (VkCommandPool)cmdPool, nullptr);
        if (fence) vkDestroyFence(dev, (VkFence)(uintptr_t)fence, nullptr);
        vkDestroyDevice(dev, nullptr);
    }
    if (instance) vkDestroyInstance((VkInstance)instance, nullptr);
    instance = nullptr; phys = nullptr; device = nullptr; cmdPool = nullptr; fence = nullptr; descPool = nullptr; queue = nullptr;
    ready = false;
}

GpuProbeInfo VulkanBackend::probe() {
    GpuProbeInfo info;
    VkApplicationInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "FusionLM";
    ai.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ici, nullptr, &inst);
    if (r != VK_SUCCESS) { info.error = "vkCreateInstance 失败 (" + std::to_string((int)r) + ")"; return info; }
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    uint32_t qf = 0;
    std::string err;
    if (pickDevice(inst, pd, qf, info.deviceName, err)) info.available = true;
    else info.error = err;
    vkDestroyInstance(inst, nullptr);
    return info;
}

bool VulkanBackend::createBuffer(Buffer& b, size_t bytes, std::string* error) {
    VkDevice dev = (VkDevice)device;
    VkDeviceSize size = (VkDeviceSize)((bytes + 15) / 16 * 16);
    if (size < 16) size = 16;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkResult r = vkCreateBuffer(dev, &bi, nullptr, &buf);
    if (r != VK_SUCCESS) { if (error) *error = "vkCreateBuffer 失败"; return false; }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties((VkPhysicalDevice)phys, &mp);
    uint32_t chosen = UINT32_MAX;
    for (int pass = 0; pass < 2 && chosen == UINT32_MAX; ++pass) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            bool host = (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (!host) continue;
            if (pass == 0 && !(f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) continue;
            if ((req.memoryTypeBits & (1u << i)) == 0) continue;
            chosen = i; break;
        }
    }
    if (chosen == UINT32_MAX) { vkDestroyBuffer(dev, buf, nullptr); if (error) *error = "找不到 HOST_VISIBLE|HOST_COHERENT 显存类型"; return false; }
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = chosen;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    r = vkAllocateMemory(dev, &mai, nullptr, &mem);
    if (r != VK_SUCCESS) { vkDestroyBuffer(dev, buf, nullptr); if (error) *error = "vkAllocateMemory 失败 (" + std::to_string((int)r) + ")"; return false; }
    r = vkBindBufferMemory(dev, buf, mem, 0);
    if (r != VK_SUCCESS) { vkDestroyBuffer(dev, buf, nullptr); vkFreeMemory(dev, mem, nullptr); if (error) *error = "vkBindBufferMemory 失败"; return false; }
    void* mapped = nullptr;
    r = vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &mapped);
    if (r != VK_SUCCESS) { vkDestroyBuffer(dev, buf, nullptr); vkFreeMemory(dev, mem, nullptr); if (error) *error = "vkMapMemory 失败"; return false; }
    b.handle = asPtr((uint64_t)(uintptr_t)buf); b.memory = asPtr((uint64_t)(uintptr_t)mem); b.mapped = mapped; b.size = (size_t)size; b.memType = chosen;
    trackedBuffers.emplace_back(b.handle, b.memory);
    return true;
}

bool VulkanBackend::uploadWeight(const GGUF& g, const std::string& name, Buffer& dst, uint32_t& wtype, std::string* error) {
    QTensor q;
    if (!loadQuantTensor(g, name, q, error)) return false;
    if (!createBuffer(dst, q.data.size(), error)) return false;
    memcpy(dst.mapped, q.data.data(), q.data.size());
    wtype = shaderWType(q.type);
    return true;
}

bool VulkanBackend::uploadF32(const std::vector<float>& data, Buffer& dst, std::string* error) {
    if (!createBuffer(dst, data.size() * 4, error)) return false;
    memcpy(dst.mapped, data.data(), data.size() * 4);
    return true;
}

bool VulkanBackend::uploadF32Tensor(const GGUF& g, const std::string& name, Buffer& dst, std::string* error) {
    const TensorInfo* t = g.tensor(name);
    if (!t) { if (error) *error = "缺少张量: " + name; return false; }
    std::vector<float> tmp;
    if (!tensorToFloat(*t, g.tensorData(*t), tmp, error)) return false;
    return uploadF32(tmp, dst, error);
}

bool VulkanBackend::makePipe(Pipe& p, const uint32_t* spv, size_t spvBytes, int nBufs, uint32_t pushSize, std::string* error) {
    VkDevice dev = (VkDevice)device;
    p.nBufs = nBufs;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spvBytes; smi.pCode = spv;
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(dev, &smi, nullptr, &mod);
    if (r != VK_SUCCESS) { if (error) *error = "vkCreateShaderModule 失败"; return false; }
    std::vector<VkDescriptorSetLayoutBinding> binds(nBufs);
    for (int i = 0; i < nBufs; ++i) {
        binds[i].binding = i; binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli{};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = nBufs; dli.pBindings = binds.data();
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    r = vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl);
    if (r != VK_SUCCESS) { vkDestroyShaderModule(dev, mod, nullptr); if (error) *error = "vkCreateDescriptorSetLayout 失败"; return false; }
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; pcr.offset = 0; pcr.size = pushSize;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    r = vkCreatePipelineLayout(dev, &pli, nullptr, &layout);
    if (r != VK_SUCCESS) { vkDestroyDescriptorSetLayout(dev, dsl, nullptr); vkDestroyShaderModule(dev, mod, nullptr); if (error) *error = "vkCreatePipelineLayout 失败"; return false; }
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = mod; cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe);
    vkDestroyShaderModule(dev, mod, nullptr);
    if (r != VK_SUCCESS) { vkDestroyPipelineLayout(dev, layout, nullptr); vkDestroyDescriptorSetLayout(dev, dsl, nullptr); if (error) *error = "vkCreateComputePipelines 失败 (" + std::to_string((int)r) + ")"; return false; }
    p.dsl = asPtr((uint64_t)(uintptr_t)dsl); p.layout = asPtr((uint64_t)(uintptr_t)layout); p.pipeline = asPtr((uint64_t)(uintptr_t)pipe);
    return true;
}

void* VulkanBackend::makeSet(const Pipe& p, const std::vector<Buffer*>& buffers) {
    VkDevice dev = (VkDevice)device;
    VkDescriptorSetLayout dsl = vkdsl(p.dsl);
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = (VkDescriptorPool)descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(dev, &ai, &set) != VK_SUCCESS) return nullptr;
    std::vector<VkDescriptorBufferInfo> infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        infos[i].buffer = vkb(buffers[i]->handle); infos[i].offset = 0; infos[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set; writes[i].dstBinding = (uint32_t)i; writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(dev, (uint32_t)writes.size(), writes.data(), 0, nullptr);
    return asPtr((uint64_t)(uintptr_t)set);
}

bool VulkanBackend::beginCmd(std::string* error) {
    VkResult r = vkResetCommandBuffer((VkCommandBuffer)cmd, 0);
    if (r != VK_SUCCESS) { if (error) *error = "vkResetCommandBuffer 失败"; return false; }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    r = vkBeginCommandBuffer((VkCommandBuffer)cmd, &bi);
    if (r != VK_SUCCESS) { if (error) *error = "vkBeginCommandBuffer 失败"; return false; }
    return true;
}

bool VulkanBackend::submitCmd(std::string* error) {
    VkResult r = vkEndCommandBuffer((VkCommandBuffer)cmd);
    if (r != VK_SUCCESS) { if (error) *error = "vkEndCommandBuffer 失败"; return false; }
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1;
    VkCommandBuffer cb = (VkCommandBuffer)cmd; si.pCommandBuffers = &cb;
    r = vkQueueSubmit((VkQueue)queue, 1, &si, (VkFence)fence);
    if (r != VK_SUCCESS) { if (error) *error = "vkQueueSubmit 失败 (" + std::to_string((int)r) + ")"; return false; }
    r = vkWaitForFences((VkDevice)device, 1, (VkFence*)&fence, VK_TRUE, 30000000000ull);
    if (r != VK_SUCCESS) { if (error) *error = "等待 GPU 超时或失败 (" + std::to_string((int)r) + ")"; return false; }
    vkResetFences((VkDevice)device, 1, (VkFence*)&fence);
    return true;
}

void VulkanBackend::barrier() {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier((VkCommandBuffer)cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VulkanBackend::dispatch(const Pipe& p, void* set, uint32_t gx, uint32_t gy, uint32_t gz, const void* pc, uint32_t pcSize) {
    VkCommandBuffer cb = (VkCommandBuffer)cmd;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vkpipe(p.pipeline));
    VkDescriptorSet ds = vkd(set);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vkpl(p.layout), 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, vkpl(p.layout), VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pc);
    vkCmdDispatch(cb, gx, gy, gz);
    barrier();
}

void VulkanBackend::hostWrite(Buffer& b, const void* src, size_t bytes) {
    memcpy(b.mapped, src, bytes);
    VkMappedMemoryRange r{}; r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE; r.memory = vkm(b.memory); r.offset = 0; r.size = VK_WHOLE_SIZE;
    vkFlushMappedMemoryRanges((VkDevice)device, 1, &r);
}

void VulkanBackend::hostRead(Buffer& b, void* dst, size_t bytes) {
    VkMappedMemoryRange r{}; r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE; r.memory = vkm(b.memory); r.offset = 0; r.size = VK_WHOLE_SIZE;
    vkInvalidateMappedMemoryRanges((VkDevice)device, 1, &r);
    memcpy(dst, b.mapped, bytes);
}

bool VulkanBackend::load(const GGUF& g, const ModelConfig& c, int ctx, int npuStart, bool cpuAssist,
                         std::function<void(int)> progress, std::string* error) {
    cfg = c; ctxLen = ctx; firstNpuLayer = npuStart; fusionCpu = cpuAssist;
    ready = false;
    E = cfg.nEmbd; I = cfg.nFF; Hq = cfg.nHead; Hkv = cfg.nHeadKv; HD = cfg.headDim; Q = Hq * HD; KV = Hkv * HD; V = cfg.nVocab;
    if (ctxLen > 4096) ctxLen = 4096;
    if ((E % 32) != 0 || (I % 32) != 0 || (Q % 32) != 0 || (KV % 32) != 0 || (V % 32) != 0) {
        if (error) *error = "模型维度需为 32 的倍数（当前量化内核限制）";
        return false;
    }
    VkApplicationInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO; ai.pApplicationName = "FusionLM"; ai.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{}; ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO; ici.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ici, nullptr, &inst);
    if (r != VK_SUCCESS) { if (error) *error = "vkCreateInstance 失败"; return false; }
    instance = asPtr((uint64_t)(uintptr_t)inst);
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    uint32_t qf = 0;
    std::string pickupErr;
    if (!pickDevice(inst, pd, qf, deviceName, pickupErr)) { if (error) *error = pickupErr; return false; }
    phys = asPtr((uint64_t)(uintptr_t)pd);
    queueFamily = qf;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{}; qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO; qci.queueFamilyIndex = queueFamily; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{}; dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    r = vkCreateDevice(pd, &dci, nullptr, &dev);
    if (r != VK_SUCCESS) { if (error) *error = "vkCreateDevice 失败 (" + std::to_string((int)r) + ")"; return false; }
    device = asPtr((uint64_t)(uintptr_t)dev);
    VkQueue vkQueue = VK_NULL_HANDLE; vkGetDeviceQueue(dev, queueFamily, 0, &vkQueue); queue = asPtr((uint64_t)(uintptr_t)vkQueue);
    VkCommandPoolCreateInfo cpci{}; cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; cpci.queueFamilyIndex = queueFamily; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cp = VK_NULL_HANDLE; r = vkCreateCommandPool(dev, &cpci, nullptr, &cp);
    if (r != VK_SUCCESS) { if (error) *error = "vkCreateCommandPool 失败"; return false; }
    cmdPool = asPtr((uint64_t)(uintptr_t)cp);
    VkCommandBufferAllocateInfo cbai{}; cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE; r = vkAllocateCommandBuffers(dev, &cbai, &cb);
    if (r != VK_SUCCESS) { if (error) *error = "vkAllocateCommandBuffers 失败"; return false; }
    cmd = asPtr((uint64_t)(uintptr_t)cb);
    VkFenceCreateInfo fci{}; fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fe = VK_NULL_HANDLE; r = vkCreateFence(dev, &fci, nullptr, &fe);
    if (r != VK_SUCCESS) { if (error) *error = "vkCreateFence 失败"; return false; }
    fence = asPtr((uint64_t)(uintptr_t)fe);
    VkDescriptorPoolSize poolSize{}; poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; poolSize.descriptorCount = 8000;
    VkDescriptorPoolCreateInfo dpci{}; dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO; dpci.maxSets = 2048; dpci.poolSizeCount = 1; dpci.pPoolSizes = &poolSize;
    VkDescriptorPool dp = VK_NULL_HANDLE; r = vkCreateDescriptorPool(dev, &dpci, nullptr, &dp);
    if (r != VK_SUCCESS) { if (error) *error = "vkCreateDescriptorPool 失败"; return false; }
    descPool = asPtr((uint64_t)(uintptr_t)dp);
    if (!makePipe(pRms, rmsnorm_spv, rmsnorm_spv_size, 3, sizeof(PcRms<float>), error)) return false;
    if (!makePipe(pMatvec, matvec_spv, matvec_spv_size, 4, sizeof(PcMatvec), error)) return false;
    if (!makePipe(pAdd, add_spv, add_spv_size, 3, sizeof(PcElem), error)) return false;
    if (!makePipe(pSilu, silu_mul_spv, silu_mul_spv_size, 3, sizeof(PcElem), error)) return false;
    if (!makePipe(pRope, rope_spv, rope_spv_size, 5, sizeof(PcRope), error)) return false;
    if (!makePipe(pKv, kv_write_spv, kv_write_spv_size, 4, sizeof(PcKv), error)) return false;
    if (!makePipe(pAttn, attention_spv, attention_spv_size, 4, sizeof(PcAttn), error)) return false;
    if (!makePipe(pEmbed, embed_spv, embed_spv_size, 2, sizeof(PcEmbed), error)) return false;

    if (!createBuffer(xCur, (size_t)E * 4, error) || !createBuffer(xTmp, (size_t)E * 4, error) || !createBuffer(normed, (size_t)E * 4, error) ||
        !createBuffer(normedFF, (size_t)E * 4, error) || !createBuffer(q, (size_t)Q * 4, error) || !createBuffer(k, (size_t)KV * 4, error) ||
        !createBuffer(v, (size_t)KV * 4, error) || !createBuffer(attnOut, (size_t)Q * 4, error) || !createBuffer(oOut, (size_t)E * 4, error) ||
        !createBuffer(gateBuf, (size_t)I * 4, error) || !createBuffer(upBuf, (size_t)I * 4, error) || !createBuffer(actBuf, (size_t)I * 4, error) ||
        !createBuffer(ffnOut, (size_t)E * 4, error) || !createBuffer(logitsBuf, (size_t)V * 4, error) ||
        !createBuffer(dummyBias, 16, error) || !createBuffer(dummyF32, 16, error)) return false;
    memset(dummyBias.mapped, 0, dummyBias.size); memset(dummyF32.mapped, 0, dummyF32.size);
    {
        std::vector<float> freqs((size_t)(HD / 2));
        if ((int)cfg.ropeInvFreq.size() >= HD / 2) {
            for (int i = 0; i < HD / 2; ++i) freqs[(size_t)i] = cfg.ropeInvFreq[(size_t)i];
        } else {
            for (int i = 0; i < HD / 2; ++i) freqs[(size_t)i] = std::pow(cfg.ropeTheta, -2.0f * (float)i / (float)HD);
        }
        if (!uploadF32(freqs, ropeFreq, error)) return false;
    }

    if (!uploadWeight(g, "token_embd.weight", tokenEmbd, tokenEmbdType, error)) return false;
    if (!uploadF32Tensor(g, "output_norm.weight", outputNorm, error)) return false;
    if (!fusionCpu) {
        if (cfg.tiedOutput) { outputWeight = tokenEmbd; outputWeightType = tokenEmbdType; }
        else if (!uploadWeight(g, "output.weight", outputWeight, outputWeightType, error)) return false;
    }
    layers.resize(cfg.nLayers);
    for (int l = 0; l < cfg.nLayers; ++l) {
        auto& L = layers[l];
        L.npu = fusionCpu && l >= firstNpuLayer;
        std::string p = "blk." + std::to_string(l) + ".";
        if (!uploadF32Tensor(g, p + "attn_norm.weight", L.attnNorm, error) || !uploadF32Tensor(g, p + "ffn_norm.weight", L.ffnNorm, error)) return false;
        if (!uploadWeight(g, p + "attn_q.weight", L.wq, L.wqType, error) ||
            !uploadWeight(g, p + "attn_k.weight", L.wk, L.wkType, error) ||
            !uploadWeight(g, p + "attn_v.weight", L.wv, L.wvType, error) ||
            !uploadWeight(g, p + "attn_output.weight", L.wo, L.woType, error)) return false;
        if (cfg.hasQkvBias) {
            if (!uploadF32Tensor(g, p + "attn_q.bias", L.bq, error) || !uploadF32Tensor(g, p + "attn_k.bias", L.bk, error) || !uploadF32Tensor(g, p + "attn_v.bias", L.bv, error)) return false;
        }
        if (!L.npu) {
            if (!uploadWeight(g, p + "ffn_gate.weight", L.wg, L.wgType, error) ||
                !uploadWeight(g, p + "ffn_up.weight", L.wu, L.wuType, error) ||
                !uploadWeight(g, p + "ffn_down.weight", L.wd, L.wdType, error)) return false;
        }
        if (!createBuffer(L.kCache, (size_t)Hkv * ctxLen * HD * 4, error) || !createBuffer(L.vCache, (size_t)Hkv * ctxLen * HD * 4, error)) return false;
        if (progress) progress((l + 1) * 100 / cfg.nLayers);
    }

    for (int l = 0; l < cfg.nLayers; ++l) {
        auto& L = layers[l];
        Buffer* bq = cfg.hasQkvBias ? &L.bq : &dummyBias;
        Buffer* bk = cfg.hasQkvBias ? &L.bk : &dummyBias;
        Buffer* bv = cfg.hasQkvBias ? &L.bv : &dummyBias;
        L.dNormAttn = makeSet(pRms, {&xCur, &L.attnNorm, &normed});
        L.dQ = makeSet(pMatvec, {&L.wq, bq, &normed, &q});
        L.dK = makeSet(pMatvec, {&L.wk, bk, &normed, &k});
        L.dV = makeSet(pMatvec, {&L.wv, bv, &normed, &v});
        L.dRope = makeSet(pRope, {&q, &k, &q, &k, &ropeFreq});
        L.dKv = makeSet(pKv, {&k, &v, &L.kCache, &L.vCache});
        L.dAttn = makeSet(pAttn, {&q, &L.kCache, &L.vCache, &attnOut});
        L.dO = makeSet(pMatvec, {&L.wo, &dummyBias, &attnOut, &oOut});
        L.dAdd1 = makeSet(pAdd, {&xCur, &oOut, &xTmp});
        L.dNormFfn = makeSet(pRms, {&xTmp, &L.ffnNorm, &normedFF});
        L.dAdd2 = makeSet(pAdd, {&xTmp, &ffnOut, &xCur});
        if (!L.npu) {
            L.dGate = makeSet(pMatvec, {&L.wg, &dummyBias, &normedFF, &gateBuf});
            L.dUp = makeSet(pMatvec, {&L.wu, &dummyBias, &normedFF, &upBuf});
            L.dSilu = makeSet(pSilu, {&gateBuf, &upBuf, &actBuf});
            L.dDown = makeSet(pMatvec, {&L.wd, &dummyBias, &actBuf, &ffnOut});
        }
        if (!L.dNormAttn || !L.dQ || !L.dK || !L.dV || !L.dRope || !L.dKv || !L.dAttn || !L.dO || !L.dAdd1 || !L.dNormFfn || !L.dAdd2 ||
            (!L.npu && (!L.dGate || !L.dUp || !L.dSilu || !L.dDown))) {
            if (error) *error = "Vulkan 描述符集分配失败";
            return false;
        }
    }
    embedSet = makeSet(pEmbed, {&tokenEmbd, &xCur});
    if (!embedSet) { if (error) *error = "embedding 描述符集分配失败"; return false; }
    finalNormSet = makeSet(pRms, {&xCur, &outputNorm, &normed});
    if (!finalNormSet) { if (error) *error = "输出归一化描述符集分配失败"; return false; }
    if (!fusionCpu) {
        finalLmSet = makeSet(pMatvec, {&outputWeight, &dummyBias, &normed, &logitsBuf});
        if (!finalLmSet) { if (error) *error = "输出头描述符集分配失败"; return false; }
    }
    ready = true;
    return true;
}

bool VulkanBackend::forward(int token, int pos, bool needLogits, bool cpuHead,
                            const std::function<bool(int, const float*, const float*, float*)>& cpuLayer,
                            std::vector<float>& outLogits, std::vector<float>& outNormed, std::string* error) {
    if (!ready) { if (error) *error = "GPU 未加载"; return false; }
    if (token < 0 || token >= V) { if (error) *error = "token 越界"; return false; }
    if (pos < 0 || pos >= ctxLen) { if (error) *error = "上下文已满"; return false; }
    if (!beginCmd(error)) return false;
    PcEmbed pe{token, E, (int32_t)tokenEmbdType, 0};
    dispatch(pEmbed, embedSet, (uint32_t)((E + 127) / 128), 1, 1, &pe, sizeof(pe));
    PcRms<float> rms{E, cfg.rmsEps, 0, 0};
    PcElem elem{E, 0, 0, 0};
    int biasFlags = cfg.hasQkvBias ? 1 : 0;
    for (int l = 0; l < cfg.nLayers; ++l) {
        auto& L = layers[l];
        dispatch(pRms, L.dNormAttn, 1, 1, 1, &rms, sizeof(rms));
        PcMatvec pq{Q, E, biasFlags, (int32_t)L.wqType}, pk{KV, E, biasFlags, (int32_t)L.wkType}, pv{KV, E, biasFlags, (int32_t)L.wvType};
        dispatch(pMatvec, L.dQ, (uint32_t)std::min(Q, 32768), (uint32_t)((Q + 32767) / 32768), 1, &pq, sizeof(pq));
        dispatch(pMatvec, L.dK, (uint32_t)std::min(KV, 32768), (uint32_t)((KV + 32767) / 32768), 1, &pk, sizeof(pk));
        dispatch(pMatvec, L.dV, (uint32_t)std::min(KV, 32768), (uint32_t)((KV + 32767) / 32768), 1, &pv, sizeof(pv));
        PcRope rope{pos, Hq, Hkv, HD, cfg.ropeTheta, 1, 1, cfg.ropeLayout};
        dispatch(pRope, L.dRope, (uint32_t)((HD / 2 + 63) / 64), (uint32_t)std::max(Hq, Hkv), 1, &rope, sizeof(rope));
        PcKv kv{pos, Hkv, HD, ctxLen};
        dispatch(pKv, L.dKv, (uint32_t)((Hkv * HD + 127) / 128), 1, 1, &kv, sizeof(kv));
        PcAttn at{Hq, Hkv, HD, pos, ctxLen, 1.0f / std::sqrt((float)HD), 0, 0};
        dispatch(pAttn, L.dAttn, (uint32_t)Hq, 1, 1, &at, sizeof(at));
        PcMatvec po{E, Q, 0, (int32_t)L.woType};
        dispatch(pMatvec, L.dO, (uint32_t)std::min(E, 32768), (uint32_t)((E + 32767) / 32768), 1, &po, sizeof(po));
        dispatch(pAdd, L.dAdd1, (uint32_t)((E + 127) / 128), 1, 1, &elem, sizeof(elem));
        PcRms<float> rmsF{E, cfg.rmsEps, 0, 0};
        dispatch(pRms, L.dNormFfn, 1, 1, 1, &rmsF, sizeof(rmsF));
        if (L.npu) {
            if (!cpuLayer) { if (error) *error = "CPU 协同层缺少回调"; return false; }
            if (!submitCmd(error)) return false;
            std::vector<float> hidden((size_t)E), residual((size_t)E), next((size_t)E);
            hostRead(normedFF, hidden.data(), (size_t)E * 4);
            hostRead(xTmp, residual.data(), (size_t)E * 4);
            if (!cpuLayer(l, hidden.data(), residual.data(), next.data())) {
                if (error && error->empty()) *error = "融合前馈执行失败";
                return false;
            }
            hostWrite(xCur, next.data(), (size_t)E * 4);
            if (!beginCmd(error)) return false;
        } else {
            PcMatvec pg{I, E, 0, (int32_t)L.wgType};
            dispatch(pMatvec, L.dGate, (uint32_t)std::min(I, 32768), (uint32_t)((I + 32767) / 32768), 1, &pg, sizeof(pg));
            PcMatvec pu{I, E, 0, (int32_t)L.wuType};
            dispatch(pMatvec, L.dUp, (uint32_t)std::min(I, 32768), (uint32_t)((I + 32767) / 32768), 1, &pu, sizeof(pu));
            PcMatvec pe2{I, 0, 0, 0};
            dispatch(pSilu, L.dSilu, (uint32_t)((I + 127) / 128), 1, 1, &pe2, sizeof(pe2));
            PcMatvec pd{E, I, 0, (int32_t)L.wdType};
            dispatch(pMatvec, L.dDown, (uint32_t)std::min(E, 32768), (uint32_t)((E + 32767) / 32768), 1, &pd, sizeof(pd));
            dispatch(pAdd, L.dAdd2, (uint32_t)((E + 127) / 128), 1, 1, &elem, sizeof(elem));
        }
    }
    if (!needLogits) {
        return submitCmd(error);
    }
    PcRms<float> rmsFinal{E, cfg.rmsEps, 0, 0};
    if (cpuHead || fusionCpu) {
        if (!fusionCpu || !cpuHead) { if (error) *error = "CPU 输出头未启用"; return false; }
        dispatch(pRms, finalNormSet, 1, 1, 1, &rmsFinal, sizeof(rmsFinal));
        if (!submitCmd(error)) return false;
        outNormed.resize((size_t)E);
        hostRead(normed, outNormed.data(), (size_t)E * 4);
        return true;
    }
    dispatch(pRms, finalNormSet, 1, 1, 1, &rmsFinal, sizeof(rmsFinal));
    PcMatvec plm{V, E, 0, (int32_t)outputWeightType};
    dispatch(pMatvec, finalLmSet, (uint32_t)std::min(V, 32768), (uint32_t)((V + 32767) / 32768), 1, &plm, sizeof(plm));
    if (!submitCmd(error)) return false;
    outLogits.resize((size_t)V);
    hostRead(logitsBuf, outLogits.data(), (size_t)V * 4);
    return true;
}
