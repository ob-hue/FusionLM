package com.hybridcore.app

import android.app.ActivityManager
import android.app.Application
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.StatFs
import android.provider.OpenableColumns
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.hybridcore.app.engine.NativeBridge
import com.hybridcore.app.engine.NativeCallback
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.roundToInt

enum class Screen { Home, Chat, Models }

data class DeviceCaps(
    val probed: Boolean = false,
    val gpuAvailable: Boolean = false,
    val gpuName: String = "",
    val gpuError: String = "",
    val npuAvailable: Boolean = false,
    val npuStatus: String = "探测中…",
    val npuVersion: String = "",
    val npuDevice: String = "",
    val npuDevices: String = "",
    val npuDiagnostics: String = "",
    val cpuCores: Int = 0,
    val cpuThreads: Int = 0,
    val soc: String = "",
    val deviceName: String = "",
    val marketName: String = "",
    val osName: String = "",
    val isTurbo5Max: Boolean = false,
    val abi: String = "",
    val android: String = "",
    val ramGb: Double = 0.0,
) {
    val nominalRamGb: Int get() = if (ramGb > 0.0) ceil(ramGb - 0.05).toInt() else 0
    val socVendor: String
        get() {
            val s = soc.lowercase(Locale.ROOT)
            return when {
                s.contains("天玑") || s.contains("mediatek") || s.contains("mt6") || s.contains("mt8") || s.contains("mt9") -> "MediaTek"
                s.contains("骁龙") || s.contains("snapdragon") || s.contains("qualcomm") || s.startsWith("sm") -> "Qualcomm"
                s.contains("exynos") || s.contains("samsung") -> "Samsung"
                s.contains("tensor") || s.contains("google") -> "Google"
                s.contains("kirin") || s.contains("hisilicon") -> "HiSilicon"
                s.contains("unisoc") || s.contains("ums") || s.contains("紫光展锐") -> "Unisoc"
                s.isBlank() -> ""
                else -> "Other"
            }
        }
}

data class EngineInfo(
    val loaded: Boolean = false,
    val modelName: String = "",
    val arch: String = "",
    val layers: Int = 0,
    val embd: Int = 0,
    val ffn: Int = 0,
    val heads: Int = 0,
    val kvHeads: Int = 0,
    val vocab: Int = 0,
    val context: Int = 2048,
    val mode: String = "fusion",
    val backend: String = "cpu",
    val gpuName: String = "",
    val npuStatus: String = "",
    val npuVersion: String = "",
    val npuDevice: String = "",
    val npuLayers: Int = 0,
    val npuStartLayer: Int = 30,
    val gpuLayers: Int = 0,
    val attentionLayers: Int = 0,
    val cpuAssist: Boolean = false,
    val cpuThreads: Int = 0,
    val addBos: Boolean = false,
    val loadMs: Long = 0,
    val fallbackReason: String = "",
    val error: String = "",
) {
    val routeLabel: String
        get() = when {
            backend == "gpu" && mode == "fusion" && npuLayers > 0 -> "CPU × GPU × NPU 联合"
            backend == "gpu" && mode == "fusion" -> "CPU × GPU 联合"
            backend == "gpu" -> "Vulkan GPU 独享"
            else -> "CPU 量化后端"
        }
}

data class ModelEntry(
    val id: String,
    val name: String,
    val subtitle: String,
    val fileName: String,
    val path: String,
    val sizeBytes: Long,
    val quant: String,
    val family: String,
    val paramsLabel: String,
    val minRamGb: Double,
    val template: String,
    val description: String,
    val urls: List<String> = emptyList(),
    val recommended: Boolean = false,
    val imported: Boolean = false,
)

data class ChatMessage(
    val id: Long,
    val role: String, // user / assistant
    val text: String,
    val streaming: Boolean = false,
    val meta: String = "",
    val backend: String = "",
    val mode: String = "",
    val gpuLayers: Int = 0,
    val npuLayers: Int = 0,
    val cpuThreads: Int = 0,
    val tokPerSec: Int = 0,
    val ttftMs: Long = 0,
    val cacheReused: Int = 0,
    val stopped: Boolean = false,
    val isError: Boolean = false,
)

class AppViewModel(application: Application) : AndroidViewModel(application) {
    private val app = application
    private val prefs = application.getSharedPreferences("hybridcore_prefs", Context.MODE_PRIVATE)
    private val main = Handler(Looper.getMainLooper())
    private val modelsDir = File(application.filesDir, "models").apply { mkdirs() }
    private var handle: Long = 0L
    private var nextMsgId = 1L

    var screen by mutableStateOf(Screen.Home)
    var caps by mutableStateOf(DeviceCaps())
    var engine by mutableStateOf(EngineInfo())
    var loadedModelId by mutableStateOf<String?>(null)
    var messages by mutableStateOf<List<ChatMessage>>(emptyList())
    var input by mutableStateOf("")
    var generating by mutableStateOf(false)
    var loading by mutableStateOf(false)
    var loadingStage by mutableStateOf("")
    var loadingProgress by mutableStateOf(0)
    var downloading by mutableStateOf(false)
    var downloadProgress by mutableStateOf(0f)
    var downloadText by mutableStateOf("")
    var importing by mutableStateOf(false)
    var importText by mutableStateOf("")
    var models by mutableStateOf<List<ModelEntry>>(emptyList())
    var selectedModelId by mutableStateOf("qwen2.5-0.5b-q4_0")
    var mode by mutableStateOf("fusion")
    var npuPercent by mutableStateOf(10)
    var appliedMode by mutableStateOf("fusion")
    var appliedNpuPercent by mutableStateOf(10)
    // 0 = 自动，其余为手动选择的具体值
    var contextChoice by mutableStateOf(0)
    var threadChoice by mutableStateOf(0)
    var appliedContextChoice by mutableStateOf(0)
    var appliedThreadChoice by mutableStateOf(0)
    var modelsRevision by mutableStateOf(0)
    var banner by mutableStateOf<String?>(null)
    var errorDialog by mutableStateOf<String?>(null)
    var showAbout by mutableStateOf(false)
    var reprobing by mutableStateOf(false)
    var freeStorageBytes by mutableStateOf(0L)

    val currentModel: ModelEntry?
        get() = models.firstOrNull { it.id == selectedModelId } ?: models.firstOrNull()

    val currentAppliedNpuLayers: Int get() = engine.npuLayers

    val hasPendingChanges: Boolean
        get() = engine.loaded && (
            mode != appliedMode ||
                npuPercent != appliedNpuPercent ||
                contextChoice != appliedContextChoice ||
                threadChoice != appliedThreadChoice
            )

    fun modelFits(entry: ModelEntry): Boolean = caps.ramGb <= 0.0 || caps.ramGb + 0.05 >= entry.minRamGb

    fun modelRamLabel(entry: ModelEntry): String {
        val gb = if (entry.minRamGb >= 10.0) entry.minRamGb.roundToInt() else ceil(entry.minRamGb).toInt()
        return "${gb}GB+ 内存"
    }

    fun hasSpaceFor(entry: ModelEntry): Boolean {
        if (File(entry.path).exists()) return true
        val need = entry.sizeBytes + 96L * 1024L * 1024L
        return freeStorageBytes == 0L || freeStorageBytes >= need
    }

    fun refreshStorage() {
        try {
            val st = StatFs(modelsDir.absolutePath)
            freeStorageBytes = st.availableBytes
        } catch (_: Throwable) {
            freeStorageBytes = 0L
        }
    }

    private fun catalogModels(): List<ModelEntry> = listOf(
        ModelEntry(
            id = "smollm2-360m-q8_0",
            name = "SmolLM2-360M-Instruct",
            subtitle = "超轻量 · 4GB 内存设备也能跑",
            fileName = "smollm2-360m-instruct-q8_0.gguf",
            path = File(modelsDir, "smollm2-360m-instruct-q8_0.gguf").absolutePath,
            sizeBytes = 386404992L,
            quant = "Q8_0",
            family = "SmolLM2",
            paramsLabel = "360M",
            minRamGb = 2.0,
            template = "chatml",
            description = "约 3.6 亿参数的英文小模型，启动最快、占用最低；适合低内存设备或快速体验本地推理。中文能力有限。",
            urls = listOf(
                "https://www.modelscope.cn/models/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/master/smollm2-360m-instruct-q8_0.gguf",
                "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf",
            ),
        ),
        ModelEntry(
            id = "qwen2.5-0.5b-q4_0",
            name = "Qwen2.5-0.5B-Instruct",
            subtitle = "通义千问 · 中文对话小模型",
            fileName = "qwen2.5-0.5b-instruct-q4_0.gguf",
            path = File(modelsDir, "qwen2.5-0.5b-instruct-q4_0.gguf").absolutePath,
            sizeBytes = 428730208L,
            quant = "Q4_0",
            family = "Qwen2.5",
            paramsLabel = "0.5B",
            minRamGb = 2.0,
            template = "chatml",
            description = "约 5 亿参数，中文指令跟随与日常问答，体积小、速度快；4GB 以上设备首选，红米 Turbo 5 Max 默认保留。",
            urls = listOf(
                "https://www.modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/master/qwen2.5-0.5b-instruct-q4_0.gguf",
                "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf",
            ),
            recommended = true,
        ),
        ModelEntry(
            id = "qwen2.5-coder-0.5b-q4_0",
            name = "Qwen2.5-Coder-0.5B-Instruct",
            subtitle = "轻量代码模型 · 低内存写代码",
            fileName = "qwen2.5-coder-0.5b-instruct-q4_0.gguf",
            path = File(modelsDir, "qwen2.5-coder-0.5b-instruct-q4_0.gguf").absolutePath,
            sizeBytes = 428730240L,
            quant = "Q4_0",
            family = "Qwen2.5-Coder",
            paramsLabel = "0.5B",
            minRamGb = 2.0,
            template = "chatml",
            description = "面向代码的 5 亿参数轻量模型，解释语法、写小函数很快；不到 0.5GB，4GB 级设备也能使用的编程助手。",
            urls = listOf(
                "https://www.modelscope.cn/models/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/master/qwen2.5-coder-0.5b-instruct-q4_0.gguf",
                "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q4_0.gguf",
            ),
        ),
        ModelEntry(
            id = "tinyllama-1.1b-chat-q4_0",
            name = "TinyLlama-1.1B-Chat",
            subtitle = "轻量 Llama 架构 · 英文对话",
            fileName = "tinyllama-1.1b-chat-v1.0.q4_0.gguf",
            path = File(modelsDir, "tinyllama-1.1b-chat-v1.0.q4_0.gguf").absolutePath,
            sizeBytes = 637699456L,
            quant = "Q4_0",
            family = "TinyLlama",
            paramsLabel = "1.1B",
            minRamGb = 4.0,
            template = "zephyr",
            description = "约 11 亿参数的紧凑 Llama 架构模型，SentencePiece 分词与 Zephyr 对话模板已适配；英文问答轻快，中文一般，适合 6GB 左右设备。",
            urls = listOf(
                "https://www.modelscope.cn/models/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/master/tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
                "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
            ),
        ),
        ModelEntry(
            id = "llama-3.2-1b-instruct-q4_0",
            name = "Llama-3.2-1B-Instruct",
            subtitle = "Meta Llama 3.2 · 轻量英文指令模型",
            fileName = "Llama-3.2-1B-Instruct-Q4_0.gguf",
            path = File(modelsDir, "Llama-3.2-1B-Instruct-Q4_0.gguf").absolutePath,
            sizeBytes = 773025824L,
            quant = "Q4_0",
            family = "Llama 3.2",
            paramsLabel = "1B",
            minRamGb = 4.0,
            template = "llama3",
            description = "Meta 的 10 亿参数指令模型，已适配 Llama3 相邻配对 RoPE、rope_freqs 频率缩放与官方对话模板；英文对话清晰，推荐 6GB 及以上设备。",
            urls = listOf(
                "https://www.modelscope.cn/models/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/master/Llama-3.2-1B-Instruct-Q4_0.gguf",
                "https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf",
            ),
        ),
        ModelEntry(
            id = "qwen2.5-1.5b-instruct-q4_0",
            name = "Qwen2.5-1.5B-Instruct",
            subtitle = "通义千问 · 6GB 档位均衡之选",
            fileName = "qwen2.5-1.5b-instruct-q4_0.gguf",
            path = File(modelsDir, "qwen2.5-1.5b-instruct-q4_0.gguf").absolutePath,
            sizeBytes = 1066227232L,
            quant = "Q4_0",
            family = "Qwen2.5",
            paramsLabel = "1.5B",
            minRamGb = 6.0,
            template = "chatml",
            description = "约 15 亿参数，中文理解与指令跟随明显强于 0.5B，体积约 1.0GB；推荐 6GB 及以上内存设备。",
            urls = listOf(
                "https://www.modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/master/qwen2.5-1.5b-instruct-q4_0.gguf",
                "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_0.gguf",
            ),
        ),
        ModelEntry(
            id = "qwen2.5-coder-1.5b-q4_0",
            name = "Qwen2.5-Coder-1.5B-Instruct",
            subtitle = "代码补全与解释 · 6GB 档位",
            fileName = "qwen2.5-coder-1.5b-instruct-q4_0.gguf",
            path = File(modelsDir, "qwen2.5-coder-1.5b-instruct-q4_0.gguf").absolutePath,
            sizeBytes = 1066227264L,
            quant = "Q4_0",
            family = "Qwen2.5-Coder",
            paramsLabel = "1.5B",
            minRamGb = 6.0,
            template = "chatml",
            description = "面向代码的 1.5B 模型，适合在手机上解释代码、补全函数、写小脚本；编程向优先于通用对话。",
            urls = listOf(
                "https://www.modelscope.cn/models/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/master/qwen2.5-coder-1.5b-instruct-q4_0.gguf",
                "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_0.gguf",
            ),
        ),
        ModelEntry(
            id = "llama-3.2-3b-instruct-q4_0",
            name = "Llama-3.2-3B-Instruct",
            subtitle = "Meta Llama 3.2 · 3B 英文高质量",
            fileName = "Llama-3.2-3B-Instruct-Q4_0.gguf",
            path = File(modelsDir, "Llama-3.2-3B-Instruct-Q4_0.gguf").absolutePath,
            sizeBytes = 1921909184L,
            quant = "Q4_0",
            family = "Llama 3.2",
            paramsLabel = "3B",
            minRamGb = 9.0,
            template = "llama3",
            description = "约 30 亿参数的 Llama 3.2 指令模型，英文写作、总结与推理质量更高；约 1.8GB，推荐 12GB 及以上内存设备。",
            urls = listOf(
                "https://www.modelscope.cn/models/unsloth/Llama-3.2-3B-Instruct-GGUF/resolve/master/Llama-3.2-3B-Instruct-Q4_0.gguf",
                "https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0.gguf",
            ),
        ),
        ModelEntry(
            id = "qwen2.5-3b-instruct-q4_0",
            name = "Qwen2.5-3B-Instruct",
            subtitle = "通义千问 · 12GB 档位高质量",
            fileName = "qwen2.5-3b-instruct-q4_0.gguf",
            path = File(modelsDir, "qwen2.5-3b-instruct-q4_0.gguf").absolutePath,
            sizeBytes = 1997879712L,
            quant = "Q4_0",
            family = "Qwen2.5",
            paramsLabel = "3B",
            minRamGb = 9.0,
            template = "chatml",
            description = "约 30 亿参数，中文问答、总结与推理质量更高；约 1.9GB，量化权重全部走 GPU，推荐 12GB 及以上设备。",
            urls = listOf(
                "https://www.modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/master/qwen2.5-3b-instruct-q4_0.gguf",
                "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_0.gguf",
            ),
        ),
        ModelEntry(
            id = "qwen2.5-coder-3b-q4_0",
            name = "Qwen2.5-Coder-3B-Instruct",
            subtitle = "代码进阶 · 12GB 档位",
            fileName = "qwen2.5-coder-3b-instruct-q4_0.gguf",
            path = File(modelsDir, "qwen2.5-coder-3b-instruct-q4_0.gguf").absolutePath,
            sizeBytes = 1997879744L,
            quant = "Q4_0",
            family = "Qwen2.5-Coder",
            paramsLabel = "3B",
            minRamGb = 9.0,
            template = "chatml",
            description = "约 30 亿参数的代码模型，复杂函数补全、调试与多文件代码理解比 1.5B 更强；约 1.9GB，推荐 12GB 及以上设备。",
            urls = listOf(
                "https://www.modelscope.cn/models/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/master/qwen2.5-coder-3b-instruct-q4_0.gguf",
                "https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_0.gguf",
            ),
        ),
        ModelEntry(
            id = "qwen2.5-coder-7b-q4_0",
            name = "Qwen2.5-Coder-7B-Instruct",
            subtitle = "代码旗舰 · 16GB 大内存专属",
            fileName = "qwen2.5-coder-7b-instruct-q4_0.gguf",
            path = File(modelsDir, "qwen2.5-coder-7b-instruct-q4_0.gguf").absolutePath,
            sizeBytes = 4431390720L,
            quant = "Q4_0",
            family = "Qwen2.5-Coder",
            paramsLabel = "7B",
            minRamGb = 15.0,
            template = "chatml",
            description = "约 70 亿参数代码模型，需要约 4.1GB 下载空间与 16GB 内存；GPU 以 Q4_0/Q8_0 原生量化权重驻留，不再膨胀成 FP16。",
            urls = listOf(
                "https://www.modelscope.cn/models/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/master/qwen2.5-coder-7b-instruct-q4_0.gguf",
                "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_0.gguf",
            ),
        ),
    )

    fun gpuSplitText(): String {
        val total = if (engine.loaded && engine.layers > 0) engine.layers else 24
        val npu = if (mode == "fusion" && npuPercent > 0) max(1, (total * npuPercent / 100.0).roundToInt().coerceIn(1, total)) else 0
        val gpu = total - npu
        return if (mode == "fusion") "$gpu 层 GPU · $npu 层 NPU · CPU 协同" else "全部在 GPU 上运行"
    }

    init {
        try {
            handle = NativeBridge.nativeCreate()
        } catch (t: Throwable) {
            errorDialog = "加载本地推理引擎失败：${t.message}"
        }
        mode = prefs.getString("mode", "fusion") ?: "fusion"
        if (mode == "hybrid") mode = "fusion"
        if (mode != "fusion" && mode != "gpu" && mode != "cpu") mode = "fusion"
        appliedMode = mode
        npuPercent = prefs.getInt("npu_percent", 10)
        appliedNpuPercent = npuPercent
        val savedContext = prefs.getInt("context_choice", 0)
        contextChoice = if (savedContext in CONTEXT_CHOICES) savedContext else 0
        appliedContextChoice = contextChoice
        val savedThreads = prefs.getInt("thread_choice", 0)
        threadChoice = if (savedThreads in THREAD_CHOICES) savedThreads else 0
        appliedThreadChoice = threadChoice
        selectedModelId = prefs.getString("selected_model", "qwen2.5-0.5b-q4_0") ?: "qwen2.5-0.5b-q4_0"
        rebuildModelList()
        refreshStorage()
        probeAsync()
    }

    private fun rebuildModelList() {
        val list = catalogModels().toMutableList()
        try {
            val arr = JSONArray(prefs.getString("imported_models", "[]") ?: "[]")
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                val path = o.getString("path")
                if (File(path).exists()) {
                    val size = o.optLong("size", File(path).length())
                    val estRam = max(2.0, size / 1073741824.0 * 1.5 + 1.0)
                    list.add(
                        ModelEntry(
                            id = o.getString("id"),
                            name = o.getString("name"),
                            subtitle = "本地导入 GGUF",
                            fileName = File(path).name,
                            path = path,
                            sizeBytes = size,
                            quant = o.optString("quant", "GGUF"),
                            family = "Imported",
                            paramsLabel = "?",
                            minRamGb = estRam,
                            template = "chatml",
                            description = "从手机存储导入的本地模型，数据仅保存在本机。建议使用 Q4_0 / Q8_0 量化；Q4_K / Q6_K 等权重会在加载时转换为 Q8_0。",
                            imported = true,
                        )
                    )
                }
            }
        } catch (_: Throwable) {
        }
        models = list
        if (list.none { it.id == selectedModelId }) {
            selectedModelId = list.firstOrNull()?.id ?: "qwen2.5-0.5b-q4_0"
            prefs.edit().putString("selected_model", selectedModelId).apply()
        }
    }

    private fun saveImported(list: List<ModelEntry>) {
        val arr = JSONArray()
        for (m in list.filter { it.imported }) {
            arr.put(JSONObject().put("id", m.id).put("name", m.name).put("path", m.path).put("size", m.sizeBytes).put("quant", m.quant))
        }
        prefs.edit().putString("imported_models", arr.toString()).apply()
    }

    private fun sysProp(key: String): String = try {
        val cls = Class.forName("android.os.SystemProperties")
        val getter = cls.getMethod("get", String::class.java, String::class.java)
        (getter.invoke(null, key, "") as? String)?.trim() ?: ""
    } catch (_: Throwable) {
        ""
    }

    private fun prettyDeviceName(raw: String): String {
        var s = raw.trim()
        if (s.isEmpty()) return s
        s = s.replace(Regex("(?i)\\bREDMI\\b"), "红米")
        s = s.replace(Regex("(?i)\\bXiaomi\\b"), "小米")
        s = s.replace(Regex("(?i)\\bOnePlus\\b"), "一加")
        s = s.replace(Regex("(?i)\\bOPPO\\b"), "OPPO")
        s = s.replace(Regex("(?i)\\bvivo\\b"), "vivo")
        s = s.replace(Regex("(?i)\\bsamsung\\b"), "三星")
        s = s.replace(Regex("(?i)\\bHONOR\\b"), "荣耀")
        return s
    }

    private fun detectHyperOsName(): String {
        val name = sysProp("ro.mi.os.version.name")
        val major = sysProp("ro.mi.os.version.major")
        if (name.isNotBlank() || major.isNotBlank()) {
            val src = name.ifBlank { major }
            val osMatch = Regex("(?i)OS\\s*(\\d+)").find(src)
            if (osMatch != null) return "澎湃 OS ${osMatch.groupValues[1]}"
            val num = Regex("(\\d+)").find(src)
            if (num != null) return "澎湃 OS ${num.groupValues[1]}"
            return "澎湃 OS"
        }
        val miui = sysProp("ro.miui.ui.version.name")
        if (miui.isNotBlank()) return "MIUI $miui"
        return "Android ${Build.VERSION.RELEASE}"
    }

    private fun prettyOs(): String {
        val manufacturer = Build.MANUFACTURER ?: ""
        val brand = Build.BRAND ?: ""
        val miOs = sysProp("ro.mi.os.version.name")
        val miui = sysProp("ro.miui.ui.version.name")
        val isXiaomi = listOf(manufacturer, brand).any { it.contains("xiaomi", true) || it.contains("redmi", true) } || miOs.isNotBlank() || miui.isNotBlank()
        if (isXiaomi) return detectHyperOsName()
        val colorOs = sysProp("ro.build.version.oplusrom")
        if (colorOs.isNotBlank()) return "ColorOS ${colorOs.take(6)}"
        val origin = sysProp("ro.vivo.os.version")
        if (origin.isNotBlank()) return "OriginOS $origin"
        val harmony = sysProp("hw_sc.build.platform.version")
        if (harmony.isNotBlank()) return "HarmonyOS $harmony"
        val oneUi = sysProp("ro.build.version.oneui")
        if (oneUi.isNotBlank()) return "One UI $oneUi"
        return "Android ${Build.VERSION.RELEASE}"
    }

    private fun prettySoc(socRaw: String): String {
        val s = socRaw.trim()
        if (s.contains("9500", true) || s.contains("mt6991", true)) return "天玑 9500s · MT6991"
        val low = s.lowercase(Locale.ROOT)
        return when {
            low.contains("mediatek") || low.startsWith("mt") -> "MediaTek $s"
            low.startsWith("sm") || low.startsWith("msm") -> "Qualcomm $s"
            low.contains("exynos") -> "Samsung $s"
            low.contains("tensor") -> "Google $s"
            low.contains("kirin") -> "HiSilicon $s"
            low.contains("unisoc") || low.startsWith("ums") -> "Unisoc $s"
            s.isBlank() -> "未知"
            else -> s
        }
    }

    private fun runProbe(): DeviceCaps {
        val manufacturer = Build.MANUFACTURER ?: ""
        val brand = Build.BRAND ?: ""
        val model = Build.MODEL ?: ""
        val marketRaw = listOf(
            "ro.product.marketname", "ro.product.vendor.marketname",
            "ro.product.odm.marketname", "ro.product.system.marketname"
        ).map { sysProp(it) }.firstOrNull { it.isNotBlank() } ?: ""
        val am = app.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        val ramGb = mi.totalMem.toDouble() / (1024.0 * 1024.0 * 1024.0)
        var soc = ""
        try {
            if (Build.VERSION.SDK_INT >= 31) soc = Build.SOC_MODEL ?: ""
        } catch (_: Throwable) {
        }
        if (soc.isBlank()) soc = sysProp("ro.soc.model")
        if (soc.isBlank()) soc = sysProp("ro.board.platform")
        if (soc.isBlank()) soc = sysProp("ro.hardware")
        if (soc.isBlank()) soc = Build.HARDWARE ?: ""
        val socIds = listOf(soc, sysProp("ro.board.platform"), sysProp("ro.hardware"), sysProp("ro.boot.hardware"), Build.HARDWARE ?: "")
        val is9500s = socIds.any { it.contains("9500", true) || it.contains("mt6991", true) }
        val socDisplay = prettySoc(if (is9500s) "9500s" else soc)
        val osName = prettyOs()
        val turboName = listOf(marketRaw, model).any { it.contains("Turbo 5 Max", true) }
        val isTurbo5Max = turboName || (is9500s && ramGb >= 14.0 && (marketRaw.isBlank() || marketRaw.contains("turbo", true)))
        val displayName = when {
            isTurbo5Max -> "红米 Turbo 5 Max"
            marketRaw.isNotBlank() -> prettyDeviceName(marketRaw)
            else -> prettyDeviceName("$manufacturer $model".trim())
        }
        val cores = Runtime.getRuntime().availableProcessors()
        val base = DeviceCaps(
            probed = true,
            soc = socDisplay,
            deviceName = displayName,
            marketName = marketRaw,
            osName = osName,
            isTurbo5Max = isTurbo5Max,
            abi = Build.SUPPORTED_ABIS.firstOrNull() ?: "",
            android = "Android ${Build.VERSION.RELEASE} · API ${Build.VERSION.SDK_INT}",
            ramGb = ramGb,
            cpuCores = cores,
            cpuThreads = cores.coerceIn(2, 8),
            gpuAvailable = false,
            gpuName = "探测中…",
            npuStatus = "探测中…",
        )
        return try {
            val j = JSONObject(NativeBridge.nativeProbe())
            base.copy(
                gpuAvailable = j.optBoolean("gpuAvailable", false),
                gpuName = j.optString("gpuName", ""),
                gpuError = j.optString("gpuError", ""),
                npuAvailable = j.optBoolean("npuAvailable", false),
                npuStatus = j.optString("npuStatus", ""),
                npuVersion = j.optString("npuVersion", ""),
                npuDevice = j.optString("npuDevice", ""),
                npuDevices = j.optString("npuDevices", ""),
                npuDiagnostics = j.optString("npuDiagnostics", ""),
                cpuCores = j.optInt("cpuCores", cores),
                cpuThreads = j.optInt("cpuThreads", cores.coerceIn(2, 8)),
            )
        } catch (t: Throwable) {
            base.copy(npuStatus = "探测异常：${t.message}", gpuError = t.message ?: "")
        }
    }

    private fun contextForDevice(): Int = when {
        caps.ramGb >= 11.5 -> 4096
        caps.ramGb >= 6.5 -> 2048
        caps.ramGb > 0.0 -> 1024
        else -> 2048
    }

    fun effectiveContext(): Int {
        val chosen = contextChoice
        return if (chosen > 0 && chosen in CONTEXT_CHOICES) chosen else contextForDevice()
    }

    fun effectiveThreads(): Int {
        val chosen = threadChoice
        if (chosen > 0 && chosen in THREAD_CHOICES) return chosen
        val probed = caps.cpuThreads
        return if (probed > 0) probed else Runtime.getRuntime().availableProcessors().coerceIn(2, 8)
    }

    fun selectContextChoice(value: Int) {
        if (downloading || loading || generating || importing) return
        if (value !in CONTEXT_CHOICES) return
        contextChoice = value
        prefs.edit().putInt("context_choice", value).apply()
    }

    fun selectThreadChoice(value: Int) {
        if (downloading || loading || generating || importing) return
        if (value !in THREAD_CHOICES) return
        threadChoice = value
        prefs.edit().putInt("thread_choice", value).apply()
    }

    private fun applyDeviceProfileIfNeeded() {
        if (!caps.probed) return
        if (prefs.getBoolean("fusionlm_profile_v2", false)) return
        val newMode = if (caps.gpuAvailable) "fusion" else "cpu"
        val newNpuPercent = if (caps.gpuAvailable && caps.npuAvailable && caps.ramGb >= 5.5) 10 else 0
        mode = newMode
        npuPercent = newNpuPercent
        appliedMode = mode
        appliedNpuPercent = npuPercent
        prefs.edit()
            .putString("mode", mode)
            .putInt("npu_percent", npuPercent)
            .putBoolean("fusionlm_profile_v2", true)
            .apply()
    }

    private fun probeAsync() {
        viewModelScope.launch {
            val c = withContext(Dispatchers.IO) { runProbe() }
            caps = c
            applyDeviceProfileIfNeeded()
            refreshStorage()
            val m = currentModel
            if (!loading && m != null && File(m.path).exists()) {
                if (modelFits(m)) {
                    loadModel(m, mode, npuPercent, true)
                } else {
                    banner = "已检测到 ${m.name}，但它需要至少 ${modelRamLabel(m)}，本机内存不足；请到模型库选择更轻量的模型。"
                }
            }
        }
    }

    fun reprobe() {
        if (reprobing) return
        reprobing = true
        viewModelScope.launch {
            val c = withContext(Dispatchers.IO) { runProbe() }
            caps = c
            reprobing = false
        }
    }

    fun selectModel(id: String) {
        if (generating || loading) return
        selectedModelId = id
        prefs.edit().putString("selected_model", id).apply()
    }

    fun applyAndReload() {
        val m = currentModel ?: return
        if (!modelFits(m)) {
            errorDialog = "${m.name} 需要至少 ${modelRamLabel(m)}，本机可用总内存约 ${String.format(Locale.US, "%.1f", caps.ramGb)}GB。请选择更轻量的模型。"
            return
        }
        prefs.edit()
            .putString("mode", mode)
            .putInt("npu_percent", npuPercent)
            .putInt("context_choice", contextChoice)
            .putInt("thread_choice", threadChoice)
            .apply()
        loadModel(m, mode, npuPercent, false)
    }

    fun downloadAndLoad(entry: ModelEntry) {
        if (downloading || loading || generating || importing) return
        if (!modelFits(entry)) {
            errorDialog = "内存不足：${entry.name} 建议至少 ${modelRamLabel(entry)}，本机总内存约 ${String.format(Locale.US, "%.1f", caps.ramGb)}GB。"
            return
        }
        refreshStorage()
        if (!hasSpaceFor(entry)) {
            errorDialog = "存储空间不足：下载 ${entry.name} 需要约 ${entry.sizeBytes / 1048576}MB 并预留临时空间，请清理手机存储后重试。"
            return
        }
        if (downloading || loading || generating || importing) return
        selectedModelId = entry.id
        prefs.edit().putString("selected_model", entry.id).apply()
        val target = File(entry.path)
        if (entry.imported || target.exists()) {
            loadModel(entry, mode, npuPercent, false)
            return
        }
        downloading = true
        downloadProgress = 0f
        downloadText = "准备下载…"
        banner = null
        viewModelScope.launch {
            try {
                withContext(Dispatchers.IO) { downloadEntry(entry, target) }
                downloading = false
                downloadProgress = 1f
                refreshStorage()
                loadModel(entry, mode, npuPercent, false)
            } catch (t: Throwable) {
                downloading = false
                errorDialog = "模型下载失败：${t.message ?: "网络异常"}\n\n可切换网络后重试（支持断点续传），或从「模型库」导入已下载的 GGUF 文件。"
            }
        }
    }

    private suspend fun downloadEntry(entry: ModelEntry, target: File) {
        val part = File(target.path + ".part")
        var lastErr: Throwable? = null
        for (url in entry.urls) {
            try {
                downloadWithResume(url, part, entry.sizeBytes) { got ->
                    main.post {
                        downloadProgress = (got.toFloat() / entry.sizeBytes.coerceAtLeast(1)).coerceIn(0f, 1f)
                        downloadText = "正在下载 · ${got / 1048576} / ${entry.sizeBytes / 1048576} MB"
                    }
                }
                if (part.length() != entry.sizeBytes) throw IOException("下载文件大小不符（${part.length()}/${entry.sizeBytes}）")
                val magic = ByteArray(4)
                part.inputStream().use { it.read(magic) }
                if (String(magic) != "GGUF") throw IOException("下载的文件不是有效的 GGUF 模型")
                if (target.exists()) target.delete()
                if (!part.renameTo(target)) throw IOException("无法保存模型文件")
                return
            } catch (t: Throwable) {
                lastErr = t
            }
        }
        throw lastErr ?: IOException("没有可用的下载地址")
    }

    private fun downloadWithResume(url: String, part: File, expected: Long, onBytes: (Long) -> Unit) {
        var existing = if (part.exists()) part.length() else 0L
        if (expected > 0 && existing >= expected) return
        var conn: HttpURLConnection? = null
        var attempt = 0
        while (attempt < 3) {
            attempt++
            try {
                existing = if (part.exists()) part.length() else 0L
                conn = (URL(url).openConnection() as HttpURLConnection).apply {
                    connectTimeout = 20000
                    readTimeout = 30000
                    instanceFollowRedirects = true
                    setRequestProperty("User-Agent", "Mozilla/5.0 FusionLM/2.0")
                    if (existing > 0) setRequestProperty("Range", "bytes=$existing-")
                }
                val code = conn.responseCode
                if (code == 200) {
                    if (existing > 0) { existing = 0; part.delete() }
                } else if (code != 206) {
                    throw IOException("HTTP $code")
                }
                conn.inputStream.use { input ->
                    FileOutputStream(part, existing > 0).use { out ->
                        val buf = ByteArray(128 * 1024)
                        var total = existing
                        var lastReport = 0L
                        while (true) {
                            val n = input.read(buf)
                            if (n < 0) break
                            out.write(buf, 0, n)
                            total += n
                            if (total - lastReport >= 512 * 1024) { onBytes(total); lastReport = total }
                        }
                        out.flush()
                        onBytes(total)
                    }
                }
                conn.disconnect()
                val len = part.length()
                if (expected > 0 && len < expected) {
                    if (attempt >= 3) throw IOException("连接中断，已下载 $len/$expected 字节")
                    continue
                }
                if (expected > 0 && len > expected) {
                    part.delete()
                    throw IOException("服务器返回的文件大于预期（$len/$expected）")
                }
                return
            } catch (t: Throwable) {
                try { conn?.disconnect() } catch (_: Throwable) {}
                if (attempt >= 3) throw t
            }
        }
    }

    fun loadModel(entry: ModelEntry, loadMode: String, percent: Int, silent: Boolean) {
        if (handle == 0L) { errorDialog = "本地引擎未初始化"; return }
        if (loading || generating) return
        if (!modelFits(entry)) {
            errorDialog = "内存不足：${entry.name} 需要至少 ${modelRamLabel(entry)}，本机总内存约 ${String.format(Locale.US, "%.1f", caps.ramGb)}GB。"
            return
        }
        val file = File(entry.path)
        if (!file.exists()) { errorDialog = "模型文件不存在，请先下载或导入"; return }
        loading = true
        loadedModelId = null
        loadingProgress = 0
        loadingStage = if (silent) "正在加载上次使用的模型…" else "准备加载模型…"
        banner = null
        appliedMode = loadMode
        appliedNpuPercent = percent
        appliedContextChoice = contextChoice
        appliedThreadChoice = threadChoice
        val threads = effectiveThreads()
        val opts = JSONObject()
            .put("mode", loadMode)
            .put("npuPercent", if (loadMode == "fusion") percent else 0)
            .put("context", effectiveContext())
            .put("threads", threads)
            .toString()
        viewModelScope.launch {
            var resultJson = ""
            var failure: String? = null
            withContext(Dispatchers.IO) {
                try {
                    val cb = object : NativeCallback {
                        override fun onEvent(type: String, data: String) {
                            if (type == "progress") {
                                val cut = data.lastIndexOf('|')
                                val msg = if (cut > 0) data.substring(0, cut) else data
                                val pct = if (cut > 0) data.substring(cut + 1).toIntOrNull() ?: 0 else 0
                                main.post { loadingStage = msg; loadingProgress = pct.coerceIn(0, 100) }
                            }
                        }
                    }
                    resultJson = NativeBridge.nativeLoad(handle, entry.path, opts, cb)
                } catch (t: Throwable) {
                    failure = t.message ?: t.javaClass.simpleName
                }
            }
            loading = false
            if (failure != null) {
                errorDialog = "加载模型失败：$failure"
                return@launch
            }
            val info = parseEngineInfo(resultJson)
            engine = info
            if (info.loaded) {
                loadedModelId = entry.id
                messages = emptyList()
                input = ""
                banner = if (info.fallbackReason.isNotBlank()) info.fallbackReason else null
                loadingProgress = 100
            } else {
                errorDialog = info.error.ifBlank { "模型加载失败" }
            }
        }
    }

    private fun parseEngineInfo(json: String): EngineInfo {
        return try {
            val j = JSONObject(json)
            EngineInfo(
                loaded = j.optBoolean("loaded", false),
                modelName = j.optString("modelName", ""),
                arch = j.optString("arch", ""),
                layers = j.optInt("layers", 0),
                embd = j.optInt("embd", 0),
                ffn = j.optInt("ffn", 0),
                heads = j.optInt("heads", 0),
                kvHeads = j.optInt("kvHeads", 0),
                vocab = j.optInt("vocab", 0),
                context = j.optInt("context", 2048),
                mode = j.optString("mode", "fusion"),
                backend = j.optString("backend", "cpu"),
                gpuName = j.optString("gpuName", ""),
                npuStatus = j.optString("npuStatus", ""),
                npuVersion = j.optString("npuVersion", ""),
                npuDevice = j.optString("npuDevice", ""),
                npuLayers = j.optInt("npuLayers", 0),
                npuStartLayer = j.optInt("npuStartLayer", 30),
                gpuLayers = j.optInt("gpuLayers", 0),
                attentionLayers = j.optInt("attentionLayers", 0),
                cpuAssist = j.optBoolean("cpuAssist", false),
                cpuThreads = j.optInt("cpuThreads", 0),
                addBos = j.optBoolean("addBos", false),
                loadMs = j.optLong("loadMs", 0),
                fallbackReason = j.optString("fallbackReason", ""),
                error = j.optString("error", ""),
            )
        } catch (t: Throwable) {
            EngineInfo(loaded = false, error = "解析引擎返回失败：${t.message}")
        }
    }

    fun sendMessage(preset: String? = null) {
        val text = (preset ?: input).trim()
        if (text.isEmpty()) return
        if (generating || loading) return
        if (!engine.loaded) {
            banner = "请先在首页下载并加载模型"
            screen = Screen.Home
            return
        }
        if (handle == 0L) return
        input = ""
        val user = ChatMessage(id = nextMsgId++, role = "user", text = text)
        val assistantId = nextMsgId++
        messages = messages + user + ChatMessage(id = assistantId, role = "assistant", text = "", streaming = true)
        generating = true
        val history = messages.filter { !it.isError && it.text.isNotBlank() && it.role != "assistant" || (it.role == "assistant" && it.id != assistantId && it.text.isNotBlank()) }
            .filter { it.id != assistantId }
            .map { it.copy(text = it.text.trim()) }
        val prompt = buildPrompt(history)
        val params = JSONObject()
            .put("maxTokens", 384)
            .put("temperature", 0.7)
            .put("topP", 0.8)
            .put("topK", 20)
            .put("repetitionPenalty", 1.1)
            .put("seed", -1)
            .toString()
        viewModelScope.launch {
            var resultJson = ""
            var failure: String? = null
            withContext(Dispatchers.IO) {
                try {
                    val cb = object : NativeCallback {
                        override fun onEvent(type: String, data: String) {
                            if (type == "token") {
                                main.post { appendToken(assistantId, data) }
                            } else if (type == "error") {
                                main.post { appendToken(assistantId, "\n[错误] $data") }
                            }
                        }
                    }
                    resultJson = NativeBridge.nativeGenerate(handle, prompt, params, cb)
                } catch (t: Throwable) {
                    failure = t.message ?: t.javaClass.simpleName
                }
            }
            finishGeneration(assistantId, resultJson, failure)
        }
    }

    private fun appendToken(id: Long, token: String) {
        messages = messages.map { if (it.id == id) it.copy(text = it.text + token) else it }
    }

    private fun finishGeneration(id: Long, resultJson: String, failure: String?) {
        generating = false
        val old = messages.firstOrNull { it.id == id } ?: return
        if (failure != null) {
            messages = messages.map {
                if (it.id == id) it.copy(streaming = false, isError = old.text.isBlank(), text = if (old.text.isBlank()) "生成失败：$failure" else old.text + "\n\n[已中断] $failure") else it
            }
            return
        }
        try {
            val j = JSONObject(resultJson)
            if (!j.optBoolean("ok", false)) {
                val err = j.optString("error", "推理失败")
                messages = messages.map { if (it.id == id) it.copy(streaming = false, isError = true, text = if (old.text.isBlank()) "生成失败：$err" else old.text + "\n\n[已中断] $err") else it }
                return
            }
            val backend = j.optString("backend", "cpu")
            val modeOut = j.optString("mode", "fusion")
            val gpuLayers = j.optInt("gpuLayers", 0)
            val npuLayers = j.optInt("npuLayers", 0)
            val cpuThreads = j.optInt("cpuThreads", engine.cpuThreads)
            val tps = j.optInt("tokPerSec", 0)
            val ttft = j.optLong("ttftMs", 0)
            val stopped = j.optBoolean("stopped", false)
            val cacheReused = j.optInt("cacheReused", 0).coerceAtLeast(0)
            val route = when {
                backend == "gpu" && modeOut == "fusion" && npuLayers > 0 -> "CPU 下投影/头 + GPU $gpuLayers 层 + NPU $npuLayers 层"
                backend == "gpu" && modeOut == "fusion" -> "CPU 输出头 + GPU $gpuLayers 层"
                backend == "gpu" -> "Vulkan GPU · $gpuLayers 层"
                else -> "CPU 量化 · $cpuThreads 线程"
            }
            val meta = buildString {
                append("$route · $tps tok/s · 首字 ${String.format(Locale.US, "%.1f", ttft / 1000.0)}s")
                if (stopped) append(" · 已停止")
                if (cacheReused > 0) append(" · 复用 $cacheReused tokens")
            }
            messages = messages.map {
                if (it.id == id) it.copy(
                    streaming = false,
                    meta = meta,
                    backend = backend,
                    mode = modeOut,
                    gpuLayers = gpuLayers,
                    npuLayers = npuLayers,
                    cpuThreads = cpuThreads,
                    tokPerSec = tps,
                    ttftMs = ttft,
                    cacheReused = cacheReused,
                    stopped = stopped,
                ) else it
            }
        } catch (t: Throwable) {
            messages = messages.map { if (it.id == id) it.copy(streaming = false, isError = true, text = old.text + "\n\n[响应解析失败]") else it }
        }
    }

    fun stopGeneration() {
        if (generating && handle != 0L) {
            try { NativeBridge.nativeStop(handle) } catch (_: Throwable) {}
        }
    }

    fun clearChat() {
        if (generating) return
        messages = emptyList()
    }

    private fun buildPrompt(history: List<ChatMessage>): String {
        val sys = "你是一个简洁、可靠的中文助手，名字叫 FusionLM。回答准确、直接。"
        val tmpl = currentModel?.template ?: if (engine.arch == "llama") "llama3" else "chatml"
        val sb = StringBuilder()
        when (tmpl) {
            "llama3" -> {
                if (!engine.addBos) sb.append("<|begin_of_text|>")
                sb.append("<|start_header_id|>system<|end_header_id|>\n\n").append(sys).append("<|eot_id|>")
                for (m in history) {
                    if (m.role == "user" || m.role == "assistant") {
                        sb.append("<|start_header_id|>").append(m.role).append("<|end_header_id|>\n\n")
                            .append(m.text.trim()).append("<|eot_id|>")
                    }
                }
                sb.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            }
            "zephyr" -> {
                sb.append("<|system|>\n").append(sys).append("</s>\n")
                for (m in history) {
                    if (m.role == "user") sb.append("<|user|>\n").append(m.text.trim()).append("</s>\n")
                    else if (m.role == "assistant") sb.append("<|assistant|>\n").append(m.text.trim()).append("</s>\n")
                }
                sb.append("<|assistant|>\n")
            }
            else -> {
                sb.append("<|im_start|>system\n").append(sys).append("<|im_end|>\n")
                for (m in history) {
                    if (m.role == "user" || m.role == "assistant") {
                        sb.append("<|im_start|>").append(m.role).append("\n").append(m.text.trim()).append("<|im_end|>\n")
                    }
                }
                sb.append("<|im_start|>assistant\n")
            }
        }
        return sb.toString()
    }

    fun importLocal(uri: Uri) {
        if (downloading || loading || generating || importing) return
        importing = true
        importText = "正在导入本地模型…"
        viewModelScope.launch {
            var entry: ModelEntry? = null
            var err: String? = null
            withContext(Dispatchers.IO) {
                try {
                    var displayName = "本地模型.gguf"
                    try {
                        app.contentResolver.query(uri, null, null, null, null)?.use { c ->
                            if (c.moveToFirst()) {
                                val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                                if (idx >= 0) displayName = c.getString(idx) ?: displayName
                            }
                        }
                    } catch (_: Throwable) {
                    }
                    if (!displayName.lowercase(Locale.ROOT).endsWith(".gguf")) displayName += ".gguf"
                    val id = "import_" + System.currentTimeMillis()
                    val dest = File(modelsDir, id + ".gguf")
                    app.contentResolver.openInputStream(uri)?.use { input ->
                        FileOutputStream(dest).use { out ->
                            val buf = ByteArray(256 * 1024)
                            var total = 0L
                            var lastReport = 0L
                            while (true) {
                                val n = input.read(buf)
                                if (n < 0) break
                                out.write(buf, 0, n)
                                total += n
                                if (total - lastReport > 2 * 1024 * 1024) {
                                    lastReport = total
                                    main.post { importText = "正在导入本地模型 · ${total / 1048576} MB" }
                                }
                            }
                        }
                    } ?: throw IOException("无法读取所选文件")
                    val niceName = displayName.removeSuffix(".gguf").take(40).ifBlank { "本地模型" }
                    val size = dest.length()
                    entry = ModelEntry(
                        id = id,
                        name = niceName,
                        subtitle = "本地导入 GGUF",
                        fileName = dest.name,
                        path = dest.absolutePath,
                        sizeBytes = size,
                        quant = "GGUF",
                        family = "Imported",
                        paramsLabel = "?",
                        minRamGb = max(2.0, size / 1073741824.0 * 1.5 + 1.0),
                        template = "chatml",
                        description = "从手机存储导入的本地模型，数据仅保存在本机。",
                        imported = true,
                    )
                } catch (t: Throwable) {
                    err = t.message ?: "导入失败"
                }
            }
            importing = false
            val e = entry
            if (e != null) {
                val next = models + e
                models = next
                saveImported(next)
                selectedModelId = e.id
                prefs.edit().putString("selected_model", e.id).apply()
                screen = Screen.Home
                loadModel(e, mode, npuPercent, false)
            } else if (err != null) {
                errorDialog = "导入失败：$err"
            }
        }
    }

    private fun deleteModelFiles(entry: ModelEntry) {
        val f = File(entry.path)
        val part = File(entry.path + ".part")
        val safeDir = try { modelsDir.canonicalPath } catch (_: Throwable) { modelsDir.absolutePath }
        try {
            if (f.exists() && f.parentFile?.canonicalPath == safeDir) f.delete()
        } catch (_: Throwable) {
        }
        try {
            if (part.exists() && part.parentFile?.canonicalPath == safeDir) part.delete()
        } catch (_: Throwable) {
        }
    }

    private fun fallbackSelectedModelId(): String =
        models.firstOrNull { it.id == "qwen2.5-0.5b-q4_0" }?.id
            ?: models.firstOrNull()?.id
            ?: "qwen2.5-0.5b-q4_0"

    fun deleteImported(entry: ModelEntry) {
        if (!entry.imported || downloading || loading || generating || importing) return
        if (engine.loaded && loadedModelId == entry.id) return
        deleteModelFiles(entry)
        val next = models.filter { it.id != entry.id }
        models = next
        saveImported(next)
        if (selectedModelId == entry.id) {
            selectedModelId = fallbackSelectedModelId()
            prefs.edit().putString("selected_model", selectedModelId).apply()
        }
        refreshStorage()
        modelsRevision++
    }

    /** 删除已下载的内置模型权重；内置条目仍保留在模型库中，可随时重新下载。 */
    fun deleteBuiltInModel(entry: ModelEntry) {
        if (entry.imported) return
        if (downloading || loading || generating || importing) return
        if (engine.loaded && loadedModelId == entry.id) return
        deleteModelFiles(entry)
        refreshStorage()
        rebuildModelList()
        if (selectedModelId == entry.id) {
            selectedModelId = fallbackSelectedModelId()
            prefs.edit().putString("selected_model", selectedModelId).apply()
        }
        modelsRevision++
    }

    fun importFromUrl(url: String) {
        if (downloading || loading || generating || importing) return
        val trimmed = url.trim()
        if (!trimmed.startsWith("http://") && !trimmed.startsWith("https://")) {
            errorDialog = "请输入有效的 http(s) 下载链接"
            return
        }
        importing = true
        importText = "连接模型地址…"
        viewModelScope.launch {
            var entry: ModelEntry? = null
            var err: String? = null
            withContext(Dispatchers.IO) {
                try {
                    val id = "url_" + System.currentTimeMillis()
                    val dest = File(modelsDir, id + ".gguf")
                    val part = File(dest.path + ".part")
                    val name = trimmed.substringAfterLast('/').substringBefore('?').ifBlank { "下载模型.gguf" }
                    var expected = 0L
                    try {
                        var probe: HttpURLConnection? = null
                        for (pass in 0..5) {
                            probe = (URL(trimmed).openConnection() as HttpURLConnection).apply {
                                connectTimeout = 15000; readTimeout = 15000; instanceFollowRedirects = true
                                requestMethod = "HEAD"; setRequestProperty("User-Agent", "Mozilla/5.0 FusionLM/2.0")
                            }
                            val code = probe.responseCode
                            if (code in 300..399) {
                                val loc = probe.getHeaderField("Location") ?: break
                                probe.disconnect()
                                var nextUrl: String = if (loc.startsWith("http")) loc else URL(URL(trimmed), loc).toString()
                                for (p2 in 0..5) {
                                    val pconn = (URL(nextUrl).openConnection() as HttpURLConnection).apply {
                                        connectTimeout = 15000; readTimeout = 15000; requestMethod = "HEAD"; instanceFollowRedirects = true
                                        setRequestProperty("User-Agent", "Mozilla/5.0 FusionLM/2.0")
                                    }
                                    val c2 = pconn.responseCode
                                    if (c2 in 200..299) {
                                        expected = pconn.contentLengthLong.coerceAtLeast(0)
                                        pconn.disconnect(); break
                                    }
                                    val l2 = pconn.getHeaderField("Location")
                                    pconn.disconnect()
                                    if (l2 == null) break
                                    nextUrl = if (l2.startsWith("http")) l2 else URL(URL(nextUrl), l2).toString()
                                }
                                break
                            }
                            if (code in 200..299) expected = probe.contentLengthLong.coerceAtLeast(0)
                            probe.disconnect()
                            break
                        }
                    } catch (_: Throwable) {
                    }
                    importText = "正在下载模型…"
                    downloadWithResume(trimmed, part, expected) { got ->
                        main.post {
                            importText = if (expected > 0) "正在下载模型 · ${got / 1048576} / ${expected / 1048576} MB" else "正在下载模型 · ${got / 1048576} MB"
                        }
                    }
                    if (dest.exists()) dest.delete()
                    if (!part.renameTo(dest)) throw IOException("无法保存下载的模型")
                    val size = dest.length()
                    entry = ModelEntry(
                        id = id,
                        name = name.removeSuffix(".gguf").take(40),
                        subtitle = "链接导入 GGUF",
                        fileName = dest.name,
                        path = dest.absolutePath,
                        sizeBytes = size,
                        quant = "GGUF",
                        family = "Imported",
                        paramsLabel = "?",
                        minRamGb = max(2.0, size / 1073741824.0 * 1.5 + 1.0),
                        template = "chatml",
                        description = "从链接下载到本机的 GGUF 模型，数据仅保存在本机。",
                        imported = true,
                    )
                } catch (t: Throwable) {
                    err = t.message ?: "下载失败"
                }
            }
            importing = false
            val e = entry
            if (e != null) {
                val next = models + e
                models = next
                saveImported(next)
                selectedModelId = e.id
                prefs.edit().putString("selected_model", e.id).apply()
                screen = Screen.Home
                loadModel(e, mode, npuPercent, false)
            } else if (err != null) {
                errorDialog = "链接导入失败：$err"
            }
        }
    }

    fun dismissError() { errorDialog = null }
    fun consumeBanner() { banner = null }

    override fun onCleared() {
        super.onCleared()
        if (handle != 0L) {
            try { NativeBridge.nativeDestroy(handle) } catch (_: Throwable) {}
            handle = 0L
        }
    }

    companion object {
        val CONTEXT_CHOICES = listOf(0, 1024, 2048, 4096)
        val THREAD_CHOICES = listOf(0, 2, 4, 6, 8)
    }
}
