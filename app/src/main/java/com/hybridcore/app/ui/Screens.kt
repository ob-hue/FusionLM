package com.hybridcore.app.ui

import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.List
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.hybridcore.app.ChatMessage
import com.hybridcore.app.DeviceCaps
import com.hybridcore.app.EngineInfo
import com.hybridcore.app.AppViewModel
import com.hybridcore.app.ModelEntry
import com.hybridcore.app.Screen
import java.io.File
import java.util.Locale
import kotlin.math.roundToInt

fun formatBytes(bytes: Long): String {
    if (bytes <= 0) return "0 MB"
    val mb = bytes / 1048576.0
    return if (mb >= 1024) String.format(Locale.US, "%.2f GB", mb / 1024.0) else String.format(Locale.US, "%.0f MB", mb)
}

private fun formatLoad(ms: Long): String {
    return if (ms >= 1000) String.format(Locale.US, "%.1f s", ms / 1000.0) else "$ms ms"
}

// ---------------------------------------------------------------------------
// Shared header
// ---------------------------------------------------------------------------

@Composable
private fun HomeTopBar(vm: AppViewModel, onOpenModels: () -> Unit, onOpenAbout: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(top = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        BrandMark(42.dp)
        Spacer(Modifier.width(11.dp))
        Column(Modifier.weight(1f)) {
            Text("FusionLM", style = MaterialTheme.typography.titleLarge, color = TextPrimary, fontWeight = FontWeight.Black)
            Text("CPU × GPU × NPU · 端侧融合推理", style = MaterialTheme.typography.labelSmall, color = TextMuted, letterSpacing = 0.8.sp)
        }
        Box(
            Modifier
                .size(40.dp)
                .clip(CircleShape)
                .background(Surface1.copy(alpha = 0.75f))
                .border(1.dp, LineSoft, CircleShape)
                .clickable(onClick = onOpenModels),
            contentAlignment = Alignment.Center
        ) { Icon(Icons.Default.List, contentDescription = "模型库", tint = TextSecondary, modifier = Modifier.size(20.dp)) }
        Spacer(Modifier.width(8.dp))
        Box(
            Modifier
                .size(40.dp)
                .clip(CircleShape)
                .background(Surface1.copy(alpha = 0.75f))
                .border(1.dp, LineSoft, CircleShape)
                .clickable(onClick = onOpenAbout),
            contentAlignment = Alignment.Center
        ) { Icon(Icons.Default.Info, contentDescription = "关于", tint = TextSecondary, modifier = Modifier.size(20.dp)) }
    }
}

// ---------------------------------------------------------------------------
// Home
// ---------------------------------------------------------------------------

@Composable
fun HomeScreen(vm: AppViewModel, onOpenModels: () -> Unit) {
    val scroll = rememberScrollState()
    Column(
        Modifier
            .fillMaxSize()
            .verticalScroll(scroll)
            .padding(horizontal = 20.dp)
    ) {
        HomeTopBar(vm, onOpenModels = onOpenModels, onOpenAbout = { vm.showAbout = true })
        Spacer(Modifier.height(22.dp))

        SectionLabel("CPU × GPU × NPU · 本地三擎")
        Spacer(Modifier.height(10.dp))
        Text("把三枚引擎\n拧成一股算力", style = MaterialTheme.typography.displaySmall, color = TextPrimary, fontWeight = FontWeight.Black)
        Spacer(Modifier.height(10.dp))
        Text(
            "在手机上本地运行小模型。GPU 负责注意力与大部分前馈层，NPU 接管后部若干层的 Gate/Up，CPU 用 NEON 与线程池完成 SwiGLU、Down 投影、残差和输出头——同一模型、同一次前向，三枚引擎按算子接力。",
            style = MaterialTheme.typography.bodyMedium, color = TextSecondary
        )
        Spacer(Modifier.height(18.dp))

        EngineHeroCard(vm)
        Spacer(Modifier.height(12.dp))
        HardwareStrip(vm)
        if (vm.caps.probed) {
            Spacer(Modifier.height(10.dp))
            ProfileRibbon(vm)
        }
        Spacer(Modifier.height(16.dp))

        val b = vm.banner
        if (b != null) {
            NoticeCard(text = b, color = Amber, onDismiss = { vm.consumeBanner() })
            Spacer(Modifier.height(12.dp))
        }

        CurrentModelCard(vm, onOpenModels = onOpenModels)
        Spacer(Modifier.height(14.dp))
        SplitControlCard(vm)
        Spacer(Modifier.height(14.dp))
        EngineSettingsCard(vm)
        Spacer(Modifier.height(14.dp))
        ArchitectureCard()
        Spacer(Modifier.height(20.dp))
        Text(
            "v3.0.0 · FusionLM · 自研 C++17 量化推理内核\nVulkan / NeuroPilot / NNAPI / NEON · 权重仅保存在本机",
            style = MaterialTheme.typography.bodySmall, color = TextMuted, textAlign = TextAlign.Center, modifier = Modifier.fillMaxWidth()
        )
        Spacer(Modifier.height(26.dp))
    }
}

@Composable
private fun EngineHeroCard(vm: AppViewModel) {
    val e = vm.engine
    val total = if (e.loaded) e.layers else 24
    val previewNpu = if (vm.mode == "fusion") (total * vm.npuPercent / 100.0).roundToInt().coerceIn(if (vm.npuPercent > 0) 1 else 0, total) else 0
    val npuLayers = if (e.loaded) e.npuLayers else previewNpu
    val gpuLayers = if (e.loaded) e.gpuLayers else total - previewNpu
    val cpuOnly = e.loaded && e.backend == "cpu"
    val gpuActive = if (e.loaded) e.backend == "gpu" else vm.mode != "cpu" && (vm.caps.gpuAvailable || !vm.caps.probed)
    val npuActive = npuLayers > 0 && gpuActive
    val cpuActive = if (e.loaded) e.cpuAssist else vm.mode == "fusion" || vm.mode == "cpu"
    val threads = when {
        e.loaded && e.cpuThreads > 0 -> e.cpuThreads
        else -> vm.effectiveThreads()
    }
    val npuTag = when {
        vm.caps.npuAvailable && vm.caps.socVendor == "MediaTek" -> "NeuroPilot"
        vm.caps.npuAvailable -> "NNAPI"
        else -> "NPU"
    }
    val pulse by rememberInfiniteTransition(label = "pulse").animateFloat(
        initialValue = 0.35f, targetValue = 1f,
        animationSpec = infiniteRepeatable(tween(1400, easing = FastOutSlowInEasing), RepeatMode.Reverse), label = "pulseAlpha"
    )
    GlassCard(
        shape = RoundedCornerShape(26.dp),
        color = Color(0xFF0E1629),
        borderColor = Violet.copy(alpha = 0.22f),
        contentPadding = PaddingValues(16.dp)
    ) {
        Column {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    Modifier.size(8.dp).clip(CircleShape).background(if (e.loaded) Green.copy(alpha = pulse) else TextMuted)
                )
                Spacer(Modifier.width(8.dp))
                Text(
                    if (e.loaded) "FusionLM 已就绪" else if (vm.loading) "正在预热引擎" else "FusionLM 待命",
                    color = TextPrimary, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold
                )
                Spacer(Modifier.weight(1f))
                Pill(
                    text = if (e.loaded) e.routeLabel else if (vm.mode == "fusion") "三擎联合" else if (vm.mode == "gpu") "仅 GPU" else "仅 CPU",
                    color = if (e.loaded && e.backend == "gpu" && e.npuLayers > 0) Cyan else Violet,
                    bg = Color.White.copy(alpha = 0.04f)
                )
            }
            Spacer(Modifier.height(14.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                EngineBlock(
                    modifier = Modifier.weight(1f), name = "CPU", tag = "NEON · ${threads}T",
                    subtitle = when {
                        cpuOnly -> "全模型量化"
                        cpuActive && npuLayers > 0 -> "激活·Down·头"
                        cpuActive -> "归一化·输出头"
                        else -> "未启用"
                    },
                    color = Amber, active = cpuActive
                )
                Spacer(Modifier.width(6.dp))
                EngineBlock(
                    modifier = Modifier.weight(1f), name = "GPU", tag = "Vulkan",
                    subtitle = when {
                        cpuOnly -> "已回退"
                        gpuActive -> "注意力·${gpuLayers}层FFN"
                        else -> "未启用"
                    },
                    color = Violet, active = gpuActive && !cpuOnly
                )
                Spacer(Modifier.width(6.dp))
                EngineBlock(
                    modifier = Modifier.weight(1f), name = "NPU", tag = npuTag,
                    subtitle = if (npuActive) "后 ${npuLayers} 层 Gate/Up" else "未启用",
                    color = Cyan, active = npuActive
                )
            }
            Spacer(Modifier.height(14.dp))
            // Split bar
            Row(Modifier.fillMaxWidth().height(7.dp).clip(RoundedCornerShape(50)).background(Surface3)) {
                if (cpuOnly) {
                    Box(Modifier.weight(1f).fillMaxSize().background(Brush.horizontalGradient(listOf(Amber.copy(alpha = 0.75f), Color(0xFFFDE68A)))))
                } else {
                    if (gpuLayers > 0) Box(Modifier.weight(gpuLayers.toFloat()).fillMaxSize().background(Brush.horizontalGradient(listOf(VioletDeep, Violet))))
                    if (npuLayers > 0) Box(Modifier.weight(npuLayers.toFloat()).fillMaxSize().background(Brush.horizontalGradient(listOf(CyanDeep, Cyan))))
                    if (cpuActive && gpuActive) Box(Modifier.weight(maxOf(1f, npuLayers.toFloat())).fillMaxSize().background(Brush.horizontalGradient(listOf(Amber.copy(alpha = 0.8f), Color(0xFFFDE68A)))))
                }
            }
            Spacer(Modifier.height(9.dp))
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(6.dp).clip(CircleShape).background(Amber))
                Spacer(Modifier.width(5.dp))
                Text(if (cpuOnly) "CPU 全模型" else "CPU 协同 · $threads 线程", color = TextSecondary, fontSize = 10.sp)
                Spacer(Modifier.weight(1f))
                Box(Modifier.size(6.dp).clip(CircleShape).background(Violet))
                Spacer(Modifier.width(5.dp))
                Text(if (cpuOnly) "GPU 未启用" else "GPU $gpuLayers 层 FFN", color = TextSecondary, fontSize = 10.sp)
                Spacer(Modifier.weight(1f))
                Box(Modifier.size(6.dp).clip(CircleShape).background(Cyan))
                Spacer(Modifier.width(5.dp))
                Text("NPU $npuLayers 层", color = TextSecondary, fontSize = 10.sp)
            }
            Spacer(Modifier.height(11.dp))
            Box(Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(Color.White.copy(alpha = 0.035f)).padding(horizontal = 11.dp, vertical = 8.dp)) {
                Text(
                    when {
                        cpuOnly -> "当前由 CPU 量化后端独立完成全部 $total 层：Q4_0/Q8_0 权重 + 多线程 NEON（x86 标量回退），不调用 GPU / NPU。"
                        e.loaded && npuLayers > 0 -> "当前真实分工：GPU 负责全部注意力与 $gpuLayers 层 FFN；NPU 负责后 $npuLayers 层 Gate/Up；CPU 负责这些层的 SwiGLU + Down 投影 + 残差，以及最终 RMSNorm 与 LM Head（$threads 线程）。"
                        e.loaded -> "当前真实分工：GPU 负责全部 $gpuLayers 层注意力和 FFN；NPU 未参与；CPU 负责最终 RMSNorm 与 LM Head（$threads 线程），仍是 CPU + GPU 联合计算。"
                        else -> "三擎联合：GPU 执行注意力与未卸载 FFN；NPU 执行后部指定层的 Gate/Up；CPU 执行 SwiGLU、NPU 层的 Down 投影与残差，并计算最终归一化和 LM Head。"
                    },
                    color = TextSecondary, fontSize = 10.5.sp, lineHeight = 15.5.sp
                )
            }
        }
    }
}

@Composable
private fun RowScope.EngineBlock(modifier: Modifier, name: String, tag: String, subtitle: String, color: Color, active: Boolean) {
    val alpha = if (active) 1f else 0.38f
    Box(
        modifier
            .clip(RoundedCornerShape(18.dp))
            .background(Brush.verticalGradient(listOf(color.copy(alpha = 0.13f), color.copy(alpha = 0.035f))))
            .border(1.dp, color.copy(alpha = if (active) 0.38f else 0.13f), RoundedCornerShape(18.dp))
            .padding(vertical = 11.dp, horizontal = 8.dp)
    ) {
        Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(5.dp).clip(CircleShape).background(if (active) color else TextMuted))
                Spacer(Modifier.width(5.dp))
                Text(tag.uppercase(Locale.US), color = color.copy(alpha = alpha), fontSize = 8.5.sp, letterSpacing = 1.0.sp, fontWeight = FontWeight.Bold)
            }
            Spacer(Modifier.height(4.dp))
            Text(name, color = if (active) TextPrimary else TextMuted, fontSize = 24.sp, fontWeight = FontWeight.Black, letterSpacing = 0.5.sp)
            Spacer(Modifier.height(2.dp))
            Text(subtitle, color = if (active) TextSecondary else TextMuted, fontSize = 10.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}

@Composable
private fun HardwareStrip(vm: AppViewModel) {
    val c = vm.caps
    Column {
        GlassCard(shape = RoundedCornerShape(20.dp), contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp)) {
            Column {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.Top) {
                    HardwareItem("芯片", if (c.soc.isNotBlank()) c.soc else "探测中…", Amber, Modifier.weight(1.15f))
                    Box(Modifier.width(1.dp).height(34.dp).background(LineSoft))
                    HardwareItem("GPU", if (c.probed) (if (c.gpuAvailable) c.gpuName.ifBlank { "Vulkan GPU" } else "未就绪") else "探测中…", Violet, Modifier.weight(1f))
                    Box(Modifier.width(1.dp).height(34.dp).background(LineSoft))
                    HardwareItem("NPU", if (c.probed) (if (c.npuAvailable) "${if (c.socVendor == "MediaTek") "NeuroPilot" else "NPU"} ${c.npuVersion.ifBlank { "就绪" }}" else "未检测到") else "探测中…", Cyan, Modifier.weight(1f))
                }
                Spacer(Modifier.height(9.dp))
                ThinDivider()
                Spacer(Modifier.height(8.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        listOf(c.deviceName.ifBlank { "Android 设备" }, c.osName).filter { it.isNotBlank() }.joinToString(" · "),
                        color = TextMuted, fontSize = 10.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f)
                    )
                    Text(
                        listOf(
                            if (c.nominalRamGb > 0) "${c.nominalRamGb}GB RAM" else "",
                            if (c.cpuCores > 0) "CPU ${c.cpuCores} 核/${c.cpuThreads} 线程" else "",
                            c.abi
                        ).filter { it.isNotBlank() }.joinToString(" · "),
                        color = TextMuted, fontSize = 10.sp, maxLines = 1
                    )
                }
            }
        }
    }
}

@Composable
private fun ProfileRibbon(vm: AppViewModel) {
    val ram = if (vm.caps.nominalRamGb > 0) "${vm.caps.nominalRamGb}GB" else "—"
    val os = vm.caps.osName.ifBlank { "Android" }
    val ctx = if (vm.engine.loaded) vm.engine.context else vm.effectiveContext()
    val threads = if (vm.engine.loaded && vm.engine.cpuThreads > 0) vm.engine.cpuThreads else vm.effectiveThreads()
    val modeText = if (vm.mode == "fusion" && vm.npuPercent > 0) "${vm.modeLabel()} · NPU ${vm.npuPercent}%" else vm.modeLabel()
    Row(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(18.dp))
            .background(Brush.horizontalGradient(listOf(Cyan.copy(alpha = 0.11f), Violet.copy(alpha = 0.10f))))
            .border(1.dp, Cyan.copy(alpha = 0.28f), RoundedCornerShape(18.dp))
            .padding(horizontal = 13.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            Modifier.size(32.dp).clip(RoundedCornerShape(10.dp)).background(Cyan.copy(alpha = 0.15f)).border(1.dp, Cyan.copy(alpha = 0.3f), RoundedCornerShape(10.dp)),
            contentAlignment = Alignment.Center
        ) { Text("定", color = Cyan, fontSize = 13.sp, fontWeight = FontWeight.Black) }
        Spacer(Modifier.width(10.dp))
        Column(Modifier.weight(1f)) {
            Text(
                if (vm.caps.isTurbo5Max) "红米 Turbo 5 Max 专属调优" else "${vm.caps.deviceName.ifBlank { "Android 设备" }} · 自适应配置",
                color = TextPrimary, fontSize = 12.5.sp, fontWeight = FontWeight.Bold
            )
            Text("$os · $ram 内存 · $modeText · 上下文 $ctx · CPU $threads 线程", color = TextSecondary, fontSize = 10.5.sp, lineHeight = 15.sp)
        }
        Pill(if (vm.caps.isTurbo5Max) "专属" else "自适应", Cyan, fontSize = 9)
    }
}

private fun AppViewModel.modeLabel(): String = when (mode) {
    "fusion" -> "三擎联合"
    "gpu" -> "仅 GPU"
    else -> "仅 CPU"
}

@Composable
private fun HardwareItem(label: String, value: String, color: Color, modifier: Modifier = Modifier) {
    Column(modifier.padding(horizontal = 7.dp)) {
        Text(label.uppercase(Locale.US), color = color, fontSize = 9.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.0.sp)
        Spacer(Modifier.height(3.dp))
        Text(value, color = TextPrimary, fontSize = 11.5.sp, fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

@Composable
private fun NoticeCard(text: String, color: Color, onDismiss: () -> Unit) {
    Row(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(color.copy(alpha = 0.09f))
            .border(1.dp, color.copy(alpha = 0.3f), RoundedCornerShape(16.dp))
            .padding(start = 12.dp, end = 4.dp, top = 9.dp, bottom = 9.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Icon(Icons.Default.Warning, contentDescription = null, tint = color, modifier = Modifier.size(17.dp))
        Spacer(Modifier.width(8.dp))
        Text(text, color = Color(0xFFFDE68A), fontSize = 11.5.sp, lineHeight = 16.sp, modifier = Modifier.weight(1f))
        IconButton(onClick = onDismiss, modifier = Modifier.size(30.dp)) {
            Icon(Icons.Default.Close, contentDescription = "关闭提示", tint = TextSecondary, modifier = Modifier.size(15.dp))
        }
    }
}

@Composable
private fun CurrentModelCard(vm: AppViewModel, onOpenModels: () -> Unit) {
    val entry = vm.currentModel
    val exists = entry != null && File(entry.path).exists()
    val loaded = entry != null && vm.engine.loaded && vm.loadedModelId == entry.id
    val fits = entry == null || vm.modelFits(entry)
    val spaceOk = entry == null || vm.hasSpaceFor(entry)
    GlassCard {
        Column {
            Row(verticalAlignment = Alignment.CenterVertically) {
                SectionLabel("模型引擎", color = Violet)
                Spacer(Modifier.weight(1f))
                if (loaded) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.CheckCircle, contentDescription = null, tint = Green, modifier = Modifier.size(13.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("已加载", color = Green, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
                    }
                } else {
                    Pill(if (exists) "可加载" else "未下载", Amber)
                }
            }
            Spacer(Modifier.height(11.dp))
            Text(entry?.name ?: "未选择模型", style = MaterialTheme.typography.titleLarge, color = TextPrimary, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(5.dp))
            Text(entry?.subtitle ?: "", color = TextSecondary, fontSize = 12.5.sp)
            Spacer(Modifier.height(9.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Pill("GGUF", Violet, fontSize = 9)
                Spacer(Modifier.width(6.dp))
                Pill(entry?.quant ?: "Q4_0", Blue, fontSize = 9)
                Spacer(Modifier.width(6.dp))
                Text(formatBytes(entry?.sizeBytes ?: 0L), color = TextMuted, fontSize = 11.sp)
            }
            Spacer(Modifier.height(9.dp))
            Text(entry?.description ?: "", color = TextSecondary, fontSize = 12.5.sp, lineHeight = 19.sp)
            if (entry != null && !fits) {
                Spacer(Modifier.height(8.dp))
                Text(
                    "内存不足：该模型建议至少 ${vm.modelRamLabel(entry)}，本机总内存约 ${String.format(Locale.US, "%.1f", vm.caps.ramGb)}GB。请到模型库选择更轻量的模型。",
                    color = Amber, fontSize = 11.sp, lineHeight = 16.sp
                )
            }
            Spacer(Modifier.height(14.dp))

            when {
                vm.downloading && vm.selectedModelId == entry?.id -> {
                    LinearProgressIndicator(
                        progress = { vm.downloadProgress }, modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(50)),
                        color = Cyan, trackColor = Surface3
                    )
                    Spacer(Modifier.height(8.dp))
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Text(vm.downloadText, color = TextSecondary, fontSize = 11.5.sp, modifier = Modifier.weight(1f))
                        Text("${(vm.downloadProgress * 100).roundToInt()}%", color = Cyan, fontSize = 11.5.sp, fontWeight = FontWeight.Bold)
                    }
                }
                vm.loading -> {
                    LinearProgressIndicator(
                        progress = { vm.loadingProgress / 100f }, modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(50)),
                        color = if (vm.loadingProgress < 20) Amber else Cyan, trackColor = Surface3
                    )
                    Spacer(Modifier.height(8.dp))
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Text(vm.loadingStage.ifBlank { "正在加载模型…" }, color = TextSecondary, fontSize = 11.5.sp, maxLines = 2, modifier = Modifier.weight(1f))
                        Text("${vm.loadingProgress}%", color = Cyan, fontSize = 11.5.sp, fontWeight = FontWeight.Bold)
                    }
                }
                loaded -> {
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        GradientButton("开始对话", onClick = { vm.screen = Screen.Chat }, modifier = Modifier.weight(1f), icon = Icons.AutoMirrored.Filled.Send)
                        Spacer(Modifier.width(9.dp))
                        GhostButton("重载", onClick = { vm.applyAndReload() }, enabled = !vm.generating, icon = Icons.Default.Refresh)
                    }
                    Spacer(Modifier.height(9.dp))
                    Text(
                        "已加载 ${formatLoad(vm.engine.loadMs)} · ${vm.engine.routeLabel} · GPU ${vm.engine.gpuLayers} 层 / NPU ${vm.engine.npuLayers} 层 / CPU ${vm.engine.cpuThreads} 线程 · 上下文 ${vm.engine.context}",
                        color = TextMuted, fontSize = 10.5.sp, lineHeight = 15.sp
                    )
                }
                exists -> {
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        GradientButton("加载模型", onClick = { vm.loadModel(entry!!, vm.mode, vm.npuPercent, false) }, modifier = Modifier.weight(1f), icon = Icons.Default.PlayArrow, enabled = fits && !vm.generating && !vm.importing)
                        Spacer(Modifier.width(9.dp))
                        GhostButton("模型库", onClick = onOpenModels)
                    }
                }
                else -> {
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        GradientButton(
                            "下载并加载", onClick = { if (entry != null) vm.downloadAndLoad(entry) },
                            modifier = Modifier.weight(1f), enabled = fits && spaceOk && !vm.generating && !vm.importing && !vm.loading, icon = Icons.Default.KeyboardArrowDown
                        )
                        Spacer(Modifier.width(9.dp))
                        GhostButton("模型库", onClick = onOpenModels)
                    }
                    Spacer(Modifier.height(8.dp))
                    Text(
                        if (!spaceOk) "存储空间不足：需要约 ${formatBytes(entry?.sizeBytes ?: 0L)}，请清理手机存储。"
                        else "首次使用需下载约 ${formatBytes(entry?.sizeBytes ?: 0L)} 权重（支持断点续传），之后全程离线运行。",
                        color = if (!spaceOk) Amber else TextMuted, fontSize = 10.5.sp, lineHeight = 15.sp
                    )
                }
            }
        }
    }
}

@Composable
private fun SplitControlCard(vm: AppViewModel) {
    val busy = vm.loading || vm.generating || vm.downloading || vm.importing
    val changed = vm.hasPendingChanges
    val splitThreads = if (vm.engine.loaded && vm.engine.cpuThreads > 0) vm.engine.cpuThreads else vm.effectiveThreads()
    GlassCard {
        Column {
            Row(verticalAlignment = Alignment.CenterVertically) {
                SectionLabel("算力分工", color = Cyan)
                Spacer(Modifier.weight(1f))
                Text(if (vm.engine.loaded) "当前 ${vm.engine.routeLabel}" else "加载时生效", color = TextMuted, fontSize = 10.5.sp)
            }
            Spacer(Modifier.height(12.dp))
            Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(Color(0xFF0A1120)).padding(4.dp)) {
                ModeChip("三擎联合", vm.mode == "fusion", enabled = !busy, modifier = Modifier.weight(1f)) { vm.mode = "fusion" }
                ModeChip("仅 GPU", vm.mode == "gpu", enabled = !busy, modifier = Modifier.weight(1f)) { vm.mode = "gpu" }
                ModeChip("仅 CPU", vm.mode == "cpu", enabled = !busy, modifier = Modifier.weight(1f)) { vm.mode = "cpu" }
            }
            Spacer(Modifier.height(14.dp))
            if (vm.mode == "fusion") {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text("NPU 接管比例（CPU 始终协同）", color = TextPrimary, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                        Text(vm.gpuSplitText(), color = TextSecondary, fontSize = 11.sp)
                    }
                    Text("${vm.npuPercent}%", color = Cyan, fontSize = 20.sp, fontWeight = FontWeight.Black)
                }
                Spacer(Modifier.height(2.dp))
                Slider(
                    value = vm.npuPercent.toFloat(),
                    onValueChange = { vm.npuPercent = (it / 5f).roundToInt() * 5 },
                    valueRange = 0f..100f,
                    enabled = !busy,
                    colors = SliderDefaults.colors(
                        thumbColor = Cyan, activeTrackColor = CyanDeep, inactiveTrackColor = Surface3,
                        activeTickColor = Color.Transparent, inactiveTickColor = Color.Transparent,
                        disabledThumbColor = TextMuted, disabledActiveTrackColor = CyanDeep.copy(alpha = 0.35f), disabledInactiveTrackColor = Surface2
                    )
                )
                Text(
                    when {
                        vm.npuPercent == 0 -> "NPU 占比 0%：GPU 负责全部层，CPU 负责最终 RMSNorm + LM Head（$splitThreads 线程）—— 仍是 CPU + GPU 联合计算。"
                        vm.npuPercent >= 80 -> "NPU 负责大部分前馈 Gate/Up，GPU 专注于注意力；逐层交接开销会变大，编译 NPU 层耗时也更长。"
                        else -> {
                            val total = if (vm.engine.loaded) vm.engine.layers else 24
                            val npuPlan = (total * vm.npuPercent / 100.0).roundToInt().coerceIn(1, total)
                            "后部 $npuPlan 层由 NPU 执行 Gate/Up；CPU 执行这些层的 SwiGLU + Down 投影 + 残差，并负责最终 RMSNorm 与 LM Head；GPU 执行注意力与其余层 FFN。"
                        }
                    },
                    color = TextSecondary, fontSize = 11.5.sp, lineHeight = 17.sp
                )
                if (!vm.caps.npuAvailable && vm.caps.probed) {
                    Spacer(Modifier.height(6.dp))
                    Text(
                        "本机未探测到受支持的 NPU（适配 MediaTek NeuroPilot 与 Android NNAPI 加速器）：将自动以 CPU + GPU 联合运行，不会影响对话使用。",
                        color = Amber.copy(alpha = 0.88f), fontSize = 10.5.sp, lineHeight = 15.5.sp
                    )
                }
            } else if (vm.mode == "gpu") {
                Text("仅 GPU（保留模式）：Vulkan GPU 独享全部层的注意力、FFN 与 LM Head，权重以 Q4_0/Q8_0 原生量化驻留，适合对比三擎联合的收益或追求最短执行路径。", color = TextSecondary, fontSize = 12.sp, lineHeight = 18.sp)
            } else {
                Text("仅 CPU：不调用 GPU / NPU，使用 Q4_0/Q8_0 量化权重 + NEON 多线程内核，兼容性兜底，也适合验证 CPU 后端；旧版标量实现已替换。", color = TextSecondary, fontSize = 12.sp, lineHeight = 18.sp)
            }
            Spacer(Modifier.height(8.dp))
            Text(
                "分工可随时重载对比；每条回答下方会如实显示实际参与的引擎、层数、CPU 线程与 tok/s。NPU 不可用或比例设为 0 时，自动退化为 CPU + GPU 联合。",
                color = Amber.copy(alpha = 0.88f), fontSize = 10.5.sp, lineHeight = 15.5.sp
            )
            if (changed) {
                Spacer(Modifier.height(12.dp))
                GradientButton(
                    "应用新分工并重载模型", onClick = { vm.applyAndReload() }, enabled = !busy, modifier = Modifier.fillMaxWidth(),
                    icon = Icons.Default.Refresh, colors = listOf(Violet, Cyan), contentColor = Color(0xFF080D1A)
                )
            } else if (vm.engine.loaded && vm.engine.fallbackReason.isNotBlank()) {
                Spacer(Modifier.height(8.dp))
                Text("提示：${vm.engine.fallbackReason}", color = Amber.copy(alpha = 0.9f), fontSize = 10.5.sp, lineHeight = 15.sp)
            }
        }
    }
}

@Composable
private fun EngineSettingsCard(vm: AppViewModel) {
    val busy = vm.loading || vm.generating || vm.downloading || vm.importing
    val changed = vm.hasPendingChanges
    val effectiveCtx = vm.effectiveContext()
    val effectiveThreads = vm.effectiveThreads()
    val shownCtx = if (vm.engine.loaded) vm.engine.context else effectiveCtx
    val shownThreads = if (vm.engine.loaded && vm.engine.cpuThreads > 0) vm.engine.cpuThreads else effectiveThreads
    val ctxPending = vm.engine.loaded && vm.contextChoice != vm.appliedContextChoice
    val threadPending = vm.engine.loaded && vm.threadChoice != vm.appliedThreadChoice
    GlassCard(borderColor = Violet.copy(alpha = 0.22f)) {
        Column {
            Row(verticalAlignment = Alignment.CenterVertically) {
                SectionLabel("引擎设置", color = Violet)
                Spacer(Modifier.weight(1f))
                Text(
                    if (vm.engine.loaded) "修改后需重载模型" else "加载模型时生效",
                    color = TextMuted, fontSize = 10.5.sp
                )
            }
            Spacer(Modifier.height(13.dp))

            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("上下文长度", color = TextPrimary, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                    Text(
                        buildString {
                            append("当前 $shownCtx tokens")
                            if (ctxPending) append(" · 重载后 $effectiveCtx")
                            append(if (vm.contextChoice == 0) " · 自动按内存" else " · 手动")
                        },
                        color = TextSecondary, fontSize = 11.sp
                    )
                }
                Pill(if (vm.contextChoice == 0) "自动" else "${vm.contextChoice}", Cyan, fontSize = 9)
            }
            Spacer(Modifier.height(9.dp))
            Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(Color(0xFF0A1120)).padding(4.dp)) {
                AppViewModel.CONTEXT_CHOICES.forEach { value ->
                    ModeChip(
                        text = if (value == 0) "自动" else value.toString(),
                        selected = vm.contextChoice == value,
                        enabled = !busy,
                        modifier = Modifier.weight(1f)
                    ) { vm.selectContextChoice(value) }
                }
            }
            Spacer(Modifier.height(7.dp))
            Text(
                if (vm.contextChoice == 0) "自动：≥11.5GB 内存 → 4096，≥6.5GB → 2048，其余 → 1024。上下文越长占用内存越多。"
                else "手动选择 ${vm.contextChoice} tokens；较长的上下文会占用更多内存，请按设备余量选择。",
                color = TextMuted, fontSize = 10.5.sp, lineHeight = 15.sp
            )

            Spacer(Modifier.height(14.dp))
            ThinDivider()
            Spacer(Modifier.height(12.dp))

            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("CPU 推理线程数", color = TextPrimary, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                    Text(
                        buildString {
                            append("当前 $shownThreads 线程")
                            if (threadPending) append(" · 重载后 $effectiveThreads")
                            append(if (vm.threadChoice == 0) " · 自动" else " · 手动")
                        },
                        color = TextSecondary, fontSize = 11.sp
                    )
                }
                Pill(if (vm.threadChoice == 0) "自动" else "${vm.threadChoice}T", Amber, fontSize = 9)
            }
            Spacer(Modifier.height(9.dp))
            Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(Color(0xFF0A1120)).padding(4.dp)) {
                AppViewModel.THREAD_CHOICES.forEach { value ->
                    ModeChip(
                        text = if (value == 0) "自动" else value.toString(),
                        selected = vm.threadChoice == value,
                        enabled = !busy,
                        modifier = Modifier.weight(1f)
                    ) { vm.selectThreadChoice(value) }
                }
            }
            Spacer(Modifier.height(7.dp))
            Text(
                "仅影响 CPU 参与的算子和仅 CPU 模式（三擎联合 / 仅 GPU 模式下属 GPU 的算子不受影响）；自动使用硬件探测到的线程数。",
                color = TextMuted, fontSize = 10.5.sp, lineHeight = 15.sp
            )

            if (changed) {
                Spacer(Modifier.height(12.dp))
                GradientButton(
                    "应用新分工并重载模型", onClick = { vm.applyAndReload() }, enabled = !busy, modifier = Modifier.fillMaxWidth(),
                    icon = Icons.Default.Refresh, colors = listOf(Violet, Cyan), contentColor = Color(0xFF080D1A)
                )
            }
        }
    }
}

@Composable
private fun ModeChip(text: String, selected: Boolean, enabled: Boolean, modifier: Modifier = Modifier, onClick: () -> Unit) {
    val shape = RoundedCornerShape(11.dp)
    Box(
        modifier
            .height(38.dp)
            .clip(shape)
            .background(if (selected) Brush.horizontalGradient(listOf(VioletDeep.copy(alpha = 0.85f), CyanDeep.copy(alpha = 0.72f))) else Brush.horizontalGradient(listOf(Color.Transparent, Color.Transparent)))
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text,
            color = if (selected) Color.White else if (enabled) TextSecondary else TextMuted,
            fontSize = 12.sp, fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium
        )
    }
}

@Composable
private fun ArchitectureCard() {
    GlassCard(color = Color(0xFF0C1425), contentPadding = PaddingValues(16.dp)) {
        Column {
            SectionLabel("它为什么是「三擎联合」", color = Amber)
            Spacer(Modifier.height(10.dp))
            ArchRow("01", "按算子与层接力", "GPU 算注意力与大部分 FFN；NPU 算后部层 Gate/Up；CPU 算 SwiGLU、Down 投影、残差与最终输出头——同一 token 的同一次前向被三枚引擎分掉。")
            Spacer(Modifier.height(10.dp))
            ArchRow("02", "原生量化权重路径", "Q4_0/Q8_0 直接驻留 GPU，加载时不再膨胀成 FP16；Q6_K/Q4_1/Q4_K 自动转 Q8_0。CPU 用 NEON + 持久线程池，预填充阶段跳过无用 LM Head。")
            Spacer(Modifier.height(10.dp))
            ArchRow("03", "按机型自适应与诚实回退", "按 SoC / 内存 / 核心数选择上下文、NPU 比例与线程数；NPU 不可用时自动 CPU+GPU；GPU 不可用时回退纯 CPU。界面永远显示真实参与的引擎。")
        }
    }
}

@Composable
private fun ArchRow(num: String, title: String, body: String) {
    Row(verticalAlignment = Alignment.Top) {
        Box(
            Modifier.size(28.dp).clip(RoundedCornerShape(9.dp)).background(Amber.copy(alpha = 0.12f)).border(1.dp, Amber.copy(alpha = 0.25f), RoundedCornerShape(9.dp)),
            contentAlignment = Alignment.Center
        ) { Text(num, color = Amber, fontSize = 10.sp, fontWeight = FontWeight.Bold) }
        Spacer(Modifier.width(10.dp))
        Column(Modifier.weight(1f)) {
            Text(title, color = TextPrimary, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(2.dp))
            Text(body, color = TextSecondary, fontSize = 11.5.sp, lineHeight = 17.sp)
        }
    }
}

// ---------------------------------------------------------------------------
// Chat
// ---------------------------------------------------------------------------

@Composable
fun ChatScreen(vm: AppViewModel) {
    val listState = rememberLazyListState()
    val lastLen = vm.messages.lastOrNull()?.text?.length ?: 0
    val routeTag = when {
        vm.engine.backend == "gpu" && vm.engine.mode == "fusion" && vm.engine.npuLayers > 0 -> "CPU+GPU+NPU"
        vm.engine.backend == "gpu" && vm.engine.mode == "fusion" -> "CPU+GPU"
        vm.engine.backend == "gpu" -> "GPU"
        else -> "CPU"
    }
    val routeColor = when {
        vm.engine.backend == "gpu" && vm.engine.npuLayers > 0 -> Cyan
        vm.engine.backend == "gpu" -> Violet
        else -> Amber
    }
    LaunchedEffect(vm.messages.size, lastLen) {
        if (vm.messages.isNotEmpty()) {
            try { listState.animateScrollToItem(vm.messages.size) } catch (_: Throwable) {}
        }
    }
    Column(Modifier.fillMaxSize().imePadding()) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = { vm.screen = Screen.Home }, enabled = !vm.generating) {
                Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "返回", tint = if (vm.generating) TextMuted else TextPrimary)
            }
            Column(Modifier.weight(1f)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("FusionLM 对话", style = MaterialTheme.typography.titleMedium, color = TextPrimary, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.width(8.dp))
                    Pill(routeTag, routeColor, fontSize = 9)
                }
                Text(
                    "${vm.currentModel?.name ?: "模型"} · 上下文 ${vm.engine.context}",
                    color = TextMuted, fontSize = 10.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis
                )
            }
            IconButton(onClick = { vm.clearChat() }, enabled = !vm.generating && vm.messages.isNotEmpty()) {
                Icon(Icons.Default.Delete, contentDescription = "清空对话", tint = if (!vm.generating && vm.messages.isNotEmpty()) TextSecondary else TextMuted.copy(alpha = 0.4f), modifier = Modifier.size(20.dp))
            }
        }
        Box(Modifier.weight(1f).fillMaxWidth()) {
            if (vm.messages.isEmpty()) {
                ChatEmpty(vm)
            } else {
                LazyColumn(
                    state = listState,
                    modifier = Modifier.fillMaxSize(),
                    contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 8.dp, bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    items(vm.messages, key = { it.id }) { m -> MessageBubble(m) }
                    item(key = "tail") { Spacer(Modifier.height(1.dp)) }
                }
            }
        }
        ChatInputBar(vm)
    }
}

@Composable
private fun ChatEmpty(vm: AppViewModel) {
    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp),
        horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center
    ) {
        BrandMark(62.dp)
        Spacer(Modifier.height(16.dp))
        Text("今天想让 FusionLM\n帮你做点什么？", style = MaterialTheme.typography.headlineMedium, color = TextPrimary, textAlign = TextAlign.Center, fontWeight = FontWeight.Black)
        Spacer(Modifier.height(8.dp))
        Text("本地推理 · 对话与模型权重都不会离开这台手机", color = TextMuted, fontSize = 11.5.sp, textAlign = TextAlign.Center)
        Spacer(Modifier.height(22.dp))
        SuggestionCard("用三句话解释：CPU、GPU 和 NPU 为什么要协作？", onClick = { vm.sendMessage("用三句话解释：CPU、GPU 和 NPU 为什么要协作？") })
        Spacer(Modifier.height(9.dp))
        SuggestionCard("写一首关于秋天的五言绝句", onClick = { vm.sendMessage("写一首关于秋天的五言绝句") })
        Spacer(Modifier.height(9.dp))
        SuggestionCard("帮我制定一个 7 天早睡计划", onClick = { vm.sendMessage("帮我制定一个 7 天早睡计划") })
    }
}

@Composable
private fun SuggestionCard(text: String, onClick: () -> Unit) {
    Row(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(Surface1.copy(alpha = 0.82f))
            .border(1.dp, LineSoft, RoundedCornerShape(16.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 15.dp, vertical = 13.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(text, color = TextPrimary, fontSize = 13.sp, lineHeight = 19.sp, modifier = Modifier.weight(1f))
        Spacer(Modifier.width(8.dp))
        Text("↗", color = Cyan, fontSize = 15.sp, fontWeight = FontWeight.Bold)
    }
}

@Composable
private fun MessageBubble(m: ChatMessage) {
    if (m.role == "user") {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
            Box(Modifier.fillMaxWidth(0.82f), contentAlignment = Alignment.CenterEnd) {
                Box(
                    Modifier
                        .clip(RoundedCornerShape(20.dp, 20.dp, 6.dp, 20.dp))
                        .background(Brush.linearGradient(listOf(Color(0xFF6D4CE8), Color(0xFF2F78DB))))
                        .padding(horizontal = 14.dp, vertical = 10.dp)
                ) {
                    Text(m.text, color = Color.White, fontSize = 14.5.sp, lineHeight = 22.sp)
                }
            }
        }
        return
    }
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.Top) {
        BrandMark(28.dp)
        Spacer(Modifier.width(9.dp))
        Column(Modifier.weight(1f)) {
            val bg = if (m.isError) Color(0xFF2A1420) else Surface1.copy(alpha = 0.92f)
            val border = if (m.isError) Rose.copy(alpha = 0.3f) else LineSoft.copy(alpha = 0.75f)
            Surface(shape = RoundedCornerShape(6.dp, 20.dp, 20.dp, 20.dp), color = bg, border = BorderStroke(1.dp, border)) {
                Column(Modifier.padding(horizontal = 14.dp, vertical = 11.dp)) {
                    if (m.text.isEmpty() && m.streaming) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Box(Modifier.size(6.dp).clip(CircleShape).background(Cyan))
                            Spacer(Modifier.width(7.dp))
                            Text("正在本地生成…", color = TextSecondary, fontSize = 13.5.sp)
                        }
                    } else {
                        val content = buildAnnotatedString {
                            append(m.text)
                            if (m.streaming) {
                                withStyle(SpanStyle(color = Cyan, fontWeight = FontWeight.Bold)) { append(" ▍") }
                            }
                        }
                        Text(content, color = if (m.isError) Color(0xFFFECDD3) else TextPrimary, fontSize = 14.5.sp, lineHeight = 23.sp)
                    }
                }
            }
            if (m.meta.isNotBlank() && !m.streaming) {
                Spacer(Modifier.height(7.dp))
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(start = 3.dp)) {
                    Box(Modifier.size(5.dp).clip(CircleShape).background(
                        when {
                            m.backend == "gpu" && m.npuLayers > 0 -> Cyan
                            m.backend == "gpu" -> Violet
                            else -> Amber
                        }
                    ))
                    Spacer(Modifier.width(6.dp))
                    Text(
                        m.meta, color = TextMuted, fontSize = 10.sp, maxLines = 1, overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f, fill = false)
                    )
                }
            }
        }
    }
}

@Composable
private fun ChatInputBar(vm: AppViewModel) {
    val generating = vm.generating
    Column(Modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, top = 6.dp, bottom = 8.dp)) {
        Row(
            Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(24.dp))
                .background(Surface1)
                .border(1.dp, LineSoft, RoundedCornerShape(24.dp))
                .padding(start = 16.dp, end = 6.dp, top = 5.dp, bottom = 5.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            BasicTextField(
                value = vm.input,
                onValueChange = { if (!generating) vm.input = it },
                enabled = !generating,
                modifier = Modifier.weight(1f).padding(vertical = 8.dp),
                textStyle = MaterialTheme.typography.bodyLarge.copy(color = TextPrimary),
                cursorBrush = androidx.compose.ui.graphics.SolidColor(Cyan),
                maxLines = 4,
                decorationBox = { inner ->
                    Box {
                        if (vm.input.isEmpty()) {
                            Text(if (generating) "正在生成回答…" else "给 FusionLM 发消息…", color = TextMuted, fontSize = 14.5.sp)
                        }
                        inner()
                    }
                }
            )
            Spacer(Modifier.width(6.dp))
            Box(
                Modifier
                    .size(42.dp)
                    .clip(CircleShape)
                    .background(
                        if (generating) Brush.linearGradient(listOf(Color(0xFF7F1D1D), Rose))
                        else if (vm.input.isNotBlank() && vm.engine.loaded) Brush.linearGradient(listOf(CyanDeep, Cyan))
                        else Brush.linearGradient(listOf(Surface3, Surface3))
                    )
                    .clickable {
                        if (generating) vm.stopGeneration() else vm.sendMessage()
                    },
                contentAlignment = Alignment.Center
            ) {
                if (generating) {
                    Box(Modifier.size(11.dp).clip(RoundedCornerShape(2.dp)).background(Color.White))
                } else {
                    Icon(
                        Icons.AutoMirrored.Filled.Send, contentDescription = "发送",
                        tint = if (vm.input.isNotBlank() && vm.engine.loaded) Color(0xFF04212B) else TextMuted,
                        modifier = Modifier.size(19.dp)
                    )
                }
            }
        }
        Spacer(Modifier.height(6.dp))
        Text(
            if (generating) "FusionLM 正在本机计算 · 点击方形按钮可随时停止" else "由本机 CPU / GPU / NPU 实时生成 · 重要信息请自行核验",
            color = TextMuted, fontSize = 9.5.sp, textAlign = TextAlign.Center, modifier = Modifier.fillMaxWidth()
        )
    }
}

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

@Composable
fun ModelsScreen(vm: AppViewModel, onBack: () -> Unit, onPickFile: () -> Unit, onOpenUrl: () -> Unit) {
    val scroll = rememberScrollState()
    LaunchedEffect(Unit) { vm.refreshStorage() }
    Column(Modifier.fillMaxSize().verticalScroll(scroll).padding(horizontal = 20.dp)) {
        Row(Modifier.fillMaxWidth().padding(top = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onBack, enabled = !vm.loading && !vm.generating) {
                Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "返回", tint = TextPrimary)
            }
            Column(Modifier.weight(1f)) {
                Text("模型库", style = MaterialTheme.typography.titleLarge, color = TextPrimary, fontWeight = FontWeight.Bold)
                Text("把模型装进手机 · 全程离线运行", color = TextMuted, fontSize = 11.sp)
            }
        }
        Spacer(Modifier.height(10.dp))
        Text("本地小模型", style = MaterialTheme.typography.headlineMedium, color = TextPrimary, fontWeight = FontWeight.Black)
        Spacer(Modifier.height(7.dp))
        Text(
            if (vm.caps.isTurbo5Max) "已为红米 Turbo 5 Max（${vm.caps.osName.ifBlank { "澎湃 OS 4" }} · ${vm.caps.nominalRamGb}GB）调优：默认 4096 上下文、三擎联合 NPU 10%（2/24 层）。默认 Qwen2.5-0.5B 已缓存；也可按需求切换到 1.5B / 3B / Coder-7B 或导入 GGUF。"
            else "当前设备：${vm.caps.deviceName.ifBlank { "Android 设备" }} · ${vm.caps.nominalRamGb}GB RAM · CPU ${vm.caps.cpuCores} 核。11 个内置模型覆盖 4GB–16GB 档位：4GB 选 0.5B/360M，6-8GB 选 1B/1.5B，12GB 选 3B，16GB 可选 Coder-7B；也可以导入自己的 GGUF。",
            color = TextSecondary, fontSize = 12.5.sp, lineHeight = 19.sp
        )
        Spacer(Modifier.height(13.dp))
        ModelLibraryStatusStrip(vm)
        Spacer(Modifier.height(16.dp))
        val revision = vm.modelsRevision
        vm.models.forEach { entry ->
            key(entry.id, revision) {
                ModelLibraryCard(vm, entry, onOpenUrl = onOpenUrl)
            }
            Spacer(Modifier.height(12.dp))
        }
        ImportCard(vm, onPickFile = onPickFile, onOpenUrl = onOpenUrl)
        Spacer(Modifier.height(14.dp))
        GlassCard(color = Color(0xFF0C1425), contentPadding = PaddingValues(16.dp)) {
            Column {
                SectionLabel("兼容范围", color = Amber)
                Spacer(Modifier.height(9.dp))
                Text(
                    "已内置并验证：Qwen2.5 / Qwen2.5-Coder（0.5B–7B）、Llama-3.2-1B/3B、TinyLlama-1.1B、SmolLM2-360M。支持 GPT-2 byte-level BPE 与 SentencePiece；自动识别 RoPE 配对布局（split-half / 相邻）并读取 rope_freqs 或 Llama3 频率缩放。带其他特殊激活的 Gemma 等暂不支持。\n" +
                    "支持的权重：GGUF v2/v3。Q4_0 / Q8_0 直接用于 GPU 与 CPU；F32 / F16 / Q4_1 / Q4_K / Q6_K 在加载时转为 Q8_0；暂不支持 Q5_K、IQ 系列与多分片 GGUF。\n" +
                    "三擎联合：Vulkan 量化 GPU + CPU NEON 线程池（SwiGLU、Down 投影、残差、LM Head）+ MediaTek NeuroPilot 或 Android NNAPI 加速器 NPU（Gate/Up）。只选择 NNAPI ACCELERATOR 设备，不把 CPU/GPU 驱动冒充 NPU；NPU 不可用时自动降为 CPU+GPU 联合。\n" +
                    "仅 GPU 模式保留全 GPU 路径；GPU 不可用时自动回退纯 CPU 量化后端。",
                    color = TextSecondary, fontSize = 11.5.sp, lineHeight = 18.sp
                )
            }
        }
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
private fun ModelLibraryStatusStrip(vm: AppViewModel) {
    val c = vm.caps
    GlassCard(shape = RoundedCornerShape(18.dp), contentPadding = PaddingValues(horizontal = 13.dp, vertical = 10.dp)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            LibraryStat(
                label = "本机内存",
                value = when {
                    c.nominalRamGb > 0 -> "${c.nominalRamGb}GB · 系统 ${String.format(Locale.US, "%.1f", c.ramGb)}GB"
                    c.probed -> String.format(Locale.US, "%.1fGB", c.ramGb)
                    else -> "探测中…"
                },
                color = Cyan,
                modifier = Modifier.weight(1.35f)
            )
            Box(Modifier.width(1.dp).height(30.dp).background(LineSoft))
            LibraryStat(
                label = "可用存储",
                value = if (vm.freeStorageBytes > 0) formatBytes(vm.freeStorageBytes) else "计算中…",
                color = Green,
                modifier = Modifier.weight(1f)
            )
            Box(Modifier.width(1.dp).height(30.dp).background(LineSoft))
            LibraryStat(
                label = "当前线程",
                value = "${vm.effectiveThreads()} 线程 · " + if (vm.threadChoice == 0) "自动" else "手动",
                color = Amber,
                modifier = Modifier.weight(1.1f)
            )
        }
    }
}

@Composable
private fun LibraryStat(label: String, value: String, color: Color, modifier: Modifier = Modifier) {
    Column(modifier.padding(horizontal = 8.dp)) {
        Text(label.uppercase(Locale.US), color = color, fontSize = 9.sp, fontWeight = FontWeight.Bold, letterSpacing = 0.8.sp)
        Spacer(Modifier.height(3.dp))
        Text(value, color = TextPrimary, fontSize = 11.sp, fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

@Composable
private fun ModelLibraryCard(vm: AppViewModel, entry: ModelEntry, onOpenUrl: () -> Unit) {
    val exists = File(entry.path).exists()
    val loaded = vm.engine.loaded && vm.loadedModelId == entry.id
    val selected = vm.selectedModelId == entry.id
    val busy = vm.loading || vm.downloading || vm.generating || vm.importing
    val isDownloading = vm.downloading && vm.selectedModelId == entry.id
    val isLoading = vm.loading && vm.loadedModelId == null && vm.selectedModelId == entry.id
    val fits = vm.modelFits(entry)
    val spaceOk = vm.hasSpaceFor(entry)
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(22.dp),
        color = Surface1.copy(alpha = 0.92f),
        border = BorderStroke(1.dp, if (selected) Cyan.copy(alpha = 0.35f) else LineSoft.copy(alpha = 0.75f))
    ) {
        Column(Modifier.padding(16.dp)) {
            Row(verticalAlignment = Alignment.Top) {
                Column(Modifier.weight(1f)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(entry.name, style = MaterialTheme.typography.titleMedium, color = TextPrimary, fontWeight = FontWeight.Bold, maxLines = 2, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f, fill = false))
                        if (entry.recommended) {
                            Spacer(Modifier.width(7.dp))
                            Pill("推荐", Amber, fontSize = 9)
                        }
                    }
                    Spacer(Modifier.height(4.dp))
                    Text(entry.subtitle, color = TextSecondary, fontSize = 11.5.sp)
                }
                if (exists && !loaded) {
                    IconButton(
                        onClick = {
                            if (entry.imported) vm.deleteImported(entry) else vm.deleteBuiltInModel(entry)
                        },
                        enabled = !busy,
                        modifier = Modifier.size(32.dp)
                    ) {
                        Icon(
                            Icons.Default.Delete,
                            contentDescription = if (entry.imported) "删除导入的模型" else "删除已下载的模型",
                            tint = if (busy) TextMuted.copy(alpha = 0.4f) else Rose.copy(alpha = 0.85f),
                            modifier = Modifier.size(17.dp)
                        )
                    }
                }
            }
            Spacer(Modifier.height(9.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Pill(entry.family, Cyan, fontSize = 9)
                Spacer(Modifier.width(6.dp))
                Pill(entry.paramsLabel, Amber, fontSize = 9)
                Spacer(Modifier.width(6.dp))
                Pill(entry.quant, Violet, fontSize = 9)
                Spacer(Modifier.width(6.dp))
                Pill(formatBytes(entry.sizeBytes), Blue, fontSize = 9)
            }
            Spacer(Modifier.height(6.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (fits) Pill("适配本机", Green, fontSize = 9, border = false)
                else Pill("需要 ${vm.modelRamLabel(entry)}", Rose, fontSize = 9)
                Spacer(Modifier.width(6.dp))
                Pill(
                    when { loaded -> "已加载"; exists -> "已下载"; else -> "未下载" },
                    when { loaded -> Green; exists -> Green.copy(alpha = 0.8f); else -> TextSecondary },
                    fontSize = 9, border = false
                )
                if (!exists && !spaceOk) {
                    Spacer(Modifier.width(6.dp))
                    Pill("存储不足", Rose, fontSize = 9)
                }
            }
            Spacer(Modifier.height(9.dp))
            Text(entry.description, color = TextSecondary, fontSize = 12.sp, lineHeight = 18.sp)
            if (!fits) {
                Spacer(Modifier.height(7.dp))
                Text(
                    "本机总内存约 ${String.format(Locale.US, "%.1f", vm.caps.ramGb)}GB，低于该模型建议的 ${String.format(Locale.US, "%.1f", entry.minRamGb)}GB，已禁用下载/加载以避免 OOM。",
                    color = Amber, fontSize = 11.sp, lineHeight = 16.sp
                )
            }
            Spacer(Modifier.height(13.dp))
            when {
                isDownloading -> {
                    LinearProgressIndicator(progress = { vm.downloadProgress }, modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(50)), color = Cyan, trackColor = Surface3)
                    Spacer(Modifier.height(7.dp))
                    Text(vm.downloadText, color = TextSecondary, fontSize = 11.sp)
                }
                isLoading -> {
                    LinearProgressIndicator(progress = { vm.loadingProgress / 100f }, modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(50)), color = Cyan, trackColor = Surface3)
                    Spacer(Modifier.height(7.dp))
                    Text(vm.loadingStage, color = TextSecondary, fontSize = 11.sp)
                }
                exists -> {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        GradientButton(
                            if (loaded) "进入对话" else "加载并使用",
                            onClick = {
                                if (loaded) { vm.screen = Screen.Chat }
                                else { vm.selectModel(entry.id); vm.loadModel(entry, vm.mode, vm.npuPercent, false) }
                            },
                            modifier = Modifier.weight(1f), enabled = !busy && fits,
                            icon = if (loaded) Icons.AutoMirrored.Filled.Send else Icons.Default.PlayArrow
                        )
                        if (!loaded) {
                            Spacer(Modifier.width(8.dp))
                            GhostButton("设为当前", onClick = { vm.selectModel(entry.id) }, enabled = !busy, height = 52.dp)
                        }
                    }
                }
                else -> {
                    GradientButton(
                        when {
                            isDownloading -> "下载中…"
                            !fits -> "内存不足"
                            !spaceOk -> "存储不足"
                            else -> "下载并使用"
                        },
                        onClick = { vm.downloadAndLoad(entry) }, modifier = Modifier.fillMaxWidth(), enabled = !busy && fits && spaceOk, icon = Icons.Default.KeyboardArrowDown
                    )
                }
            }
        }
    }
}

@Composable
private fun ImportCard(vm: AppViewModel, onPickFile: () -> Unit, onOpenUrl: () -> Unit) {
    val busy = vm.loading || vm.downloading || vm.generating || vm.importing
    GlassCard(color = Color(0xFF0D1628), borderColor = Cyan.copy(alpha = 0.18f)) {
        Column {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    Modifier.size(36.dp).clip(RoundedCornerShape(11.dp)).background(Cyan.copy(alpha = 0.1f)).border(1.dp, Cyan.copy(alpha = 0.25f), RoundedCornerShape(11.dp)),
                    contentAlignment = Alignment.Center
                ) { Icon(Icons.Default.Add, contentDescription = null, tint = Cyan, modifier = Modifier.size(20.dp)) }
                Spacer(Modifier.width(10.dp))
                Column(Modifier.weight(1f)) {
                    Text("导入自己的 GGUF 模型", color = TextPrimary, fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
                    Text("文件只保存到本机应用目录，不上传", color = TextMuted, fontSize = 11.sp)
                }
            }
            if (vm.importing) {
                Spacer(Modifier.height(12.dp))
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth().height(5.dp).clip(RoundedCornerShape(50)), color = Cyan, trackColor = Surface3)
                Spacer(Modifier.height(7.dp))
                Text(vm.importText, color = TextSecondary, fontSize = 11.5.sp)
            } else {
                Spacer(Modifier.height(13.dp))
                Row(Modifier.fillMaxWidth()) {
                    GhostButton("从手机选择文件", onClick = onPickFile, modifier = Modifier.weight(1f), enabled = !busy, icon = Icons.Default.Add)
                    Spacer(Modifier.width(9.dp))
                    GhostButton("从链接下载", onClick = onOpenUrl, modifier = Modifier.weight(1f), enabled = !busy, icon = Icons.Default.KeyboardArrowDown)
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dialogs
// ---------------------------------------------------------------------------

@Composable
fun ErrorDialog(message: String, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = Surface2,
        shape = RoundedCornerShape(24.dp),
        title = {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Default.Warning, contentDescription = null, tint = Amber, modifier = Modifier.size(20.dp))
                Spacer(Modifier.width(8.dp))
                Text("提示", color = TextPrimary, fontWeight = FontWeight.Bold, fontSize = 18.sp)
            }
        },
        text = { Text(message, color = TextSecondary, fontSize = 13.5.sp, lineHeight = 21.sp) },
        confirmButton = { TextButton(onClick = onDismiss) { Text("知道了", color = Cyan, fontWeight = FontWeight.Bold) } }
    )
}

@Composable
fun UrlImportDialog(onDismiss: () -> Unit, onConfirm: (String) -> Unit) {
    var url by remember { mutableStateOf("") }
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = Surface2,
        shape = RoundedCornerShape(24.dp),
        title = { Text("从链接下载模型", color = TextPrimary, fontWeight = FontWeight.Bold, fontSize = 18.sp) },
        text = {
            Column {
                Text("粘贴可直接下载的 GGUF 文件地址（支持重定向，建议使用 ModelScope / Hugging Face 的直链）。", color = TextSecondary, fontSize = 12.5.sp, lineHeight = 19.sp)
                Spacer(Modifier.height(12.dp))
                OutlinedTextField(
                    value = url, onValueChange = { url = it },
                    modifier = Modifier.fillMaxWidth(), singleLine = true,
                    placeholder = { Text("https://…/model.gguf", color = TextMuted, fontSize = 13.sp) },
                    textStyle = MaterialTheme.typography.bodyMedium.copy(color = TextPrimary),
                    shape = RoundedCornerShape(14.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = Cyan, unfocusedBorderColor = LineSoft, cursorColor = Cyan,
                        focusedContainerColor = Surface1, unfocusedContainerColor = Surface1
                    )
                )
            }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text("取消", color = TextSecondary) } },
        confirmButton = {
            TextButton(onClick = { if (url.isNotBlank()) { onConfirm(url); onDismiss() } }, enabled = url.isNotBlank()) {
                Text("下载并导入", color = if (url.isNotBlank()) Cyan else TextMuted, fontWeight = FontWeight.Bold)
            }
        }
    )
}

@Composable
fun AboutDialog(caps: DeviceCaps, reprobing: Boolean, onReprobe: () -> Unit, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = Surface2,
        shape = RoundedCornerShape(24.dp),
        title = {
            Row(verticalAlignment = Alignment.CenterVertically) {
                BrandMark(34.dp)
                Spacer(Modifier.width(10.dp))
                Column {
                    Text("FusionLM", color = TextPrimary, fontWeight = FontWeight.Bold, fontSize = 18.sp)
                    Text("v3.0.0 · CPU × GPU × NPU 端侧融合推理", color = TextMuted, fontSize = 10.5.sp)
                }
            }
        },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text("设计目标", color = Cyan, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(4.dp))
                Text("为红米 Turbo 5 Max（天玑 9500s / MT6991，澎湃 OS 4，16GB）深度调优，同时适配任何 ARM64 Android 设备：同一模型、同一次前向里，让 CPU、Vulkan GPU 与 NPU（MediaTek NeuroPilot 或 Android NNAPI 加速器）按算子与层接力，并保留仅 GPU / 仅 CPU 路径。", color = TextSecondary, fontSize = 12.5.sp, lineHeight = 19.sp)
                Spacer(Modifier.height(12.dp))
                Text("三擎联合是怎么做的", color = Cyan, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(4.dp))
                Text("• GPU（Vulkan Compute）：量化 Embedding 查表、RMSNorm、QKV/O 投影、RoPE（布局与频率表随模型）、GQA 注意力、未卸载层 FFN；仅 GPU 模式下还负责 LM Head。权重以 Q4_0/Q8_0 原生量化驻留，不再膨胀为 FP16。\n• NPU：优先 MediaTek Neuron / MDLA，非 MediaTek 机型尝试 Android NNAPI ACCELERATOR；负责后部指定层的 FFN Gate/Up FP16 投影。\n• CPU（ARM NEON / x86 AVX2 + 持久线程池）：NPU 层的 SwiGLU 激活、Down 投影与残差相加，以及最终 RMSNorm 与 LM Head；仅 CPU 模式下用同一量化内核完成全部层。", color = TextSecondary, fontSize = 12.5.sp, lineHeight = 19.sp)
                Spacer(Modifier.height(12.dp))
                Text("边界与回退", color = Cyan, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(4.dp))
                Text("NPU 卸载只承担 FFN 的 Gate/Up 投影，不参与注意力；实际收益取决于机型、散热与分工比例。MediaTek NeuroPilot 已在天玑 9500s 真机验证；NNAPI 路径需要 Android 10+ 且驱动暴露 ACCELERATOR 设备，尚未在 Qualcomm 等真机实测。NPU 不可用、编译失败或只有 CPU/GPU NNAPI 驱动时，自动回退 CPU + GPU 联合；GPU 不可用时回退纯 CPU。应用不会把模拟当真实 NPU 展示。", color = TextSecondary, fontSize = 12.5.sp, lineHeight = 19.sp)
                Spacer(Modifier.height(12.dp))
                Text("隐私与许可", color = Cyan, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(4.dp))
                Text("所有推理在本机完成，不需要账号，也不调用云端 API。11 个内置可选模型包括 Qwen2.5 0.5B/1.5B/3B、Qwen2.5-Coder 0.5B/1.5B/3B/7B、Llama 3.2 1B/3B、TinyLlama 1.1B、SmolLM2 360M；各模型遵循其原始许可（Apache-2.0、Llama 社区许可等），需由用户自行确认并下载，应用不内嵌权重。NeuroPilot 为 MediaTek 的运行时接口，NNAPI 为 Android 系统接口。", color = TextSecondary, fontSize = 12.5.sp, lineHeight = 19.sp)
                Spacer(Modifier.height(12.dp))
                Text("硬件诊断", color = Cyan, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(4.dp))
                Text(
                    "设备：${caps.deviceName.ifBlank { "未知" }} · ${caps.osName.ifBlank { "—" }} · ${caps.android.ifBlank { "—" }} · 标称 ${caps.nominalRamGb}GB（系统 ${String.format(Locale.US, "%.1f", caps.ramGb)}GB）RAM\n" +
                    "芯片：${caps.soc.ifBlank { "未知" }} · ${caps.abi}\n" +
                    "CPU：${caps.cpuCores} 核 · 推理线程池 ${caps.cpuThreads} 线程（NEON 量化内核）\n" +
                    "GPU：${if (caps.gpuAvailable) caps.gpuName.ifBlank { "可用" } else "不可用（${caps.gpuError.ifBlank { "未探测到" }}）"}\n" +
                    "NPU：${if (caps.npuAvailable) "可用 · ${caps.npuVersion} · ${caps.npuDevice}（${caps.npuDevices}）" else caps.npuStatus}",
                    color = TextSecondary, fontSize = 11.5.sp, lineHeight = 17.sp
                )
                if (caps.npuDiagnostics.isNotBlank()) {
                    Spacer(Modifier.height(7.dp))
                    Surface(color = Surface1.copy(alpha = 0.85f), shape = RoundedCornerShape(12.dp), border = BorderStroke(1.dp, LineSoft)) {
                        Text(
                            caps.npuDiagnostics.trim(),
                            color = TextMuted, fontSize = 9.5.sp, lineHeight = 13.sp, fontFamily = FontFamily.Monospace,
                            modifier = Modifier.fillMaxWidth().padding(10.dp)
                        )
                    }
                }
                Spacer(Modifier.height(8.dp))
                TextButton(onClick = onReprobe, enabled = !reprobing) {
                    Text(if (reprobing) "正在重新探测…" else "重新检测硬件", color = if (reprobing) TextMuted else Cyan, fontWeight = FontWeight.Bold)
                }
                Text("v2.0.0：GPU 权重改为 Q4_0/Q8_0 原生量化；CPU 使用 NEON + 多线程；三擎联合为默认模式，NPU 不可用时自动 CPU+GPU；仅 GPU 与仅 CPU 模式保留可作为对照。", color = TextMuted, fontSize = 10.5.sp, lineHeight = 15.sp)
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("关闭", color = Cyan, fontWeight = FontWeight.Bold) } }
    )
}
