package com.hybridcore.app

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.union
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import com.hybridcore.app.ui.AboutDialog
import com.hybridcore.app.ui.Backdrop
import com.hybridcore.app.ui.ChatScreen
import com.hybridcore.app.ui.ErrorDialog
import com.hybridcore.app.ui.HomeScreen
import com.hybridcore.app.ui.HybridTheme
import com.hybridcore.app.ui.ModelsScreen
import com.hybridcore.app.ui.UrlImportDialog

class MainActivity : ComponentActivity() {
    private lateinit var vm: AppViewModel

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        vm = AppViewModel(application)
        setContent {
            HybridTheme {
                HybridApp(vm)
            }
        }
    }
}

@Composable
private fun HybridApp(vm: AppViewModel) {
    var showUrlDialog by remember { mutableStateOf(false) }
    val filePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) vm.importLocal(uri)
    }
    BackHandler(enabled = vm.screen != Screen.Home) {
        if (!vm.generating && !vm.loading) vm.screen = Screen.Home
    }
    Box(Modifier.fillMaxSize()) {
        Backdrop()
        Box(
            Modifier
                .fillMaxSize()
                .windowInsetsPadding(WindowInsets.safeDrawing)
        ) {
            when (vm.screen) {
                Screen.Home -> HomeScreen(vm, onOpenModels = { vm.screen = Screen.Models })
                Screen.Chat -> ChatScreen(vm)
                Screen.Models -> ModelsScreen(
                    vm,
                    onBack = { vm.screen = Screen.Home },
                    onPickFile = { filePicker.launch(arrayOf("*/*")) },
                    onOpenUrl = { showUrlDialog = true }
                )
            }
        }
        val err = vm.errorDialog
        if (err != null) {
            ErrorDialog(message = err, onDismiss = { vm.dismissError() })
        }
        if (vm.showAbout) {
            AboutDialog(caps = vm.caps, reprobing = vm.reprobing, onReprobe = { vm.reprobe() }, onDismiss = { vm.showAbout = false })
        }
        if (showUrlDialog) {
            UrlImportDialog(onDismiss = { showUrlDialog = false }, onConfirm = { url -> vm.importFromUrl(url) })
        }
    }
}
