package com.hybridcore.app.engine

interface NativeCallback {
    fun onEvent(type: String, data: String)
}

object NativeBridge {
    init {
        System.loadLibrary("fusionlm")
    }

    external fun nativeCreate(): Long
    external fun nativeDestroy(handle: Long)
    external fun nativeProbe(): String
    external fun nativeLoad(handle: Long, path: String, optionsJson: String, callback: NativeCallback): String
    external fun nativeGenerate(handle: Long, prompt: String, paramsJson: String, callback: NativeCallback): String
    external fun nativeStop(handle: Long)
    external fun nativeInfo(handle: Long): String
}
