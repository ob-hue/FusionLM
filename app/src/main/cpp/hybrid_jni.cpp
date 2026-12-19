#include <jni.h>
#include "engine.h"
#include <string>

namespace {
HybridEngine* eng(jlong h) { return (HybridEngine*)(uintptr_t)h; }
void emitToJava(JNIEnv* env, jobject cb, const std::string& type, const std::string& data) {
    if (!cb) return;
    jclass cls = env->GetObjectClass(cb);
    jmethodID mid = env->GetMethodID(cls, "onEvent", "(Ljava/lang/String;Ljava/lang/String;)V");
    if (mid) {
        jstring jt = env->NewStringUTF(type.c_str());
        jstring jd = env->NewStringUTF(data.c_str());
        env->CallVoidMethod(cb, mid, jt, jd);
        if (env->ExceptionCheck()) env->ExceptionClear();
        env->DeleteLocalRef(jt); env->DeleteLocalRef(jd);
    }
    env->DeleteLocalRef(cls);
}
std::string jstr(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* p = env->GetStringUTFChars(s, nullptr);
    std::string r = p ? p : "";
    if (p) env->ReleaseStringUTFChars(s, p);
    return r;
}
}

extern "C" JNIEXPORT jlong JNICALL Java_com_hybridcore_app_engine_NativeBridge_nativeCreate(JNIEnv*, jobject) {
    return (jlong)(uintptr_t)new HybridEngine();
}
extern "C" JNIEXPORT void JNICALL Java_com_hybridcore_app_engine_NativeBridge_nativeDestroy(JNIEnv*, jobject, jlong h) {
    delete eng(h);
}
extern "C" JNIEXPORT jstring JNICALL Java_com_hybridcore_app_engine_NativeBridge_nativeProbe(JNIEnv* env, jobject) {
    std::string r = HybridEngine::probeJson();
    return env->NewStringUTF(r.c_str());
}
extern "C" JNIEXPORT jstring JNICALL Java_com_hybridcore_app_engine_NativeBridge_nativeLoad(JNIEnv* env, jobject, jlong h, jstring path, jstring options, jobject cb) {
    std::string r = eng(h)->load(jstr(env, path), jstr(env, options), [&](const std::string& t, const std::string& d) { emitToJava(env, cb, t, d); });
    return env->NewStringUTF(r.c_str());
}
extern "C" JNIEXPORT jstring JNICALL Java_com_hybridcore_app_engine_NativeBridge_nativeGenerate(JNIEnv* env, jobject, jlong h, jstring prompt, jstring params, jobject cb) {
    std::string r = eng(h)->generate(jstr(env, prompt), jstr(env, params), [&](const std::string& t, const std::string& d) { emitToJava(env, cb, t, d); });
    return env->NewStringUTF(r.c_str());
}
extern "C" JNIEXPORT void JNICALL Java_com_hybridcore_app_engine_NativeBridge_nativeStop(JNIEnv*, jobject, jlong h) {
    if (h) eng(h)->requestStop();
}
extern "C" JNIEXPORT jstring JNICALL Java_com_hybridcore_app_engine_NativeBridge_nativeInfo(JNIEnv* env, jobject, jlong h) {
    return env->NewStringUTF(eng(h)->infoJson().c_str());
}
extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM*, void*) { return JNI_VERSION_1_6; }
