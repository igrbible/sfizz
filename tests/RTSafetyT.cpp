// SPDX-License-Identifier: BSD-2-Clause

// This code is part of the sfizz library and is licensed under a BSD 2-clause
// license. You should have receive a LICENSE.md file along with the code.
// If not, contact the sfizz maintainers at https://github.com/sfztools/sfizz

#include "Catch.h"
#include "TestHelpers.h"
#include "sfizz/AudioBuffer.h"
#include "sfizz/FilePool.h"
#include "sfizz/Logger.h"
#include "sfizz/Synth.h"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#if defined(__GLIBC__)
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#endif

namespace {

thread_local int gRtDepth = 0;
thread_local bool gInHook = false;
thread_local bool gTrapOnViolation = false;
thread_local int gViolations = 0;
thread_local const char* gLastTag = nullptr;

inline void recordViolation(const char* tag) noexcept
{
    ++gViolations;
    gLastTag = tag;
    if (gTrapOnViolation)
        std::abort();
}

struct ScopedRTGuard {
    explicit ScopedRTGuard(bool trap = false) noexcept
        : prevTrap_(gTrapOnViolation)
    {
        if (gRtDepth == 0) {
            gViolations = 0;
            gLastTag = nullptr;
        }
        gTrapOnViolation = trap;
        ++gRtDepth;
    }

    ~ScopedRTGuard() noexcept
    {
        --gRtDepth;
        gTrapOnViolation = prevTrap_;
    }

    ScopedRTGuard(const ScopedRTGuard&) = delete;
    ScopedRTGuard& operator=(const ScopedRTGuard&) = delete;

    static int violations() noexcept { return gViolations; }
    static const char* lastTag() noexcept { return gLastTag ? gLastTag : ""; }

private:
    bool prevTrap_ { false };
};

} // namespace

#if defined(__GLIBC__)

#define RT_EXPORT __attribute__((visibility("default")))

extern "C" {
void* __libc_malloc(size_t);
void* __libc_calloc(size_t, size_t);
void* __libc_realloc(void*, size_t);
void __libc_free(void*);
void* __libc_memalign(size_t, size_t);
}

namespace {

using MutexLockFn = int (*)(pthread_mutex_t*);
using CondWaitFn = int (*)(pthread_cond_t*, pthread_mutex_t*);
using CondTimedWaitFn = int (*)(pthread_cond_t*, pthread_mutex_t*, const struct timespec*);
using FopenFn = FILE* (*)(const char*, const char*);
using OpenFn = int (*)(const char*, int, ...);

MutexLockFn gRealMutexLock = nullptr;
CondWaitFn gRealCondWait = nullptr;
CondTimedWaitFn gRealCondTimedWait = nullptr;
FopenFn gRealFopen = nullptr;
OpenFn gRealOpen = nullptr;
OpenFn gRealOpen64 = nullptr;

__attribute__((constructor)) void initRTHooks() noexcept
{
    gInHook = true;
    gRealMutexLock = reinterpret_cast<MutexLockFn>(dlsym(RTLD_NEXT, "pthread_mutex_lock"));
    gRealCondWait = reinterpret_cast<CondWaitFn>(dlsym(RTLD_NEXT, "pthread_cond_wait"));
    gRealCondTimedWait = reinterpret_cast<CondTimedWaitFn>(dlsym(RTLD_NEXT, "pthread_cond_timedwait"));
    gRealFopen = reinterpret_cast<FopenFn>(dlsym(RTLD_NEXT, "fopen"));
    gRealOpen = reinterpret_cast<OpenFn>(dlsym(RTLD_NEXT, "open"));
    gRealOpen64 = reinterpret_cast<OpenFn>(dlsym(RTLD_NEXT, "open64"));
    gInHook = false;
}

} // namespace

extern "C" RT_EXPORT void* malloc(size_t size)
{
    if (gRtDepth > 0 && !gInHook)
        recordViolation("malloc");

    return __libc_malloc(size);
}

extern "C" RT_EXPORT void* calloc(size_t nmemb, size_t size)
{
    if (gRtDepth > 0 && !gInHook)
        recordViolation("calloc");

    return __libc_calloc(nmemb, size);
}

extern "C" RT_EXPORT void* realloc(void* ptr, size_t size)
{
    if (gRtDepth > 0 && !gInHook)
        recordViolation("realloc");

    return __libc_realloc(ptr, size);
}

extern "C" RT_EXPORT void free(void* ptr)
{
    if (ptr != nullptr && gRtDepth > 0 && !gInHook)
        recordViolation("free");

    __libc_free(ptr);
}

extern "C" RT_EXPORT void* memalign(size_t alignment, size_t size)
{
    if (gRtDepth > 0 && !gInHook)
        recordViolation("memalign");

    return __libc_memalign(alignment, size);
}

extern "C" RT_EXPORT void* aligned_alloc(size_t alignment, size_t size)
{
    if (gRtDepth > 0 && !gInHook)
        recordViolation("aligned_alloc");

    return __libc_memalign(alignment, size);
}

extern "C" RT_EXPORT int posix_memalign(void** memptr, size_t alignment, size_t size)
{
    if (gRtDepth > 0 && !gInHook)
        recordViolation("posix_memalign");

    if (alignment < sizeof(void*) || (alignment & (alignment - 1)) != 0)
        return EINVAL;

    void* ptr = __libc_memalign(alignment, size);
    if (ptr == nullptr && size != 0)
        return ENOMEM;

    *memptr = ptr;
    return 0;
}

extern "C" RT_EXPORT int pthread_mutex_lock(pthread_mutex_t* mutex)
{
    if (gRealMutexLock == nullptr) {
        gInHook = true;
        gRealMutexLock = reinterpret_cast<MutexLockFn>(dlsym(RTLD_NEXT, "pthread_mutex_lock"));
        gInHook = false;
    }

    if (gRtDepth > 0 && !gInHook)
        recordViolation("pthread_mutex_lock");

    return gRealMutexLock(mutex);
}

extern "C" RT_EXPORT int pthread_cond_wait(pthread_cond_t* cond, pthread_mutex_t* mutex)
{
    if (gRealCondWait == nullptr) {
        gInHook = true;
        gRealCondWait = reinterpret_cast<CondWaitFn>(dlsym(RTLD_NEXT, "pthread_cond_wait"));
        gInHook = false;
    }

    if (gRtDepth > 0 && !gInHook)
        recordViolation("pthread_cond_wait");

    return gRealCondWait(cond, mutex);
}

extern "C" RT_EXPORT int pthread_cond_timedwait(pthread_cond_t* cond,
                                                pthread_mutex_t* mutex,
                                                const struct timespec* abstime)
{
    if (gRealCondTimedWait == nullptr) {
        gInHook = true;
        gRealCondTimedWait = reinterpret_cast<CondTimedWaitFn>(dlsym(RTLD_NEXT, "pthread_cond_timedwait"));
        gInHook = false;
    }

    if (gRtDepth > 0 && !gInHook)
        recordViolation("pthread_cond_timedwait");

    return gRealCondTimedWait(cond, mutex, abstime);
}

extern "C" RT_EXPORT FILE* fopen(const char* pathname, const char* mode)
{
    if (gRealFopen == nullptr) {
        gInHook = true;
        gRealFopen = reinterpret_cast<FopenFn>(dlsym(RTLD_NEXT, "fopen"));
        gInHook = false;
    }

    if (gRtDepth > 0 && !gInHook)
        recordViolation("fopen");

    return gRealFopen(pathname, mode);
}

extern "C" RT_EXPORT int open(const char* pathname, int flags, ...)
{
    if (gRealOpen == nullptr) {
        gInHook = true;
        gRealOpen = reinterpret_cast<OpenFn>(dlsym(RTLD_NEXT, "open"));
        gInHook = false;
    }

    if (gRtDepth > 0 && !gInHook)
        recordViolation("open");

    mode_t mode = 0;
    const bool needsMode = (flags & O_CREAT) != 0
#ifdef O_TMPFILE
        || (flags & O_TMPFILE) == O_TMPFILE
#endif
        ;
    if (needsMode) {
        va_list args;
        va_start(args, flags);
        mode = static_cast<mode_t>(va_arg(args, int));
        va_end(args);
        return gRealOpen(pathname, flags, mode);
    }

    return gRealOpen(pathname, flags);
}

extern "C" RT_EXPORT int open64(const char* pathname, int flags, ...)
{
    if (gRealOpen64 == nullptr) {
        gInHook = true;
        gRealOpen64 = reinterpret_cast<OpenFn>(dlsym(RTLD_NEXT, "open64"));
        gInHook = false;
    }

    if (gRtDepth > 0 && !gInHook)
        recordViolation("open64");

    mode_t mode = 0;
    const bool needsMode = (flags & O_CREAT) != 0
#ifdef O_TMPFILE
        || (flags & O_TMPFILE) == O_TMPFILE
#endif
        ;
    if (needsMode) {
        va_list args;
        va_start(args, flags);
        mode = static_cast<mode_t>(va_arg(args, int));
        va_end(args);
        return gRealOpen64(pathname, flags, mode);
    }

    return gRealOpen64(pathname, flags);
}

#else

void* operator new(std::size_t size)
{
    if (gRtDepth > 0 && !gInHook)
        recordViolation("operator new");

    if (void* ptr = std::malloc(size))
        return ptr;

    throw std::bad_alloc();
}

void* operator new[](std::size_t size)
{
    if (gRtDepth > 0 && !gInHook)
        recordViolation("operator new[]");

    if (void* ptr = std::malloc(size))
        return ptr;

    throw std::bad_alloc();
}

void operator delete(void* ptr) noexcept
{
    if (ptr != nullptr && gRtDepth > 0 && !gInHook)
        recordViolation("operator delete");

    std::free(ptr);
}

void operator delete[](void* ptr) noexcept
{
    if (ptr != nullptr && gRtDepth > 0 && !gInHook)
        recordViolation("operator delete[]");

    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept
{
    if (ptr != nullptr && gRtDepth > 0 && !gInHook)
        recordViolation("operator delete");

    std::free(ptr);
}

void operator delete[](void* ptr, std::size_t) noexcept
{
    if (ptr != nullptr && gRtDepth > 0 && !gInHook)
        recordViolation("operator delete[]");

    std::free(ptr);
}

#endif

TEST_CASE("[RTSafety] Guard detects allocations, mutex locks, and file I/O")
{
    int mallocViolations = 0;
    {
        ScopedRTGuard guard;
        void* volatile p = std::malloc(16);
        std::free(p);
        mallocViolations = ScopedRTGuard::violations();
    }
    REQUIRE(mallocViolations >= 2);

    int vecViolations = 0;
    {
        ScopedRTGuard guard;
        {
            std::vector<int> v;
            v.push_back(42);
            volatile int* volatile sink = v.data();
            (void)sink;
        }
        vecViolations = ScopedRTGuard::violations();
    }
    REQUIRE(vecViolations >= 2);

    int newViolations = 0;
    {
        ScopedRTGuard guard;
        int* volatile p = new int(7);
        delete p;
        newViolations = ScopedRTGuard::violations();
    }
    REQUIRE(newViolations >= 2);

#if defined(__GLIBC__)
    int mutexViolations = 0;
    std::mutex mutex;
    {
        ScopedRTGuard guard;
        std::lock_guard<std::mutex> lock(mutex);
        mutexViolations = ScopedRTGuard::violations();
    }
    REQUIRE(mutexViolations >= 1);

    int fopenViolations = 0;
    {
        ScopedRTGuard guard;
        FILE* f = std::fopen("/dev/null", "r");
        if (f != nullptr)
            std::fclose(f);

        fopenViolations = ScopedRTGuard::violations();
    }
    REQUIRE(fopenViolations >= 1);
#endif
}

TEST_CASE("[RTSafety] FilePool::getFilePromise and FileData::getData are RT-safe")
{
    sfz::FilePool pool;
    auto logger = std::make_shared<sfz::Logger>();
    logger->setBufferingEnabled(true);

    sfz::FileDataPtr streamingFile;
    sfz::FileDataPtr ramFile;
    {
        sfz::FileLoader streamLoader { pool, testFilesDir(), 512, false, {}, logger.get() };
        streamingFile = streamLoader.preloadFile(sfz::FileId("looped_flute.wav"), 0);
        sfz::FileLoader ramLoader { pool, testFilesDir(), 512, true, {}, logger.get() };
        ramFile = ramLoader.preloadFile(sfz::FileId("kick.wav"), 0);
    }
    REQUIRE(streamingFile);
    REQUIRE(ramFile);
    REQUIRE(!streamingFile->fullyLoaded);
    REQUIRE(ramFile->fullyLoaded);

    std::atomic<bool> stopControl { false };
    std::thread controlThread([&]() {
        while (!stopControl.load(std::memory_order_acquire)) {
            sfz::FileLoader loader { pool, testFilesDir(), 512, false };
            auto loaded = loader.preloadFile(sfz::FileId("snare.wav"), 0);
            (void)loaded;
            pool.collectGarbage();
        }
    });

    int rtViolations = 0;
    const char* rtTag = "";
    bool gotValidSpans = true;
    {
        ScopedRTGuard guard;
        for (int i = 0; i < 64; ++i) {
            sfz::FileDataHolder h1 = pool.getFilePromise(streamingFile, false, logger);
            sfz::FileDataHolder h2 = pool.getFilePromise(ramFile, false, logger);
            if (!h1 || !h2) {
                gotValidSpans = false;
                break;
            }
            auto s1 = h1->getData();
            auto s2 = h2->getData();
            if (s1.getNumFrames() == 0 || s2.getNumFrames() == 0) {
                gotValidSpans = false;
                break;
            }
        }
        rtViolations = ScopedRTGuard::violations();
        rtTag = ScopedRTGuard::lastTag();
    }

    stopControl.store(true, std::memory_order_release);
    controlThread.join();
    pool.waitForBackgroundLoading();

    INFO("Last RT violation: " << rtTag);
    REQUIRE(gotValidSpans);
    REQUIRE(rtViolations == 0);
}

TEST_CASE("[RTSafety] Synth MIDI events and renderBlock are RT-safe")
{
    sfz::Synth synth;
    synth.setPreloadSize(1024);
    synth.setLogBufferingEnabled(true);
    REQUIRE(synth.loadSfzString(testFile("rt_safety.sfz"), R"(
        <region> key=60 sample=looped_flute.wav loop_mode=no_loop
        <region> key=62 sample=kick.wav
        <region> key=64 sample=ramp_wave.wav oscillator=on
        <region> key=66 sample=embedded_beep.wav
        <sample> name=embedded_beep.wav base64data=UklGRjAAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQwAAAAAAAD///8AAAAAAAA=
    )"));

    sfz::AudioBuffer<float> buffer { 2, static_cast<unsigned>(synth.getSamplesPerBlock()) };

    // Warm up one block outside the guard to absorb any one-time libc/platform init.
    synth.renderBlock(buffer);

    int rtViolations = 0;
    const char* rtTag = "";
    {
        ScopedRTGuard guard;
        synth.noteOn(0, 60, 100);
        synth.noteOn(0, 62, 100);
        synth.noteOn(0, 64, 100);
        synth.noteOn(0, 66, 100);
        synth.hdcc(0, 7, 0.8f);
        synth.pitchWheel(0, 1024);
        for (int block = 0; block < 8; ++block)
            synth.renderBlock(buffer);

        synth.noteOff(0, 60, 0);
        synth.noteOff(0, 62, 0);
        synth.noteOff(0, 64, 0);
        synth.noteOff(0, 66, 0);
        for (int block = 0; block < 4; ++block)
            synth.renderBlock(buffer);

        rtViolations = ScopedRTGuard::violations();
        rtTag = ScopedRTGuard::lastTag();
    }

    synth.getResources().getFilePool().waitForBackgroundLoading();

    INFO("Last RT violation: " << rtTag);
    REQUIRE(rtViolations == 0);
}
