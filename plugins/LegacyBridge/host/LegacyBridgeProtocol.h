#pragma once
#include <cstdint>
#include <cstddef>
// Local IPC only; common ABI for x86 helper and x64 proxy. All fields little-endian.
#pragma pack(push, 4)
struct LegacyBridgeBlock {
    uint32_t magic;              // 0x4d4c4231
    uint32_t version;            // 1
    uint32_t status;             // 0 initializing/pending, 1 ready/ok, 2 error, 3 stopped
    uint32_t command;            // 1 process, 2 stop, 3 reset (returns error; restart child instead)
    uint32_t frames;
    uint32_t sampleRate;
    uint32_t maxFrames;          // 4096
    uint32_t sequence;
    uint32_t processedSequence;
    uint32_t latencySamples;
    uint32_t inputs;
    uint32_t outputs;
    int64_t framePosition;
    double bpm;
    char message[448];
    float input[2][4096];
    float output[2][4096];
};
#pragma pack(pop)
static_assert(offsetof(LegacyBridgeBlock, input) == 512);
static_assert(offsetof(LegacyBridgeBlock, output) == 33280);
static_assert(sizeof(LegacyBridgeBlock) == 66048);
// Object names: Local\\MutagenLegacy_<TOKEN>_memory, _request, _response.
// Client creates mapping/events. Events are auto-reset. Child opens existing handles.
// Child CLI: --server TOKEN --parent-pid PID --plugin DLL --fxb BANK --rate RATE
// The child signals response once when ready; then once per completed request.
