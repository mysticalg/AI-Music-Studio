#pragma once
#include "LegacyBridgeProtocol.h"
#pragma pack(push, 4)
struct LegacyMidiEvent {
    int32_t deltaFrames;
    uint8_t data[4];
};
struct LegacyInstrumentBlock {
    LegacyBridgeBlock audio; // version=2; same base offsets; inputs=0, outputs=original count
    uint32_t parameterCount; // min(original parameter count, 256)
    float parametersInitial[256]; // original values after restoring bank; helper writes on ready
    float parametersValues[256]; // client values; only dirty entries are applied
    uint8_t parametersDirty[256]; // client sets; helper clears after applying
    float outputPairGains[16]; // linear gains for original stereo output pairs
    uint32_t midiCount;
    LegacyMidiEvent midi[2048];
};
#pragma pack(pop)
static_assert(sizeof(LegacyMidiEvent)==8);
static_assert(offsetof(LegacyInstrumentBlock,parameterCount)==66048);
static_assert(offsetof(LegacyInstrumentBlock,parametersInitial)==66052);
static_assert(offsetof(LegacyInstrumentBlock,parametersValues)==67076);
static_assert(offsetof(LegacyInstrumentBlock,parametersDirty)==68100);
static_assert(offsetof(LegacyInstrumentBlock,outputPairGains)==68356);
static_assert(offsetof(LegacyInstrumentBlock,midiCount)==68420);
static_assert(offsetof(LegacyInstrumentBlock,midi)==68424);
static_assert(sizeof(LegacyInstrumentBlock)==84808);
// CLI adds --instrument; same named objects and commands as audio FX protocol.
// maxFrames=4096. MIDI count <=2048, deltaFrames in [0,frames-1].
// Helper initializes Initial and Values from the restored original synth and clears Dirty.
